"""Complex grouped-query attention, and how it bolts onto a frozen backbone.

Two pieces:

``ComplexGQA``
    Queries and keys are complex. Scores are the **Born-rule** readout
    ``|<q|k>|^2`` — not a real dot product — and values are summed coherently
    before the real part is read out. Grouped-query: ``n_kv_heads`` key/value
    heads are shared across ``n_heads / n_kv_heads`` query heads, so the KV
    cache shrinks by that factor while the phase geometry stays per-query.
    With ``n_kv_heads == n_heads`` it is plain complex multi-head attention.

``ComplexQSAAdapter``
    The retrofit. A frozen pretrained decoder layer keeps its real-valued
    attention and MLP; this adapter reads its hidden states, runs them through
    the complex stack (norm -> ComplexGQA -> gate neuron -> projection) and adds
    the result back. The output projection is **zero-initialised**, so at step 0
    the graft is exactly the identity and the pretrained model is bit-identical
    to itself. That is the whole point: you are not converting a real model into
    a complex one and hoping it survives — you are bolting a complex path onto a
    model that never moves.

The gate neuron defaults to the Elbàlor neuron, which lives in a separate
distribution. ``pip install qsa-attention[neuron]`` provides it; ``ComplexGQA``
on its own needs only torch.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from mirror_dimension import TagNativePhaseRoPE

__all__ = ["ComplexGQA", "ComplexQSAAdapter", "ComplexGraftLayer",
           "apply_complex_graft", "unwrap_complex_graft", "complex_parameters"]


class ComplexGQA(nn.Module):
    """Grouped-query complex attention with a Born-rule score.

    Args:
        d_model: model width.
        n_heads: query heads.
        n_kv_heads: key/value heads (must divide ``n_heads``). ``None`` = MHA.
        base: phase base for the tag-native rotation.
        causal: apply a causal mask over the local window.
    """

    def __init__(self, d_model, n_heads, n_kv_heads=None, dropout=0.0,
                 base=10000.0, causal=True, memory_window=None):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must divide by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        if n_heads % self.n_kv_heads:
            raise ValueError("n_kv_heads must divide n_heads")
        self.group = n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.causal = causal
        # Hot-read bound: how many of the newest diary entries join each
        # forward as extra attention columns. The diary itself is the
        # persistent store (bounded by max_entries, saved to disk, every
        # entry tag-addressable); this only bounds the per-step read, which
        # is what keeps a long training run's attention cost flat instead
        # of growing with every committed entry. ``None`` = read the whole
        # diary (the 0.3.5/0.3.6 behaviour, kept for tiny diaries and
        # backwards compatibility); callers that train or serve long
        # conversations must pass a window -- Jervis passes 1024.
        self.memory_window = memory_window
        self.dropout = nn.Dropout(dropout)

        kv_dim = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.k_proj = nn.Linear(d_model, 2 * kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, 2 * kv_dim, bias=False)
        self.o_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.rope = TagNativePhaseRoPE(self.head_dim, base=base)

    def _split(self, packed, n_heads):
        r, i = packed.chunk(2, dim=-1)
        B, T, _ = r.shape
        shape = (B, T, n_heads, self.head_dim)
        return r.reshape(shape), i.reshape(shape)

    def forward(self, x, tags=None, memory=None):
        """x: (B, T, d_model) real. Returns (out, stats) and sets ``pending``.

        ``memory`` is a ``mirror_dimension.EternalMemory`` diary for this
        layer (or any object with ``recent(n)`` / ``size``). When given, the
        diary's stored keys/values join the local window as extra columns
        every query may attend to, and the raw (unrotated, ungrouped) KV of
        this call is exposed as ``self.pending`` for the caller to commit
        with ``memory.append(...)`` after the step. Without memory the
        behaviour is unchanged, which keeps every existing caller working.
        """
        B, T, _ = x.shape
        qr, qi = self._split(self.q_proj(x), self.n_heads)
        kr, ki = self._split(self.k_proj(x), self.n_kv_heads)
        vr, vi = self._split(self.v_proj(x), self.n_kv_heads)
        # Raw KV keep references here, before rotation and group fan-out,
        # so the diary write is exactly reversible by tag.
        raw_k = (kr.detach(), ki.detach())
        raw_v = (vr.detach(), vi.detach())

        if tags is None:
            tags = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        tags = tags.to(x.device)
        if tags.dim() > 1:
            # Positional tags are shared across the batch; keep one row.
            tags = tags[0]

        # (B, H, T, dh): the layout the tag rotation expects (..., T, head_dim).
        qr, qi = qr.permute(0, 2, 1, 3), qi.permute(0, 2, 1, 3)
        kr, ki = kr.permute(0, 2, 1, 3), ki.permute(0, 2, 1, 3)
        vr, vi = vr.permute(0, 2, 1, 3), vi.permute(0, 2, 1, 3)

        # Tag-native rotation on queries and keys only. Unit modulus, so the
        # Hermitian product keeps exactly the tag offset.
        qr, qi = self.rope.rotate_tag_only(qr, qi, tags)
        kr, ki = self.rope.rotate_tag_only(kr, ki, tags)

        # Resonance phase read off the (already tag-rotated) key argument,
        # for the diary. kr/ki here are (B, Hkv, T, dh); permuting to
        # (B, T, Hkv, dh) puts row 0 in the diary layout (T, n_head, head_dim)
        # directly -- NO further transpose (an extra permute(1,0,2) shipped
        # (Hkv, T, dh), which made EternalMemory.append raise on shape and
        # ComplexGraftLayer silently swallow it, so the diary never grew).
        theta_res = self.rope.resonance(
            kr.permute(0, 2, 1, 3), ki.permute(0, 2, 1, 3))  # (B,T,Hkv,dh)
        self.pending = {
            "k_r": raw_k[0][0].contiguous(),
            "k_i": raw_k[1][0].contiguous(),
            "v_r": raw_v[0][0].contiguous(),
            "v_i": raw_v[1][0].contiguous(),
            "res_phase": theta_res[0].contiguous(),
        }

        # Grouped-query: share each KV head across its query group.
        if self.group > 1:
            kr = kr.repeat_interleave(self.group, dim=1)
            ki = ki.repeat_interleave(self.group, dim=1)
            vr = vr.repeat_interleave(self.group, dim=1)
            vi = vi.repeat_interleave(self.group, dim=1)

        # torch.complex has no bfloat16/half kernel, so the streams are lifted
        # through float32. The graft then keeps complex64 regardless of the
        # base model's autocast dtype.
        q = torch.complex(qr.float(), qi.float())
        k = torch.complex(kr.float(), ki.float())
        v = torch.complex(vr.float(), vi.float())

        n_mem = 0
        if memory is not None and getattr(memory, "size", 0):
            # Hot read: the newest ``memory_window`` entries only. Scores are
            # (B, H, T, T + n_mem), so reading the whole diary made every
            # step costlier than the last until the allocator died -- the
            # diary growing unboundedly per forward IS the memory design
            # (it persists on disk); the per-step read must stay bounded.
            n_read = (memory.size if self.memory_window is None
                      else min(memory.size, int(self.memory_window)))
            mk_r, mk_i, _mres, mv_r, mv_i, _mtags = memory.recent(n_read)
            # diary stores KV heads tag-rotated; share across query groups
            def _diary(t):
                t = t.float().to(x.device).permute(1, 0, 2).unsqueeze(0)  # (1,Hkv,Nm,dh)
                if self.group > 1:
                    t = t.repeat_interleave(self.group, dim=1)
                return t.expand(B, -1, -1, -1)
            mem_k = torch.complex(_diary(mk_r), _diary(mk_i))
            mem_v_r, mem_v_i = _diary(mv_r), _diary(mv_i)
            mem_v = torch.complex(mem_v_r, mem_v_i)
            k = torch.cat([mem_k, k], dim=2)
            v = torch.cat([mem_v, v], dim=2)
            n_mem = mem_k.shape[2]

        inner = torch.matmul(q, k.conj().transpose(-1, -2))   # (B,H,T,T+Nm) complex
        # Born readout: probability from magnitude squared.
        scores = inner.real.pow(2) + inner.imag.pow(2)
        scores = scores / math.sqrt(self.head_dim)

        if self.causal and (T > 1 or n_mem):
            mask = torch.full((T, T + n_mem), float("-inf"), device=x.device)
            mask[:, n_mem:] = torch.triu(
                torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
            mask[:, :n_mem] = 0.0
            scores = scores + mask

        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        stats = {"entropy": _entropy(weights)}
        if memory is not None:
            stats["memory"] = n_mem

        # Coherent sum of complex values, then read the real part.
        out_r = torch.matmul(weights.to(v.real.dtype), v.real)  # (B,H,T,dh)
        out_i = torch.matmul(weights.to(v.imag.dtype), v.imag)
        out = torch.cat([out_r, out_i], dim=-1)                  # (B,H,T,2dh)
        out = out.permute(0, 2, 1, 3).reshape(B, T, 2 * self.d_model)
        # The complex path runs in float32; the projection follows the base
        # model's dtype (fp16/bf16), so bridge before the matmul.
        out = out.to(self.o_proj.weight.dtype)
        return self.o_proj(out), stats


def _entropy(weights):
    """Mean entropy of the attention weights, computed in chunks along the
    query axis and under no_grad. The naive form materialised a second
    full-size copy of ``weights`` (``p.log()``) inside a forward that had
    already allocated the scores -- on a long diary read that copy alone
    was the OOM. Chunking keeps the stat's own footprint at one query row."""
    with torch.no_grad():
        total, n = 0.0, 0
        for w in weights.chunk(8, dim=-2):
            p = w.clamp_min(1e-9)
            total += float((-(p * p.log()).sum(-1)).mean()) * w.size(-2)
            n += w.size(-2)
        return total / max(n, 1)


def default_neuron(d_model):
    """The Elbàlor gate neuron, imported lazily.

    It ships in ``elbalor-neuron``, which is a separate distribution, so this
    module (and ``ComplexGQA``) stays installable with torch alone.
    """
    try:
        from elbalor import ElbalorNeuron
    except ImportError:
        try:
            from necro import ElbalorNeuron
        except ImportError as e:
            raise ImportError(
                "ComplexQSAAdapter needs the Elbàlor gate neuron. Install it "
                "with:  pip install \"qsa-attention[neuron]\"") from e
    return ElbalorNeuron(d_model)


class ComplexQSAAdapter(nn.Module):
    """Zero-initialised complex path bolted onto a frozen decoder layer.

    Args:
        neuron: any real->real ``nn.Module`` used as the gate. Defaults to the
            Elbàlor neuron (see ``default_neuron``).
    """

    def __init__(self, d_model, n_heads, n_kv_heads=None, dropout=0.05,
                 base=10000.0, neuron=None, memory_window=None):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.gqa = ComplexGQA(d_model, n_heads, n_kv_heads, dropout=dropout,
                              base=base, memory_window=memory_window)
        self.neuron = neuron if neuron is not None else default_neuron(d_model)
        self.out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.res_scale = 1.0
        self._complex_neuron = None

    def _wants_complex(self):
        """True when the gate neuron carries complex parameters.

        ``ComplexGQA`` returns a real tensor (real and imaginary streams are
        concatenated and projected), while the Elbàlor neuron works in the
        complex field. Without this bridge the real tensor hits a complex
        weight and the whole graft dies with a dtype error on the first
        forward pass.
        """
        if self._complex_neuron is None:
            self._complex_neuron = any(p.is_complex()
                                       for p in self.neuron.parameters())
        return self._complex_neuron

    def forward(self, h, tags=None, memory=None):
        x = self.gqa(self.norm(h), tags=tags, memory=memory)[0]
        self.pending = getattr(self.gqa, "pending", None)
        # ComplexQSAAdapter returns a real tensor. The Elbàlor neuron takes real
        # input and complexifies internally, so do not lift it here.
        if x.is_complex():
            x = x.real
        y = self.neuron(x)
        if y.is_complex():
            y = y.real
        # The complex path runs in float32; the host model may be fp16/bf16.
        y = y.to(self.out.weight.dtype)
        return self.out(y).to(h.dtype) * self.res_scale


class ComplexGraftLayer(nn.Module):
    """Wraps a frozen ``transformers`` decoder layer, adds the complex path."""

    def __init__(self, base_layer, d_model, n_heads, n_kv_heads=None,
                 neuron=None, memory_window=None):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.adapter = ComplexQSAAdapter(d_model, n_heads, n_kv_heads,
                                        neuron=neuron,
                                        memory_window=memory_window)
        # Backwards-compatible knob: callers and persisted grafts read it
        # back off the layer. Default covers the training case; a caller
        # that attaches a tiny diary may set it to None for a full read.
        self.memory_window = memory_window
        # Eternal KV diary for this layer (mirror_dimension.EternalMemory).
        # None = no persistent memory (previous behaviour). The trainer and
        # the loader attach one; every forward then reads the diary and
        # commits its pending KV write after the step.
        self.memory = None
        self.pending = None
        # While True, forwards still READ the diary but never commit to it.
        # The trainer sets this around eval/probe forwards: scoring the
        # held-out set must measure the model, not grow its memory with
        # validation batches (which also evicted real entries at the cap).
        self.commit_enabled = True

    def __getattr__(self, name):
        """Delegate layer metadata (attention_type, rotary_emb, ...) to base.

        ``Qwen2Model`` reads ``decoder_layer.attention_type`` and friends, so a
        wrapper that does not forward unknown attributes breaks the model it is
        supposed to be bolting onto.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    def forward(self, hidden_states, *args, **kwargs):
        tags = kwargs.pop("tags", None)
        memory = kwargs.pop("memory", None) or getattr(self, "memory", None)
        out = self.base(hidden_states, *args, **kwargs)
        h = out[0] if isinstance(out, tuple) else out
        graft = self.adapter(h, tags=tags, memory=memory)
        self.pending = getattr(self.adapter, "pending", None)
        # Commit this step's KV to the Eternal diary (batch-shared, row 0,
        # exactly the library contract). Bounded: retire oldest entries
        # rather than raising mid-run.
        if memory is not None and self.pending and self.commit_enabled:
            try:
                p = self.pending
                need = p["k_r"].shape[0]
                cap = memory.max_entries
                size = memory.size
                if size + need > cap:
                    # Amortized compaction: drop to 75% of capacity in one
                    # truncate instead of re-stamping the whole diary on
                    # every forward past the bound. Oldest entries retire;
                    # survivors keep their payloads exactly (truncate
                    # re-stamps tags with the compensating rotation).
                    keep = max(0, int(cap * 0.75) - need)
                    if keep < size:
                        memory.truncate(keep)
                        size = memory.size
                if size + need <= cap:
                    memory.append(p["k_r"], p["k_i"], p["v_r"], p["v_i"],
                                  p.get("res_phase"))
            except Exception:
                pass  # memory write must never kill the host forward
        h = h + graft
        if isinstance(out, tuple):
            return (h,) + tuple(out[1:])
        return h


def _blocks(model):
    return getattr(getattr(model, "model", model), "layers", None)


def apply_complex_graft(model, d_model, n_heads, n_kv_heads=None,
                        num_upper_layers=4, neuron=None, memory_window=None):
    """Attach the complex path to the top N decoder layers, frozen underneath.

    ``memory_window`` bounds how many of the newest Eternal KV diary entries
    each grafted layer reads per forward (None = whole diary, the pre-0.3.7
    behaviour). Any caller whose diary grows without bound -- training, or
    a long-lived chat -- must pass one, or attention cost grows with every
    committed entry until the allocator dies.
    """
    blocks = _blocks(model)
    if blocks is None:
        raise AttributeError("no decoder layer list found (model.model.layers)")
    chosen = range(max(0, len(blocks) - num_upper_layers), len(blocks))
    wrapped = []
    for idx in chosen:
        base = blocks[idx]
        layer = ComplexGraftLayer(base, d_model, n_heads, n_kv_heads,
                                  neuron=neuron,
                                  memory_window=memory_window)
        # Grafting a model that is already on the GPU is the normal case; the
        # new branch has to land where the frozen one lives.
        #
        # Match the DEVICE always, but never cast a complex tensor to the base
        # model's real dtype: ``.to(dtype=bf16)`` silently discards the
        # imaginary part, after which the grafted neuron fails on its first
        # forward pass with "complex<float> != float".
        #
        # This must go through ``.to()`` and never through
        # ``p.data = p.data.to(dtype)``. Assigning ``.data`` skips ``_apply``,
        # which is the only hook that lets a complex module (``ComplexLinear``,
        # ``ElbalorNeuron``, ``ArchD_STDP_Linear``) protect itself. Bypassing it
        # cast the Elbàlor core's float32 companions to bf16 and killed the
        # graft in ``torch.complex``. ``.to()`` lets each module decide what it
        # can hold.
        anchor = next(base.parameters(), None)
        if anchor is not None:
            layer.to(device=anchor.device)
            if anchor.is_floating_point():
                layer.to(dtype=anchor.dtype)
        blocks[idx] = layer
        wrapped.append(layer)
    return wrapped


def unwrap_complex_graft(model):
    """Remove the complex branches so the real model can be serialised.

    The Elbàlor neuron keeps complex64 weights. Safetensors has no C64 dtype,
    so a model carrying the adapters cannot be written to ``.safetensors``.
    The adapters are therefore saved separately with ``torch.save`` and
    re-attached by the loader — the merged file stays a plain real-valued
    Hugging Face checkpoint that any runtime can open.
    """
    blocks = _blocks(model)
    if blocks is None:
        return 0
    restored = 0
    for i, layer in enumerate(blocks):
        if isinstance(layer, ComplexGraftLayer):
            blocks[i] = layer.base
            restored += 1
    return restored


def complex_parameters(model):
    """The trainable set: everything the graft added, nothing it froze."""
    return [p for p in model.parameters() if p.requires_grad]
