"""QSA with a live eternal-KV memory attached, plus the block that hosts it.

The only change to stock QSA is *where the position phase comes from* and *what
else is in the key set*:

* every query and key is rotated by ``TagNativePhaseRoPE`` using its own tag,
  so the Hermitian score depends on ``Delta t`` alone, not on the slot;
* the key set is ``[memory ; current window]`` — the diary entries are already
  tag-rotated on disk, so they only need their stored resonance phase applied;
* the causal mask covers the current window only. Memory is, by definition, in
  the past.

Everything else is the paper's math: Hermitian interference, CP^(n-1)
normalisation (row L2, no exponentials), coherent superposition, Born readout.

Requires ``mirror-dimension>=0.3.0`` for the tag-native rotation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mirror_dimension import TagNativePhaseRoPE, rotate_by_phase

from .attention import cp_superposition
from .complex_linear import ComplexLinear
from .layers import ComplexFeedForward
from .norm import ComplexRMSNorm

__all__ = ["MemoryQSA", "NematronBlock"]


class MemoryQSA(nn.Module):
    """Complex-projective attention over ``[eternal memory ; local window]``.

    Args:
        d_model, n_heads: as in QSA.
        base: phase base, must match the diary's (default 10000).
        memory_window: how many of the most recent diary entries participate.
            Set 0 to run the block with no memory at all.
        n_kv_heads: grouped-query heads. ``None`` keeps one KV head per query
            head, bit for bit identical to the ungrouped path.
    """

    def __init__(self, d_model, n_heads, dropout=0.0, base=10000.0,
                 memory_window=256, learnable_resonance=True,
                 n_kv_heads=None):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must divide by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        # Grouped-query: share K/V across query-head groups. ``None`` keeps the
        # original one-head-per-query behaviour, bit for bit.
        self.n_kv_heads = n_kv_heads or n_heads
        if n_heads % self.n_kv_heads:
            raise ValueError("n_kv_heads must divide n_heads")
        self.group = n_heads // self.n_kv_heads
        self.d_k = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.d_k
        self.memory_window = memory_window
        self.res_scale = 0.9

        self.wq = ComplexLinear(d_model, d_model)
        self.wk = ComplexLinear(d_model, self.kv_dim)
        self.wv = ComplexLinear(d_model, self.kv_dim)
        self.wo = ComplexLinear(d_model, d_model)
        self.rope = TagNativePhaseRoPE(self.d_k, base=base,
                                       learnable_resonance=learnable_resonance)
        self.dropout = nn.Dropout(dropout)

    def _heads(self, t, n_heads=None):
        n = n_heads or self.n_heads
        B, T, _ = t.shape
        return t.view(B, T, n, self.d_k).transpose(1, 2)

    def forward(self, r, i, tags, memory=None, attention_mask=None):
        """Return ``(delta_r, delta_i, pending)``.

        ``pending`` is what the caller commits to the diary *after* the step:
        raw (unrotated, ungrouped) keys/values plus the key-side resonance
        phase, so the write is exactly reversible by tag.
        """
        B, T, C = r.shape
        zero = torch.zeros_like(r)
        if tags is not None and tags.dim() > 1:
            # Tags are positional and shared across the batch.
            tags = tags[0]

        qr, qi = self.wq(r, zero)
        kr, ki = self.wk(r, zero)
        vr, vi = self.wv(r, zero)
        q_r, q_i = self._heads(qr), self._heads(qi)
        k_r, k_i = self._heads(kr, self.n_kv_heads), self._heads(ki, self.n_kv_heads)
        v_r, v_i = self._heads(vr, self.n_kv_heads), self._heads(vi, self.n_kv_heads)

        # The key's resonance phase is read off its *pre-rotation* argument,
        # then folded into the rotation. Values never see any of this.
        theta_res_k = self.rope.resonance(k_r, k_i)

        q_r, q_i = self.rope.rotate(q_r, q_i, tags)
        k_r, k_i = self.rope.rotate(k_r, k_i, tags)

        # What the diary stores is the KV head set, before it is fanned out
        # across query groups. Keep these references now: after the expansion
        # below, ``k_r`` has n_heads rows and writing that to memory would
        # silently multiply the diary's head count by the group size.
        kv_write = (k_r, k_i, v_r, v_i, theta_res_k)

        # Share each KV head across its query group after rotation, so the
        # phase is computed once per KV head and then reused.
        if self.group > 1:
            k_r = k_r.repeat_interleave(self.group, dim=1)
            k_i = k_i.repeat_interleave(self.group, dim=1)
            v_r = v_r.repeat_interleave(self.group, dim=1)
            v_i = v_i.repeat_interleave(self.group, dim=1)
            theta_res_k = theta_res_k.repeat_interleave(self.group, dim=1)

        all_k = (k_r, k_i)
        all_v = (v_r, v_i)
        n_mem = 0

        if memory is not None and self.memory_window > 0 and memory.size > 0:
            m_kr, m_ki, m_res, m_vr, m_vi, _ = memory.recent(self.memory_window)
            # Stored keys are already rotated by their own tags; add resonance.
            m_kr, m_ki = rotate_by_phase(
                m_kr.transpose(0, 1).unsqueeze(0),
                m_ki.transpose(0, 1).unsqueeze(0),
                m_res.transpose(0, 1).unsqueeze(0),
            )
            # Memory is batch-shared: every sequence sees the same diary.
            m_kr = m_kr.expand(B, -1, -1, -1)
            m_ki = m_ki.expand(B, -1, -1, -1)
            m_vr_x = m_vr.transpose(0, 1).unsqueeze(0).expand(B, -1, -1, -1)
            m_vi_x = m_vi.transpose(0, 1).unsqueeze(0).expand(B, -1, -1, -1)
            # The diary stores KV heads; the local window here is per query
            # head. Share each diary head across its group, exactly like the
            # window's keys, or the two sets cannot be concatenated.
            if self.group > 1:
                m_kr = m_kr.repeat_interleave(self.group, dim=1)
                m_ki = m_ki.repeat_interleave(self.group, dim=1)
                m_vr_x = m_vr_x.repeat_interleave(self.group, dim=1)
                m_vi_x = m_vi_x.repeat_interleave(self.group, dim=1)
            n_mem = m_kr.shape[2]
            all_k = (torch.cat([m_kr, k_r], dim=2), torch.cat([m_ki, k_i], dim=2))
            all_v = (torch.cat([m_vr_x, v_r], dim=2),
                     torch.cat([m_vi_x, v_i], dim=2))

        kk_r, kk_i = all_k
        vv_r, vv_i = all_v
        S_real = (torch.einsum("bhqd,bhkd->bhqk", q_r, kk_r)
                  + torch.einsum("bhqd,bhkd->bhqk", q_i, kk_i))
        S_imag = (torch.einsum("bhqd,bhkd->bhqk", q_i, kk_r)
                  - torch.einsum("bhqd,bhkd->bhqk", q_r, kk_i))

        # Causal over the local window; memory columns are always visible.
        causal = torch.tril(torch.ones(T, T, device=r.device, dtype=r.dtype))
        if n_mem:
            causal = torch.cat(
                [torch.ones(T, n_mem, device=r.device, dtype=r.dtype), causal], dim=1)
        S_real = S_real * causal.view(1, 1, T, -1)
        S_imag = S_imag * causal.view(1, 1, T, -1)

        if attention_mask is not None:
            key_mask = attention_mask.to(r.dtype).view(B, 1, 1, -1)
            S_real = S_real * key_mask
            S_imag = S_imag * key_mask

        out_r, out_i = cp_superposition(S_real, S_imag, vv_r, vv_i, self.d_k,
                                        dropout=self.dropout)
        out_r = out_r.transpose(1, 2).contiguous().view(B, T, C)
        out_i = out_i.transpose(1, 2).contiguous().view(B, T, C)
        out_r, out_i = self.wo(out_r, out_i)

        w_kr, w_ki, w_vr, w_vi, w_res = kv_write
        pending = {
            "k_r": w_kr[0].transpose(0, 1).contiguous(),
            "k_i": w_ki[0].transpose(0, 1).contiguous(),
            "v_r": w_vr[0].transpose(0, 1).contiguous(),
            "v_i": w_vi[0].transpose(0, 1).contiguous(),
            "res_phase": w_res[0].transpose(0, 1).contiguous(),
        }
        return out_r, out_i, pending


class NematronBlock(nn.Module):
    """Complex RMS norm -> memory-QSA -> complex RMS norm -> complex FFN.

    The imaginary stream is a first-class carrier here: it is normalised,
    attended, and fed forward, not a discarded companion.
    """

    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.05,
                 base=10000.0, memory_window=256, learnable_resonance=True,
                 n_kv_heads=None):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.ln1 = ComplexRMSNorm(d_model)
        self.attn = MemoryQSA(d_model, n_heads, dropout=dropout, base=base,
                              memory_window=memory_window,
                              learnable_resonance=learnable_resonance,
                              n_kv_heads=n_kv_heads)
        self.ln2 = ComplexRMSNorm(d_model)
        self.ffn = ComplexFeedForward(d_model, d_ff, dropout=dropout)
        self.res_scale = 0.9

    def forward(self, r, i, tags, memory=None, attention_mask=None):
        rn, inn = self.ln1(r, i)
        dr, di, pending = self.attn(rn, inn, tags, memory=memory,
                                    attention_mask=attention_mask)
        r = r + self.res_scale * dr
        i = i + self.res_scale * di

        rn, inn = self.ln2(r, i)
        ff_r, ff_i = self.ffn(rn, inn)
        # ComplexFeedForward returns x + 0.9*out on its input; take the delta so
        # the un-normalised residual survives.
        r = r + (ff_r - rn)
        i = i + (ff_i - inn)
        return r, i, pending
