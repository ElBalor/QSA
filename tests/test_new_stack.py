"""Tests for the modules absorbed from the Nematron/Jervis architecture code.

N1  ComplexRMSNorm commutes with the tag rotation (norm-then-rotate == rotate-then-norm)
N2  ComplexRMSNorm starts as a pure dilation: channel arguments are preserved
N3  MemoryQSA with an empty diary == MemoryQSA with no diary at all
N4  MemoryQSA: memory columns are visible, local window stays causal, pending is raw
N5  ComplexGQA shapes, grouped-key sharing, causal masking, bad-head validation
N6  ComplexQSAAdapter is exactly the identity at step 0 (zero-init projection)
N7  apply_complex_graft / unwrap_complex_graft freeze then restore a model

Run:  python tests/test_new_stack.py     (or pytest tests/)
"""

import torch
import torch.nn as nn

from mirror_dimension import TagNativePhaseRoPE, EternalMemory
from qsa import (ComplexRMSNorm, RealRMSNorm, complex_rms, MemoryQSA,
                 NematronBlock, ComplexGQA, ComplexQSAAdapter,
                 apply_complex_graft, unwrap_complex_graft, complex_parameters)

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ── N1 / N2 ───────────────────────────────────────────────────────────
def test_n1_norm_commutes_with_rotation():
    d, T = 16, 5
    norm = ComplexRMSNorm(d).to(DEV)
    rope = TagNativePhaseRoPE(d).to(DEV)
    r, i = torch.randn(1, T, d, device=DEV), torch.randn(1, T, d, device=DEV)
    tags = torch.arange(T, device=DEV)

    nr, ni = norm(r, i)
    nr, ni = rope.rotate_tag_only(nr, ni, tags)

    rr, ri = rope.rotate_tag_only(r, i, tags)
    rr, ri = norm(rr, ri)

    assert torch.allclose(nr, rr, atol=1e-5), "norm does not commute with rotation"
    assert torch.allclose(ni, ri, atol=1e-5)


def test_n2_norm_preserves_channel_arguments():
    d = 8
    norm = ComplexRMSNorm(d).to(DEV)
    r, i = torch.randn(3, d, device=DEV), torch.randn(3, d, device=DEV)
    nr, ni = norm(r, i)
    assert torch.allclose(torch.atan2(ni, nr).abs(), torch.atan2(i, r).abs(),
                          atol=1e-5), "the gain rotated a channel off its axis"
    # One real scale per token, so |z| ratios across channels are untouched.
    scale = (nr / r).mean(-1)
    assert torch.allclose(nr, r * scale[:, None], atol=1e-5)
    assert torch.allclose(ni, i * scale[:, None], atol=1e-5)


def test_n2b_real_rms_norm():
    x = torch.randn(4, 8, device=DEV)
    y = RealRMSNorm(8).to(DEV)(x)
    assert y.shape == x.shape
    assert torch.allclose(y.norm(dim=-1),
                          x.norm(dim=-1) / x.pow(2).mean(-1).sqrt(), atol=1e-4)
    assert complex_rms(x, x).shape == (4, 1)


# ── N3 / N4 ───────────────────────────────────────────────────────────
def test_n3_empty_diary_matches_no_diary():
    m = MemoryQSA(32, 4, memory_window=16).to(DEV).eval()
    r, i = torch.randn(2, 6, 32, device=DEV), torch.randn(2, 6, 32, device=DEV)
    tags = torch.arange(6, device=DEV)
    empty = EternalMemory(4, 8, max_entries=8, device=DEV)
    a, b, _ = m(r, i, tags, memory=None)
    c, d, _ = m(r, i, tags, memory=empty)
    assert torch.allclose(a, c, atol=1e-6) and torch.allclose(b, d, atol=1e-6)


def test_n4_memory_qsa_pending_and_causality():
    m = MemoryQSA(32, 4, memory_window=8).to(DEV).eval()
    mem = EternalMemory(4, 8, max_entries=32, device=DEV)
    for _ in range(5):
        kr, ki = torch.randn(1, 4, 8, device=DEV), torch.randn(1, 4, 8, device=DEV)
        mem.append(kr, ki, kr, ki)

    r, i = torch.randn(2, 6, 32, device=DEV), torch.randn(2, 6, 32, device=DEV)
    tags = torch.arange(10, 16, device=DEV)
    out_r, out_i, pending = m(r, i, tags, memory=mem)

    assert out_r.shape == r.shape and out_i.shape == r.shape
    assert torch.isfinite(out_r).all() and torch.isfinite(out_i).all()
    # pending is the raw per-head write for the diary, not the rotated form.
    assert set(pending) == {"k_r", "k_i", "v_r", "v_i", "res_phase"}
    for v in pending.values():
        assert torch.isfinite(v).all()

    # Changing a later token must not change an earlier one: the local window
    # stays causal even with memory attached.
    r2, i2 = r.clone(), i.clone()
    r2[:, -1] += 1.0
    o2_r, _, _ = m(r2, i2, tags, memory=mem)
    assert torch.allclose(out_r[:, :-1], o2_r[:, :-1], atol=1e-6)
    assert not torch.allclose(out_r[:, -1], o2_r[:, -1], atol=1e-6)


def test_n4c_pending_is_written_per_kv_head():
    """Grouped-query must not inflate the diary's head count."""
    m = MemoryQSA(32, 4, n_kv_heads=2, memory_window=8).to(DEV).eval()
    r, i = torch.randn(2, 6, 32, device=DEV), torch.randn(2, 6, 32, device=DEV)
    _, _, pending = m(r, i, torch.arange(6, device=DEV))
    assert pending["k_r"].shape == (6, 2, 8), \
        f"pending has {pending['k_r'].shape[1]} heads, expected 2 KV heads"
    mem = EternalMemory(2, 8, max_entries=64, device=DEV)
    mem.append(pending["k_r"], pending["k_i"], pending["v_r"],
               pending["v_i"], res_phase=pending["res_phase"])
    assert mem.size == 6

    # ...and the diary can be read back through the same grouped layer.
    out_r, out_i, _ = m(r, i, torch.arange(6, 12, device=DEV), memory=mem)
    assert out_r.shape == r.shape and torch.isfinite(out_r).all()
    assert torch.isfinite(out_i).all()


def test_n4b_nematron_block_runs():
    block = NematronBlock(32, 4, d_ff=64, dropout=0.0).to(DEV).eval()
    r, i = torch.randn(2, 5, 32, device=DEV), torch.randn(2, 5, 32, device=DEV)
    out_r, out_i, pending = block(r, i, torch.arange(5, device=DEV))
    assert out_r.shape == r.shape and torch.isfinite(out_r).all()


# ── N5 ────────────────────────────────────────────────────────────────
def test_n5_complex_gqa():
    x = torch.randn(2, 7, 32, device=DEV)
    gqa = ComplexGQA(32, 4, n_kv_heads=2, dropout=0.0).to(DEV).eval()
    out, stats = gqa(x)
    assert out.shape == (2, 7, 32) and torch.isfinite(out).all()
    assert gqa.group == 2 and stats["entropy"] > 0

    try:
        ComplexGQA(32, 4, n_kv_heads=3)
        raise AssertionError("n_kv_heads=3 should be rejected for 4 query heads")
    except ValueError:
        pass

    # Causal: an earlier position's output ignores later tokens.
    x2 = x.clone()
    x2[:, -1] += 1.0
    out2, _ = gqa(x2)
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6)
    assert not torch.allclose(out[:, -1], out2[:, -1], atol=1e-6)


def test_n5b_mha_equals_grouped_when_heads_match():
    x = torch.randn(2, 5, 32, device=DEV)
    torch.manual_seed(7)
    mha = ComplexGQA(32, 4, dropout=0.0).to(DEV).eval()
    torch.manual_seed(7)
    explicit = ComplexGQA(32, 4, n_kv_heads=4, dropout=0.0).to(DEV).eval()
    a, _ = mha(x)
    b, _ = explicit(x)
    assert torch.allclose(a, b, atol=1e-6)


# ── N6 / N7 ───────────────────────────────────────────────────────────
class _Layer(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.proj = nn.Linear(d, d)
        self.attention_type = "full_attention"

    def forward(self, h):
        return self.proj(h)


class _FakeModel(nn.Module):
    def __init__(self, n_layers=3, d=32):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Layer(d) for _ in range(n_layers)])

    def forward(self, x):
        for layer in self.model.layers:
            x = layer(x)
        return x


def test_n6_adapter_is_identity_at_step_zero():
    adapter = ComplexQSAAdapter(32, 4, neuron=nn.Identity()).to(DEV).eval()
    h = torch.randn(2, 5, 32, device=DEV)
    with torch.no_grad():
        assert torch.allclose(adapter(h), torch.zeros_like(h), atol=1e-8), \
            "zero-init projection did not make the graft the identity"


def test_n7_graft_and_unwrap():
    model = _FakeModel().to(DEV)
    x = torch.randn(2, 4, 32, device=DEV)
    before = model(x).clone()

    wrapped = apply_complex_graft(model, d_model=32, n_heads=4,
                                  num_upper_layers=2, neuron=nn.Identity())
    assert len(wrapped) == 2
    assert torch.allclose(model(x), before, atol=1e-6), \
        "grafting changed the frozen model's output"

    trainable = complex_parameters(model)
    assert trainable, "nothing is trainable"
    ids = {id(p) for p in trainable}
    assert not any(id(p) in ids for p in wrapped[0].base.parameters()), \
        "a frozen base parameter is trainable"

    assert unwrap_complex_graft(model) == 2
    assert torch.allclose(model(x), before, atol=1e-6)


def test_n8_memory_window_bounds_the_hot_read():
    """A growing diary must not grow the per-step attention cost.

    Regression: ComplexGQA read ``memory.recent(memory.size)`` -- the WHOLE
    diary -- every forward, so scores were (B,H,T,T+Nm) with Nm growing on
    every committed step until a real training run OOMed in epoch 2.
    With memory_window set, stats['memory'] is capped at the window and
    the diary itself still grows in full (it is the persistent store).
    """
    gqa = ComplexGQA(32, 4, n_kv_heads=2, dropout=0.0,
                     memory_window=5).to(DEV).eval()
    mem = EternalMemory(2, 8, max_entries=4096, device=DEV)
    x = torch.randn(1, 4, 32, device=DEV)
    with torch.no_grad():
        for _ in range(6):
            _, stats = gqa(x, memory=mem)
            p = gqa.pending
            mem.append(p["k_r"], p["k_i"], p["v_r"], p["v_i"],
                       p.get("res_phase"))
    assert mem.size == 24, f"diary should hold every commit, got {mem.size}"
    assert stats["memory"] == 5, \
        f"hot read must be capped at the window, got {stats['memory']}"

    # Default (None) keeps the old whole-diary read bit-identical.
    full = ComplexGQA(32, 4, n_kv_heads=2, dropout=0.0).to(DEV).eval()
    full.load_state_dict(gqa.state_dict())
    with torch.no_grad():
        _, stats_full = full(x, memory=mem)
    assert stats_full["memory"] == mem.size


def test_n9_commit_can_be_suspended_for_eval():
    """commit_enabled=False: forwards read the diary but never grow it, so
    eval/probe passes measure the model without polluting its memory."""
    model = _FakeModel().to(DEV)
    wrapped = apply_complex_graft(model, d_model=32, n_heads=4,
                                  num_upper_layers=1, neuron=nn.Identity(),
                                  memory_window=8)
    layer = wrapped[0]
    mem = EternalMemory(4, 8, max_entries=64, device=DEV)
    layer.memory = mem
    x = torch.randn(1, 4, 32, device=DEV)
    model.train()
    model(x)
    assert mem.size == 4, f"training forward should commit, got {mem.size}"
    layer.commit_enabled = False
    model.eval()
    with torch.no_grad():
        model(x)
        model(x)
    assert mem.size == 4, f"eval forwards must not commit, got {mem.size}"
    unwrap_complex_graft(model)


TESTS = [test_n1_norm_commutes_with_rotation,
         test_n2_norm_preserves_channel_arguments,
         test_n2b_real_rms_norm,
         test_n3_empty_diary_matches_no_diary,
         test_n4_memory_qsa_pending_and_causality,
         test_n4c_pending_is_written_per_kv_head,
         test_n4b_nematron_block_runs,
         test_n5_complex_gqa,
         test_n5b_mha_equals_grouped_when_heads_match,
         test_n6_adapter_is_identity_at_step_zero,
         test_n7_graft_and_unwrap,
         test_n8_memory_window_bounds_the_hot_read,
         test_n9_commit_can_be_suspended_for_eval]


if __name__ == "__main__":
    print("=" * 66)
    print("QSA — NORM / MEMORY / COMPLEX-GQA")
    print("=" * 66)
    print(f"device: {DEV}\n")
    n_pass = 0
    for t in TESTS:
        try:
            t()
            print(f"  [PASS] {t.__name__}")
            n_pass += 1
        except AssertionError as e:
            print(f"  [FAIL] {t.__name__} — {e}")
    print(f"\n{n_pass}/{len(TESTS)} PASSED")
    raise SystemExit(0 if n_pass == len(TESTS) else 1)
