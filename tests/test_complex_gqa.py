import torch
import torch.nn as nn

def test_adapter_accepts_real_input_with_the_complex_neuron():
    """The default gate neuron is complex; ComplexGQA emits real.

    This is the exact failure that killed the first Jervis full-stack smoke
    test: `expected m1 and m2 to have the same dtype, complex<float> != float`.
    """
    import torch
    from qsa.complex_gqa import ComplexQSAAdapter

    torch.manual_seed(0)
    d_model, n_heads = 32, 4
    adapter = ComplexQSAAdapter(d_model, n_heads, n_kv_heads=2)
    h = torch.randn(2, 7, d_model)          # real, exactly what Qwen feeds
    out = adapter(h)
    assert out.shape == h.shape
    assert not out.is_complex(), "adapter must return a real tensor"
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert any(p.grad is not None for p in adapter.parameters())


class _MiniBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        return self.lin(x)


class _MiniBase(nn.Module):
    def __init__(self, d, n=2):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MiniBlock(d) for _ in range(n)])


def test_graft_onto_a_bf16_base_keeps_complex_weights():
    """The real failure: a bf16 base flattened the graft, then the first
    forward pass died with ``complex<float> != float``."""
    import torch
    from qsa.complex_gqa import apply_complex_graft

    torch.manual_seed(0)
    base = _MiniBase(32).to(torch.bfloat16)
    wrapped = apply_complex_graft(base, d_model=32, n_heads=4, n_kv_heads=2,
                                  num_upper_layers=1)
    layer = wrapped[0]
    complex_p = [p for p in layer.parameters() if p.is_complex()]
    assert complex_p, "the graft lost its complex parameters to the base dtype"
    assert all(p.dtype == torch.complex64 for p in complex_p)

    h = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    out = layer(h)
    assert out.shape == h.shape
    assert torch.isfinite(out.float()).all()
