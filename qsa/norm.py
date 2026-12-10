"""Complex RMS normalisation.

``LayerNorm`` is the wrong operator for a complex hidden state. It subtracts a
per-feature mean, i.e. it is a *translation*. On CP^(n-1) the state is a ray:
what carries meaning is the argument of every channel and the magnitude ratios
between channels, and a translation moves the origin, rotates the whole space
off its ray, and destroys both. RMS normalisation is a *dilation* by one
positive real scalar per token, so it keeps every channel's argument exactly
where the Hermitian score needs it.

Three properties this buys, all of them load-bearing for tag-native RoPE:

1. It commutes with the per-channel phase rotation.
   ``R_phi(z / s) == R_phi(z) / s`` for real ``s > 0``, so a state can be
   normalised before or after being phase-stamped without changing the phase
   geometry. LayerNorm does not commute: its mean vector is rotated while the
   scalar denominator is not.
2. It is a pure dilation, so it preserves ``|z_c|`` ordering across channels
   (intensity still means something) and leaves the ray structure intact.
3. It is computed from the token itself, no running statistics. A token
   written to an eternal KV diary at inference and replayed during training
   sees the identical operator, so there is no train/eval skew.

The gain is a *complex* per-channel scale, applied after the division, so it is
itself an element of the same dilation/rotation group and cannot move a channel
off its own phase axis beyond the intended rotation.
"""

import torch
import torch.nn as nn

__all__ = ["ComplexRMSNorm", "RealRMSNorm", "complex_rms"]


def complex_rms(r, i, eps=1e-6):
    """Return one positive real scale per token: sqrt(mean_c(r^2 + i^2) + eps)."""
    return torch.rsqrt(torch.mean(r * r + i * i, dim=-1, keepdim=True) + eps)


class ComplexRMSNorm(nn.Module):
    """Joint RMS norm over both streams with a complex per-channel gain.

    ``r, i: (..., d)`` -> same shapes. One scalar divides the whole complex
    vector; the gain ``g = g_r + i g_i`` then rotates and scales each channel.
    Initialised to the identity (``g_r = 1``, ``g_i = 0``).
    """

    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.gain_r = nn.Parameter(torch.ones(d_model))
        self.gain_i = nn.Parameter(torch.zeros(d_model))

    def forward(self, r, i):
        inv = complex_rms(r, i, self.eps)
        r = r * inv
        i = i * inv
        return (
            self.gain_r * r - self.gain_i * i,
            self.gain_r * i + self.gain_i * r,
        )

    def extra_repr(self):
        return f"d_model={self.d_model}, eps={self.eps}"


class RealRMSNorm(nn.Module):
    """Real RMS norm (used on the real-only sensory projection path)."""

    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        return self.gain * x * torch.rsqrt(
            torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
