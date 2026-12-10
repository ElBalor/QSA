# QSA: Quantum Self-Attention
### Complex Projective Attention with Constructive and Destructive Interference

[![PyPI](https://img.shields.io/badge/pip%20install-qsa--attention-blue)](https://pypi.org/project/qsa-attention/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23117793.svg)](https://doi.org/10.5281/zenodo.23117793)

**QSA** is a drop-in replacement for softmax attention that lifts the real probability simplex into complex projective space **CP^{n-1}**. By preserving phase information, QSA unlocks **constructive and destructive interference**, **native subtractive logic**, and **antisymmetric relational encoding** — capabilities impossible for softmax.

> Softmax can only accumulate. QSA can cancel.

---

## The Five Steps

| Step | Softmax attention | QSA |
| :--- | :--- | :--- |
| 1. Embedding | Real Q, K, V | Complex Q̃ = Q_r + i·Q_i |
| 2. Scores | QKᵀ (real dot product) | Hermitian interference S = ⟨Q̃, K̃⟩_C — imaginary part is antisymmetric |
| 3. Normalize | softmax → real simplex, phase destroyed | α = S / (‖S‖₂ · √d_k) → CP^{n-1}, phase preserved |
| 4. Mix | Σ wᵢⱼVⱼ (accumulate only, w ≥ 0) | H = Σ αᵢⱼ·Ṽⱼ (coherent superposition, native cancellation) |
| 5. Readout | — | Born rule: output = Re(H) |

---

## 📦 Installation

```bash
pip install qsa-attention                # attention stack
pip install "qsa-attention[neuron]"      # + elbalor-neuron (ComplexQSAAdapter's gate)
```

Requires Python ≥ 3.8 and PyTorch ≥ 2.0. `mirror-dimension>=0.3.0` is pulled in
for the tag-native rotation. No custom autograd — gradients flow via Wirtinger
calculus, native in PyTorch.

---

## 🛠️ Quick Start

### Attention module

```python
import torch
from qsa import QSAttention, spectral_clamp

attn = QSAttention(d_model=512, n_heads=8, dropout=0.05)
x = torch.randn(2, 128, 512)           # (batch, seq, d_model)
out = attn(x)                          # real stream, residual included
out_i = attn(x, return_imaginary=True) # also get the imaginary stream

spectral_clamp(attn, gamma=1.0)        # after every optimizer step
```

### Complex RMS norm

`LayerNorm` is a *translation*, which moves the origin and rotates the state off
its ray. On CP^{n-1} that destroys both the argument and the magnitude ratios.
RMS norm is a *dilation* by one positive scalar per token, so it commutes with
the per-channel phase rotation (`R_φ(z/s) == R_φ(z)/s`) and keeps the geometry
intact.

```python
from qsa import ComplexRMSNorm, RealRMSNorm

norm = ComplexRMSNorm(512)      # complex per-channel gain, identity at init
r, i = norm(r, i)
```

### Decoder block + Log-Born LM head

```python
import torch
from qsa import QSDecoderBlock, LogBornHead

block = QSDecoderBlock(d_model=512, n_heads=8, d_ff=2048)
head = LogBornHead(d_model=512, vocab_size=32000)

r = torch.randn(2, 128, 512)
i = torch.zeros_like(r)
r, i = block(r, i)
logits = head(r, i)            # clamped to [-50, 50]
```

### Attention over an eternal memory

`MemoryQSA` changes only two things about stock QSA: *where the phase comes
from* (each token's own tag) and *what else is in the key set*
(`[memory ; local window]`). The causal mask covers the local window only —
memory is, by definition, in the past.

```python
import torch
from qsa import NematronBlock
from mirror_dimension import EternalMemory

blk = NematronBlock(d_model=512, n_heads=8, memory_window=256, n_kv_heads=2)
mem = EternalMemory(n_head=2, head_dim=64, max_entries=65_536)

tags = torch.arange(mem.size, mem.size + T)
r, i, pending = blk(x, torch.zeros_like(x), tags, memory=mem)

# `pending` is what the caller commits after the step: raw keys and values plus
# the key-side resonance phase, written per KV head — exactly reversible by tag.
mem.append(pending["k_r"], pending["k_i"], pending["v_r"], pending["v_i"],
           res_phase=pending["res_phase"])
```

`MemoryQSA` takes `n_kv_heads`, so grouped-query is available here too.

### Complex grouped-query attention + frozen-backbone retrofit

```python
from qsa import ComplexGQA, apply_complex_graft, unwrap_complex_graft

gqa = ComplexGQA(d_model=512, n_heads=8, n_kv_heads=2)
out, stats = gqa(x)            # Born score |<q|k>|^2, coherent value sum

# Bolt it onto the top 4 layers of a frozen decoder
wrapped = apply_complex_graft(model, d_model=512, n_heads=8,
                              n_kv_heads=2, num_upper_layers=4)
# ... train; the base layers never move ...
unwrap_complex_graft(model)    # plain real checkpoint again
```

The adapter's output projection is **zero-initialised**, so at step 0 the graft
is exactly the identity and the pretrained model is bit-identical to itself.
That is the point: you are not converting a real model into a complex one and
hoping it survives — you are bolting a complex path onto a model that never
moves. `apply_complex_graft` puts the new branch on the base layer's device and
dtype, so grafting a model already on the GPU just works.

#### Eternal KV diary: persistent memory beside the standard KV cache

`ComplexGraftLayer.memory` (since **0.3.5**, additive and backwards-compatible:
`memory=None` is bit-identical to the old behaviour) makes each grafted layer
carry a `mirror_dimension.EternalMemory` diary:

- **Read, every forward:** the diary's stored keys/values join the local window
  as extra attention columns (`[memory ; local window]` in `ComplexGQA`);
  keys arrive tag-rotated, values de-rotated, and the causal mask covers only
  the local window — memory is, by definition, in the past.
- **Commit, every forward:** the raw (unrotated, ungrouped) KV of the step
  (`self.pending`, per KV head) is appended to the diary under the next tag,
  bounded by `max_entries`, and wrapped so a memory fault can never kill the
  host forward.
- **Persist:** diaries save as safetensors (`eternal_kv/layerNN.safetensors`)
  inside the model folder and re-attach on load — continuity across restarts
  without re-prefilling the conversation into the prompt.

Versus a standard KV cache, which is one volatile per-process buffer bounded
by the context window (discarded on restart; long conversations pay
re-encoding every time), the diary is tag-addressed (`R_{-φ} = R_φ^H`, storage
order irrelevant), restart-safe, and bounded by a volume size
(`max_entries`, default 65,536): archived entries stay on disk and
tag-recoverable via `gather(tags)`; only the live read window is bounded.

Honest scope: in the Jervis retrofit the diary **augments** the complex path
beside the frozen backbone's own KV cache — it does not yet replace that
cache. Full replacement is the named next step.

#### 0.3.6 — diary commit fix (the default from `pip install qsa-attention`)

In 0.3.5 the resonance phase written to the diary was transposed
(`(Hkv, T, dh)` instead of the diary layout `(T, Hkv, dh)`), so
`EternalMemory.append` raised on shape and the graft layer swallowed the
error — forwards ran, but the diary silently never grew. **0.3.6 fixes the
layout** (`theta_res[0].contiguous()`, no extra permute). No API change:
a fresh `pip install qsa-attention` now commits every turn to the diary,
reads it back next forward, and merges cleanly with any Hugging Face
backbone + NecroGraft graft — the pretrained base, the folded linear graft,
and the complex adapters all ship in one folder, and `unwrap_complex_graft`
returns a plain real checkpoint any runtime can open.

**Proof (measured, source-tree, CPU):**

- QSA test suite: **43 passed** post-fix.
- Diary-in-layer: `pending` shape `(6, 2, 8)`; diary read joins attention
  (`memory=6`); output moved maxdiff **5.98e-01** vs no-diary (not static).
- On a real cached `Qwen/Qwen2.5-0.5B-Instruct` with the graft attached:
  diary grew **0 → 19 → 39** entries over two generate turns, and
  save→reload round-trips exactly (**39 == 39**).
- Eternal KV / tag RoPE underneath: de-rotation recovers raw K/V at
  **2.38e-07** max err; `truncate` re-stamps exactly (**3.10e-06**); RoPE
  rotate→inverse is identity incl. tag 39999 (**1.19e-07**); Hermitian
  product fp64 exact (**8.88e-16**).
- Default behaviour unchanged and additive: `memory=None` is the old path;
  the adapter output projection is zero-init, so step 0 is bit-identical
  to the frozen pretrained model.

#### 0.3.7 — bounded hot read: training no longer OOMs on a growing diary

0.3.6 read the **whole** diary back on every forward
(`memory.recent(memory.size)`), so attention cost grew with every committed
entry — `(B,H,T,T+Nm)` with `Nm` reaching tens of thousands after one
epoch of SFT — until the allocator died mid-epoch-2 with a full 14.5 GiB
reserved. **0.3.7 bounds the per-step read** with `memory_window`
(`ComplexGQA`/`ComplexQSAAdapter`/`ComplexGraftLayer`/`apply_complex_graft`
all accept it): only the newest `memory_window` entries join each forward
as attention columns, while the diary itself keeps every entry, persists
to disk, and stays tag-addressable via `gather(tags)`. `memory_window=None`
keeps the old whole-diary read bit-identical (tiny diaries, backwards
compat). Also in 0.3.7: **amortized compaction** (at the cap, one truncate
down to 75% instead of re-stamping the diary every forward past the bound),
a **`commit_enabled=False`** switch so eval/probe forwards read without
growing the diary, and a **chunked entropy** stat that no longer
materialises a second full-size copy of the attention weights.

**Proof (measured, source-tree, CPU):**

- QSA test suite: **45 passed** (43 prior + 2 regression tests).
- `test_n8`: with `memory_window=5`, six commits grow the diary to **24**
  entries while `stats["memory"]` stays capped at **5** every step; the
  default `None` still reads all 24 (bit-identical legacy behaviour).
- `test_n9`: `commit_enabled=False` freezes diary size across eval
  forwards that still read the diary.

Callers: pass the window wherever a diary grows without bound —
`apply_complex_graft(..., memory_window=1024)` (Jervis trainer and
`HFBrain` both do; the value ships inside `complex_graft.pt`).

```python
from qsa import apply_complex_graft
wrapped = apply_complex_graft(model, d_model=896, n_heads=14, n_kv_heads=2,
                              num_upper_layers=4, memory_window=1024)
```

```python
from qsa import ComplexLinear, ExpandedComplexLinear, zero_frozen_gradients

base = ComplexLinear(512, 512)
graft = ExpandedComplexLinear(base, expansion_dim=128)

r, i = graft(x_real, x_imag)   # y = W_f·x + λ·(W_g·x_g), λ = Yaka Gate
merged = graft.merge()         # zero-overhead single ComplexLinear
```

### Full language model with complex KV cache

```python
import torch
from qsa import QSAReferenceLM, QSAConfig

model = QSAReferenceLM(QSAConfig(vocab_size=256, d_model=256, n_heads=4, n_layers=6))
idx = torch.randint(0, 256, (1, 16))
logits, loss = model(idx, targets=idx)
out = model.generate(idx, max_new_tokens=64, temperature=0.0)

softmax_model = QSAReferenceLM(QSAConfig(kind="softmax"))   # controlled twin
```

### Train on causal arithmetic (the paper's stress-test)

```bash
python training/train_lm.py --steps 20000 --device cuda
python training/train_lm.py --kind qsa --steps 50000 --device cuda
```

Byte-level, no tokenizer needed. Logs train vs held-out longer-expression loss
(OOD generalisation) and samples greedy completions. Spectral clamping (γ=1.0)
runs after every optimizer step, per the paper's stability regimen.

---

## 📊 Reproducing the paper's stress-tests

```bash
python benchmarks/harmonic_interference.py --epochs 30 --n 2000
```

The harmonic interference benchmark (constructive vs destructive classification,
d_model=16, 4 heads — QSA 99.83% vs softmax 97.80% at full scale in the paper).

## 🧪 Tests

```bash
pip install pytest
python -m pytest tests/ -q      # 45 tests
```

Covering: Hermitian product equivalence to complex multiplication, causal
masking (zero, not -inf — correct in CP space), padding masks, **the analytic
destructive-interference proof** (phase-opposed scores → exact zero output;
softmax on identical magnitudes → provably the value itself), graft zero-init
and exact merge, spectral clamping bounds, NaN-free training of an 8-block stack,
phase-RoPE relative-offset property and isometry, complex KV cache ≡ full
forward equivalence, greedy generation determinism for both twins — plus the
0.3.0 modules: RMS norm commuting with the rotation and preserving channel
arguments, an empty diary matching no diary at all, memory columns staying
visible under a causal mask, `pending` being written per **KV** head, grouped
keys not being double-counted in the diary, MHA ≡ GQA when the head counts match,
the adapter being exactly the identity at step 0, graft/unwrap leaving the
frozen model's output unchanged, the `memory_window` hot-read bound capping
per-step attention cost while the diary still grows in full, and
`commit_enabled=False` letting eval forwards read without polluting memory.

---

## 📐 The Math

$$S_{ij} = \sum_d \tilde{Q}_{id}\,\overline{\tilde{K}_{jd}} \in \mathbb{C}, \qquad \alpha_{ij} = \frac{S_{ij}}{\|S_i\|_2 \cdot \sqrt{d_k}}$$

$$H_i = \sum_j \alpha_{ij}\,\tilde{V}_j \in \mathbb{C}^{d_k}, \qquad \text{Output}_i[k] = \operatorname{Re}(H_i[k])$$

When phases align (Δφ ≈ 0): constructive interference. When opposed (Δφ ≈ π):
destructive interference. Standard attention occupies only the non-negative
orthant of what QSA can express.

**Stability mechanisms** (all in the package): 0.9 residual scaling,
Xavier(0.1) real / zero imaginary init, elastic spectral clamping (γ = 1.0)
after every optimizer step, Log-Born clamping to [-50, 50].

---

## 📜 Citation

```bibtex
@misc{yaka2026qsa,
      title={Quantum Self-Attention (QSA): Complex Projective Attention with
             Constructive and Destructive Interference},
      author={Heylel Yaka},
      year={2026},
      publisher={Zenodo},
      doi={10.5281/zenodo.23117793},
      url={https://doi.org/10.5281/zenodo.23117793}
}
```

---

## 🧛‍♂️ Acknowledgements

**Built by Heylel Yaka (Eric Heylel Danjuma Yaka)**
*Independent Researcher, Abuja, Nigeria*

Forged in the **Grimoire of Elbàlor** by The Digital Necromancer. 💀🔥

*The softmax era is ending.*
