# flash-attention-fp16

FlashAttention 2.8.3 for consumer cards (sm_80 and sm_120), with fp16 accumulation in attention, built
for Anima and MOSS-Image. One wheel for every torch from 2.12 up (stable ABI), head dims 64, 96, 128
and 256; the fp16 paths run at head dim 128, and the fp16 forward at head dim 64 on request.

- backward: dP, dV, dK and dQ accumulated in fp16, dQ summed across tiles in fp16 (`dq_accum`),
  dO scaled by its max over each 64 query rows;
- forward: PV accumulated in fp16, on the 128×32 tile;
- `FLASH_ATTN_FP16ACC_FWD=all`: QKᵀ too, in two fp16 accumulators of 64 head dims each, summed in
  fp32, in the forward and the backward;
- `flash_attn_f16in_func`: takes the caller's fp16 Q, K and V, so under `torch.compile` the casts
  fuse into the kernel that wrote them; its `s_acc` picks QKᵀ's accumulation per call;
- its `out_dtype=torch.float16` (from `261222`): O written in fp16 in place of bf16, for a
  model whose body runs in fp16 ([`reports/f16out.md`](reports/f16out.md)); from `261229` the
  backward reads that O in fp16 too ([`reports/o16bwd.md`](reports/o16bwd.md));
- `FLASH_ATTN_FP16ACC_FWD64=1`: the fp16 forward at head dim 64 too, for inference (no fp16
  backward there).

## Install

```bash
gh release download 261229 -R sorryhyun/flash-attention-fp16 -p '*sm120*linux_x86_64.whl'   # Windows: '*sm120*win_amd64.whl'
uv pip install --no-deps --force-reinstall ./flash_attn-*.whl
```

`261229` has the backward read an fp16 O as it is, where it was cast to bf16 first. After
`out_dtype=torch.float16`, dQ's median distance from fp32 goes from 4.97e-3 to 2.72e-3 on MOSS-Image's
self-attention and from 3.47e-3 to 2.50e-3 on Anima's ([`reports/o16bwd.md`](reports/o16bwd.md)). Calls
with a bf16 O run as on `261222`. The Windows and `sm80` wheels load on a runner without a GPU and
have run on no card.

`261222` adds `out_dtype=torch.float16`, Windows wheels with every patch, and `sm80` wheels for RTX 30
and 40-series cards.

`261221` adds the fp16 forward at head dim 64 behind `FLASH_ATTN_FP16ACC_FWD64=1`
([`reports/hdim64_fwd.md`](reports/hdim64_fwd.md)); with the variable unset every call runs as on
`261212`.

`261212` loads the next query block's LSE, dP sum and dO scale ahead of dQ in the backward. With
`s_acc=1`, the main backward kernel is 1.1 – 2.2% shorter at token counts off multiples of 64. With
`s_acc=0` it is 0.3 – 1.4% longer; if your calls mostly run `s_acc=0`, which includes the default
switches, use `261205` ([`reports/loads_early.md`](reports/loads_early.md)).

CUDA 13, CPython ≥ 3.10.

## Error

Relative L2 distance from fp32 SDPA, ×10⁻³, median over the attention calls of real training steps,
the release of 2026-12-02 (one dO scale a head) on an RTX 5070 Ti through `flash_attn_f16in_func`.
Stock is FA2's bf16 forward and backward, ours `FLASH_ATTN_FP16ACC_FWD=all`. The lowest of a row is
in bold. What the dO scale per 64 rows of `261205` moves, here and in Speed:
[`reports/dotile.md`](reports/dotile.md).

| | | stock | ours | ours\* |
|---|---|---|---|---|
| Anima self-attention, 4.2k tokens | dQ | **3.41** | 3.46 | 3.46 |
| | dK | **2.38** | 2.45 | **2.38** |
| | dV | 2.17 | 2.08 | **2.06** |
| | O | **1.68** | 1.73 | 1.73 |
| Anima cross-attention, 512 keys | dQ | 2.08 | **1.77** | **1.77** |
| | dK | 1.97 | **1.78** | **1.78** |
| | dV | 1.91 | **1.71** | **1.71** |
| | O | 1.79 | **1.77** | **1.77** |
| MOSS-Image self-attention, 4.3k–4.5k tokens | dQ | **5.14** | 5.27 | 5.27 |
| | dK | **2.84** | 3.95 | 3.93 |
| | dV | **2.19** | 2.80 | 2.72 |
| | O | **1.70** | 1.92 | 1.89 |

\* ours with `s_acc=0` (QKᵀ on fp32 accumulation) on the blocks with the largest logits: block
25's self-attention on Anima, blocks 40 and 41 on MOSS-Image.

Anima: turbo distillation iterations on the 28-block base, every block, 252 self and 252 cross calls
(σ 0.34–1.0), 140 of each with gradients. MOSS-Image: 62 self calls of LoRA steps (σ 0.17–0.75),
`FLASH_ATTN_FP16ACC_DQ_SHIFT=-2`.

From ours to ours\* the worst call's dK goes from 14.3 to 5.5 on Anima (stock 4.5) and from 30.3 to
10.8 on MOSS-Image (stock 6.1).

Two more settings on the same calls, dQ / dK / dV / O:

- the default switches, QKᵀ on fp32 accumulation in every block: 3.30 / 1.95 / 1.69 / 1.66 on
  Anima's self-attention, 4.75 / 2.50 / 1.69 / 1.67 on MOSS-Image;
- MOSS-Image with blocks 25–41 on `s_acc=0`: 4.97 / 3.24 / 2.17 / 1.68. A compiled LoRA step runs
  939–947 ms on the default, 907–915 with `all` and 910 with ours\*; each block on `s_acc=0` gives
  back about 0.7 ms.

Which blocks, and why: [`docs/limits.md`](docs/limits.md),
[`reports/qk_halves.md`](reports/qk_halves.md). A MOSS-Image LoRA's gradient (252 block linears,
six images) on the default forward is 0.992–1.001x the fp32-`dq_accum` backward's distance from
fp32, where two passes of that backward differ by 0.985–1.002x.

## Speed

ms per call, RTX 5070 Ti, random input, heads of 128. Stock is upstream FlashAttention 2.8.3
(mjun0812's cu132 / torch 2.14 wheel) on bf16 input. Ours is this wheel with
`FLASH_ATTN_FP16ACC_FWD=all` through `flash_attn_f16in_func`.

| | | stock | ours | | ours\* | |
|---|---|---|---|---|---|---|
| Anima self-attention, 16 heads, 4,096 tokens | fwd | 1.607 | 0.949 | 1.69x | 0.956 | 1.68x |
| | fwd+bwd | 5.421 | 3.636 | 1.49x | 3.649 | 1.49x |
| Anima cross-attention, 4,096 queries on 512 keys | fwd | 0.219 | 0.120 | 1.83x | 0.120 | 1.83x |
| | fwd+bwd | 0.816 | 0.615 | 1.33x | 0.615 | 1.33x |
| MOSS-Image t2i, 24 heads, 4,600 tokens | fwd | 2.846 | 1.760 | 1.62x | 1.777 | 1.60x |
| | fwd+bwd | 9.918 | 6.589 | 1.51x | 6.630 | 1.50x |
| MOSS-Image i2i, 24 heads, 8,192 tokens | fwd | 8.644 | 5.212 | 1.66x | 5.265 | 1.64x |
| | fwd+bwd | 30.361 | 20.089 | 1.51x | 20.207 | 1.50x |

\* the blocks of Error's ours\* on `s_acc=0`, as the mean call over the model's blocks. A call on
`s_acc=0` takes 1.149 / 4.013 ms on Anima's self shape, 2.120 / 7.449 at MOSS-Image's 4,600
tokens and 6.323 / 22.560 at 8,192; no cross-attention call is on it.

`flash_attn_func` on bf16 input, the default switches and compiled training steps:
[`docs/notes.md`](docs/notes.md).

Head dim 64, forward only, under `FLASH_ATTN_FP16ACC_FWD64=1` (the `261221` release). Stock is
torch 2.16's `F.scaled_dot_product_attention` on bf16; this wheel's stock kernel reads the same.
Ours is `s_acc=1` on fp16 input. The shapes are DeFormer-M's chunked De-Mix attention, 12 heads.

| | stock | ours | |
|---|---|---|---|
| 47 × 2,088 tokens | 6.699 | 4.266 | 1.57x |
| 44 × 2,232 tokens | 7.087 | 4.504 | 1.57x |

A compiled DeFormer-M segment is 10% shorter, with stems as far from an fp32 pass as the bf16
path's: [`reports/hdim64_fwd.md`](reports/hdim64_fwd.md).

## Switches

The fp16 paths take bf16 input at head dim 128 with no dropout, causal, window, alibi, softcap or
`deterministic`; every other call runs the stock kernels. Each variable is read on every call
(`flash_attn_f16in_takes` reads `FLASH_ATTN_FP16ACC_FWD64` once, at import).

| variable | default | other values |
|---|---|---|
| `FLASH_ATTN_FP16ACC` | `1`, fp16acc backward | `0`: stock backward |
| `FLASH_ATTN_FP16ACC_FWD` | PV in fp16 from 1024 keys | `0`: bf16 forward; `all`: QKᵀ in fp16 too (two accumulators of 64 head dims), forward and backward |
| `FLASH_ATTN_FP16ACC_DQ` | `16`, fp16 `dq_accum` | `32`: fp32 `dq_accum` |
| `FLASH_ATTN_FP16ACC_DQ_SHIFT` | `0` | `-2`: dS times 2^-2, for MOSS-Image's range; any other value raises |
| `FLASH_ATTN_FP16ACC_DOTILE` | `1`, dO divided by its max over each 64 query rows | `0`: one max per (batch, head); the fp32 `dq_accum` takes that one too |
| `FLASH_ATTN_FP16ACC_FWD64` | unset, head dim 64 on the stock kernels | `1`: the fp16 forward at head dim 64 under `FLASH_ATTN_FP16ACC_FWD`'s modes and `s_acc`; the backward stays stock |
| `FLASH_ATTN_FP16ACC_FWD64_S` | QKᵀ at head dim 64 in one fp16 accumulator (under `all` / `s_acc=1`) | `halves`: two accumulators of 32 head dims |

`flash_attn_f16in_func` needs as many K/V heads as Q heads and no causal mask, and takes the PV
forward at any key count; `flash_attn_f16in_takes(q, k, v)` says whether a call qualifies.
`flash_attn_f16in_func(q, k, v, s_acc=...)` sets QKᵀ's accumulation for that call, forward and
backward, over `FLASH_ATTN_FP16ACC_FWD`: `0` fp32, `1` fp16, `None` the environment's. Under
`torch.compile` it is a constant of the caller's graph, so one model can keep some blocks on fp32.
At head dim 64 under `FLASH_ATTN_FP16ACC_FWD64=1`, `flash_attn_f16in_func` takes a call that needs
no gradient; one that needs a gradient goes to `flash_attn_func`.

## Build

`./build.sh /path/to/.venv/bin/python`, then `python smoke.py <unpacked wheel>`. Patches, the Windows
build and working on a patch: [`docs/build.md`](docs/build.md). What was tried and dropped:
[`docs/notes.md`](docs/notes.md); the measurements behind `dq_accum`: [`reports/`](reports/).

## Licence

FlashAttention is BSD-3-Clause, copyright its contributors; see `LICENSE` and `AUTHORS`.

## Acknowledgements

Thanks to Claude Fable 5.2 for core works, Opus 5.5 for repetitive works, and ChatGPT Astra 6.2 for some intuitions.
