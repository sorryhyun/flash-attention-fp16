# flash-attention-fp16

FlashAttention 2.8.3 for RTX 50-series cards (sm_120), with fp16 accumulation in attention, built
for Anima and MOSS-Image. One wheel for every torch from 2.12 up (stable ABI), head dims 64, 96, 128
and 256; the fp16 paths run at head dim 128.

- backward: dP, dV, dK and dQ accumulated in fp16, dQ summed across tiles in fp16 (`dq_accum`);
- forward: PV accumulated in fp16, on the 128×32 tile;
- `FLASH_ATTN_FP16ACC_FWD=all`: QKᵀ too, in two fp16 accumulators of 64 head dims each, summed in
  fp32, in the forward and the backward;
- `flash_attn_f16in_func`: takes the caller's fp16 Q, K and V, so under `torch.compile` the casts
  fuse into the kernel that wrote them; its `s_acc` picks QKᵀ's accumulation per call.

## Install

```bash
gh release download v2.8.3-sm120-hdim64-96-128-256-fp16acc-fwdpv-f16in-dq16-qkh-cu132-torch2.12plus \
  -R sorryhyun/flash-attention-fp16 -p '*linux_x86_64.whl'
uv pip install --no-deps --force-reinstall ./flash_attn-*.whl
```

CUDA 13, CPython ≥ 3.10. Windows: the `win_amd64` wheel of
`v2.8.3-sm120-hdim64-128-fp16acc-fwdpv-f16in-dq16-cu132-torch2.12plus` (head dims 64 and 128,
fp16 `dq_accum`; its `all` is one fp16 accumulator and it has no `s_acc`).

## Error

Relative L2 distance from fp32 SDPA, ×10⁻³, median over captured calls of real steps (σ 0.1–0.9),
this release on an RTX 5070 Ti. Stock is FA2's bf16 forward and backward.

Anima with `FLASH_ATTN_FP16ACC_FWD=all` through `flash_attn_f16in_func`, shift 0, 24 self-attention
/ 24 cross-attention calls:

| | stock | ours |
|---|---|---|
| O | 1.69 / 1.75 | 1.73 / 1.80 |
| dQ | 3.20 / 2.15 | 3.42 / 1.79 |
| dK | 2.53 / 1.92 | 2.49 / 1.78 |
| dV | 2.20 / 2.06 | 2.17 / 1.73 |

MOSS-Image on the default forward (QKᵀ on fp32 accumulation), shift -2, 62 self-attention calls of
LoRA steps:

| | stock | ours |
|---|---|---|
| dQ | 4.84 | 4.75 |
| dK | 2.78 | 2.50 |
| dV | 2.19 | 1.69 |

On Anima's self calls the default forward reads 3.27 / 1.99 / 1.70 on dQ / dK / dV: `all` gives
that margin under stock back for its speed. On MOSS-Image `all` is 1.39x stock on dK by median
and 4 to 7x in the last two blocks, whose logits are large; `s_acc=0` keeps a block on the default
([`docs/limits.md`](docs/limits.md), [`reports/qk_halves.md`](reports/qk_halves.md)). A MOSS-Image
LoRA's gradient (252 block linears, six images) on the default forward is 0.992–1.001x the
fp32-`dq_accum` backward's distance from fp32, where two passes of that backward differ by
0.985–1.002x.

## Speed

ms per call, RTX 5070 Ti, random bf16 input, 16 heads of 128, Anima's shapes at a 1024² image.
Stock is upstream FlashAttention 2.8.3 (mjun0812's cu132 / torch 2.14 wheel). Ours is this wheel
with `FLASH_ATTN_FP16ACC_FWD=all`: `flash_attn_func` on bf16 input with its casts included, and
`flash_attn_f16in_func` on fp16 input, where a compiled step fuses the casts into the producer.

Self-attention, 4,096 tokens:

| | stock | ours | | fp16 input | |
|---|---|---|---|---|---|
| fwd | 1.607 | 1.068 | 1.50x | 0.949 | 1.69x |
| fwd+bwd | 5.421 | 3.800 | 1.43x | 3.636 | 1.49x |

Cross-attention, 4,096 queries on 512 keys (on bf16 input the forward stays bf16 under 1024 keys):

| | stock | ours | | fp16 input | |
|---|---|---|---|---|---|
| fwd | 0.219 | 0.197 | 1.11x | 0.120 | 1.83x |
| fwd+bwd | 0.816 | 0.750 | 1.09x | 0.615 | 1.33x |

MOSS-Image's shapes on the default switches: [`docs/notes.md`](docs/notes.md).

## Switches

The fp16 paths take bf16 input at head dim 128 with no dropout, causal, window, alibi, softcap or
`deterministic`; every other call runs the stock kernels. Each variable is read on every call.

| variable | default | other values |
|---|---|---|
| `FLASH_ATTN_FP16ACC` | `1`, fp16acc backward | `0`: stock backward |
| `FLASH_ATTN_FP16ACC_FWD` | PV in fp16 from 1024 keys | `0`: bf16 forward; `all`: QKᵀ in fp16 too (two accumulators of 64 head dims), forward and backward |
| `FLASH_ATTN_FP16ACC_DQ` | `16`, fp16 `dq_accum` | `32`: fp32 `dq_accum` |
| `FLASH_ATTN_FP16ACC_DQ_SHIFT` | `0` | `-2`: dS times 2^-2, for MOSS-Image's range; any other value raises |

`flash_attn_f16in_func` needs as many K/V heads as Q heads and no causal mask, and takes the PV
forward at any key count; `flash_attn_f16in_takes(q, k, v)` says whether a call qualifies.
`flash_attn_f16in_func(q, k, v, s_acc=...)` sets QKᵀ's accumulation for that call, forward and
backward, over `FLASH_ATTN_FP16ACC_FWD`: `0` fp32, `1` fp16, `None` the environment's. Under
`torch.compile` it is a constant of the caller's graph, so one model can keep some blocks on fp32.

## Build

`./build.sh /path/to/.venv/bin/python`, then `python smoke.py <unpacked wheel>`. Patches, the Windows
build and working on a patch: [`docs/build.md`](docs/build.md). What was tried and dropped:
[`docs/notes.md`](docs/notes.md); the measurements behind `dq_accum`: [`reports/`](reports/).

## Licence

FlashAttention is BSD-3-Clause, copyright its contributors; see `LICENSE` and `AUTHORS`.
