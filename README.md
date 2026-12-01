# flash-attention-fp16

FlashAttention 2.8.3 for RTX 50-series cards (sm_120), with fp16 accumulation in attention, built
for MOSS-Image and Anima. One wheel for every torch from 2.12 up (stable ABI), head dims 64, 96, 128
and 256; the fp16 paths run at head dim 128.

- backward: dP, dV, dK and dQ accumulated in fp16, dQ summed across tiles in fp16 (`dq_accum`);
- forward: PV accumulated in fp16, on the 128×32 tile;
- `flash_attn_f16in_func`: takes the caller's fp16 Q, K and V, so under `torch.compile` the casts
  fuse into the kernel that wrote them.

## Install

```bash
gh release download v2.8.3-sm120-hdim64-96-128-256-fp16acc-fwdpv-f16in-dq16-cu132-torch2.12plus \
  -R sorryhyun/flash-attention-fp16 -p '*linux_x86_64.whl'
uv pip install --no-deps --force-reinstall ./flash_attn-*.whl
```

CUDA 13, CPython ≥ 3.10. Windows: the `win_amd64` wheel of
`v2.8.3-sm120-hdim64-128-fp16acc-fwdpv-f16in-cu132-torch2.12plus` (head dims 64 and 128, fp32
`dq_accum`).

## Error

Distance from fp32 SDPA as a multiple of stock bf16 FA2's, median per σ on captured calls, RTX
5070 Ti, the wheel's defaults:

| | dQ | dK | dV |
|---|---|---|---|
| Anima, 48 calls (self and cross; σ 0.1, 0.5, 0.9) | 0.78–1.05x | 0.76–0.92x | 0.74–0.84x |
| MOSS-Image, 62 self calls of LoRA steps | 0.96–1.00x | 0.89–0.90x | 0.74–0.81x |

The PV forward's O is 0.96–1.00x the bf16 forward's distance on the Anima calls. A MOSS-Image
LoRA's gradient (252 block linears, six images, σ 0.1, 0.5, 0.9) is 0.992–1.001x the
fp32-`dq_accum` backward's distance from fp32, where two passes of that backward differ by
0.985–1.002x. Ranges and inputs where the error grows: [`docs/limits.md`](docs/limits.md).

## Speed

ms per call, RTX 5070 Ti, bf16. Each row changes one thing.

| | MOSS self, 24 heads, 4.6k tokens | Anima self, 16 heads, 4.1k | Anima cross, 512 keys |
|---|---|---|---|
| 128×32 forward tile, against 128×64 | 2.831 → 2.684 | 1.582 → 1.499 | 0.209 → 0.187 |
| PV fp16acc forward, against bf16 | 2.801 → 2.436 | 1.550 → 1.327 | |
| fp16acc backward, against stock | 6.992 → 5.628 | 3.787 → 2.973 | 0.607 → 0.619 |
| fp16 `dq_accum`, against fp32 (backward's three kernels) | 5.318 → 5.084 | 2.819 → 2.707 | 0.491 → 0.435 |
| `flash_attn_f16in_func`, against bf16 input | 5.49 → 5.19 (backward) | | 0.823 → 0.770 (forward + backward) |

Compiled training steps:

| | MOSS-Image | Anima |
|---|---|---|
| fp16acc backward | step 1071–1082 → 1022 ms | |
| fp16 input | forward + backward 964.0 → 944.2 ms | step 392 → 380 ms |
| fp16 `dq_accum` | backward 654.1 → 645.4 ms | backward 242.8 → 237.0 ms |

A MOSS-Image 1024² render (int8 base, 50 steps, CFG 3) goes from 10.6–10.9 s to 10.3 s with the PV
forward.

## Switches

The fp16 paths take bf16 input at head dim 128 with no dropout, causal, window, alibi, softcap or
`deterministic`; every other call runs the stock kernels. Each variable is read on every call.

| variable | default | other values |
|---|---|---|
| `FLASH_ATTN_FP16ACC` | `1`, fp16acc backward | `0`: stock backward |
| `FLASH_ATTN_FP16ACC_FWD` | PV in fp16 from 1024 keys | `0`: bf16 forward; `all`: QKᵀ in fp16 too, forward and backward |
| `FLASH_ATTN_FP16ACC_DQ` | `16`, fp16 `dq_accum` | `32`: fp32 `dq_accum` |
| `FLASH_ATTN_FP16ACC_DQ_SHIFT` | `0` | `-2`: dS times 2^-2, for MOSS-Image's range; any other value raises |

`flash_attn_f16in_func` needs as many K/V heads as Q heads and no causal mask, and takes the PV
forward at any key count; `flash_attn_f16in_takes(q, k, v)` says whether a call qualifies.

## Build

`./build.sh /path/to/.venv/bin/python`, then `python smoke.py <unpacked wheel>`. Patches, the Windows
build and working on a patch: [`docs/build.md`](docs/build.md). What was tried and dropped:
[`docs/notes.md`](docs/notes.md); the measurements behind `dq_accum`: [`reports/`](reports/).

## Licence

FlashAttention is BSD-3-Clause, copyright its contributors; see `LICENSE` and `AUTHORS`.
