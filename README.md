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

Relative L2 distance from fp32 SDPA, ×10⁻³, on captured calls of real steps (median per σ band; the
range is over σ 0.1–0.9). Stock is FA2's bf16 backward; ours is the fp16acc backward with the fp16
`dq_accum`, shift 0.

MOSS-Image, 62 self-attention calls of LoRA steps:

| | stock | ours |
|---|---|---|
| dQ | 4.73–5.08 | 4.71–5.05 |
| dK | 2.72–3.12 | 2.43–2.80 |
| dV | 2.07–2.25 | 1.67–1.69 |

Anima, 24 self-attention calls:

| | stock | ours |
|---|---|---|
| dQ | 2.80–3.55 | 2.95–3.58 |
| dK | 2.32–2.67 | 1.99–2.06 |
| dV | 2.15–2.31 | 1.70–1.72 |

Anima, 24 cross-attention calls (512 keys):

| | stock | ours |
|---|---|---|
| dQ | 2.03–2.22 | 1.72–1.74 |
| dK | 1.91–2.02 | 1.68–1.79 |
| dV | 2.02–2.23 | 1.68–1.73 |

The PV forward's O is 0.96–1.00x the bf16 forward's distance on the Anima calls. A MOSS-Image
LoRA's gradient (252 block linears, six images) is 0.992–1.001x the fp32-`dq_accum` backward's
distance from fp32, where two passes of that backward differ by 0.985–1.002x. Inputs where the
error grows: [`docs/limits.md`](docs/limits.md).

## Speed

ms per call, RTX 5070 Ti, random bf16 input, 24 heads of 128, self-attention. Stock is upstream
FlashAttention 2.8.3 (mjun0812's cu132 / torch 2.14 wheel); ours is `flash_attn_func` with every
switch at its default, casts included.

MOSS-Image t2i, 4,600 tokens:

| | stock | ours | |
|---|---|---|---|
| forward | 2.925 | 2.404 | 1.22x |
| forward + backward | 10.173 | 7.903 | 1.29x |

MOSS-Image i2i, 8,192 tokens:

| | stock | ours | |
|---|---|---|---|
| forward | 8.850 | 6.913 | 1.28x |
| forward + backward | 31.168 | 23.570 | 1.32x |

`flash_attn_f16in_func` on fp16 input, where a compiled step fuses the casts into the producer:
2.19 and 7.66 ms at 4,600 tokens, 6.51 and 23.15 ms at 8,192.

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
