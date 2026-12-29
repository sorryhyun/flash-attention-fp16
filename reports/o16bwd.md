# The backward reads an fp16 O (2026-12-29)

What `patches/o16bwd.patch` changes ([issue 1](https://github.com/sorryhyun/flash-attention-fp16/issues/1)),
measured on an RTX 5070 Ti on captured calls of Anima and MOSS-Image. The numbers are from a
development build: the `261222` patches with `flash_api.o` and the fp16 backward unit rebuilt (CUDA
13.5). The script and raw numbers are in the private research checkout.

## Facts

### What changed

- The pre-kernel forms `dpsum_i = dO_i · O_i` from the O the forward saved, and the main kernel uses
  `dP_ij - dpsum_i`. O's rounding stays in dQ and dK; dV does not read O.
- That is the term upstream's
  [Dao-AILab/flash-attention#3296](https://github.com/Dao-AILab/flash-attention/issues/3296) reports:
  one offset added to every key leaves O as it is and changes dQ. The issue was open on 2026-12-29.
- Since `261222` the forward can write O in fp16, but the backward took O in dO's dtype, so callers cast
  it to bf16 first. Now `bwd` on fp16 Q, K, V takes a bf16 `dout` with an `out` in bf16 or fp16, told
  apart by dtype. dO stays bf16, since a small one does not fit fp16, and dQ, dK and dV come back in bf16.
- The fp16 O is a second instantiation of the pre-kernel. The main kernel is the same one after both.
- `flash_attn_f16in_func(..., out_dtype=torch.float16)` hands its O over uncast. Its own dO arrives in
  fp16 from autograd; a model with small gradients needs an autograd Function that returns O widened to
  fp32. `flash_attn_interface.BACKWARD_TAKES_FP16_OUT` tells such a caller that the cast can go.

### Error

Relative L2 distance from fp32 SDPA, ×10⁻³, one forward with fp16 O and its backward run on O cast to
bf16 and on O as it is. `s_acc` as anima_lora's trainers set it: 0 on Anima's self-attention blocks 6
and 25 and MOSS-Image's blocks 25–41, 1 elsewhere. MOSS-Image under `FLASH_ATTN_FP16ACC_DQ_SHIFT=-2`.
Medians over calls; the ratio is fp16 O over bf16 O per call, median [lowest – highest].

| | calls | | bf16 O | fp16 O | ratio | calls nearer |
|---|---|---|---|---|---|---|
| MOSS-Image self | 62 | dQ | 4.97 | 2.72 | 0.55 [0.38 – 0.88] | 62 |
| | | dK | 3.25 | 2.84 | 0.86 [0.55 – 0.99] | 62 |
| Anima self | 24 | dQ | 3.47 | 2.50 | 0.74 [0.41 – 1.08] | 20 |
| | | dK | 2.54 | 2.35 | 0.95 [0.66 – 1.02] | 22 |
| Anima cross, 512 keys | 24 | dQ | 1.80 | 1.80 | 1.00 [0.97 – 1.00] | 13 |
| | | dK | 1.76 | 1.77 | 1.00 [0.97 – 1.16] | 10 |

dQ by block, mean over 6 calls:

| block | bf16 O | fp16 O |
|---|---|---|
| Anima self 0 | 2.00 | 2.00 |
| Anima self 9 | 2.72 | 2.35 |
| Anima self 18 | 3.99 | 2.58 |
| Anima self 27 | 15.86 | 7.04 |
| MOSS-Image 0 | 4.70 | 2.38 |
| MOSS-Image 14 | 5.60 | 2.98 |
| MOSS-Image 28 | 4.56 | 2.48 |
| MOSS-Image 41 | 34.62 | 24.69 |

dV is equal between the two on every call, and no gradient is non-finite (110 calls, each under both
values of `s_acc`).

### Time

Random input, `s_acc=1`, ms per backward call with the cast of O where there is one: median [range] of 7
alternated repeats of 20 calls. The kernels are µs from the torch profiler.

| shape | bf16 O | fp16 O | pre-kernel | main kernel |
|---|---|---|---|---|
| 4,096 tokens, 16 heads | 2.480 [2.412 – 2.490] | 2.452 [2.426 – 2.480] | 65 → 90 | 2325 → 2328 |
| 4,104 tokens, 16 heads | 2.503 [2.472 – 2.539] | 2.472 [2.465 – 2.520] | 64 → 91 | 2359 → 2358 |
| 4,104 on 512 keys, 16 heads | 0.434 [0.432 – 0.436] | 0.405 [0.403 – 0.407] | 64 → 86 | 301 → 299 |
| 4,600 tokens, 24 heads | 4.643 [4.618 – 4.653] | 4.586 [4.578 – 4.600] | 129 → 152 | 4405 → 4404 |

### Training memory and step time

anima_lora's LoRA trainers with fp16 blocks under `torch.compile`, 12 steps a run, one run each. The
first two MOSS-Image rows are one development build, with and without the cast of O to bf16 in the
backward of anima_lora's autograd Function; the third is the `261222` wheel, which needs the cast.

| run | peak GB | s/step |
|---|---|---|
| MOSS-Image, fp16 O kept | 12.79 | 0.91 |
| MOSS-Image, cast put back | 13.9 | 0.91 |
| MOSS-Image, `261222` | 13.93 | 0.90 |
| Anima, fp16 O kept | 14.1 | 1.03 |
| Anima, `261222` | 15.1 | 1.05 |

- The three MOSS-Image runs saw the same samples in the same order; loss per step is within 2e-4. The two
  Anima runs did not see the same images.
- What one compiled MOSS-Image block saves for the backward at 4,253 tokens: 235.4 MB with the fp16 O
  kept, 261.6 MB with the cast. The list with the cast has a bf16 `[1, 4253, 24, 128]` (26.1 MB) beside
  the same O in fp16. Every block printed (0, 6, 20, 30, 41 of 42) shows it.
- The LoRAs saved from the runs with the fp16 O kept hold no non-finite value. None was rendered.

## Interpretation

- O's bf16 rounding was the largest term of dQ's error on most self-attention blocks of both models.
  What is left is the main kernel's fp16 accumulation and the bf16 rounding of dQ itself, 1.6 – 1.8e-3.
- The cross-attention calls and Anima's block 0 do not move: dQ there is already at its own rounding.
- The pre-kernel is likely longer because O comes from DRAM, where the cast had just left its copy in the
  L2; it was not profiled. The cast it replaces cost more.
- Under `torch.compile` the cast in the backward was moved into the forward, so each block kept O twice.
  26.1 MB over 42 blocks is 1.10 GB, the difference in the peak. The 1 GB on Anima is likely the same
  thing; its saved tensors were not listed.
- No effect on a trained LoRA is expected at this size.
