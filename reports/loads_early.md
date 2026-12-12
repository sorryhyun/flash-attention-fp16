# The next m block's loads ahead of dQ (2026-12-12)

What `patches/loads_early.patch` changes in the `261212` release, measured on an RTX 5070 Ti. The
development build and the release wheel were both measured. Scripts and raw numbers are in the
private research checkout.

## Facts

### What changed

- The backward's main loop needs three values for the next m block (block of query rows): its
  LSE, its dP sum (dO·O) and its dO scale.
- `261205` loads them after dQ's reductions. It loads the dP sum at the top of the next iteration.
- Here the loads come right after the barrier before shared dO is reused, ahead of dQ's GEMM. The
  dP sum is carried in registers across iterations.
- This applies only to the four kernels with the dO scale per 64 rows: head dim 128, fp16
  `dq_accum`, `s_acc` 0 and 1, shift 0 and −2. All other kernels keep `261205`'s order.
- No switch turns it off.
- Registers per thread on the four kernels: 238 – 246. Stack and local memory: 0.

### On a development build (both orders in one process, alternated)

- **Main kernel:** with `s_acc=1`, the main backward kernel is 1.7 – 2.6% shorter at token counts
  off multiples of 64 (4,104 × 16 heads, 4,600 × 24, the 512-key cross shape). It is 1.8% shorter
  at 8,192 × 24 and level at 4,096 and 4,608.
- **`s_acc=0`:** within +0.6% on every shape.
- **Repeat bar:** the same order run twice differed by at most 0.5%.
- **Barrier stalls:** at 4,600 × 24 tokens, the share of stall samples at barriers falls from
  10.2% to 6.6%. That is the level of one dO scale per head.
- **Compiled Anima LoRA step:** 160 steps, 2,976 – 4,200 tokens. The backward is 1.8 ms shorter by
  paired median; the same order run in two positions of the pattern differs by 0.3 and 0.6 ms. The
  whole step is −3.0 ms, with a same-order gap of 6.4 ms.

### The release wheel against `261205`

Captured calls through `flash_attn_f16in_func`, default switches and `FLASH_ATTN_FP16ACC_FWD=all`:
Anima's 24 self and 24 cross calls, and MOSS-Image's 62 calls at shift −2.
- O, dK and dV are identical to `261205`'s on every call.
- dQ's distance from fp32 changes per call, because the fp16 `dq_accum`'s atomic order varies
  between runs. Its median and maximum per kind are the same to three significant digits.
- No value is non-finite.

Main kernel, µs per backward call, in separate processes in the order `261205`, `261212`,
`261205`, `261212`. "Repeat" is how far `261205`'s two runs are apart.

| shape (L × H, shift) | `s_acc` | `261205` | `261212` | change | repeat |
|---|---|---|---|---|---|
| 4,104 × 16, 0 | 1 | 2324 | 2298 | −1.1% | 0.7% |
| | 0 | 2568 | 2583 | +0.6% | 0.9% |
| 4,096 × 16, 0 | 1 | 2311 | 2325 | +0.6% | 1.4% |
| | 0 | 2509 | 2532 | +0.9% | 0.8% |
| 4,104 × 16 on 512 keys, 0 | 1 | 314 | 307 | −2.2% | 0.0% |
| | 0 | 343 | 344 | +0.3% | 0.6% |
| 4,600 × 24, 0 | 1 | 4444 | 4375 | −1.6% | 0.9% |
| | 0 | 4818 | 4842 | +0.5% | 0.9% |
| 4,608 × 24, 0 | 1 | 4453 | 4458 | +0.1% | 1.0% |
| | 0 | 4779 | 4827 | +1.0% | 1.0% |
| 4,600 × 24, −2 | 1 | 4461 | 4385 | −1.7% | 0.8% |
| | 0 | 4806 | 4842 | +0.7% | 0.6% |
| 4,608 × 24, −2 | 1 | 4532 | 4461 | −1.6% | 0.7% |
| | 0 | 4767 | 4834 | +1.4% | 0.0% |
| 8,192 × 24, −2 | 1 | 14326 | 14130 | −1.4% | 0.5% |
| | 0 | 15256 | 15350 | +0.6% | 0.5% |

## Interpretation

- **`s_acc=1`:** the release keeps the development build's gain at token counts off multiples of
  64. A training step mostly runs that variant.
- **Where the gain comes from:** the loads now sit behind dQ's and dK's GEMMs. Warps no longer
  wait on them at the loop's top barrier. This takes back most of what the per-64-row dO scale of
  `261205` had added there.
- **`s_acc=0`:** every row is slower here, by 0.3 – 1.4%. On the development build too, most
  `s_acc=0` rows read slightly slower. A caller that runs mostly `s_acc=0` loses a little and gains
  nothing. That includes the default switches, where `FLASH_ATTN_FP16ACC_FWD` is unset and QKᵀ runs on
  fp32. `261205` stays the release to use there.
