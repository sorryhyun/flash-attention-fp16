# The dO scale per 64 query rows (2026-12-05)

What `patches/dotile.patch` changes, measured on the released wheel (`261205`) on an RTX 5070 Ti:
error on synthetic dO and on captured calls of Anima and MOSS-Image, kernel time, and a compiled
LoRA step. Scripts and raw numbers are in the private research checkout. The kernel table's shapes
read faster and the step slower: the step's token counts run another variant of the main kernel
(the last part of Kernel time).

## Facts

### What changed

- The fp16 backward casts dO to fp16 after dividing it by a scale, and multiplies dQ, dK and dV by
  the scale afterwards. Before this release the scale was the largest |dO| of each (batch, head),
  found by a kernel of its own (`amax`).
- Now the scale is the largest |dO| of each block of 64 query rows (the backward kernel's m block).
  The pre-kernel, which already loads dO to form dO·O, takes the max from the values in its
  registers and writes one scale per (batch, head, m block). dK and dV sum over query rows, so the
  main kernel multiplies each m block's fp16 fragment by that block's scale where it adds the
  fragment to its fp32 sum. dQ takes its block's scale in `convert_dQ`. The `amax` kernel is gone.
- It is the default with the fp16 `dq_accum`. `FLASH_ATTN_FP16ACC_DOTILE=0`, and the fp32
  `dq_accum` (`FLASH_ATTN_FP16ACC_DQ=32`), keep one scale per (batch, head).
- The forward, the stock kernels and head dims 64, 96 and 256 are untouched.

### Error on synthetic dO

H 4, head dim 128, random Q, K, V; dO rows at 1e-7 with some rows ×1000. Relative L2 from fp32
SDPA of dQ on the rows that were not enlarged, attention spread uniformly over the keys
(Q, K scale 0.05); stock bf16 reads 0.0023–0.0024 on every row of the table.

| L | large rows | one scale a head | per 64 rows |
|---|---|---|---|
| 4096 | one row | 0.090 | 0.011 |
| 4096 | rows 0–255 | 0.141 | 0.0021 |
| 4096 | rows 100–355 | 0.132 | 0.015 |
| 4096 | 1% of rows, at random | 0.136 | 0.066 |
| 4096 | a ramp, ×1000 down to ×1 | 0.027 | 0.0021 |
| 8192 | one row | 0.182 | 0.016 |
| 8192 | rows 0–255 | 0.276 | 0.0025 |
| 8192 | rows 100–355 | 0.271 | 0.022 |
| 8192 | 1% of rows, at random | 0.255 | 0.122 |
| 8192 | a ramp, ×1000 down to ×1 | 0.054 | 0.0024 |

With peaked attention (Q, K scale 1.0) at L 8192 the same rows read 0.022, 0.034, 0.033, 0.031 and
0.0070 under one scale a head, and 0.0031, 0.0025, 0.0036, 0.015 and 0.0025 per 64 rows. On the
whole tensor, L 8192 with one large row and uniform attention: dQ 7.3x stock and dK 6.9x under one
scale a head, 1.26x and 0.96x per 64 rows. With no large row the two read the same (dQ 0.91x
stock at L 4096, 1.04–1.05x at L 8192). No arm gave a non-finite value.

### Error on captured calls

Per-call ratio over stock FA2's error, median [max] over calls, the default switches (QKᵀ on fp32
accumulation) through `flash_attn_f16in_func`. "Small rows": dQ on each head's tenth of rows with
the smallest dO.

| | | dQ | dK | dV | dQ, small rows |
|---|---|---|---|---|---|
| Anima self, 24 calls | one scale a head | 1.05 [1.34] | 0.87 [1.06] | 0.76 [0.86] | 1.05 [1.21] |
| | per 64 rows | 1.05 [1.35] | 0.87 [1.05] | 0.76 [0.86] | 1.02 [1.20] |
| Anima cross (512 keys), 24 calls | one scale a head | 0.80 [0.99] | 0.89 [1.01] | 0.83 [1.00] | 0.85 [2.63] |
| | per 64 rows | 0.80 [0.98] | 0.86 [1.01] | 0.83 [1.00] | 0.80 [0.97] |
| MOSS-Image self, 62 calls, shift -2 | one scale a head | 0.94 [1.45] | 0.88 [2.06] | 0.78 [0.95] | 1.02 [1.88] |
| | per 64 rows | 0.93 [1.43] | 0.87 [1.82] | 0.78 [0.95] | 0.95 [1.30] |
| MOSS-Image self, 62 calls, shift 0 | one scale a head | 0.93 [1.45] | 0.87 [2.06] | 0.78 [0.95] | 0.96 [1.31] |
| | per 64 rows | 0.93 [1.43] | 0.87 [1.82] | 0.78 [0.95] | 0.95 [1.30] |

- One cross-attention call of an Anima turbo iteration (block 15, the student's forward at σ 1.0),
  whose dO holds rows 930–1,180 times its median row in every head: dK 1.51x stock under one scale a
  head, 0.98x per 64 rows (0.96x with `s_acc=1`); dQ 1.05x and 1.00x.
- A second call of that forward (block 13, dQ 4.7x stock) does not move: one query row holds
  97–99% of one head's dQ and its error is the rounding of that row's own dS.
- The largest |dq_accum| on the MOSS-Image capture, rebuilt in fp32: 1,244 under one scale a head
  and 1,793 per 64 rows at shift 0 (block 40; 36x under fp16's limit), 311 and 448 at shift -2. On
  the Anima capture 288 and 319.
- Non-finite values: 0 on every call and arm.

### Kernel time

µs per backward call, the kernels summed, torch profiler, median of 5 alternating profiles of 20
calls, random input, the two scales switched by environment in one process.

| shape | `s_acc` | one scale a head | per 64 rows |
|---|---|---|---|
| Anima self `[1, 4096, 16, 128]` | 1 | 2389 | 2373 |
| | 0 | 2619 | 2583 |
| Anima cross, 512 keys | 1 | 410 | 385 |
| | 0 | 446 | 411 |
| MOSS-Image t2i `[1, 4600, 24, 128]` | 1 | 4489 | 4589 |
| | 0 | 4981 | 4978 |
| MOSS-Image i2i `[1, 8192, 24, 128]` | 1 | 14340 | 14312 |
| | 0 | 15544 | 15466 |

- By kernel: `amax` 21–64 µs to 0, the pre-kernel 14–16 µs longer, the main kernel −31 to +23 µs
  except MOSS-Image t2i with `s_acc=1`, where it reads 4271 to 4393 (five profiles: 4264–4328
  against 4360–4425). A development build of 12-03 read +126 µs a call on that shape and mode.
- Forward + backward by CUDA events (7 repeats of 30 calls): −25 to −69 µs a call on six of the
  eight rows, +107 µs on MOSS-Image t2i `s_acc=1` (6.574 to 6.681 ms), and +145 µs on Anima self
  `s_acc=1`, where the repeats of each arm span 3.51–3.90 ms.

The main kernel by token count (the same read, a second run). FlashAttention launches a second
variant of it when the query or key count is not a multiple of 64. One scale a head → per 64 rows:

| tokens × heads | multiple of 64 | `s_acc=1` | `s_acc=0` |
|---|---|---|---|
| 2,990 × 16 | no | 1197 → 1232 | 1350 → 1349 |
| 4,104 × 16 | no | 2238 → 2300 | 2525 → 2529 |
| 4,200 × 16 | no | 2422 → 2489 | 2721 → 2711 |
| 4,600 × 16 | no | 2839 → 2929 | 3186 → 3184 |
| 4,600 × 24 | no | 4265 → 4367 | 4743 → 5065 (4765 → 4783 in the first run) |
| 4,104 × 16 on 512 keys | no | 301 → 309 | 340 → 340 |
| 3,520 × 16 | yes | 1712 → 1692 | 1927 → 1844 |
| 4,096 × 16 | yes | 2265 → 2254 | 2496 → 2471 |
| 4,160 × 16 | yes | 2321 → 2458 (each arm's five profiles span 2305–2582) | 2585 → 2518 |
| 4,608 × 16 | yes | 3132 → 2968 | 3476 → 3162 |
| 4,096 × 24 | yes | 3420 → 3419 | 3723 → 3737 |
| 4,608 × 24 | yes | 4608 → 4383 | 5053 → 4768 |

- The kernels summed at 4,104 × 16: +54 µs a call under `s_acc=1`, −1 under `s_acc=0`, −1 on 512
  keys under `s_acc=1`.
- `cuobjdump -res-usage`: the `s_acc=1` main kernel at shift 0 takes 228 registers (multiples of
  64) and 232 (others) under one scale a head, 243 and 234 per 64 rows; stack 0 in every variant.

### A compiled LoRA step

Anima LoRA, int8 full, compiled, 2,990–4,200 tokens, blocks 6 and 25 on `s_acc=0` and the rest on
`s_acc=1`; 80 timed steps an arm, the two scales alternated in one process.

| | one scale a head | per 64 rows | paired median | same arm, two positions |
|---|---|---|---|---|
| step, ms | 369.1 | 371.3 | +2.8 (quartiles −4.8, +8.2) | 6.4 and −4.1 |
| backward, ms | 220.3 | 222.3 | +1.9 (quartiles −0.8, +5.8) | 0.5 and 0.3 |

Non-finite losses: 0. Of the 180 steps, 12 had a token count that is a multiple of 64.

`grid.py` on the released wheel: the table of [`docs/limits.md`](../docs/limits.md). Its two rows
with one large dO row read dQ 1.29x and dK 0.96x stock at V scale 1 (L 8192, uniform attention)
and 8.7x and 29x at V scale 0.01. With plain dO and V scale 0.01 the same shape reads 10.8x on
both.

## Interpretation

One scale a head lets a head's largest dO row set the fp16 exponent for all of its rows, so rows
far below it lose bits in dS; a scale per 64 rows confines that to the block the large row sits in.
The synthetic rows show the size of it and its limit: a band that fills whole blocks leaves the
other rows at stock's error, a band that straddles a block boundary leaves the rows sharing its two
end blocks exposed, and rows scattered at 1 in 100 put a large row in about half of the blocks, so
half the gain is lost. On the captured calls the medians do not move, since most of the calls have
no such row; the worst small-row figures do (2.63 to 0.97 on Anima's cross calls, 1.88 to 1.30 on
MOSS-Image), and so does the one call of a turbo iteration that carried a real outlier.

The scale does nothing for a call whose error is a single row's own rounding (the block 13 call),
and nothing for small V, where dP itself is small: those limits stay in `docs/limits.md`.

On time, removing a kernel launch saves 16–35 µs a call where the main kernel is level, and the
main kernel is not level everywhere. A training step's token count is seldom a multiple of 64, so
its calls run the variant with the bounds handling, and under `s_acc=1` that variant came out
2.4–3.2% slower with the scale per 64 rows at every such count read. By the table, the 26
self-attention calls of an Anima step at +54 µs and the rest at about 0 make +1.4 ms, against +1.9
measured. MOSS-Image t2i's 4,600 tokens are the same case, about 0.1 ms a call; a MOSS-Image step
under the new scale was not timed.

No register spill explains it, and the multiples of 64 move by −5% to +6% with no pattern. The
scale adds a multiply where each tile's fp16 partials of dK and dV are drained into fp32, work
that [`docs/notes.md`](../docs/notes.md) found is not hidden behind the tensor pipe; why one
variant pays for it under `s_acc=1` and the other does not was not read.
A speed table measured only at 4,096 or 8,192 tokens, the README's included, does not show a
step's variant.
