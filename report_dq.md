# fp16 `dq_accum` (dq16), and dK and dV by reduction too (dqkv16) (2026-12-01)

Three measurements that follow [hypothesis.md](hypothesis.md) on an RTX 5070 Ti: ncu on the shipped
backward (its step 2), a build with an fp16 `dq_accum` (H2, its step 4), and the same build with dK and
dV accumulated in the L2 as well. dq16 passed its speed and error bars on the calls measured here.
dqkv16 ran slower than both and is dropped.

**dq16 is not in `build.sh` and not released: its range on real MOSS steps, its LoRA-gradient ratio
and its time in a training step have not been run.**

## What ran

- Scripts are in the private research checkout: `finished/int8_train/src/fa2_ncu_lg.py` and
  `fa2_dq16_bench.py` (private). Raw numbers sit beside them and are not tracked:
  `finished/int8_train/assets/fa2_ncu_lg_*.csv`, `fa2_dq16.json` and `fa2_dqkv16.json` (private,
  local). The build tree is `anima_lora/output/int8_train/fa2_build_dq16/` (local).
- Shapes: MOSS self `[1, 4600, 24, 128]` with random input, Anima self `[1, 4131, 16, 128]` and Anima
  cross (512 keys) from the Anima capture. Errors are against fp32 SDPA on the capture's 48 calls
  (24 self, 24 cross; σ 0.1, 0.5, 0.9; blocks 0, 9, 18, 27), as in the earlier fp16acc benches.
- Arms, all in one process on one build, switched by environment on each call: `stock`
  (`FLASH_ATTN_FP16ACC=0`), `shipped` (the released fp16acc backward), `dq16`
  (`FLASH_ATTN_FP16ACC_DQ=16`), `dqkv16` (`FLASH_ATTN_FP16ACC_DKV=16` on top).
- Kernel times are µs per call from the torch profiler, 20 backward calls a profile, 5 profiles an arm
  with the arms alternated: median [min–max].
- Bars, written in the bench's header before each run: the MOSS main kernel faster by more than 50 µs
  (half of what the instruction count predicted for dq16; the spread between alternating profiles on
  record is 21 µs, [notes.md](notes.md)); dQ, dK and dV each within 2x stock FA2's distance from fp32,
  median per σ (hypothesis.md, step 4); no non-finite gradient.

## 1. ncu on the shipped backward

### Facts

Installed wheel (`v2.8.3-sm120-hdim64-96-128-256-fp16acc-fwdpv-f16in`), the main backward kernel, mean
of 2 profiled launches, job `20261201-142702-a18388`:

| | MOSS fp16acc | MOSS stock | Anima fp16acc | Anima stock |
|---|---|---|---|---|
| kernel under ncu | 5.82 ms | 8.22 ms | 3.15 ms | 4.46 ms |
| tensor pipe active | 74.0% | 91.2% | 74.4% | 91.4% |
| stall, `lg_throttle` | 0.94% | 0.97% | 0.86% | 0.94% |
| stall, long scoreboard | 3.79% | 0.44% | 3.66% | 0.44% |
| L2 throughput, of peak | 62.5% | 44.4% | 62.8% | 44.5% |
| DRAM throughput, of peak | 5.5% | 3.9% | 6.0% | 4.3% |
| reduction sector hit rate | 98.6% | 98.6% | 98.5% | 98.5% |

- MOSS, either path: 31.85 M warp-level reduction instructions a call, 127.4 M L2 sectors and 4.08 GB
  for them, of 260.5 M sectors and 8.34 GB in all. 0.30 GB reaches DRAM.
- Reduction sector misses: 1,769,472 a call, which times 32 B is `dq_accum`'s 54 MiB.

### Interpretation

At the shipped rate the reductions do not hold the warps back: `lg_throttle` stays under 1% and does
not move when the fp16acc kernel issues them 1.41x as fast. The L2 is not saturated either, and each
sector of `dq_accum` misses once, so a 54 MiB buffer on a 48 MiB L2 costs one pass through DRAM and
nothing more. On this evidence the memory half of H2 looked worth nothing. Section 2 shows that
reading was wrong: the long-scoreboard stall, 0.44% on stock and 3.8% here, already said that global
loads wait longer on the fp16acc kernel.

## 2. dq16: fp16 `dq_accum`

### Facts

`patches/dq16.patch`, after the shipped patches. With `FLASH_ATTN_FP16ACC_DQ=16`:

- dQ's fp16 fragment goes to `dq_accum` by one `red.global.add.noftz.f16x2` per MMA register (two
  fp16 of one row), with no fp32 fragment, `cvt` or `fadd`. The buffer is read as fp16 (the first half
  of the fp32 allocation), cleared as fp32 pairs by the pre-kernel, and converted by `convert_dQ`.
- No scale is applied: `dq_accum` is in the kernel's units.
- CUDA 13.2's `atomicAdd(__half2 *)` compiles on sm_120 to `ATOM.E.ADD.F16x2` followed by
  `ATOMS.CAST.SPIN`; the PTX reduction compiles to `REDG.E.ADD.F16x2.RN.STRONG.GPU`, the form the fp32
  `atomicAdd` takes (`REDG.E.ADD.F32`). The build's binary holds 32 of the first and no `ATOM.E.ADD.F16x2`.

Kernel µs per call, the second build (job `20261201-151110-3b96b3`); `sum` adds the pre-kernel and
`convert_dQ`:

| shape | arm | main kernel | sum of the three |
|---|---|---|---|
| MOSS self | stock | 6985.3 [6972.7–7005.8] | 7227.8 |
| | shipped | 5042.7 [5022.7–5067.9] | 5318.0 |
| | dq16 | 4865.3 [4858.2–4871.0] | 5084.2 |
| Anima self | stock | 3788.2 [3778.2–3795.1] | 3921.0 |
| | shipped | 2672.0 [2658.8–2696.1] | 2819.4 |
| | dq16 | 2596.5 [2595.4–2610.5] | 2706.6 |
| Anima cross | stock | 499.2 [497.9–510.3] | 615.9 |
| | shipped | 360.9 [349.9–371.5] | 490.9 |
| | dq16 | 349.4 [348.8–350.4] | 435.2 |

- dq16 against shipped, main kernel: MOSS −177 µs (3.5%), Anima self −76 µs (2.8%), Anima cross
  −12 µs with the shipped arm's range reaching down to dq16's median.
- The first build, which held dq16 alone (job `20261201-144951-1572b1`): MOSS 5025.3 [4994.1–5044.7]
  → 4853.3 [4838.1–4881.7] (−172 µs), sum 5312.7 → 5050.6; Anima self 2672.1 → 2595.8, sum 2816.6 →
  2694.2; Anima cross 349.7 → 349.3, sum 480.3 → 434.5.
- `convert_dQ` on MOSS: 93.7 → 57.3 µs. The pre-kernel: 181.6 → 161.6 [150.4–172.9] µs in the second
  build and 181.8 → 139.5 in the first.

Median error against fp32 as a multiple of stock FA2's, dQ / dK / dV (second build; the first build's
dq16 column reads 1.01 / 1.05 / 1.05 on self dQ and is otherwise the same):

| | shipped | dq16 |
|---|---|---|
| self, σ 0.1 | 0.92 / 0.76 / 0.74 | 1.04 / 0.76 / 0.74 |
| self, σ 0.5 | 0.94 / 0.80 / 0.77 | 1.05 / 0.80 / 0.77 |
| self, σ 0.9 | 0.97 / 0.89 / 0.79 | 1.04 / 0.89 / 0.79 |
| cross, σ 0.1 | 0.85 / 0.92 / 0.78 | 0.85 / 0.92 / 0.78 |
| cross, σ 0.5 | 0.82 / 0.83 / 0.81 | 0.82 / 0.83 / 0.81 |
| cross, σ 0.9 | 0.78 / 0.91 / 0.84 | 0.78 / 0.91 / 0.84 |

- Worst single call, dq16 over stock: self dQ 1.28 (1.30 in the first build), cross dQ 0.97. dK and
  dV equal the shipped arm's on every call.
- dQ error by block, self, dq16 over shipped, median [max] of 6 calls (first build): block 0
  1.16 [1.29], block 9 1.15 [1.34], block 18 1.08 [1.14], block 27 1.00 [1.01].
- No non-finite gradient tensor in 48 calls × 3 gradients, nor on the MOSS random input.
- Range of `dq_accum` on the Anima capture, rebuilt in fp32 in the kernel's units: the largest final
  value 288, the largest sum over 64-key tiles of |tile's dQ| 307 (no partial sum in any order of the
  reductions exceeds it), 213x under 65504. 44.5% of the final values are below 2^-14, fp16's
  smallest normal; 86% in block 0's self calls.

ncu on the main kernel, the second build's three paths (job `20261201-151055-ae1548`; the first
build's two paths, job `20261201-145138-4c4f45`, agree to the printed digits):

| MOSS shape | shipped path | dq16 | dqkv16 |
|---|---|---|---|
| kernel under ncu | 5.815 ms | 5.654 ms | 6.329 ms |
| warp instructions | 754.3 M | 675.9 M | 593.3 M |
| reduction instructions (warp) | 31.85 M | 15.93 M | 47.78 M |
| L2 sectors | 260.5 M | 196.8 M | 327.9 M |
| L2 throughput, of peak | 62.5% | 38.0% | 81.1% |
| tensor pipe active | 74.0% | 77.1% | 69.8% |
| stall, `lg_throttle` | 0.94% | 1.02% | 8.75% |
| stall, long scoreboard | 3.77% | 1.11% | 3.23% |
| stall, math pipe throttle | 36.7% | 43.6% | 40.3% |
| registers a thread | 226 | 232 | 246 |

On the Anima shape the same three read 3.155 / 3.070 / 3.377 ms, L2 throughput 62.7 / 38.1 / 83.0%,
`lg_throttle` 0.86 / 1.02 / 8.46%, tensor pipe active 74.4 / 77.0 / 70.7%.

### Interpretation

dq16 passes the speed bar: 172 and 177 µs on the MOSS main kernel in two builds, outside both arms'
ranges each time, against a bar of 50. It passes the error bar: dQ sits at 1.01–1.05x stock, where the
shipped backward sits at 0.92–0.97x, and nothing else moves. That step is the cost of 72 fp16 adds
across tiles, smaller than the 1.3x a random-walk estimate gave before the run.

The gain is the mechanism and not a register accident. The instruction count falls by 78.4 M, which
is 80 a warp and tile (64 of drain, 16 fewer reductions) over 124,416 tiles and 8 warps, and the
kernel uses 6 more registers, not fewer. H1 (the two dropped drain builds lost to instruction order)
is still untested: no SASS was read.

The gain is larger than the instruction count gave (2.0% forecast, 3.5% measured), and the ncu
columns say why: with half the reduction traffic, L2 throughput falls from 62% to 38% of peak and the
long-scoreboard stall from 3.8% to 1.1%. Global loads of Q and dO wait less when the L2 carries fewer
reductions. So both halves of H2 contribute, and the reading of section 1 that the L2 half was worth
nothing does not stand. How the 177 µs splits between the drain and the L2 was not separated.

The halved buffer also pays outside the main kernel: `convert_dQ` and the pre-kernel's clear handle
half the bytes, which is all of the cross-attention call's gain. Summed, a MOSS self call is 234–262 µs
shorter and an Anima self call 113–122 µs. By the ratio of the fp16acc backward (1.36 ms a call for
50–60 ms of a MOSS step) that would be near 1% of a step on either model. This is a forecast.

The subnormal share is large and did not break the bar. Block 0, where 86% of the final values are
subnormal, is also where dq16 costs most (1.16x the shipped dQ error). A static scale above 1 would
lift these values, as the blog's 2^9 does; the margin of 213x on this capture leaves room for 2^5.
MOSS's range is not measured, and its largest per-tile dQ was 1069 (128-key tiles) against 282 here (64-key tiles).

## 3. dqkv16: dK and dV by reduction too

### Facts

`patches/dropped/dqkv16.patch`, after `dq16.patch`. With `FLASH_ATTN_FP16ACC_DKV=16` as well:

- dK and dV's fp16 fragments are reduced each tile into an fp16 scratch `[2, b, h, seqlen_k_rounded,
  d]`. Each block clears its own keys' rows before the query loop and reads them back in the epilogue;
  one thread owns each pair. No fp32 accumulators across the loop, no extra kernel.
- Prediction written in the bench header before the run (Claude): level or slower.

Kernel µs per call, same job and process as the table in section 2:

| shape | shipped | dq16 | dqkv16 | dqkv16 − dq16 |
|---|---|---|---|---|
| MOSS self, main | 5042.7 [5022.7–5067.9] | 4865.3 [4858.2–4871.0] | 5742.9 [5707.2–5805.4] | +878 µs (18%) |
| MOSS self, sum | 5318.0 | 5084.2 | 5940.9 | +857 µs |
| Anima self, main | 2672.0 | 2596.5 | 2979.9 [2942.1–3014.0] | +383 µs (15%) |
| Anima cross, main | 360.9 | 349.4 | 400.2 [399.8–410.6] | +51 µs (15%) |

- ncu: the dqkv16 column of the table in section 2. Against dq16: 82.5 M fewer warp instructions,
  three times the reductions, L2 throughput 38% → 81% of peak, `lg_throttle` 1.0% → 8.8%, tensor pipe
  active 77.1% → 69.8%, 246 registers a thread.
- Median error over stock, dQ / dK / dV: self 1.01 / 0.82 / 0.84, 1.07 / 0.89 / 0.90 and
  1.04 / 0.98 / 0.91 at σ 0.1, 0.5 and 0.9; cross 0.85 / 1.10 / 0.94, 0.82 / 1.02 / 1.01 and
  0.79 / 1.09 / 1.02. Worst single call over stock: self 1.29 / 1.17 / 1.07, cross 0.98 / 1.57 / 1.24.
  No non-finite gradient tensor.
- Range on the Anima capture, kernel units (dV times the kernel's P gain of 256): dK's largest final
  value 26,685 and largest sum over 64-query tiles of |tile's dK| 38,477, 1.7x under 65504; dV 11,801
  and 14,009, 4.7x under.

### Interpretation

Refuted on speed: dqkv16 executes 21% fewer instructions than the shipped kernel and runs 14% slower
than it, 18% slower than dq16. The reductions that were free at the shipped rate are not free at
three fragments a tile: `lg_throttle` goes from 1% to 9% and the L2 to 81% of peak, so the warps now
wait on the reduction path and the tensor pipe idles more than it did with the drain. The stall
appears between 31.85 M warp reductions a call (shipped, 0.94%) and 47.78 M (8.75%). Whether that is
the L2's total load or the 72 consecutive reductions each block sends to the same 32 KB of scratch
was not separated; dQ's reductions move to a new tile each time.

The error bar holds, but the range does not leave room: dK's partial sums come within 1.7x of fp16's
limit on this capture with no scale, so the arm would need one before any image set could be trusted
not to overflow.

Taken with section 2, the direction is the opposite of "accumulate in the L2": on this card the
backward gains from sending fewer reductions, and dq16 gains because it removes a drain and halves
the reductions at once. dK and dV stay in registers.

## Open

- dq16's remaining gates from hypothesis.md, step 4: the range of the final `dq_accum` on real MOSS
  steps, the MOSS LoRA-gradient ratio against the shipped 1.000–1.005x, and a training step's time
  through `flash_attn_f16in_func` under `torch.compile`.
- A scale for dq16 (section 2), which costs no instruction if folded into dS's constant.
- H1: the SASS of the two dropped drain builds was not read.
