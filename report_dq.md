# fp16 `dq_accum` (dq16), and dK and dV by reduction too (dqkv16) (2026-12-01)

Measurements that follow [hypothesis.md](hypothesis.md) on an RTX 5070 Ti: ncu on the shipped
backward (its step 2), a build with an fp16 `dq_accum` (H2, its step 4), the same build with dK and
dV accumulated in the L2 as well, and then dq16's three gates on real training steps with a sweep
of a scale on dS (sections 4 to 6). dq16 passed its speed and error bars on the calls measured,
its LoRA-gradient gate and its step-time gate on MOSS and on Anima. Its range gate did not pass
on MOSS at scale 1. dqkv16 ran slower than both and is dropped.

**dq16 is not in `build.sh` and not released: MOSS's last two blocks need dS scaled down for
range and a scale under 1 costs Anima's dK, so the shift goes by model from an environment
variable (the user's decision, 2026-12-01); the -2 variant MOSS would take is not built, and the
gates have not been run on it.**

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

## 4. dq16's gates on real steps

Scripts (private, in the research checkout's `finished/int8_train/src/`): `moss_dq_capture.py`,
`grad_error_moss.py` (mode `bf16_dq16`), `moss_step_ab.py`, `anima_step_ab.py`,
`fa2_dq16_bench.py --capture`. Raw numbers beside them, not tracked (private, local):
`moss_dq_range.json`, `moss_dq_range_i2i.json`, `moss_grad_error_dq16.json`, `moss_step_dq16.json`
(run 1: `moss_step_dq16_run1.json`), `anima_step_dq16.json`, `fa2_dq16_moss.json`. Build:
`fa2_build_dq16/unpacked`, the first build of section 2. Bars were written in each script's header
before its run.

### Facts

Range of `dq_accum` on MOSS, rebuilt in fp32 in kernel units from the calls of real LoRA steps
(eager, block checkpointing, int8 base with an fp32 stream; every 5th self-attention call of the
first forward, all 24 heads, 64-key tiles). t2i: `configs/moss/lora.toml` of anima_lora on a
30-image set, 40 steps, 386 calls, job `20261201-155619-802a2d`. i2i: a recipe with isolated
reference tokens (`ref_isolate`), 30 steps, 504 calls of which half have 8,150–8,240 keys, job
`20261201-161600-023d13`. In brackets, how far under 65504:

| largest over the calls | t2i | i2i |
|---|---|---|
| final `dq_accum` | 1349 (48.6x) | 2055 (31.9x) |
| sum over 64-key tiles of \|tile's dQ\| (no partial sum exceeds it) | 17,169 (3.8x) | 23,977 (2.7x) |
| one tile's dQ | 5402 (12x) | 12,021 (5.4x) |

- Bar: the bound at least 7.2x under the limit, the margin the shipped backward runs MOSS's dP with
  (the research checkout's `fa2_fp16acc.md`, private). Not passed at scale 1.
- By block, t2i: the bound is at most 797 in blocks 0–34, 1240 in block 38, 1352 in block 39,
  17,169 in block 40 (median 6712 over 9 calls) and 11,480 in block 41 (median 4289 over 14). i2i:
  at most 743 in blocks 0–34 and 2056 in blocks 35–39; the five largest calls are all block 40,
  18,418–23,977.
- Share of final values under 2^-14, t2i: 3.0% at scale 1 (median per call 3.4% in blocks 0–6,
  0.09% in blocks 35–41), and 7.6%, 12.4%, 19.6% at scales 2^-2, 2^-3, 2^-4.
- The 2026-11-02 record of 1069 for one tile's dQ came from 128-key tiles, every 6th head and 91
  calls.

Errors on real MOSS calls: 62 self-attention calls captured in the t2i run above (all 42 blocks of
one step at σ 0.75; blocks 0, 14, 28 and 41 of five more steps at σ 0.73, 0.59, 0.59, 0.19, 0.17),
against fp32 SDPA, job `20261201-160542-1f8475`:

| σ band (calls) | shipped, dQ / dK / dV x stock | dq16 |
|---|---|---|
| above 2/3 (46) | 0.98 / 0.89 / 0.77 | 1.00 / 0.89 / 0.77 |
| 1/3 to 2/3 (8) | 0.94 / 0.89 / 0.81 | 0.96 / 0.89 / 0.81 |
| under 1/3 (8) | 0.97 / 0.90 / 0.74 | 1.00 / 0.90 / 0.74 |

- dq16's dQ error over the shipped path's, per call: median 1.026, largest 1.115 (block 19). dK and
  dV are the shipped path's on every call. No non-finite gradient tensor; the set holds a block-40
  call whose bound is 10,794.
- Kernel µs on a captured call, `[1, 4256, 24, 128]`: main 4254.2 [4233.1–4267.6] →
  4118.8 [4085.9–4132.2], the three kernels 4507.4 → 4297.3.
- The shipped path on block 41, all six captured calls: dQ 1.30–1.45x stock and dK 1.39–2.06x; 37–43%
  of that block's final dQ values are under 2^-14. Over the other 41 blocks of the full step the
  shipped dK is 0.74–1.20x stock.

LoRA gradient on MOSS: `grad_error_moss.py --modes bf16,bf16_rep,bf16_dq16`, the six images, seed
and σ of the 2026-11-02 run that admitted the fp16acc backward, 252 block linears, one process with
the switch set around the dq16 pass, job `20261201-155438-a6adb2`. Distance from the fp32 gradient
as a multiple of the shipped path's, median over the linears:

| σ | dq16 | the shipped path run again |
|---|---|---|
| 0.1 | 0.9989 | 0.9998 |
| 0.5 | 0.9917 | 0.9848 |
| 0.9 | 1.0011 | 1.0020 |

- Bar: 1.005x, the step the shipped backward was admitted with against stock. Per image and depth
  group (108 values): dq16 0.976–1.013, the repeat 0.977–1.032.
- The shipped path's own distance from fp32 over the image-to-image noise reads 0.754, 2.254 and
  0.761 at σ 0.1, 0.5 and 0.9; on 2026-11-02, same images, it read 0.688, 0.913 and 0.717.

Step time, the switch alternated step by step in one compiled process (shipped, dq16, dq16,
shipped), backward ms:

| | shipped | dq16 | read |
|---|---|---|---|
| MOSS, `configs/moss/lora.toml`, run 1, 120 steps (job `20261201-155619-8843ed`) | 653.8 | 645.1 | −8.7; the shipped arm's own position gap 9.9 |
| MOSS, run 2, 280 steps, joint tokens recorded (job `20261201-160857-92517e`) | 654.1 | 645.4 | fit on 1, L, L², arm: −9.89 ± 0.51 |
| Anima, `--int8 full --method lora --preset default`, 160 steps (job `20261201-155330-5a74d6`) | 242.8 | 237.0 | −5.8; position gap −0.5 |

- Medians of each arm; L is the step's joint token count (3110–4540 on MOSS). Run 1 was recorded
  as level by its bar and run 2's fit was written into the script before it ran. The same fit on
  the rest of the step (update, data, forward): +0.08 ± 0.42 ms.
- Anima at one token count: −5.5 ms (4104 tokens, 29 steps), −5.7 (4081, 15), −5.9 (4158, 13). The
  whole step 400.4 → 394.0 ms, where the shipped arm's position gap is +4.4 ms.
- No non-finite loss in either. Peak 13.18 GB on MOSS, 13.62 GB on Anima.

### Interpretation

Two gates pass. The LoRA gradient does not see dq16: its ratio sits inside the gap between two
passes of the shipped path at every σ. The kernel gain reaches a compiled step on both models at
the size the kernels forecast (10–11 ms on MOSS, 4.5–5 ms on Anima), about 1.0% of a MOSS step
and 1.5% of an Anima step, which is where precast lost its gain.

The range gate does not pass on MOSS. Nothing overflowed, and the bound assumes every tile of one
sign arrives first, but 3.8x on 40 steps of one set and 2.7x with reference keys is too little for
a default, and an overflow here is a NaN gradient. The large sums are a property of the last two
blocks, not of MOSS as a whole: blocks 0–39 keep 48x on the t2i run and 32x on i2i.

The same probe says the shipped backward has less room than its record. Its dQ tile fragment is
fp16 too, and one tile reaches 12,021 in block 40 of the i2i run, 5.4x under the limit, where the
record said 61x. Block 41 is also where the shipped path's dQ and dK error leave the band the
other blocks hold. Neither comes from dq16.

## 5. A scale on dS

### Facts

`patches/dropped/dq16_runtime_scale.patch`, after `dq16.patch`, built with head dims 64 and 128
only (`fa2_build_dq16s/unpacked_rt`, local). On the dq16 path dS is multiplied by 2^n
(`FLASH_ATTN_FP16ACC_DQ_SHIFT=n`, a kernel parameter), which scales `dq_accum`, dQ's tile fragment
and dK's tile fragment; `convert_dQ` and the epilogue divide it back. Arms n = −4, −3, −2, −1, 0, 2
on the Anima capture (48 calls, job `20261201-162526-46a0ac`) and on the 62 MOSS calls (job
`20261201-162526-a0da2e`); raw numbers `fa2_dq16s_anima.json` and `fa2_dq16s_moss.json` (private,
local). Error over the shipped path's, median [largest] of the block's calls:

| | 0 | −1 | −2 | −3 | −4 | +2 |
|---|---|---|---|---|---|---|
| Anima self dQ, block 0 | 1.21 [1.26] | 1.19 [1.33] | 1.20 [1.29] | 1.20 [1.27] | 1.21 [1.32] | 1.19 [1.27] |
| Anima self dK, block 0 | 1.00 [1.00] | 1.02 [1.06] | 1.11 [1.25] | 1.37 [1.81] | 2.04 [3.12] | 0.99 [1.00] |
| Anima cross dK, block 9 | 1.00 [1.00] | 1.19 [1.45] | 1.71 [2.57] | 3.08 [4.38] | 4.94 [6.45] | 0.97 [0.99] |
| Anima cross dK, block 0 | 1.00 [1.00] | 1.01 [1.03] | 1.07 [1.24] | 1.28 [1.97] | 2.09 [3.35] | 1.00 [1.00] |
| MOSS dQ, blocks 0–6 | 1.02 [1.06] | 1.02 [1.05] | 1.02 [1.08] | 1.03 [1.21] | 1.11 [1.66] | 1.02 [1.05] |
| MOSS dK, blocks 0–6 | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.02] | 1.01 [1.06] | 1.03 [1.20] | 1.00 [1.00] |
| MOSS dQ, blocks 21–41 | 1.00–1.04 | 1.00–1.04 | 1.00–1.04 | 1.00–1.04 | 1.00–1.05 | 1.00–1.04 |
| MOSS dK, blocks 21–41 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

- Bar: no block's median above the same block's at shift 0 by more than 1.16x, the step dq16
  itself takes over the shipped path on Anima's block 0. On Anima −1 misses it by 0.03 (cross dK,
  block 9) and −2 and below miss it; on MOSS every shift holds it.
- Anima's other blocks (self 9, 18, 27 and cross 18, 27) keep dK at 1.00–1.02 down to −3.
- Anima's dK medians over stock stay under 1 down to −2 (at −2: self 0.86 / 0.83 / 0.89 and cross
  0.92 / 0.84 / 0.95 at σ 0.1 / 0.5 / 0.9); the largest single call's dK reads 1.06, 1.22, 1.79,
  3.72 and 6.02x stock at 0, −1, −2, −3 and −4.
- No non-finite gradient tensor on either capture at any shift.
- On this build dq16 at shift 0 runs the MOSS random shape's main kernel at 4932.4 µs against the
  shipped path's 5037.6 (−105 µs), Anima's self shape at 2642.0 against 2673.9 (−32 µs). The
  first two builds read −172 / −177 and −76.

### Interpretation

One static scale does not serve both models, and the reason is dK, not dQ. A scale on dS reaches
dK's fp16 tile fragment, and Anima's early blocks hold dS values small enough that a few bits
taken there show in dK from −1 on. dQ does not care in either direction: block 0's 1.2x over the
shipped path is unchanged from −3 to +2, so it is the rounding of 72 fp16 additions and not the
subnormal share that section 2 pointed at, and a scale above 1 buys nothing. Anima keeps scale 1,
where its sums are 213x under the limit.

MOSS is the other way round. Its late blocks, where the range is short, lose nothing down to −4,
and its early blocks lose nothing measurable down to −2. So the shift can be set per model (MOSS
at −2 everywhere: bound 15x under the limit on the t2i run, 10.9x on i2i) or per block (blocks 40
and 41 at −4: 61x and 44x, and one tile 87x).

The lost time on this build is the instrument's: the only change on the dq16 path is that dS's
constant became a kernel parameter. Section 6 puts the shift back into the type.

## 6. The shift as a kernel variant

### Facts

`patches/dq16_shift.patch`, after `dq16.patch` (it applies to the full tree as well; built here
with head dims 64 and 128, `fa2_build_dq16s/unpacked`, local). `Flash_bwd_fp16acc_kernel_traits`
takes a `dQShift`; shift 0 is `dq16.patch`'s kernel unchanged and −4 is a second instantiation,
chosen by `FLASH_ATTN_FP16ACC_DQ_SHIFT=-4` on each call. Jobs `20261201-163636-cd6c6b` (Anima
capture, MOSS random shape) and `20261201-163636-e4d6e3` (MOSS calls); raw numbers
`fa2_dq16shift_anima.json` and `fa2_dq16shift_moss.json` (private, local). Main kernel µs, median
[min–max] of 5 alternating profiles, and the three kernels summed:

| shape | shipped | dq16, shift 0 | dq16, shift −4 |
|---|---|---|---|
| MOSS random | 5010.8 [4980.3–5043.6], 5286.6 | 4847.7 [4842.3–4880.8], 5055.1 | 4844.7 [4806.2–4879.1], 5042.4 |
| MOSS captured call | 4244.0 [4237.9–4247.9], 4493.7 | 4102.8 [4101.0–4114.0], 4293.1 | 4104.1 [4076.4–4125.3], 4282.5 |
| Anima self | 2667.4 [2663.5–2670.0], 2823.1 | 2591.5 [2578.0–2607.3], 2690.6 | 2593.0 [2582.9–2605.7], 2692.3 |
| Anima cross | 360.0 [349.5–371.6], 490.0 | 347.2 [336.0–349.2], 432.9 | 349.1 [347.6–360.5], 435.1 |

- Errors at shift 0 and −4 read as section 5's at the same shifts (MOSS blocks 40 and 41 at −4:
  dQ 1.02 and 1.00x the shipped path's, dK 1.00). No non-finite gradient tensor.

### Interpretation

With the shift in the type the gain is back at the first builds' size (163 µs on the MOSS random
shape against 172 and 177), and the −4 variant runs level with shift 0. A wheel can therefore hold
both variants at the cost of one more instantiation, and neither model needs its own build. Which
variants it holds follows from how the caller chooses (Open).

## Open

- How a caller picks its shift: by model, from an environment variable the trainer sets (the
  user's decision, 2026-12-01), with no change to the op. The values proposed from sections 4 and
  5 (Claude): Anima 0, MOSS −2 on every block. The other route, by block from an argument the
  forward records for its backward (MOSS's blocks 40 and 41 at −4), was not taken.
- For that: a −2 variant beside shift 0 in `dq16_shift.patch` (−2 was measured on the
  runtime-scale build only; the variant built is −4), the gates of section 4 again on that build
  (range with the shift applied, LoRA gradient, step time), then `dq16.patch` and
  `dq16_shift.patch` into `build.sh` and the variable set by anima_lora's MOSS trainer.
- The shipped backward on MOSS's last two blocks, apart from dq16: one tile's dQ 5.4x under fp16's
  limit on the i2i run, and block 41's dQ and dK at 1.3–2.1x stock. dK's and dP's tile values were
  not re-read with every head.
- The shipped path's distance from the fp32 LoRA gradient at σ 0.5 reads 2.25x the image noise
  where the 2026-11-02 run read 0.91x on the same images. Not looked into; the forward has changed
  since (PV in fp16, `f16in`).
- Not measured: Anima's range on training steps (the 48-call capture only) and on the 40-block
  checkpoint; MOSS's range on a trained LoRA or above 4,600 image tokens.
- H1: the SASS of the two dropped drain builds was not read, nor that of the runtime-scale build.
