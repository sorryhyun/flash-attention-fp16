# Hypotheses: an fp16 dQ reduction, and why the drain-assign build ran slower (2026-12-01)

Started from PyTorch's blog post on low-precision FlashAttention-4. This file covers what the post did,
what this kernel measured, and what to try on it. Steps 2 and 4 ran on 2026-12-01, step 3 on the Anima
capture and then on MOSS training steps, and H3 was added and run the same day: [report_dq.md](report_dq.md), summarised under
Outcome below. Step 1 (H1) has not been run. The sections before Outcome stand as written before the
runs.

## The source

"Low-precision FlashAttention-4: end-to-end block-scaled attention for Blackwell" (pytorch.org,
updated 2026-09-23), Meta's Ads team. Code: `facebookresearch/ads_model_kernel_library`, `lp_fa4/`.

- FA4 forward and backward with MXFP8 operands (E4M3 values, E8M0 scales, 32-element blocks), on
  `tcgen05.mma.block_scale` and TMEM. Measured on GB300 and B200. sm_120 is not mentioned.
- Q, K and V are quantized in the epilogue of the kernel that produced them. P is quantized in the
  softmax warp, reusing the row max. The backward uses square [32, 32] blocks for Q, K, dO and dS, so a
  transposed operand has the same E4M3 payload.
- dQ: the cross-tile reduction is in fp16 with a static scale of 2^9, not fp32. The post's justification
  is that "dQ values remain consistently small in our production workloads".
- Backward on LLM shapes: 1.82 PF/s with fp32 dQ and 1.98 PF/s with fp16 dQ, against cuDNN bf16 at
  1.50. On their internal shapes the figures are 1.42 and 1.58 PF/s.
- SQNR against bf16, fp32 dQ → fp16 dQ: forward output 18.84 → 18.84 dB, seed_embs grad
  27.68 → 25.65, query_norm.weight grad 28.02 → 26.02, query_proj.weight grad 27.69 → 25.66,
  key_proj.weight grad 25.15 → 25.15. The model-level claim is "neutral NE" (a recommender metric).

## This kernel, measured

The facts below are for the MOSS self-attention shape `[1, 4600, 24, 128]` on an RTX 5070 Ti.

- Kernel: `flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Flash_bwd_fp16acc_kernel_traits<128, 64, 64, 8, ...>>`.
  The grid is 72 × 1 × 24 with 256 threads. Each block takes one 64-key column, loops over 72 query
  blocks, and atomically adds its dQ tile into the fp32 `dq_accum` with one scalar `atomicAdd` per
  element (`flash_bwd_kernel.h:724`).
- dQ is built in three stages. In (1), the HMMA within one tile accumulates in fp16
  (`F16F16F16F16`). In (2), `add_fp16_accum` drains that fp16 fragment into an fp32 fragment
  (`cvt` + `fadd`). In (3), the fp32 fragment is added into `dq_accum` by atomics. The blog's fp16 dQ
  changes stage (3).
- Stage (3) issues 72 × 72 × 24 × 64 × 128 = 1.02 G fp32 atomic adds per call, 4.1 GB of payload.
  `dq_accum` holds 4608 × 24 × 128 × 4 B = 54 MiB. The card's L2 is 48 MiB.
- ncu, 2026-11-02 build, locked clocks: kernel 5.81 ms (stock bf16 8.23). Tensor pipe active 74%
  (stock 91%). FMA-pipe instructions 318 M (stock 58 M). Thread-level `hadd` (the half → float `cvt`)
  3.57 G, `fadd` 4.08 G. 226 registers a thread, one block per SM.
- Stall reasons in that profile: math-pipe throttle 36.7%, wait 24.0%, barrier 11.6%, selected 9.5%,
  MIO throttle 7.1%, long scoreboard 3.8%, short scoreboard 2.8%, not selected 2.6%. `lg_throttle` and
  the L2 atomic metrics were not collected.
- Two builds that cut drain instructions both ran slower; both are in `notes.md`. The first drained dK
  and dV only every second tile: 5.5% slower. The second assigned dP and dQ instead of adding them
  (21% of the drain's instructions): 5106–5136 µs against 4861–4882 µs, +5.8%. Its SASS was not read
  and its patch was not kept.
- Range, MOSS, 24 real training steps, 91 sampled calls, in the kernel's units: the largest per-tile
  dQ is 1069, 61x under fp16's 65504. The range of the final sum in `dq_accum` was not measured.

## Interpretation

### H1: the drain-assign build lost to register allocation and scheduling, not to its instructions

The assign still writes into an fp32 fragment, so it keeps every `cvt` and removes only that fragment's
`fadd`. The FMA pipe is 8% busy, so removing work from it was never going to show up in time. In the
second-tile build, the time came from the order of the HMMAs: tensor-pipe active fell to 72%. The
assign build also turns the `clear()` of `acc_dp` and `acc_dq` into dead code, so their live ranges
change at 226 or more registers out of 255. A different register assignment can change how ptxas
interleaves HMMA with the drain. If that is the cause, any change to the drain on this kernel needs
its SASS checked, and the instruction count alone predicts nothing.

### H2: an fp16 `dq_accum` removes the dQ drain and halves the atomics

If stage (3) is fp16, the fp16 HMMA fragment from stage (1) goes straight to `atomicAdd(__half2)`.
That drops dQ's `cvt` + `fadd` (stage 2), halves the number of atomic instructions and their payload
(2.0 GB), and puts `dq_accum` at 27 MiB, under the L2. Unlike the drain-assign build, this changes
memory traffic, which the earlier builds did not touch. Whether that traffic costs any time is
unknown: `lg_throttle` was not collected.

On precision, the dQ result leaves the kernel as bf16 (8-bit mantissa). A sum of 72 fp16 (11-bit)
terms has a random-walk error of about √72 × 2^-11 ≈ 0.4%, comparable to bf16's own rounding. The
blog's −2 dB on the dQ-path gradients (about 1.26x the error) is the same order. The existing gate for
this kernel allows 2x stock FA2.

On range, 2^9 is the blog's scale and does not transfer: 1069 × 512 is above 65504. Because fp16's
relative precision does not depend on the scale, the scale here only moves values between the overflow
limit and the subnormal range. It should be chosen from the measured maximum of the final sum, and
scale 1 may be enough.

### H3: dK and dV can accumulate in the L2 too (added 2026-12-01, after dq16 passed its bars)

A fragment that goes to global memory by reduction costs 16 issue slots a warp and tile where its
drain costs 64. Sending dK and dV the way of dQ would remove the rest of the drain except dP's, about
96 more instructions a warp and tile, and their 64 fp32 accumulator registers a thread. Each block owns
its keys' rows, so it can clear them, reduce into them and read them back itself, with no extra kernel.

Against it: this adds reductions where dq16 removed them (three fragments a tile, where the shipped
kernel has one), and dq16's ncu showed the global-load stall falling with the L2's load. dK and dV's
sums over all queries also have no bound by construction: dV's 16384 holds for one 64-query tile.

## What to try, in order

1. SASS diff, no GPU (tests H1). Rebuild the drain-assign variant, which takes about 9 minutes. Compare
   `cuobjdump -sass` and `--resource-usage` against the shipped build: registers, spills, and what sits
   between consecutive HMMAs in the query loop. If H1 holds, the same check applies to H2's build before
   it is timed.
2. ncu on the shipped build: `smsp__warp_issue_stalled_lg_throttle`, the L2 atomic and reduction
   request counts, and L2 hit rate on `dq_accum`. If atomics show no stall and no L2 pressure, H2 can
   only win the dQ drain, which the drain-assign build says is not worth much. Stop there in that case.
3. Range probe of the final `dq_accum` (max |·| and the share below 2^-14) on the MOSS and Anima
   captures, in kernel units (dO divided by its max per head, before `scale_softmax`). This sets the
   scale.
4. Build H2: fp16 `dq_accum`, `atomicAdd(__half2)` on adjacent fragment pairs, and a `convert_dQ` that
   reads half and removes the scale. Gate: dQ, dK and dV each within 2x stock FA2's distance from fp32
   (median per σ, the gate the fp16acc backward passed), the MOSS LoRA gradient ratio not worse than the
   shipped 1.000–1.005x, no NaN on the range-probe calls, and a backward kernel faster than the shipped
   one by more than its spread between alternating profiles (21 µs).

## Not taken from the post

- MXFP8 operands. `tcgen05` and TMEM do not exist on sm_120. In this card's GEMM microbench, fp8 with
  fp32 accumulation ran 1.9x bf16, because GeForce halves the fp32-accumulate rate. An int8 QKᵀ forward
  already put dQ, dK and dV at 2.5–3.4x on gradients. The post's forward SQNR of 18.84 dB is about 11%
  relative error.
- A constant scale on P. This kernel already stores P × 256.
- Quantizing in the producer's epilogue. `f16in.patch` already moves the casts into the traced
  forward, where they fuse into RoPE.
- Square blocks for transposed operands. They matter only for a low-precision backward operand, which
  this kernel does not have.

## Outcome (2026-12-01)

Numbers, jobs and raw files: [report_dq.md](report_dq.md). All on an RTX 5070 Ti.

- Step 2, ncu on the shipped build: `lg_throttle` 0.94% on the MOSS shape and 0.86% on Anima's, L2
  throughput 62% of peak, each sector of `dq_accum` missing once.
- Step 3, on the Anima capture: the final `dq_accum` reaches 288 in kernel units and its partial
  sums at most 307, 213x under 65504, with no scale. 44.5% of the final values are below 2^-14.
- Step 4, H2 (`patches/dq16.patch`, `FLASH_ATTN_FP16ACC_DQ=16`): the MOSS main kernel ran 172 and
  177 µs faster than the shipped path in two builds (3.4% and 3.5%), the three backward kernels summed
  234–262 µs faster. dQ's median error is 1.01–1.05x stock FA2's (shipped: 0.92–0.97x), dK and dV
  unchanged, no non-finite gradient. Recorded as passed on the calls measured.
- Step 4's remaining gates, on real steps (report_dq.md, section 4): the MOSS LoRA-gradient ratio
  0.992–1.001x the shipped path's (two shipped passes: 0.985–1.002x), recorded as passed; a compiled
  step's backward 9.89 ± 0.51 ms faster on MOSS and 5.8 ms on Anima, recorded as passed.
- Step 3 on MOSS: the final `dq_accum` reaches 1349 on t2i steps and 2055 on i2i, its partial-sum
  bound 17,169 and 23,977 (3.8x and 2.7x under 65504), all of it in blocks 40 and 41. Recorded as
  not passed at scale 1. A scale under 1 on dS costs Anima's dK and costs MOSS's late blocks
  nothing (section 5); a 2^-4 variant of the kernel runs at dq16's speed (section 6).
- H3 (`patches/dropped/dqkv16.patch`): the MOSS main kernel ran 878 µs slower than dq16 (18%) and
  700 µs slower than the shipped path, with 21% fewer instructions than shipped, `lg_throttle` at
  8.8% and the L2 at 81% of peak. dK's partial sums came within 1.7x of fp16's limit on the Anima
  capture. Recorded as not passed; dropped.
- H1: not run. dq16's kernel uses 232 registers a thread against 226, and dqkv16's 246.

Reading (Claude): H2 holds, and by both of its mechanisms: the instruction count fell by what the
drain and the halved reductions predict, and the global-load stall fell from 3.8% to 1.1% with the
L2's load, which the reading of step 2 alone had ruled out. H3 fails for the reason given against it.
On this card the backward gains from fewer reductions, not from moving accumulation into the L2.
