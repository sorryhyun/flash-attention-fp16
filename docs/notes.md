# Notes

Findings behind the current build, and what was tried and left out.

## Each change on its own

ms per call, RTX 5070 Ti, bf16; each row changes one thing against the build before it.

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
| `all` (QKᵀ in two fp16 accumulators) | step 969 ms, 30.6 ± 1.2 under it | step 393.2 → 376.6 ms |
| `all`, MOSS-Image's blocks 40 and 41 on `s_acc=0` | step 910 ms, against 939–947 on the default and 907–915 with `all` | |

The same Anima step on upstream FlashAttention 2.8.3, in its own process: 443.5 ms.

The `s_acc` row is the median step with the setting as each block's only compiled graph, beside
the medians of the other two over four and three runs. Settings alternated in one process compare only on one
graph: a block's second compiled graph ran its backward about 0.35 ms slower, and a first read of
the pinned settings (28.0 and 7.9 ms under the default for blocks 40–41 and 25–41) carried that.

A MOSS-Image 1024² render (int8 base, 50 steps, CFG 3) went from 10.6–10.9 s to 10.3 s with the PV
forward.

The README's speed table comes from `fa2_readme_speed.py` in the private research checkout
(2026-12-02): one wheel a process, the wheels alternated across jobs, stock upstream FlashAttention
2.8.3 on random bf16 input, ours this release with `all` through `flash_attn_f16in_func` on fp16
input. Anima's shapes: two jobs a wheel, medians within 0.005 ms. MOSS-Image's: three jobs of stock
and four of ours, the median job; the jobs of one wheel are within 0.22 ms at 4,600 tokens and 0.8 ms
at 8,192, but for one job of ours 1.3 ms up on the 8,192-token forward + backward.

The table's ours\* column is computed from two measured calls: the mean over a model's blocks with
the pinned ones at the time of a call on `s_acc=0` (two more jobs of ours with the switch at its
default, fp16 input: 1.149 / 4.013 ms forward / forward + backward on Anima's self shape, 2.120 /
7.449 at MOSS-Image's 4,600 tokens, 6.323 / 22.560 at 8,192). Anima's self-attention: 27 blocks on
`all` and block 25 pinned. MOSS-Image: 40 on `all`, blocks 40 and 41 pinned.

The same wheel and switch through `flash_attn_func` on bf16 input, its casts included (under 1024
keys the forward stays bf16):

| | stock | ours | |
|---|---|---|---|
| Anima self, 4,096 tokens, fwd | 1.607 | 1.068 | 1.50x |
| fwd+bwd | 5.421 | 3.800 | 1.43x |
| Anima cross, 512 keys, fwd | 0.219 | 0.197 | 1.11x |
| fwd+bwd | 0.816 | 0.750 | 1.09x |
| MOSS-Image t2i, 4,600 tokens, fwd | 2.846 | 1.971 | 1.44x |
| fwd+bwd | 9.918 | 6.834 | 1.45x |
| MOSS-Image i2i, 8,192 tokens, fwd | 8.644 | 5.598 | 1.54x |
| fwd+bwd | 30.361 | 20.488 | 1.48x |

MOSS-Image's shapes on the dq16 release with every switch at its default (2026-12-01; QKᵀ on fp32
accumulation, `flash_attn_func` on bf16 input with its casts):

| | stock | ours | |
|---|---|---|---|
| MOSS-Image t2i, 4,600 tokens, fwd | 2.925 | 2.404 | 1.22x |
| fwd+bwd | 10.173 | 7.903 | 1.29x |
| MOSS-Image i2i, 8,192 tokens, fwd | 8.850 | 6.913 | 1.28x |
| fwd+bwd | 31.168 | 23.570 | 1.32x |

`flash_attn_f16in_func` on fp16 input: 2.19 and 7.66 ms at 4,600 tokens, 6.51 and 23.15 ms at
8,192.

## The fp16acc backward under ncu

Under ncu with locked clocks the fp16acc backward kernel runs the tensor pipe 74% of the time against
91% for the stock bf16 kernel (5.81 against 8.23 ms). HMMA on the fp16-accumulate path is 2x, but the
per-tile drain of the fp16 partials into fp32 (`cvt` + `fadd`, 3.6 G each on this shape) raises FMA-pipe
instructions 5.5x and is not hidden with two warps per scheduler.

Draining dK and dV every second tile (fp16 partials kept across tiles) cut those instructions 20% and
still ran 5.5% slower, with or without the loop unrolled to make the drain a compile-time branch: the
partial kept across tiles chains each tile's first HMMA on the previous tile's last, and the tensor
pipe fell to 72%. Not shipped.

## precast.patch (dropped)

Released once, in `v2.8.3-sm120-hdim64-128-fp16acc-fwdpv-precast-cu132-torch2.12plus` (2026-11-04),
and removed from the build the same day. The patch is kept in
`patches/dropped/precast.patch`; it applies after `stable_abi.patch`.

### What it did

`fwd` returned its fp16 copies of Q, K and V (empty when the bf16 forward ran), `FlashAttnFunc` saved
them, and `bwd` took them with bf16 O and dO, so the backward skipped its three casts. `amax(abs(dO))`
became one kernel. Kernels unchanged; dK and dV bitwise the self-cast path.

Per call, MOSS self shape `[1, 4600, 24, 128]`, forward + backward: 7.95 → 7.73 ms.

### Why it was dropped

A MOSS-Image LoRA training step (anima_lora `configs/moss/lora.toml`: int8 base, fp32 stream,
torch.compile, `activation_memory_budget` 0.3), RTX 5070 Ti, forward and backward summed over steps
20–40, one run each:

| wheel | PV forward | forward | backward | total | peak |
|---|---|---|---|---|---|
| mjun0812 stock (two runs) | – | 7.27 / 7.24 s | 15.66 / 15.59 s | 22.92 / 22.83 s | 12.85 GB |
| fwdpv, per-torch | on | 6.87 | 14.52 | 21.38 | 12.85 |
| fwdpv, stable ABI | on | 6.87 | 14.55 | 21.42 | 12.85 |
| precast | on | 6.87 | 15.64 | 22.51 | 13.01 |
| precast | off | 7.12 | 14.44 | 21.56 | 12.85 |

With the PV forward on, precast's backward is back at stock (+55 ms a step) and the peak is 0.16 GB
higher. With it off, precast has nothing to hand over and matches the other builds. The stable ABI
costs nothing. Likely cause: the three extra fp16 tensors saved per attention call change what the
compiled graph keeps and what it recomputes under the activation budget. Not separated further.

## Drain assign for dP and dQ (dropped)

dP and dQ are added into fp32 fragments cleared just before, so the add can be an assign: 21% of the
drain's instructions per tile. Built 2026-11-10 with `f16in.patch`: gradients bitwise, the main
backward kernel 5106–5136 µs against 4861–4882 µs without it (MOSS self shape, two alternating
profiles of each build), +5.8%. SASS not read. As with draining every second tile, fewer drain
instructions did not mean less time on this kernel.

## fp16 `dq_accum` (dq16; in the build since 2026-12-01)

`patches/dq16.patch`: dQ's fp16 fragment goes to an fp16 `dq_accum` by reduction, with no fp32
drain; the default, `FLASH_ATTN_FP16ACC_DQ=32` takes the fp32 buffer. Measured 2026-12-01 as an
opt-in switch: the MOSS main backward kernel 172 and 177 µs faster in two builds, dQ's median error
1.01–1.05x stock FA2's ([`reports/dq16.md`](../reports/dq16.md), section 2). On real steps the same day
(section 4): the MOSS LoRA gradient inside the gap of two fp32-buffer passes, a compiled step's
backward 9.9 ms faster on MOSS and 5.8 ms on Anima. At shift 0 the partial sums of MOSS's blocks 40
and 41 come within 3.8x of fp16's limit on t2i steps and 2.7x on i2i.

`patches/dq16_shift.patch`: a second instantiation with dS times 2^-2
(`FLASH_ATTN_FP16ACC_DQ_SHIFT=-2`). A scale under 1 costs Anima's dK from 2^-1 on and costs MOSS's
late blocks nothing down to 2^-4, its early blocks nothing measured down to 2^-2 (section 5); the
2^-4 instantiation ran at shift 0's speed (section 6). The shift goes by model, from the environment
variable (the user's decision, 2026-12-01): anima_lora's MOSS trainer sets -2. The gates were not
run again on the -2 build: the user released it on section 5's sweep, which measured -2 as a
runtime scale.

## A runtime scale on dS (dropped)

`patches/dropped/dq16_runtime_scale.patch`, after `dq16.patch`: dS times 2^n from a kernel
parameter, the instrument of the scale sweep. With the constant turned into a parameter dq16's gain
on the MOSS shape fell from 172 µs to 105; as a compile-time variant it is back at 163.
[`reports/dq16.md`](../reports/dq16.md), sections 5 and 6.

## dK and dV by reduction (dqkv16; dropped)

`patches/dropped/dqkv16.patch`, after `dq16.patch`. dK and dV's fp16 fragments reduced into fp16
scratch each tile and read back by the block. 21% fewer instructions than the shipped kernel and 14%
slower than it on the MOSS shape, with `lg_throttle` at 8.8% and the L2 at 81% of peak; dK's partial
sums within 1.7x of fp16's limit on the Anima capture. [`reports/dq16.md`](../reports/dq16.md), section 3.

## What `flash_attn_f16in_func`'s forward op returns

The op `flash_attn::_flash_attn_forward_f16in` returns only O, the logsumexp and the RNG state.
torch's activation-budget partitioner prices a node at the sum of its outputs, and an op that also
returned its fp16 copies was recomputed in every block's backward. On the self shape O, dQ, dK and
dV are bitwise equal to the bf16-input path; the backward drops its three casts and `abs` + `amax`
on dO (one kernel, 44 µs). At 512 keys the call takes the PV forward, and O's distance from fp32
goes from 2.18e-3 to 1.69e-3.

## Stable ABI

The stable-ABI wheel costs nothing measurable on a MOSS-Image training step (the precast table
above: fwdpv per-torch 21.38 s against stable ABI 21.42 s over steps 20–40).
