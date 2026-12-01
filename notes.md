# Notes

Findings behind the current build, and what was tried and left out.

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
[`patches/dropped/precast.patch`](patches/dropped/precast.patch); it applies after `stable_abi.patch`.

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

## fp16 `dq_accum` (dq16; built, not in the build)

`patches/dq16.patch`, after the shipped patches; `FLASH_ATTN_FP16ACC_DQ=16` turns it on. dQ's fp16
fragment goes to an fp16 `dq_accum` by reduction, with no fp32 drain. Measured 2026-12-01: the MOSS
main backward kernel 172 and 177 µs faster in two builds, dQ's median error 1.01–1.05x stock FA2's
([`report_dq.md`](report_dq.md), section 2). On real steps the same day (section 4): the MOSS LoRA
gradient inside the gap of two shipped passes, a compiled step's backward 9.9 ms faster on MOSS and
5.8 ms on Anima. Its range does not hold on MOSS at scale 1: the partial sums of blocks 40 and 41
come within 3.8x of fp16's limit on t2i steps and 2.7x on i2i.

`patches/dq16_shift.patch`, after it: a second variant of the kernel with dS times 2^-4
(`FLASH_ATTN_FP16ACC_DQ_SHIFT=-4`), at the same speed. A scale under 1 costs Anima's dK from 2^-1
on and costs MOSS's late blocks nothing down to 2^-4 (section 5). The shift goes by model, from an
environment variable (the user's decision, 2026-12-01). Not in `build.sh`: the -2 variant MOSS
would take is not built and the gates have not been run on it (Open).

## A runtime scale on dS (dropped)

`patches/dropped/dq16_runtime_scale.patch`, after `dq16.patch`: dS times 2^n from a kernel
parameter, the instrument of the scale sweep. With the constant turned into a parameter dq16's gain
on the MOSS shape fell from 172 µs to 105; as a compile-time variant it is back at 163.
[`report_dq.md`](report_dq.md), sections 5 and 6.

## dK and dV by reduction (dqkv16; dropped)

`patches/dropped/dqkv16.patch`, after `dq16.patch`. dK and dV's fp16 fragments reduced into fp16
scratch each tile and read back by the block. 21% fewer instructions than the shipped kernel and 14%
slower than it on the MOSS shape, with `lg_throttle` at 8.8% and the L2 at 81% of peak; dK's partial
sums within 1.7x of fp16's limit on the Anima capture. [`report_dq.md`](report_dq.md), section 3.
