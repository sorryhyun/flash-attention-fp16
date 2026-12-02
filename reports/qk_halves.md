# QKᵀ in two fp16 accumulators, and S's mode per call (2026-12-02)

What `patches/qk_halves.patch` and `patches/s_acc.patch` add, measured on an RTX 5070 Ti: kernel
time, error and a compiled training step on Anima and MOSS-Image. Scripts and raw numbers are in
the private research checkout.

## Facts

### What changed

- Under `FLASH_ATTN_FP16ACC_FWD=all`, S = float(Q[:, :64]·K[:, :64]) + float(Q[:, 64:]·K[:, 64:]):
  the K loop of the QKᵀ GEMM puts its first 4 of 8 HMMA steps into one fp16 accumulator and its last
  4 into a second, both from zero, and the two are widened and summed in fp32. Before this release
  `all` used one fp16 accumulator over the 128 head dims. The forward's S and the backward's S take
  it alike.
- `all` now runs the fp16 `dq_accum` at both shifts, and on fp16 input the backward reads S's mode
  by the rule the forward uses.
- `flash_attn_f16in_func(q, k, v, s_acc=...)`: S's accumulation for that call, forward and backward,
  over the environment's: `0` fp32, `1` fp16, `None` unset. A trailing `int s_acc=-1` on the `fwd`
  and `bwd` schemas.
- The default is unchanged: S on fp32 accumulation.

### Kernel time

µs per call, the forward kernel and the three backward kernels summed, torch profiler, median of 5
alternating profiles of 20 calls, bf16 input, arms switched by environment in one process (a
development build with head dims 64 and 128; the main backward kernel's spread is 21 µs).

| shape | stock | default | one accumulator | two |
|---|---|---|---|---|
| Anima self `[1, 4131, 16, 128]` | 5408 | 3856 | 3354 | 3310 |
| MOSS-Image self `[1, 4256, 24, 128]` | 8522 | 6055 | 5261 | 5213 |

The released wheel against upstream FlashAttention 2.8.3 on Anima's shapes: the README's Speed
tables.

### Error

Against fp32 SDPA, relative L2, per-call ratio over stock FA2's, median [max], captured calls of
real LoRA steps. Non-finite values: 0 in every arm.

Anima, the released wheel through `flash_attn_f16in_func`, 24 self and 24 cross calls:

| | O | dQ | dK | dV |
|---|---|---|---|---|
| self, default | 0.99 [1.00] | 1.04 [1.29] | 0.87 [1.06] | 0.76 [0.86] |
| self, `all` | 1.03 [1.14] | 1.07 [1.34] | 1.01 [1.37] | 1.00 [1.26] |
| cross (512 keys), default | 0.96 [1.01] | 0.80 [0.99] | 0.89 [1.01] | 0.83 [1.00] |
| cross, `all` | 1.03 [1.14] | 0.83 [0.98] | 0.91 [1.01] | 0.85 [1.00] |

One accumulator on the self calls read 1.10 [1.44] / 1.11 [1.32] / 1.24 [1.94] / 1.32 [1.85].

MOSS-Image, 62 self calls, `all` by block, median:

| blocks | calls | O | dQ | dK | dV |
|---|---|---|---|---|---|
| 0 | 6 | 1.00 | 0.97 | 0.95 | 0.87 |
| 1–24 | 29 | 1.10 | 1.01 | 1.18 | 1.16 |
| 25–39 | 20 | 1.26 | 1.06 | 1.57 | 1.44 |
| 40 | 1 | 1.40 | 1.38 | 6.73 | 1.60 |
| 41 | 6 | 4.01 | 1.43 | 3.99 | 3.13 |

Raw q·k before the 1/√128 scale, attention-weighted mean of |q·k|: 44 in block 0, 152 in block 14,
226 in block 28, 535 in block 40, 3734 in block 41, where 4 head dims carry 86% of it. Anima's is
about 60.

### `s_acc`

On a block 0 and a block 41 call of MOSS-Image and a self and a cross call of Anima, O under
`s_acc` with the environment set to the other value is bit-equal to O under the environment value
it stands for; the MOSS-Image calls were also run through a `torch.compile` graph. dK and dV are
equal; dQ differs by up to 2.5e-3 (relative L2), which is what two backward passes of one setting
differ by.

### Compiled LoRA steps

- Anima (int8 base, 160 timed steps, the switch alternated step by step in one process): default
  393.2 ms, `all` 376.6 ms, paired difference −15.2 ms [quartiles −21.9, −6.4]; the default's two
  positions in the pattern differ by 5.9 ms. Upstream FlashAttention 2.8.3 in its own process:
  443.5 ms.
- MOSS-Image (320 timed steps, a fit on the step's token count): `all` on every block is 30.6 ± 1.2
  ms under the default's 969 ms.

### Key centering on MOSS-Image

Softmax ignores a constant added to a row of S, so a tensor taken off every key leaves O and the
gradients alone and can shrink q·k.

- The key mean taken off, with `all` on blocks 0–40 and `s_acc=0` on block 41: dK and dV at 1.16x
  and 1.10x stock by median over the 62 calls (block 40: 1.70x, 1.12x).
- Computed in the caller's compiled graph, the mean over the keys costs a MOSS-Image step 27 ms; a
  mean over every 7th key costs 12 ms; a tensor that enters the graph as an input and is subtracted
  costs 0.1 ± 1.0 ms.
- The mean of another image's keys in the same block, at another σ, gives the own mean's error on
  blocks 14 and 28 (6 calls each). The two means differ by 37 to 57% in relative L2.

### What did not measure it

A MOSS-Image LoRA's gradient against an fp32 pass (the probe that admitted dq16): a fixed tensor
taken off the keys, which changes only K's fp16 rounding, moved the error of the early blocks'
gradients by 0.07x to 3.3x per image, as far as `all` did (0.14x to 3.7x).

## Interpretation

- Two accumulators remove the cost of fp16-accumulate QKᵀ where the logits are of ordinary size:
  each rounds a partial sum of about half the size. On Anima `all` is at stock's error and takes
  16 ms off a 393 ms step, 67 ms under upstream.
- The split costs no time against one accumulator that the bench shows.
- MOSS-Image's last blocks are a different input: the error follows the size of q·k, which a
  power-of-two scale cannot change, since fp16's rounding is relative. `s_acc` leaves those blocks
  on fp32 accumulation; which blocks is the caller's setting.
- Centering the keys brings blocks 0–40 to within 1.2x stock (1.7x on block 40's dK) but has to be
  a constant the caller holds: computed per call it gives back `all`'s gain. That a constant from
  another image works as well says the shared key component belongs to the block.
- The gradient probe ranks a change that leaves the forward alone. For S's mode the meters are
  the error on captured calls and a training comparison.
