# QKᵀ in two fp16 accumulators, and S's mode per call (2026-12-02)

What `patches/qk_halves.patch` and `patches/s_acc.patch` add, measured on an RTX 5070 Ti: kernel
time, error and a compiled training step on Anima and MOSS-Image. Scripts and raw numbers are in
the private research checkout. The last two sections are a later read of the same day: every block
of Anima, and MOSS-Image with its last blocks on fp32 accumulation. The Anima capture of the first
part holds blocks 0, 9, 18 and 27, and block 25, which it leaves out, reads 2.2–7.4x stock on dK
under `all`.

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

## By block, on the released wheel: Facts

Error is the relative L2 distance from fp32 SDPA through `flash_attn_f16in_func`; `pinned` is
`all` with `s_acc=0` on the named blocks.

### Anima, every block

The calls of three int8 turbo distillation iterations on the 28-block base, blocks not compiled: 9
forwards (teacher, student and fake, σ 0.34–1.0), 252 self calls of 4,187–4,200 tokens and 252
cross calls on 512 keys, 140 of each with gradients. Over stock's, median [max], O / dQ / dK / dV:

| kind | default | `all` | block 25's self-attention pinned |
|---|---|---|---|
| self | 0.99 [1.00] / 0.99 [1.41] / 0.87 [1.30] / 0.79 [0.99] | 1.03 [1.72] / 1.02 [1.58] / 1.01 [7.44] / 1.01 [2.73] | 1.02 [1.50] / 1.02 [1.58] / 1.01 [1.58] / 1.00 [1.47] |
| cross | 0.94 [1.01] / 0.85 [1.91] / 0.91 [1.55] / 0.89 [1.00] | 1.00 [1.26] / 0.86 [5.29] / 0.94 [4.27] / 0.91 [1.13] | as `all` |

- Block 25's self-attention under `all`: dK at 2.2–7.4x stock on each of the nine forwards, O at
  1.1–1.7x, dV at 1.2–2.7x; on the default 0.93–1.00x on dK. The largest raw |q·k| is 2,451 there
  and 351 or less in the other 27 blocks.
- The next blocks up by median: block 6 at 1.22x on dK and 1.36x on dV, block 23 at 1.37x on O and
  1.23x on dK. The other blocks' medians are within 0.81–1.23x on every output.
- One cross call with gradients reads over 1.5x stock (5.29x on dQ, 4.27x on dK), in block 13 of
  the student's forward at σ 1.0; the default reads 1.91x and 1.55x on it.
- Absolute, ×10⁻³, median, dQ / dK / dV / O. Self: stock 3.41 / 2.38 / 2.17 / 1.68, `all` 3.46 /
  2.45 / 2.08 / 1.73, pinned 3.46 / 2.38 / 2.06 / 1.73, default 3.30 / 1.95 / 1.69 / 1.66. Cross:
  stock 2.08 / 1.97 / 1.91 / 1.79, `all` 1.77 / 1.78 / 1.71 / 1.77, default 1.73 / 1.74 / 1.68 /
  1.68. The worst self call's dK: stock 4.5, `all` 14.3, pinned 5.5.

### MOSS-Image, the last blocks pinned

The 62 self calls of the first part (4,256–4,513 tokens), shift −2. Absolute, ×10⁻³, median
[worst call], and the per-call ratio over stock's on dK, median [max]:

| | dQ | dK | dV | O | dK over stock |
|---|---|---|---|---|---|
| stock | 5.14 [37.2] | 2.84 [6.1] | 2.19 [2.7] | 1.70 [1.7] | |
| default | 4.75 [51.8] | 2.50 [10.8] | 1.69 [1.7] | 1.67 [1.7] | 0.88 [2.06] |
| `all` | 5.27 [53.1] | 3.95 [30.3] | 2.80 [3.7] | 1.92 [5.1] | 1.39 [6.73] |
| blocks 40 and 41 pinned | 5.27 [51.8] | 3.93 [10.8] | 2.72 [3.7] | 1.89 [2.2] | 1.36 [2.06] |
| blocks 25–41 pinned | 4.97 [51.8] | 3.24 [10.8] | 2.17 [3.7] | 1.68 [1.9] | 1.11 [2.06] |

The capture holds six calls each of blocks 0, 14, 28 and 41 and one of every other block.

The same calls with the fp32 `dq_accum` (`FLASH_ATTN_FP16ACC_DQ=32`): dQ reads 4.63 [51.8] on the
default, 5.12 [53.0] under `all` and 5.12 [51.8] with blocks 40 and 41 pinned, against 4.75, 5.27
and 5.27 above; dK, dV and O are the same to within 0.01.

A compiled LoRA step, 320 timed steps, the four settings alternated step by step in the order
default, 40–41, 25–41, `all`, `all`, 25–41, 40–41, default; each setting's coefficient in a fit of
the step time on the token count, its square and the settings, ms ± standard error:

| against the default (median step 947 ms) | step | backward |
|---|---|---|
| `all` | −31.7 ± 3.5 | −19.8 ± 1.4 |
| blocks 40 and 41 pinned | −28.0 ± 3.5 | −17.2 ± 1.4 |
| blocks 25–41 pinned | −7.9 ± 3.5 | −6.1 ± 1.4 |

The pattern's second half against its first, in the same fit: −1.8 ± 2.5 on the step. Non-finite
losses: 0.

In that run a pinned block ran on a graph compiled at the second step, beside its first step's.
Read again with the order of the graphs turned (the setting carried by the model, `s_acc` per
block):

- blocks 40 and 41 pinned as each block's first graph, against the default on second graphs:
  40.6 ± 1.1 ms shorter;
- `all` against the default on one graph: 28.8 ± 0.9;
- blocks 40 and 41 pinned on second graphs in all 42 blocks, against `all` on first graphs: the
  backward 14.7 ± 0.7 ms longer, the forward level.

Median steps on first graphs: the default 939–947 ms over four runs, `all` 907–915 over three, blocks
40 and 41 pinned 910. A compiled call with `s_acc=1` under the default variable gives the O, dK and dV
of the variable on `all` and its time (5.88 against 5.87 ms forward + backward; the default 6.50).

### Calls of MOSS-Image's shapes

`all` on fp16 input against upstream FlashAttention 2.8.3 on bf16 input, ms per call, random
input, 24 heads of 128: 2.846 → 1.760 forward and 9.918 → 6.589 forward + backward at 4,600
tokens, 8.644 → 5.212 and 30.361 → 20.089 at 8,192.
A call on `s_acc=0`, fp16 input: 2.120 and 7.449 at 4,600 tokens, 6.323 and 22.560 at 8,192; on
Anima's self shape (16 heads, 4,096 tokens) 1.149 and 4.013, against 0.949 and 3.636 under `all`.

## By block, on the released wheel: Interpretation

- On Anima one call of 56 a forward carries the cost of fp16-accumulate QKᵀ. With block 25's
  self-attention on fp32 accumulation the self calls are at stock's error by median and 1.58x on
  the worst call, the level of the worst call in the first part's capture (1.37x).
- On MOSS-Image the two pins trade differently. Blocks 40 and 41 hold the calls at 4 to 7x and
  pinning them keeps nearly all of `all`'s step gain, but the median call stays at `all`'s error,
  1.4x stock on dK. Pinning from block 25 brings the medians to stock's on dQ, dV and O and to
  1.1x on dK; by the kernel times it gives back about 12 ms of the 29.
- The first table of pinned steps understates them: its pinned blocks ran on second graphs, which
  are slower in the backward by about 0.35 ms a block. Why a second graph is slower was not looked
  into. Settings alternated in one process are comparable on one graph only.
- The default stays the setting with the lowest error on both models; `all` buys time with the
  margin the default has under stock.
