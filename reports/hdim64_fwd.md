# The fp16 forward at head dim 64 (2026-12-21)

What `patches/hdim64_fwd.patch` adds in the `261221` release, measured on an RTX 5070 Ti on the
shapes of DeFormer-M's De-Mix attention (12 heads of 64, QK-RMSNorm, bf16 inference through
`F.scaled_dot_product_attention`). Scripts and raw numbers are in the private research checkout.

## Facts

### What changed

- `FLASH_ATTN_FP16ACC_FWD64=1` opens the fp16 forward at head dim 64: fp16 Q, K and V, PV
  accumulated in fp16, bf16 O. `FLASH_ATTN_FP16ACC_FWD` and `s_acc` pick S's accumulation as at
  head dim 128, and bf16 input under 1024 keys keeps the bf16 forward.
- Under `all` / `s_acc=1`, S = QKᵀ goes into one fp16 accumulator over the 64 head dims.
  `FLASH_ATTN_FP16ACC_FWD64_S=halves` takes two accumulators of 32 head dims, summed in fp32.
- The tile is 128×64 with 4 warps. The stock kernel at head dim 64 uses 128×128.
- There is no fp16 backward at head dim 64. `flash_attn_f16in_takes` accepts head dim 64 only on a
  call that needs no gradient, and `flash_attn_f16in_func` sends the others to `flash_attn_func`.
- With the variable unset, head dim 64 runs the stock kernels as before. Every other kernel's
  source is `261212`'s.
- The `261221` wheel is built with the CUDA 13.5 toolkit; `261212` was built with 13.2.

### The kernel, on the release wheel

DeFormer-M's web UI splits a 4 s segment's attention into chunks of two shapes: the time
attention `[47, 2088, 12, 64]` and the frequency attention `[44, 2232, 12, 64]`. Random bf16
input, non-causal. ms per call, median over 5 rounds of 20 calls with the arm order turned each
round; the lowest and highest round in parentheses where given.

| arm | time shape | | freq shape | |
|---|---|---|---|---|
| SDPA (torch 2.16) | 6.699 (6.665 – 6.700) | | 7.087 (7.029 – 7.096) | |
| stock FA2 kernel, bf16 | 6.699 | 1.00x | 7.082 | 1.00x |
| PV in fp16, S in fp32 (`s_acc=0`) | 5.082 | 1.32x | 5.340 | 1.33x |
| S in one fp16 accumulator (`s_acc=1`) | 4.266 (4.236 – 4.324) | 1.57x | 4.504 (4.493 – 4.529) | 1.57x |
| S in two fp16 accumulators of 32 | 4.523 | 1.48x | 4.754 | 1.49x |
| `s_acc=1` on bf16 input, the three casts inside the call | 5.530 | 1.21x | 5.723 | 1.24x |

- The same `s_acc=1` kernel called through `flash_attn_f16in_func` read 4.075 and 4.286 ms, 4.5%
  and 4.8% under the row above. On the development build the two read 1.4% apart on one shape and
  1.2% the other way on the other.
- O's relative L2 distance from an fp32 pass, ×10⁻³, on the first 4 batch rows of the time shape
  (the freq shape reads the same to two digits):

| input | largest \|q·k\| | stock | PV only | one accumulator | two of 32 |
|---|---|---|---|---|---|
| random normal q, k, v | 51 | 2.25 | 1.70 | 1.83 | 1.76 |
| q, k RMS-normed over the head dim, gain 1.34 each | 74 | 2.04 | 1.70 | 2.25 | 1.93 |

### Tiles, on the development build

`s_acc=1` with one accumulator, ms per call on the two shapes, and registers per thread over a
tile's six kernel variants:

| tile | time shape | freq shape | registers |
|---|---|---|---|
| 128×128 | 4.750 | 4.674 | 255, with 72 – 88 bytes of stack |
| 128×64 | 4.298 | 4.537 | 178 – 238 |
| 128×32 | 4.733 | 4.995 | 167 – 173 |
| 64×64 | 4.378 | 4.610 | 105 – 128 |

### DeFormer-M's web UI, on the release wheel

The server's setting (slots decoded 4 at a time, attention rows in 4 chunks, `torch.compile` per
chunk step), three 4 s segments cut from one 181 s track, the arms alternated in one process over
5 rounds. The fp16 arms run all 26 attention modules through `flash_attn_f16in_func(q, k, v,
s_acc=1)` with Q, K and V in `[B, L, H, D]`.

| arm | seconds per segment | against SDPA |
|---|---|---|
| SDPA | 2.226 (2.221 – 2.352) | |
| one accumulator | 2.003 (2.000 – 2.060) | 10.0% shorter |
| two of 32 | 2.042 (2.024 – 2.135) | 8.3% shorter |

The 12 separated stems against an fp32 pass of the model (autocast off), relative L2 over all
stems and the three segments:

| arm | distance from fp32 | per stem, against SDPA's distance |
|---|---|---|
| SDPA, bf16 | 6.29e-3 | |
| one accumulator | 6.24e-3 | 0.95 – 1.09x |
| two of 32 | 6.20e-3 | 0.95 – 1.04x |

- Two more runs of the three arms, SDPA / one accumulator / two of 32, seconds per segment: 2.217 /
  2.000 / 2.024 on the development build (1 round) and 2.226 / 2.009 / 2.024 on the wheel installed
  in the web UI's venv (3 rounds).
- The one-accumulator arm is 6.81e-3 from the SDPA arm.
- Three stems (drums, bass, vocals) hold 93% of the track's energy. Two stems hold under 0.01%
  and read 0.66 from fp32 in every arm.
- On the checkpoint, the QK-norm gains bound |q·k| by 226 (64 times the largest q gain times the
  largest k gain of a module, 1.92 and 1.84 in the last block's time attention). With a head's
  dims equally loaded the same gains give at most 115.

### The head-dim-128 paths against `261212`

`flash_attn_f16in_func` under `FLASH_ATTN_FP16ACC_FWD=all`, random input, ms per call, in separate
processes in the order `261212`, `261221`, `261212`, `261221`. "Repeat" is how far `261212`'s two
runs are apart.

| shape | | `261212` | `261221` | change | repeat |
|---|---|---|---|---|---|
| Anima self, 4,096 × 16 | fwd | 0.931 | 0.920 | −1.2% | 0.0% |
| | fwd+bwd | 3.549 | 3.490 | −1.7% | 0.7% |
| Anima cross, 512 keys | fwd | 0.120 | 0.118 | −1.7% | 0.0% |
| | fwd+bwd | 0.570 | 0.563 | −1.2% | 0.4% |
| MOSS-Image, 4,600 × 24 | fwd | 1.775 | 1.753 | −1.2% | 1.0% |
| | fwd+bwd | 6.620 | 6.558 | −0.9% | 0.4% |

A release's cell is the mean of its two runs. The wheel's `smoke.py` passes.

## Interpretation

- **The gain.** At head dim 64 the fp16 forward is 1.57x SDPA with S in fp16 and 1.32x with only
  PV in fp16. At head dim 128 the same change gives 1.6 – 1.7x: a head of 64 runs twice as many
  exps per MMA FLOP, and the softmax takes a larger share.
- **The casts decide whether it pays.** Three casts of bf16 Q, K and V inside the call take back
  more than half of the gain (1.21x). A caller gets the full gain when Q and K come out of their
  producer in fp16, as a compiled norm + RoPE kernel does.
- **One accumulator.** On DeFormer-M the stems under one accumulator are as far from fp32 as
  SDPA's own bf16 stems are, and one accumulator is 0.7 – 1.9% of a segment faster than two over
  the three runs. On
  synthetic RMS-normed inputs one accumulator reads 1.10x the stock error and two read 0.95x, so
  a model with larger logits than DeFormer-M's has the `halves` switch.
- **The tile.** 128×128 spills registers once the fp16 accumulators are added, and 128×32 has
  half the columns per softmax pass. 128×64 reads fastest on both shapes.
- **What a caller sees.** A DeFormer-M segment is 10% shorter. SDPA's kernel was 31% of a
  segment's GPU time there, and 1.57x on that share predicts 11%.
- **The bar on kernel times.** Two arms that run the same kernel read up to 4.8% apart in this
  bench, so differences between fp16 arms under 5% are not read from it. The one-or-two
  accumulators choice rests on the segment time.
- **The rebuild.** The head-dim-128 paths read 0.9 – 1.7% faster than `261212`'s, above the
  repeat on all rows but one. No source of theirs changed, so this is the toolkit.
