# Limits

The README's error figures hold for the shapes and value ranges of MOSS-Image and Anima, both with
QK-norm. Other models can fall outside them.

- **Head dims.** A head dim from 33 to 128 or 193 to 256 runs on the next built size (FA2 pads it);
  any other raises, as does dropout. Head dims 64, 96 and 256 run the stock kernels.
- **Range.** Q, K and V are cast to fp16 with no check. An element past ±65504 gives a non-finite O,
  dQ and dK. MOSS-Image peaks at |V| 304 and |Q|, |K| 77.
- **dS underflow.** dS is stored in fp16 with no gain. When dP is small (small V, or a head whose dO
  rows are far below its largest one) and attention is spread over many keys, dS falls into fp16's
  subnormals and dQ, dK lose precision. dV keeps it, since P carries a gain of 256. The stock fp16
  kernel does the same on fp16 input; the stock bf16 kernel does not.
- **dQ accumulator range.** dq16 sums dQ across key tiles in fp16. On MOSS-Image LoRA steps at
  shift 0 the bound on those partial sums reaches 17,169 (t2i) and 23,977 (i2i with reference keys)
  in blocks 40 and 41, 2.7x under 65504; blocks 0–39 stay 32x under. Shift -2 lowers the bound 4x.
  Anima's sums stay 213x under on its capture. A shift under 0 costs Anima's dK in its early blocks
  ([`reports/dq16.md`](../reports/dq16.md), section 5).
- **QKᵀ's size under `all`.** Each fp16 accumulator rounds a partial sum of q·k over 64 head dims,
  so the error follows the raw logit. On Anima's 28-block base the largest |q·k| of a block's
  self-attention is about 350 or less and `all` reads stock's error, except in block 25: 2,451
  there, and dK at 2.2–7.4x stock. On MOSS-Image the attention-weighted |q·k| grows from 44 in
  block 0 to 535 in block 40 and 3734 in block 41, and `all` reads 6.7x and 4.0x stock on dK there
  (1.4–1.9x in blocks 25–39). `s_acc=0` on such a block keeps it on fp32 accumulation
  ([`reports/qk_halves.md`](../reports/qk_halves.md)).
- **dO scale per (batch, head).** dO is divided by its max over each (batch, head). One outlier row
  pushes the others toward underflow. A per-row scale cannot be undone in dK and dV, which sum over
  rows.
- **PV forward threshold.** Under 1024 keys the casts cost more than the kernel saves on an RTX
  5070 Ti; the threshold is that card's.

`grid.py` measures the installed wheel against fp32 (H 4, head dim 128), as multiples of stock
bf16's error:

| | dQ | dK | dV |
|---|---|---|---|
| L 1024–8192, any attention spread, V scale 1, plain dO | 0.75–0.80x | 0.75–0.81x | 0.71–0.73x |
| L 4096, uniform attention, V scale 0.01 | 6.7x | 6.7x | 0.72x |
| L 8192, uniform attention, V scale 1, one dO row ×1000 | 7.2x | 6.9x | 0.74x |
| L 8192, uniform attention, V scale 0.01, one dO row ×1000 | 38x | 48x | 0.74x |

The last row is a relative error of about 0.1. Against the stock fp16 kernel on fp16-cast inputs
with fp32 accumulation, the fp16acc gradients are 4.4–5.5x further from fp32: fp16 storage of P and
dS gains more over bf16 than fp16 accumulation loses.
