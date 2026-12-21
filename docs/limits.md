# Limits

The README's error figures hold for the shapes and value ranges of MOSS-Image and Anima, both with
QK-norm. Other models can fall outside them.

- **Head dims.** A head dim from 33 to 128 or 193 to 256 runs on the next built size (FA2 pads it);
  any other raises, as does dropout. Head dims 64, 96 and 256 run the stock kernels; head dim 64
  exactly takes the fp16 forward under `FLASH_ATTN_FP16ACC_FWD64=1`.
- **The fp16 forward at head dim 64.** Forward only: a backward at head dim 64 is the stock one,
  with S on fp32 accumulation whatever the forward's was, on Q, K, V and O of one dtype. Under
  `all` / `s_acc=1` S is one fp16 accumulator over the 64 head dims, so its error follows the raw
  logit as at head dim 128; it was read on DeFormer-M, whose QK-norm gains bound |q·k| by 226
  ([`reports/hdim64_fwd.md`](../reports/hdim64_fwd.md)).
- **Range.** Q, K and V are cast to fp16 with no check. An element past ±65504 gives a non-finite O,
  dQ and dK. MOSS-Image peaks at |V| 304 and |Q|, |K| 77.
- **dS underflow.** dS is stored in fp16 with no gain. When dP is small (small V, or query rows
  whose dO is far below the largest of their 64-row block) and attention is spread over many keys,
  dS falls into fp16's subnormals and dQ, dK lose precision. dV keeps it, since P carries a gain of 256. The stock fp16
  kernel does the same on fp16 input; the stock bf16 kernel does not.
- **dQ accumulator range.** dq16 sums dQ across key tiles in fp16. On MOSS-Image LoRA steps at
  shift 0 the bound on those partial sums reaches 17,169 (t2i) and 23,977 (i2i with reference keys)
  in blocks 40 and 41, 2.7x under 65504; blocks 0–39 stay 32x under. Shift -2 lowers the bound 4x.
  Anima's sums stay 213x under on its capture. A shift under 0 costs Anima's dK in its early blocks
  ([`reports/dq16.md`](../reports/dq16.md), section 5). These bounds were taken under one dO scale
  per (batch, head) and are not recomputed for the scale per 64 rows, which leaves more rows near
  full scale: the largest |dq_accum| itself on the t2i capture went from 1,244 to 1,793 at shift 0
  (block 40), and from 288 to 319 on Anima's ([`reports/dotile.md`](../reports/dotile.md)).
- **QKᵀ's size under `all`.** Each fp16 accumulator rounds a partial sum of q·k over 64 head dims,
  so the error follows the raw logit. On Anima's 28-block base the largest |q·k| of a block's
  self-attention is about 350 or less and `all` reads stock's error, except in block 25: 2,451
  there, and dK at 2.2–7.4x stock. On MOSS-Image the attention-weighted |q·k| grows from 44 in
  block 0 to 535 in block 40 and 3734 in block 41, and `all` reads 6.7x and 4.0x stock on dK there
  (1.4–1.9x in blocks 25–39). `s_acc=0` on such a block keeps it on fp32 accumulation
  ([`reports/qk_halves.md`](../reports/qk_halves.md)).
- **dO scale per 64 query rows.** dO is divided by its max over each block of 64 query rows of a
  (batch, head). An outlier row pushes the other rows of its block toward underflow, and outliers
  scattered through every block do it to all rows. A scale per row cannot be undone in dK and dV:
  a block's fp16 fragment sums over its rows. `FLASH_ATTN_FP16ACC_DOTILE=0` and the fp32
  `dq_accum` take one max per (batch, head), where one outlier row reaches the whole head
  ([`reports/dotile.md`](../reports/dotile.md)).
- **PV forward threshold.** Under 1024 keys the casts cost more than the kernel saves on an RTX
  5070 Ti; the threshold is that card's.

`grid.py` measures the installed wheel against fp32 (H 4, head dim 128), as multiples of stock
bf16's error:

| | dQ | dK | dV |
|---|---|---|---|
| L 1024–8192, any attention spread, V scale 1, plain dO | 0.80–1.04x | 0.75–0.80x | 0.71–0.73x |
| L 4096, uniform attention, V scale 0.01 | 5.5x | 5.5x | 0.72x |
| L 8192, uniform attention, V scale 0.01 | 10.8x | 10.8x | 0.72x |
| L 8192, uniform attention, V scale 1, one dO row ×1000 | 1.29x | 0.96x | 0.74x |
| L 8192, uniform attention, V scale 0.01, one dO row ×1000 | 8.7x | 29x | 0.74x |

The `261205` wheel. dQ in the first row grows with L under the fp16 `dq_accum`: 0.80–0.83x at L
1024, 0.91–0.92x at 4096, 1.02–1.04x at 8192. The last row's dK is a relative error of about 0.07.
The release before it, with one dO scale a head, read 7.2x / 6.9x and 38x / 48x on the two rows
with the large dO row.
Against the stock fp16 kernel on fp16-cast inputs with fp32 accumulation, the fp16acc gradients
are 4.4–6.8x further from fp32 on plain dO at V scale 1: fp16 storage of P and dS gains more over
bf16 than fp16 accumulation loses.
