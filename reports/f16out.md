# O in fp16 (2026-12-22)

What `patches/f16out.patch` adds, measured on an RTX 5070 Ti on the kernel and on DeFormer-M's web
UI, whose body runs in fp16. The numbers are from a development build: the `261221` release's
objects with `flash_api.o` and the two fp16 forward units rebuilt (CUDA 13.5). Scripts and raw
numbers are in the private research checkout.

## Facts

### What changed

- `flash_attn_f16in_func(..., out_dtype=torch.float16)` has the fp16 forward write O in fp16. `None`
  and `torch.bfloat16` give bf16 O from the same kernels as before.
- The kernel holds O in fp32 up to its last step and rounds it once, to the dtype asked for. The
  fp16 O is a second instantiation of each fp16 forward kernel, at head dims 64 and 128. Each pair
  uses the same number of registers.
- The op `flash_attn_2.fwd` has a trailing `bool fp16_out=False`. fp16 Q, K, V with an fp16 `out` and
  without the flag run the stock fp16 forward, as before.
- The backward kernel reads O and dO in bf16, so after fp16 O they are cast there. On random input
  the gradient is 0.0008 (relative L2) from the one after bf16 O.

### The kernel

Random fp16 input, `s_acc=1`, the two O dtypes alternated over 6 rounds. ms per call, and O's
relative L2 distance from fp32 SDPA (first 4 batch rows).

| shape | bf16 O | | fp16 O | |
|---|---|---|---|---|
| 47 × 2,088, 12 heads of 64 | 4.509 | 1.83e-3 | 4.478 | 0.80e-3 |
| 44 × 2,232, 12 heads of 64 | 4.725 | 1.83e-3 | 4.713 | 0.80e-3 |
| 4,096, 16 heads of 128 | 0.962 | 1.77e-3 | 0.964 | 0.66e-3 |

### DeFormer-M's web UI

A compiled 4 s segment with the int8 linears, the two O dtypes alternated in one model over 6
rounds: 1552 ms (1549 – 1553) with bf16 O, 1514 ms (1508 – 1516) with fp16 O. Silence, full-scale
noise, a square wave, DC and a sine at 4x full scale give finite stems.

The 12 stems' SNR against an fp32 pass, dB, two songs, four 4 s segments each, one pass an arm:

| arm | song 1 | song 2 |
|---|---|---|
| SDPA, no int8 | 62.01 | 62.37 |
| bf16 O, no int8 | 60.31 | 60.82 |
| fp16 O, no int8 | 61.12 | 61.76 |
| bf16 O, int8 | 50.76 | 52.67 |
| fp16 O, int8 | 50.86 | 51.83 |

The int8 arms again on eight segments a song, the input scaled by 1, 1 + 1e-6 and 1 − 1e-6:

| arm | song 1 | mean | song 2 | mean |
|---|---|---|---|---|
| bf16 O | 50.42, 50.98, 50.64 | 50.68 | 48.84, 50.96, 49.61 | 49.80 |
| fp16 O | 50.83, 50.13, 50.98 | 50.65 | 49.08, 50.08, 49.66 | 49.61 |

The gate set before the runs asked for fp16 O at or above bf16 O on both songs with and without
int8. Song 2 with int8 was 0.84 dB under it in the first table, so the gate was not passed; the
second table was added after that.

### The sm_80 code

- The fp16 kernels compile for sm_80 unchanged. Their shared memory a block is 80 KB (backward), 48
  and 32 KB (forward, head dims 128 and 64); sm_86 and sm_89 give a block up to 100 KB.
- `smoke.py` passes with the three fp16 units built as compute_80 PTX and compiled by the driver for
  this sm_120 card. No sm_80 binary has run on an RTX 30 or 40-series card.

## Interpretation

- fp16 O takes out most of O's error: what bf16 rounding adds is larger than what fp16
  accumulation does.
- With the int8 linears the two O dtypes are level on the stems. A 1e-6 change of the input moves
  a song's SNR by up to 2.1 dB, more than any gap between them, so the first table's 0.84 dB is
  within the spread.
- Without int8, fp16 O reads 0.8 and 0.9 dB higher on the two songs, about half of the gap to
  SDPA. The spread of these arms was not measured.
- The segment is 2.4% shorter while the kernel's time is level. The likely source is the bf16 to
  fp16 cast of O ahead of the next linear, which no longer runs; it was not profiled.
- A bf16 model gains nothing from fp16 O, and in training dO would arrive in fp16, whose range is
  short for small gradients. The default stays bf16.
