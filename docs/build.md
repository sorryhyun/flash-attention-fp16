# Building and changing the wheel

## Release build

```bash
./build.sh /path/to/.venv/bin/python   # torch ≥ 2.12, nvcc on PATH, CUDA_HOME set, ninja
python smoke.py <folder the wheel was unpacked to>
```

`ARCH=120` (the default) builds for RTX 50-series cards, `ARCH=80` the sm_80 code that RTX 30 and
40-series cards (sm_86, sm_89) run. `OUT=<folder>` copies the wheel there.

`build.sh` downloads the FlashAttention 2.8.3 sdist and applies, in order:

| patch | |
|---|---|
| `sm120.patch` | `is_sm8x` also true on cc 12 in `run_mha_fwd_hdim128`, for the 128×32 tile sm86 / 89 use; `-std=c++20` for torch's headers |
| `fp16acc.patch` | the fp16-accumulate backward |
| `hdim64.patch` | head dim 64 alongside 128 |
| `fwd_fp16acc.patch` | the PV fp16-accumulate forward |
| `stable_abi.patch` | torch's stable ABI (`TORCH_TARGET_VERSION` 2.12), ops under `torch.ops.flash_attn_2` |
| `f16in.patch` | fp16 Q, K, V with a bf16 `out` in `fwd` and with bf16 O / dO in `bwd`; the one-kernel dO max; `flash_attn_f16in_func` |
| `hdim96.patch` | head dim 96 (PaddleOCR-VL's tower at 72), stock kernels |
| `hdim256.patch` | head dim 256 (OvisOCR3's LM full-attention layers), stock kernels: forward 64×64 and the sm86 / 89 backward (99 KB smem, no dropout) |
| `dq16.patch` | the fp16 `dq_accum` |
| `dq16_shift.patch` | dq16's second instantiation with dS times 2^-2 |
| `qk_halves.patch` | under `FLASH_ATTN_FP16ACC_FWD=all`, S = QKᵀ in two fp16 accumulators, one per half of the head dim, summed in fp32, forward and backward; `all` takes dq16 at both shifts |
| `s_acc.patch` | `flash_attn_f16in_func(..., s_acc=)`: S's accumulation per call, a trailing `int s_acc=-1` on the `fwd` and `bwd` schemas |
| `dotile.patch` | dO divided by its max over each 64-row block of queries, taken inside the pre-kernel, in place of one max per (batch, head) from a kernel of its own; the default on the fp16 `dq_accum`, `FLASH_ATTN_FP16ACC_DOTILE=0` for the scale per head |
| `loads_early.patch` | on the kernels with the dO scale per 64 rows, the next m block's LSE, dP sum and dO scale loaded right after the barrier before sdO is reused, ahead of dQ, in place of after dQ's reductions |
| `hdim64_fwd.patch` | the fp16 forward at head dim 64 behind `FLASH_ATTN_FP16ACC_FWD64=1`, on the 128×64 tile: PV in fp16, and S in one fp16 accumulator over the 64 head dims under `all` / `s_acc=1` (`FLASH_ATTN_FP16ACC_FWD64_S=halves`: two of 32); `flash_attn_f16in_takes` at head dim 64 on calls without a gradient. Forward only |
| `f16out.patch` | `flash_attn_f16in_func(..., out_dtype=torch.float16)`: O written in fp16 by a second instantiation of the fp16 forward kernels, at head dims 64 and 128; a trailing `bool fp16_out=False` on the `fwd` schema |
| `o16bwd.patch` | `bwd` takes an fp16 `out` beside a bf16 `dout` on fp16 Q, K, V, and the pre-kernel reads that O in fp16 for dO·O; `BACKWARD_TAKES_FP16_OUT` in `flash_attn_interface` says so to a caller with its own autograd Function |
| `windows.patch` | on Windows only: see below |

The wheel's local version is `sm<ARCH>.<yymmdd>` (`VERSION` is the date, `LOCAL_VERSION` the whole
string), and the release tag is that date.

Each `cicc` takes up to 6 GB: `MAX_JOBS=6` on a 64 GB box.

## The four wheels on GitHub's runners

`.github/workflows/wheels.yml` builds {Linux, Windows} × {sm80, sm120} with `build.sh`, one job a
wheel, and keeps each as an artifact of the run. It is started by hand:

```bash
gh workflow run wheels.yml               # -f os=linux or -f os=windows for two of them
gh run download <run id> -D wheels
```

- `ci/get_cuda.py` fetches the few parts of the CUDA toolkit the build uses (0.1 GB) from NVIDIA's
  redistributable archives. The Linux wheel is built on Ubuntu 22.04, whose glibc is the oldest it
  loads on.
- The runners have no GPU. A job ends with `ci/check_wheel.py`: the wheel loads and its ops have
  this build's arguments. `smoke.py` runs on a card, on the downloaded wheel, before
  `gh release create`.
- The compiler cache is saved after every run, so a run after a failed one compiles only what it
  lacks.

## Windows

On Windows `build.sh` runs in Git Bash and adds `patches/windows.patch` (host C++20, `_USE_MATH_DEFINES`, `/Zc:preprocessor`
for CUDA 13.2's CCCL, an exported `PyInit`, and NVIDIA/cutlass#3198 in `cute/stride.hpp`, without which
MSVC stops with `C3545` from CUDA 13.4 on) and sets `DISTUTILS_USE_SDK=1` and `VSLANG=1033`; it needs MSVC 2022's environment (`vcvars64`).
Build from a console: torch decodes `cl`'s version banner with the OEM code
page, which fails on localized output or with no console attached.

## Working on a patch

A persistent tree whose first commit is the shipped build, so the new patch is its diff:

```bash
HERE=$PWD; W=/path/to/work; PY=/path/to/.venv/bin/python
tar -xzf flash_attn-2.8.3.tar.gz -C $W && cd $W/flash_attn-2.8.3     # the sdist build.sh downloads
for p in sm120 fp16acc hdim64 fwd_fp16acc stable_abi f16in hdim96 hdim256 dq16 dq16_shift \
    qk_halves s_acc dotile loads_early hdim64_fwd f16out o16bwd; do
  patch -p1 -s < $HERE/patches/$p.patch; done
git init -q . && git add -A && git commit -qm "shipped patches"
# edit csrc/flash_attn/, then:
FLASH_ATTN_CUDA_ARCHS=120 FLASH_ATTENTION_FORCE_BUILD=TRUE BUILD_TARGET=cuda MAX_JOBS=6 \
  FLASH_ATTN_TORCH_TARGET=2.12 FLASH_ATTN_LOCAL_VERSION=sm120.dev $PY setup.py bdist_wheel
unzip -q dist/*.whl -d ../unpacked        # first on sys.path in the bench; the venv keeps its wheel
git diff > $HERE/patches/<name>.patch
```

- A change to a kernel header rebuilds every translation unit: 9 to 14 minutes at `MAX_JOBS=6` with
  head dims 64 and 128 only (leave `hdim96` and `hdim256` out of the loop for development).
- A new path goes behind an environment variable read on each call, as one more traits
  instantiation (`FLASH_ATTN_FP16ACC_DQ_SHIFT` in `dq16_shift.patch`). A scale passed as a kernel
  parameter instead cost dq16 a third of its gain. The shipped path and the new one then run in one
  process on one build, with the arms alternated.
- To see what an intrinsic compiles to, build a ten-line `.cu` with `nvcc -arch=sm_120 -c` and read
  `cuobjdump -sass` on the object; on the whole extension it takes minutes. CUDA 13.2's
  `atomicAdd(__half2 *)` is `ATOM` and a CAS spin on sm_120, and a PTX `red.global.add.noftz.f16x2` is
  the `REDG` an fp32 `atomicAdd` gets.

Dropped patches are in `patches/dropped/`, each with its section in [`notes.md`](notes.md).
