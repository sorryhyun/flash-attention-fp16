#!/usr/bin/env bash
# Usage: [ARCH=80] [OUT=<folder>] [WORK=<empty folder>] build.sh <python with torch 2.12 or later>
# (nvcc on PATH, CUDA_HOME set, ninja installed; on Windows from Git Bash with MSVC's environment)
# ARCH=120: RTX 50-series. ARCH=80: the sm_80 code that sm_86 / sm_89 cards run, RTX 30 / 40-series.
# Each cicc takes up to 6 GB, so keep MAX_JOBS at 6 on a 64 GB box.
set -euo pipefail
PY=${1:?python}
ARCH=${ARCH:-120}
VERSION=${VERSION:-261229}
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$(mktemp -d)}
mkdir -p "$WORK"
PATCHES=(sm120 fp16acc hdim64 fwd_fp16acc stable_abi f16in hdim96 hdim256 dq16 dq16_shift
  qk_halves s_acc dotile loads_early hdim64_fwd f16out o16bwd)
if [[ $("$PY" -c "import sys; print(sys.platform)") == win32* ]]; then
  PATCHES+=(windows)
  export DISTUTILS_USE_SDK=1 VSLANG=1033
  PATH="$(dirname "$(command -v cl)"):$PATH"  # MSVC's link.exe ahead of Git's /usr/bin/link.exe
fi
curl -sSLO --output-dir "$WORK" https://files.pythonhosted.org/packages/3b/b2/8d76c41ad7974ee264754709c22963447f7f8134613fd9ce80984ed0dab7/flash_attn-2.8.3.tar.gz
echo "1e71dd64a9e0280e0447b8a0c2541bad4bf6ac65bdeaa2f90e51a9e57de0370d  $WORK/flash_attn-2.8.3.tar.gz" | sha256sum -c
tar -xzf "$WORK/flash_attn-2.8.3.tar.gz" -C "$WORK"
cd "$WORK/flash_attn-2.8.3"
for p in "${PATCHES[@]}"; do patch --binary -p1 < "$HERE/patches/$p.patch"; done
TARGET=${TORCH_TARGET:-2.12}
FLASH_ATTN_CUDA_ARCHS=$ARCH FLASH_ATTENTION_FORCE_BUILD=TRUE BUILD_TARGET=cuda MAX_JOBS=${MAX_JOBS:-6} \
  FLASH_ATTN_TORCH_TARGET=$TARGET \
  FLASH_ATTN_LOCAL_VERSION=${LOCAL_VERSION:-sm$ARCH.$VERSION} \
  "$PY" setup.py bdist_wheel
ls -la "$PWD"/dist/*.whl
if [[ -n ${OUT:-} ]]; then mkdir -p "$OUT" && cp dist/*.whl "$OUT"/; fi
