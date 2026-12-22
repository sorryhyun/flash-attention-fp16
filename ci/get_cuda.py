"""Downloads the parts of the CUDA toolkit the wheel's build needs (about 0.1 GB) into one folder.

    python ci/get_cuda.py <version, e.g. 13.5.1> <folder>

From NVIDIA's redistributable archives, each checked against the sha256 in the version's manifest.
"""

import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
PARTS = ("cuda_nvcc", "cuda_crt", "libnvvm", "libnvptxcompiler", "cuda_cudart", "cccl")

version, dest = sys.argv[1], Path(sys.argv[2]).resolve()
target = "windows-x86_64" if sys.platform == "win32" else "linux-x86_64"
manifest = json.loads(urllib.request.urlopen(f"{BASE}redistrib_{version}.json").read())
work = dest.parent / f"{dest.name}-download"
work.mkdir(parents=True, exist_ok=True)
for part in PARTS:
    entry = manifest[part][target]
    archive = work / entry["relative_path"].rsplit("/", 1)[-1]
    urllib.request.urlretrieve(BASE + entry["relative_path"], archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != entry["sha256"]:
        raise SystemExit(f"{archive.name}: sha256 differs from the manifest's")
    shutil.unpack_archive(archive, work / part)
    (root,) = (work / part).iterdir()
    shutil.copytree(root, dest, symlinks=True, dirs_exist_ok=True)
    print(part, manifest[part]["version"], flush=True)
shutil.rmtree(work)
