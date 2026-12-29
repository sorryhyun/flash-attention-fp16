"""Checks an installed wheel on a machine without a GPU: it loads against the installed torch, its
ops are registered with this build's arguments, and on Windows the extension imports no
version-locked Python DLL. The kernels themselves are `smoke.py`'s, on a card.
"""

import inspect
import re
import subprocess
import sys

import torch
import flash_attn_2_cuda
from flash_attn import flash_attn_f16in_func, flash_attn_interface

schema = str(torch.ops.flash_attn_2.fwd.default._schema)
print(schema)
assert "int s_acc=-1, bool fp16_out=False" in schema, "fwd lacks this build's arguments"
assert "out_dtype" in inspect.signature(flash_attn_f16in_func).parameters
assert flash_attn_interface.BACKWARD_TAKES_FP16_OUT
print(flash_attn_2_cuda.__file__)
if sys.platform == "win32":
    out = subprocess.run(
        ["dumpbin", "/dependents", flash_attn_2_cuda.__file__],
        check=True, capture_output=True, text=True,
    ).stdout
    dlls = re.findall(r"\S+\.dll", out)
    print(dlls)
    locked = [d for d in dlls if re.fullmatch(r"python3\d+\.dll", d, re.IGNORECASE)]
    assert not locked, f"version-locked: {locked}"
print("ok: torch", torch.__version__, "python", sys.version.split()[0])
