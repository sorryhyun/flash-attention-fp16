"""Runs an unpacked wheel on an sm_120 card (the sm120 wheel) or an sm_86 / sm_89 one (sm80): head dims 64, 72 (the 96 kernel), 128 and 256 give
finite gradients, 72 and 256 (causal, GQA, varlen) match SDPA, the fp16acc forward is on by default
above 1024 keys, the fp16 dQ accumulator is the default and its two switches take, `s_acc` picks S's
forward per call, the dO scale per 64-row block is the default, FLASH_ATTN_FP16ACC_FWD64=1 opens
the fp16 forward at head dim 64, `out_dtype` picks O's dtype, the backward takes an fp16 O beside a
bf16 dO, 160 raises.

    python smoke.py <folder the wheel was unpacked to>
"""

import os
import sys
from pathlib import Path

import torch

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))

import flash_attn_2_cuda  # noqa: E402
from flash_attn import flash_attn_func, flash_attn_varlen_func  # noqa: E402

assert Path(flash_attn_2_cuda.__file__).parent == root, flash_attn_2_cuda.__file__
assert torch.cuda.get_device_capability(0)[0] in (8, 12), "not an sm_8x or sm_120 card"


def grads(heads, head_dim):
    torch.manual_seed(0)
    q, k, v = (
        torch.randn(1, 512, heads, head_dim, device="cuda", dtype=torch.bfloat16).requires_grad_()
        for _ in range(3)
    )
    out = flash_attn_func(q, k, v)
    out.float().square().sum().backward()
    for t in (out, q.grad, k.grad, v.grad):
        assert t.isfinite().all(), "non-finite output or gradient"
    return torch.cat([t.grad.float().flatten() for t in (q, k, v)])


grads(16, 64)
print("head dim 64: finite")

# PaddleOCR-VL's tower: 16 heads of 72, padded to the 96 kernel
torch.manual_seed(0)
q, k, v = (
    torch.randn(1, 729, 16, 72, device="cuda", dtype=torch.bfloat16).requires_grad_()
    for _ in range(3)
)
out = flash_attn_func(q, k, v)
out.float().square().sum().backward()
fa = torch.cat([t.flatten().float() for t in (out, q.grad, k.grad, v.grad)])
q2, k2, v2 = (t.detach().float().transpose(1, 2).requires_grad_() for t in (q, k, v))
ref = torch.nn.functional.scaled_dot_product_attention(q2, k2, v2)
ref.square().sum().backward()
ref = torch.cat(
    [t.transpose(1, 2).flatten() for t in (ref.detach(), q2.grad, k2.grad, v2.grad)]
)
assert fa.isfinite().all(), "non-finite output or gradient at head dim 72"
distance = ((fa - ref).norm() / ref.norm()).item()
print(f"head dim 72: finite, {distance:.4f} from fp32 SDPA")
assert distance < 0.02

# OvisOCR3's LM: 8 Q heads over 2 K/V heads of 256, causal, rows left-padded as two varlen
# segments (pad, then real); the real segments are checked against fp32 SDPA
torch.manual_seed(0)
S, pads = 640, (0, 200)
q = torch.randn(2 * S, 8, 256, device="cuda", dtype=torch.bfloat16).requires_grad_()
k, v = (
    torch.randn(2 * S, 2, 256, device="cuda", dtype=torch.bfloat16).requires_grad_()
    for _ in range(2)
)
cu = torch.tensor([0, pads[0], S, S + pads[1], 2 * S], device="cuda", dtype=torch.int32)
out = flash_attn_varlen_func(q, k, v, cu, cu, S, S, causal=True)
real = torch.cat([torch.arange(i * S + p, (i + 1) * S) for i, p in enumerate(pads)]).cuda()
out[real].float().square().sum().backward()
fa = torch.cat([t[real].flatten().float() for t in (out, q.grad, k.grad, v.grad)])
refs = []
for i, p in enumerate(pads):
    rows = slice(i * S + p, (i + 1) * S)
    q2, k2, v2 = (t.detach()[rows].float().transpose(0, 1).requires_grad_() for t in (q, k, v))
    o2 = torch.nn.functional.scaled_dot_product_attention(
        q2, k2, v2, is_causal=True, enable_gqa=True
    )
    o2.square().sum().backward()
    refs.append([t.transpose(0, 1) for t in (o2.detach(), q2.grad, k2.grad, v2.grad)])
ref = torch.cat([torch.cat([r[j] for r in refs]).flatten() for j in range(4)])
assert fa.isfinite().all(), "non-finite output or gradient at head dim 256"
distance = ((fa - ref).norm() / ref.norm()).item()
print(f"head dim 256 (causal GQA varlen): finite, {distance:.4f} from fp32 SDPA")
assert distance < 0.02

os.environ["FLASH_ATTN_FP16ACC"] = "0"
stock = grads(24, 128)
os.environ["FLASH_ATTN_FP16ACC"] = "1"
fp16acc = grads(24, 128)
distance = ((fp16acc - stock).norm() / stock.norm()).item()
print(f"head dim 128: finite, fp16acc is {distance:.4f} from stock")
assert distance < 0.01

# dq16 (an fp16 dq_accum) is the default; FLASH_ATTN_FP16ACC_DQ=32 takes the fp32 buffer
os.environ["FLASH_ATTN_FP16ACC_DQ"] = "32"
dq32 = grads(24, 128)
os.environ.pop("FLASH_ATTN_FP16ACC_DQ")
os.environ["FLASH_ATTN_FP16ACC_DQ_SHIFT"] = "-2"
shifted = grads(24, 128)
for name, other in (("DQ=32", dq32), ("DQ_SHIFT=-2", shifted)):
    assert not torch.equal(other, fp16acc), f"{name} took the default path"
    distance = ((other - fp16acc).norm() / stock.norm()).item()
    print(f"dq16 default against {name}: {distance:.4f}")
    assert distance < 0.01
os.environ["FLASH_ATTN_FP16ACC_DQ_SHIFT"] = "-4"
try:
    grads(24, 128)
except RuntimeError as e:
    print(f"DQ_SHIFT=-4 raises: {e}")
else:
    raise AssertionError("DQ_SHIFT=-4 ran")
os.environ.pop("FLASH_ATTN_FP16ACC_DQ_SHIFT")


def fwd(lk):
    torch.manual_seed(0)
    q = torch.randn(1, 2048, 24, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(1, lk, 24, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    return flash_attn_func(q, k, v).float()


outs = {}
for flag in ("0", None, "all"):
    os.environ.pop("FLASH_ATTN_FP16ACC_FWD", None)
    if flag is not None:
        os.environ["FLASH_ATTN_FP16ACC_FWD"] = flag
    outs[flag] = (fwd(2048), fwd(512))
os.environ.pop("FLASH_ATTN_FP16ACC_FWD", None)
for flag in (None, "all"):
    long, short = outs[flag]
    assert long.isfinite().all(), "non-finite fp16acc forward"
    assert torch.equal(short, outs["0"][1]), "under 1024 keys the forward must stay bf16"
    assert not torch.equal(long, outs["0"][0]), f"FLASH_ATTN_FP16ACC_FWD={flag} took the bf16 forward"
    distance = ((long - outs["0"][0]).norm() / outs["0"][0].norm()).item()
    print(f"forward {flag or 'pv (default)'}: {distance:.4f} from bf16")
    assert distance < 0.01

# s_acc: S's accumulation per call of flash_attn_f16in_func, over FLASH_ATTN_FP16ACC_FWD
from flash_attn import flash_attn_f16in_func  # noqa: E402

torch.manual_seed(0)
q, k, v = (torch.randn(1, 2048, 24, 128, device="cuda", dtype=torch.float16) for _ in range(3))
by_env = {}
for flag in ("pv", "all"):
    os.environ["FLASH_ATTN_FP16ACC_FWD"] = flag
    by_env[flag] = flash_attn_f16in_func(q, k, v)
assert not torch.equal(by_env["pv"], by_env["all"]), "all took pv's forward"
for flag, other, s_acc in (("pv", "all", 0), ("all", "pv", 1)):
    os.environ["FLASH_ATTN_FP16ACC_FWD"] = other
    assert torch.equal(flash_attn_f16in_func(q, k, v, s_acc=s_acc), by_env[flag]), (
        f"s_acc={s_acc} did not take {flag}'s forward"
    )
os.environ.pop("FLASH_ATTN_FP16ACC_FWD")
leaves = [t.float().requires_grad_() for t in (q, k, v)]
flash_attn_f16in_func(*leaves, s_acc=1).float().square().sum().backward()
assert all(t.grad.isfinite().all() for t in leaves), "non-finite gradient under s_acc=1"
try:
    flash_attn_f16in_func(q, k, v, s_acc=2)
except RuntimeError as e:
    print(f"s_acc picks S's forward per call; s_acc=2 raises: {e}")
else:
    raise AssertionError("s_acc=2 ran")

# out_dtype=torch.float16: O in fp16 from the same forward, eager and compiled, and through the
# backward (which reads O in fp16 and dO in bf16)
def f16out(shape, compiled=False):
    torch.manual_seed(0)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.float16) for _ in range(3))
    fn = torch.compile(flash_attn_f16in_func) if compiled else flash_attn_f16in_func
    ref = torch.nn.functional.scaled_dot_product_attention(
        *(t.float().transpose(1, 2) for t in (q, k, v))
    ).transpose(1, 2)
    outs = [fn(q, k, v, s_acc=1, out_dtype=d) for d in (None, torch.bfloat16, torch.float16)]
    assert [o.dtype for o in outs] == [torch.bfloat16, torch.bfloat16, torch.float16]
    assert torch.equal(outs[0], outs[1])
    return [((o.float() - ref).norm() / ref.norm()).item() for o in outs[1:]], outs[2]


for compiled in (False, True):
    (bf16_err, f16_err), o = f16out((1, 2048, 24, 128), compiled)
    print(f"O in fp16{', compiled' if compiled else ''}: {f16_err:.5f} from fp32 SDPA, in bf16 {bf16_err:.5f}")
    assert o.isfinite().all() and f16_err < bf16_err, "fp16 O is no closer than bf16 O"
got = {}
for d in (torch.bfloat16, torch.float16):
    leaves = [t.float().requires_grad_() for t in (q, k, v)]
    flash_attn_f16in_func(*leaves, s_acc=1, out_dtype=d).float().square().sum().backward()
    got[d] = torch.cat([t.grad.flatten() for t in leaves])
distance = ((got[torch.float16] - got[torch.bfloat16]).norm() / got[torch.bfloat16].norm()).item()
print(f"gradient after fp16 O: {distance:.4f} from the one after bf16 O")
assert distance < 0.01
try:
    flash_attn_f16in_func(q, k, v, out_dtype=torch.float32)
except ValueError as e:
    print(f"out_dtype=torch.float32 raises: {e}")
else:
    raise AssertionError("out_dtype=torch.float32 ran")

# The backward reads an fp16 O as it is, beside a bf16 dO. An offset common to every key leaves O as it
# is and puts O's rounding into dQ, so there fp16 O brings dQ closer to fp32 SDPA's than bf16 O
import flash_attn.flash_attn_interface as fi  # noqa: E402

assert fi.BACKWARD_TAKES_FP16_OUT
torch.manual_seed(0)
q, k, v = (torch.randn(1, 2048, 24, 128, device="cuda", dtype=torch.float16) for _ in range(3))
k = k + 4
do = (torch.randn_like(q, dtype=torch.float32) * 1e-7).to(torch.bfloat16)
q2, k2, v2 = (t.float().transpose(1, 2).requires_grad_() for t in (q, k, v))
ref = torch.nn.functional.scaled_dot_product_attention(q2, k2, v2)
ref = torch.autograd.grad(ref, (q2, k2, v2), do.float().transpose(1, 2))
o16, lse, rng = fi._flash_attn_forward_f16in(q, k, v, 128**-0.5, 0, True)
assert o16.dtype == torch.float16


def bwd_after(out, dout=do):
    g = [torch.empty_like(t, dtype=torch.bfloat16) for t in (q, k, v)]
    fi._flash_attn_backward(
        dout, q, k, v, out, lse, *g, 0.0, 128**-0.5, False, -1, -1, 0.0, None, False,
        rng_state=rng, s_acc=0,
    )
    assert all(t.isfinite().all() for t in g), "non-finite gradient"
    return [((a.float() - b.transpose(1, 2)).norm() / b.norm()).item() for a, b in zip(g, ref)], g[2]


(e16, dv16), (ebf, dvbf) = bwd_after(o16), bwd_after(o16.to(torch.bfloat16))
print(f"keys with a common offset: dQ {e16[0]:.4f} from fp32 SDPA after fp16 O, {ebf[0]:.4f} after bf16 O")
assert e16[0] < 0.6 * ebf[0], "the backward did not read O in fp16"
assert torch.equal(dv16, dvbf), "dV does not read O"
try:
    bwd_after(o16.to(torch.bfloat16), do.to(torch.float16))
except RuntimeError:
    print("bf16 O with an fp16 dO raises")
else:
    raise AssertionError("bf16 O with an fp16 dO ran")

# dO is divided by its max over each 64-row block by default (FLASH_ATTN_FP16ACC_DOTILE=0: one max
# a head): with one dO row at 1000x the others, the other rows' dQ is closer to fp32 SDPA's
torch.manual_seed(0)
q, k, v = (torch.randn(1, 2048, 24, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
do = torch.randn(1, 2048, 24, 128, device="cuda")
do[:, 5] *= 1000
q2, k2, v2 = (t.float().transpose(1, 2).requires_grad_() for t in (q, k, v))
ref = torch.nn.functional.scaled_dot_product_attention(q2, k2, v2)
ref = torch.autograd.grad(ref, q2, do.transpose(1, 2))[0].transpose(1, 2)
small = torch.ones(2048, dtype=torch.bool, device="cuda")
small[:64] = False  # the block that holds the large row keeps its scale
err = {}
for flag in ("0", None):
    os.environ.pop("FLASH_ATTN_FP16ACC_DOTILE", None)
    if flag is not None:
        os.environ["FLASH_ATTN_FP16ACC_DOTILE"] = flag
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    out = flash_attn_func(*leaves)
    got = torch.autograd.grad(out, leaves, do.to(out.dtype))
    assert all(t.isfinite().all() for t in got), f"non-finite gradient, DOTILE={flag}"
    err[flag] = ((got[0].float() - ref)[:, small].norm() / ref[:, small].norm()).item()
print(
    f"dQ of the rows outside the large row's block: {err[None]:.4f} from fp32 SDPA, "
    f"{err['0']:.4f} under FLASH_ATTN_FP16ACC_DOTILE=0"
)
assert err[None] < err["0"], "the default did not take the per-block dO scale"

# The fp16 forward at head dim 64 runs only under FLASH_ATTN_FP16ACC_FWD64=1 (read on each call),
# with S on fp32 (pv), in one fp16 accumulator (all) or in two (FLASH_ATTN_FP16ACC_FWD64_S=halves)
def fwd64(**env):
    for name in ("FWD64", "FWD", "FWD64_S"):
        os.environ.pop(f"FLASH_ATTN_FP16ACC_{name}", None)
    for name, value in env.items():
        os.environ[f"FLASH_ATTN_FP16ACC_{name}"] = value
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 2088, 12, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    out = flash_attn_func(q, k, v).float()
    ref = torch.nn.functional.scaled_dot_product_attention(
        *(t.float().transpose(1, 2) for t in (q, k, v))
    ).transpose(1, 2)
    return out, ((out - ref).norm() / ref.norm()).item()


stock64, stock64_err = fwd64()
assert torch.equal(fwd64(FWD="all")[0], stock64), "head dim 64 left the stock forward unasked"
seen = [stock64]
for env in ({}, {"FWD": "all"}, {"FWD": "all", "FWD64_S": "halves"}):
    out, err = fwd64(FWD64="1", **env)
    assert out.isfinite().all(), "non-finite fp16 forward at head dim 64"
    assert not any(torch.equal(out, other) for other in seen), f"{env} took another arm's forward"
    seen.append(out)
    print(f"head dim 64 forward, FWD64=1 {env or 'pv'}: {err:.4f} from fp32 SDPA (stock {stock64_err:.4f})")
    assert err < 2 * stock64_err
fwd64()

# head dim 64 with O in fp16: flash_attn_f16in_func reads the variable at import, so the op itself
# is called; without the variable the call is refused, and fp16 O without fp16_out is the stock path
torch.manual_seed(0)
q, k, v = (torch.randn(2, 2088, 12, 64, device="cuda", dtype=torch.float16) for _ in range(3))
ref = torch.nn.functional.scaled_dot_product_attention(
    *(t.float().transpose(1, 2) for t in (q, k, v))
).transpose(1, 2)


def op64(dtype, **kw):
    out = torch.empty_like(q, dtype=dtype)
    torch.ops.flash_attn_2.fwd(
        q, k, v, out, None, 0.0, 64**-0.5, False, -1, -1, 0.0, False, None, **kw
    )
    return ((out.float() - ref).norm() / ref.norm()).item()


try:
    op64(torch.float16, s_acc=1, fp16_out=True)
except RuntimeError as e:
    print(f"head dim 64, fp16_out without FWD64 raises: {str(e).splitlines()[0][:120]}")
else:
    raise AssertionError("fp16_out at head dim 64 ran without FLASH_ATTN_FP16ACC_FWD64")
os.environ["FLASH_ATTN_FP16ACC_FWD64"] = "1"
for s_acc in (0, 1):
    err = {d: op64(d, s_acc=s_acc, fp16_out=d == torch.float16) for d in (torch.bfloat16, torch.float16)}
    print(f"head dim 64, s_acc={s_acc}: O in fp16 {err[torch.float16]:.5f}, in bf16 {err[torch.bfloat16]:.5f}")
    assert err[torch.float16] < err[torch.bfloat16]
os.environ.pop("FLASH_ATTN_FP16ACC_FWD64")

try:
    grads(16, 160)
except RuntimeError as e:
    print(f"head dim 160 raises: {e}")
else:
    raise AssertionError("head dim 160 ran")
print("ok")
