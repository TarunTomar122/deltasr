"""Inference-only shortcuts for DeltaSR. Each one computes the same forward values as the training code it replaces
(the straight-through and surrogate-gradient terms are exactly zero in the forward pass); tools/check_exact.py checks
the outputs and event counts against the unpatched model."""
import torch
import torch.nn.functional as F

from lv import charge, quant

_orig = {}


def _core_infer(x_q, step, theta, r, m, temp: float):
    codes = (x_q / step).round()
    d = codes - r
    k = theta.clamp(1, charge.KMAX)[None, :, None, None]
    hard = (d.abs() >= k).to(codes.dtype) * m
    rn = r + hard * d
    return rn * step, rn, hard.new_zeros(()), hard.sum()


def _lsq_infer(x, s, g):
    s = s * g + (s - s * g)
    return (x / s).round().clamp(-quant.AMAX, quant.AMAX) * s


def _qconv_forward(self, x):
    w = self.__dict__.get("_qw")
    if w is None or w.device != x.device:
        with torch.no_grad():
            w = self.qweight().detach()
        self.__dict__["_qw"] = w
    return F.conv2d(x, w, self.bias, self.stride, self.padding)


_MASK = {"of": None, "by_size": {}}


def _mask_at(x):
    """charge.mask_at with the resized masks cached for the current frame's mask only."""
    mask = charge.CX.mask
    if mask is None:
        return None
    if _MASK["of"] is not mask:
        _MASK["of"], _MASK["by_size"] = mask, {}
    size = tuple(x.shape[-2:])
    hit = _MASK["by_size"].get(size)
    if hit is None:
        hit = _MASK["by_size"][size] = F.interpolate(mask.float(), size=size, mode="nearest")
    return hit


def enable(compile_ops=False):
    """Patch in the inference shortcuts. compile_ops also wraps the elementwise neuron and quantiser ops in
    torch.compile (fused kernels)."""
    if not _orig:
        _orig.update(core=charge._CORE["fn"], lsq=quant._LSQ["fn"], qconv=quant.QConv2d.forward, mask_at=charge.mask_at)
    core, lsq = _core_infer, _lsq_infer
    if compile_ops:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
        core = torch.compile(core, dynamic=False)
        lsq = torch.compile(lsq, dynamic=False)
    charge._CORE["fn"] = core
    quant._LSQ["fn"] = lsq
    quant.QConv2d.forward = _qconv_forward
    charge.mask_at = _mask_at


def disable():
    if _orig:
        charge._CORE["fn"] = _orig["core"]
        quant._LSQ["fn"] = _orig["lsq"]
        quant.QConv2d.forward = _orig["qconv"]
        charge.mask_at = _orig["mask_at"]
