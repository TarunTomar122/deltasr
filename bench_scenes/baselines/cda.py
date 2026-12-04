"""Use the released CDA-VSR layers and pass codec priors one frame at a time."""
from importlib import import_module
import sys
from types import ModuleType

from torch import nn
from torchvision.ops import deform_conv2d


class ModulatedDeformConv2d(nn.Module):
    """MMCV-compatible arguments and state with torchvision's CPU/CUDA operation."""
    def __init__(self, in_channels, out_channels, kernel_size, padding, deform_groups, bias):
        super().__init__()
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=bias)
        self.weight, self.bias, self.padding = conv.weight, conv.bias, padding
        self.deform_groups = deform_groups

    def forward(self, x, offset, mask):
        return deform_conv2d(x, offset, self.weight, self.bias, padding=(self.padding,) * 2, mask=mask)


class CDA(nn.Module):
    requires_codec = True

    def __init__(self, net):
        super().__init__()
        self.net = net

    def step(self, x, state=None, *, codec):
        is_i, maps = codec  # maps carry dx, dy in LR pixels and normalized |luma residual|.
        if is_i:
            state = None
        elif state is None:
            raise ValueError("CDA-VSR needs an I-frame before any P-frame")
        mv, residual = maps[:, :2], maps[:, 2:3]
        sr, state = self.net(x[:, None], mv[:, None], residual[:, None], hidden_key=state, return_hs=True)
        return sr[:, 0], state


def architecture(root, namespace):
    code = root / "CDA-VSR/basicsr"
    mmcv = namespace("mmcv", code)
    ops = ModuleType("mmcv.ops")
    sys.modules["mmcv.ops"] = mmcv.ops = ops
    ops.ModulatedDeformConv2d = ModulatedDeformConv2d
    namespace("basicsr", code)
    utils = namespace("basicsr.utils", code / "utils")
    utils.get_root_logger = import_module("basicsr.utils.logger").get_root_logger
    namespace("basicsr.archs", code / "archs")
    namespace("basicsr.ops", code / "ops")
    return CDA(import_module("basicsr.archs.cdavsr_arch").CDAVSR())
