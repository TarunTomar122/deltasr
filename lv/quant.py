"""Integer training from step one: int8 weights (per output channel, max-abs scale) and signed 10-bit activation codes
with a learned step (LSQ). Rounding uses straight-through gradients."""
import torch
import torch.nn as nn
import torch.nn.functional as F

ABITS = 10
AMAX = 2 ** (ABITS - 1) - 1   # 511


def round_ste(x):
    return x.round().detach() + (x - x.detach())   # value exactly integer; straight-through gradient


class QConv2d(nn.Conv2d):
    """3x3 (or 1x1) conv with int8 per-output-channel weights when self.q is True."""
    q = True

    def qweight(self):
        w = self.weight
        if not self.q:
            return w
        s = w.detach().abs().flatten(1).amax(1).clamp_min(1e-8)[:, None, None, None] / 127
        return round_ste(w / s).clamp(-127, 127) * s

    def forward(self, x):
        return F.conv2d(x, self.qweight(), self.bias, self.stride, self.padding)


def _lsq(x, s, g):
    s = s * g + (s - s * g).detach()
    return round_ste(x / s).clamp(-AMAX, AMAX) * s


_LSQ = {'fn': _lsq}


def use_compiled(on=True):
    _LSQ['fn'] = torch.compile(_lsq, dynamic=False) if on else _lsq


class ActQ(nn.Module):
    """Signed 10-bit codes with a learned step size (LSQ). codes(x) gives the integer codes.
    g_ch (None = unchanged): channel count used for the LSQ step-gradient scale g = 1/sqrt(g_ch*H*W*511) instead of the
    input's own C. A widened model (LiveVSR4 rec_width > c_r) sets it to the parent's width, so its forward step value
    s*g + (s - s*g) (which depends on g in fp32) and the step's gradient scale stay the parent's."""
    g_ch = None

    def __init__(self, init=0.02):
        super().__init__()
        self.step = nn.Parameter(torch.tensor(float(init)))
        self.register_buffer('ready', torch.tensor(False))
        self.q = True

    def forward(self, x):
        if not self.q:
            return x
        x = x.float()                      # rounding always in fp32 (bf16 cannot hold 10-bit codes exactly)
        if not getattr(self, '_ready', False):   # LSQ init from the first batch (python flag: no sync under compile)
            if bool(self.ready):
                self._ready = True
            elif self.training:                  # initialise only from training data, never in eval mode
                if float(x.detach().abs().max()) == 0.0:
                    return x * 0                 # all-zero input (e.g. no history yet): don't initialise from it
                with torch.no_grad():
                    self.step.fill_(float(2 * x.abs().mean() / AMAX ** 0.5) + 1e-6)
                    self.ready.fill_(True)
                self._ready = True
        s = self.step.abs() + 1e-6
        n = x.numel() / x.shape[0] if self.g_ch is None else float(self.g_ch * (x.numel() // (x.shape[0] * x.shape[1])))
        g = 1.0 / (n * AMAX) ** 0.5   # LSQ step-gradient scale
        return _LSQ['fn'](x, s, g)

    def codes(self, x):
        s = self.step.detach().abs() + 1e-6
        return (x.detach() / s).round().clamp(-AMAX, AMAX)


def pinned_step(x):
    """fp32 value v to store in an ActQ.step so that its EFFECTIVE step |v| + 1e-6 (the s of ActQ.forward / codes,
    computed in fp32) equals fp32(x) exactly . The plain
    x - 1e-6 misses by one ulp for x = 1/255, so the nearest fp32 values around it are searched; the one closest to
    x - 1e-6 is returned. Raises if none within +-256 ulps (never for x >> 1e-6)."""
    t = torch.tensor(float(x), dtype=torch.float32)
    v0 = torch.tensor(float(x) - 1e-6, dtype=torch.float32)
    hits, lo, hi = [], v0.clone(), v0.clone()
    for _ in range(257):
        for v in (lo, hi):
            if torch.equal(v.abs() + 1e-6, t):
                hits.append(v.clone())
        if hits:
            break
        lo = torch.nextafter(lo, torch.tensor(float('-inf')))
        hi = torch.nextafter(hi, torch.tensor(float('inf')))
    if not hits:
        raise ValueError(f'no fp32 step v with |v| + 1e-6 == fp32({x})')
    return min(hits, key=lambda v: abs(float(v) - (float(x) - 1e-6)))
