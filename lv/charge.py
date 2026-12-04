"""Charge neurons on every conv input, for training and evaluation.

Each conv input is a grid of neurons holding a 10-bit code. A neuron remembers the value its receivers hold (r).
Each frame it computes d = code - r and sends d only if |d| >= k (its channel's learned threshold, 1..32 codes);
the receiver then holds r + d. Skipped tiles send nothing and keep r. When the camera pans, r slides with the picture
(whole pixels), like the memory. Work = events x fan-out (Cout x kh x kw) per conv; dense = every element x fan-out.

Training: the hard send decision is used forward; its gradient goes through a sigmoid surrogate, so thresholds learn
from the work penalty. States are passed in and out explicitly (no hidden mutation), so per-frame gradient
checkpointing stays exact."""
import torch
import torch.nn.functional as F
from .motion import warp_int

KMAX = 32.0


class ChargeCtx:
    on = False          # charge neurons active
    temp = 0.5          # surrogate temperature (codes)
    states_in = None    # list of r tensors (codes) or None (first frame)
    states_out = None
    idx = 0
    mask = None         # [B,1,h,w] bool at low-res tile grid... resized per layer (True = tile recomputed)
    lr_hw = None
    cost_soft = None
    cost_hard = 0.0
    dense = 0.0
    cost_w = None       # None, or [B,1,1,1] float: 1 = this sample's sends count as work, 0 = not (repeat windows with
    cost_hard_x = 0.0   #   forced-on tiles, r24 --rep_tiles_on); cost_hard_x = hard sends of the uncounted samples


CX = ChargeCtx()


N_LAYERS = {'n': 0}


def reset_frame(states_in, mask, lr_hw, cost_w=None):
    """states_in: list indexed by layer id (None = never sent yet) or None on the first frame. cost_w: see ChargeCtx."""
    n = N_LAYERS['n']
    CX.states_in = states_in if states_in is not None else [None] * n
    CX.states_out, CX.idx = list(CX.states_in), 0
    CX.mask, CX.lr_hw = mask, lr_hw
    CX.cost_soft, CX.cost_hard, CX.dense = None, 0.0, 0.0
    CX.cost_w, CX.cost_hard_x = cost_w, 0.0


def mask_at(x):
    """Tile mask resized (nearest) to x's spatial size, as float [B,1,H,W]; None = all active."""
    if CX.mask is None:
        return None
    return F.interpolate(CX.mask.float(), size=x.shape[-2:], mode='nearest')


def _core(x_q, step, theta, r, m, temp: float):
    c_ = x_q / step
    codes = c_.round().detach() + (c_ - c_.detach())   # value is exactly an integer; gradient passes straight through
    d = codes - r
    k = theta.clamp(1, KMAX)
    k = (k.detach() + (theta - theta.detach()))[None, :, None, None]   # exact clamp value, straight-through gradient
    soft = torch.sigmoid((d.abs() - k) / temp) * m
    hard = (d.abs() >= k.detach()).to(codes.dtype) * m.detach()
    g = hard + (soft - soft.detach())   # forward value exactly `hard` (0 or 1): (a + b) - b is not exact in float
    rn = r + g * d
    return rn * step, rn.detach(), soft.sum(), hard.sum()


def _core_w(x_q, step, theta, r, m, w, temp: float):
    """_core with per-sample cost weights w ([B,1,1,1], 0 or 1): the sends (and so the outputs, states and pixel-loss
    gradients) are exactly _core's; only samples with w = 1 enter the soft / hard work sums. Also returns the hard sends
    of the w = 0 samples (logged separately)."""
    c_ = x_q / step
    codes = c_.round().detach() + (c_ - c_.detach())
    d = codes - r
    k = theta.clamp(1, KMAX)
    k = (k.detach() + (theta - theta.detach()))[None, :, None, None]
    soft = torch.sigmoid((d.abs() - k) / temp) * m
    hard = (d.abs() >= k.detach()).to(codes.dtype) * m
    g = hard + (soft - soft.detach())
    rn = r + g * d
    w = w.to(soft.dtype)
    return rn * step, rn.detach(), (soft * w).sum(), (hard * w).sum(), (hard * (1 - w)).sum()


_CORE = {'fn': _core, 'fn_w': _core_w}


def use_compiled(on=True):
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
    _CORE['fn'] = torch.compile(_core, dynamic=False) if on else _core
    _CORE['fn_w'] = torch.compile(_core_w, dynamic=False) if on else _core_w
    from . import quant
    quant.use_compiled(on)


def neuron(x_q, step, theta, fan, i):
    """x_q: quantised input (values on the step grid); i: this layer's id. Returns the value the receiver holds."""
    r = CX.states_in[i]
    if r is None:
        r = torch.zeros_like(x_q)
    m = mask_at(x_q)
    if m is None:
        m = torch.ones_like(x_q[:, :1])
    if CX.cost_w is None:
        out, rn, ssum, hsum = _CORE['fn'](x_q, step, theta, r, m, CX.temp)
    else:   # r24 --rep_tiles_on: forced-on repeat samples send but are not counted as work
        out, rn, ssum, hsum, hx = _CORE['fn_w'](x_q, step, theta, r, m, CX.cost_w, CX.temp)
        CX.cost_hard_x = CX.cost_hard_x + hx.detach() * fan
    CX.states_out[i] = rn
    c = ssum * fan
    CX.cost_soft = c if CX.cost_soft is None else CX.cost_soft + c
    CX.cost_hard = CX.cost_hard + hsum.detach() * fan
    CX.dense += x_q.numel() * fan
    return out


def slide_states(states, vec, lr_hw):
    """Slide every neuron state with the block motion (whole pixels at its own resolution)."""
    out = []
    H = lr_hw[0]
    for r in states:
        if r is None:
            out.append(None); continue
        f = r.shape[-2] / H
        if f >= 1:
            out.append(warp_int(r, vec, block=8, scale=int(round(f))))
        else:   # half resolution: shift by floor(v/2) on 4-px blocks
            out.append(warp_int(r, torch.div(vec, 2, rounding_mode='floor'), block=4, scale=1))
    return out


def hinge_nonrep(w_hard, w_soft, rep, target):
    """work hinge on the NON-REPEAT mean of the batch. Repeat windows carry exactly zero work (their tile
    mask is 0 after frame 0), so the non-repeat mean is the batch mean divided by the non-repeat share nr. Hard value,
    soft-surrogate gradient. Returns (hinge, work_nr, nr); hinge is 0 (no penalty) when every window is a repeat.
    r24 --rep_tiles_on: repeat windows run with every tile forced on, but forward_spiking(force=...) leaves their sends out
    of w_hard / w_soft (ChargeCtx.cost_w), so they still carry exactly zero counted work and this division stays exact."""
    import torch
    nr = (1 - rep.float()).mean()
    if float(nr) <= 0:
        z = (w_soft - w_soft.detach()) * 0 if torch.is_tensor(w_soft) else torch.zeros(())
        return z, 0.0, 0.0
    h = (w_hard + (w_soft - w_soft.detach())) / nr
    return torch.relu(h - target), float(w_hard / nr), float(nr)
