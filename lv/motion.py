"""Whole-pixel block motion between consecutive low-res frames, and integer warping by it.

Convention: for every BLOCKxBLOCK block of frame t, v = (dy, dx) is the shift such that the block's content at pixel p
in frame t is best matched by frame t-1 at p + v (sum of absolute luma differences, full search within +-RADIUS).
Ties prefer the smallest shift (zero first), so still content gets exactly v = 0."""
import torch
import torch.nn.functional as F

BLOCK = 8
RADIUS = 8


def _luma(x):
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def _shifts(radius):
    s = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
    return sorted(s, key=lambda v: (abs(v[0]) + abs(v[1]), abs(v[0]), v))


_ORDER = {}


def block_motion(cur, prev, block=BLOCK, radius=RADIUS):
    """Vectorised full search (one unfold over all candidate shifts); same result as block_motion_loop."""
    N, _, H, W = cur.shape
    a, b = _luma(cur), _luma(prev)
    k = 2 * radius + 1
    bp = F.pad(b[:, None], (radius, radius, radius, radius), mode='replicate')
    cand = F.unfold(bp, k).view(N, k, k, H, W)                       # cand[:, i, j] = prev shifted by (i-r, j-r)
    key = (radius, cur.device)
    if key not in _ORDER:
        sh = _shifts(radius)
        _ORDER[key] = (torch.tensor([(dy + radius) * k + (dx + radius) for dy, dx in sh], device=cur.device),
                       torch.tensor(sh, device=cur.device),
                       torch.tensor([1e-7 * (abs(dy) + abs(dx)) for dy, dx in sh], device=cur.device))
    idx, sh, pen = _ORDER[key]
    cand = cand.view(N, k * k, H, W)[:, idx]                          # candidates in search order
    d = (a[:, None] - cand).abs()
    sad = F.avg_pool2d(d, block, ceil_mode=True) + pen[None, :, None, None]
    best = sad.argmin(1)                                              # first minimum in search order
    vec = sh[best].permute(0, 3, 1, 2).contiguous()
    return vec, k * k * H * W


def block_motion_loop(cur, prev, block=BLOCK, radius=RADIUS):
    """cur, prev: [N,3,H,W] in [0,1]. Returns int64 [N,2,ceil(H/b),ceil(W/b)] (dy, dx) and the number of
    absolute-difference operations (adds) used."""
    N, _, H, W = cur.shape
    a, b = _luma(cur), _luma(prev)
    bp = F.pad(b[:, None], (radius, radius, radius, radius), mode='replicate')[:, 0]
    hb, wb = -(-H // block), -(-W // block)
    best = torch.full((N, hb, wb), float('inf'), device=cur.device)
    vec = torch.zeros((N, 2, hb, wb), dtype=torch.long, device=cur.device)
    for dy, dx in _shifts(radius):
        sh = bp[:, radius + dy:radius + dy + H, radius + dx:radius + dx + W]
        d = (a - sh).abs()[:, None]
        sad = F.avg_pool2d(d, block, ceil_mode=True)[:, 0] + 1e-7 * (abs(dy) + abs(dx))
        better = sad < best
        best = torch.where(better, sad, best)
        vec[:, 0] = torch.where(better, torch.full_like(vec[:, 0], dy), vec[:, 0])
        vec[:, 1] = torch.where(better, torch.full_like(vec[:, 1], dx), vec[:, 1])
    return vec, (2 * radius + 1) ** 2 * H * W


def warp_int(x, vec, block=BLOCK, scale=1):
    """x: [N,C,H*scale,W*scale]; vec: [N,2,hb,wb] block shifts in low-res pixels. out[p] = x[p + scale*v(block(p))],
    borders clamped. Differentiable in x."""
    N, C, H, W = x.shape
    v = vec.repeat_interleave(block * scale, 2).repeat_interleave(block * scale, 3)[:, :, :H, :W] * scale
    yy = torch.arange(H, device=x.device)[None, :, None] + v[:, 0]
    xx = torch.arange(W, device=x.device)[None, None, :] + v[:, 1]
    idx = (yy.clamp(0, H - 1) * W + xx.clamp(0, W - 1)).reshape(N, 1, H * W).expand(N, C, H * W)
    return x.reshape(N, C, H * W).gather(2, idx).reshape(N, C, H, W)


def block_motion_frac(cur, prev, block=BLOCK, radius=RADIUS):
    """Like block_motion, plus a sub-pixel refinement of each block's best shift from a 3-point V (equiangular) fit to the
    SAD costs (per axis, clamped to +-0.5). Returns (vec int64 [N,2,hb,wb], frac float [N,2,hb,wb], ok bool [N,1,hb,wb])."""
    N, _, H, W = cur.shape
    a, b = _luma(cur), _luma(prev)
    k = 2 * radius + 1
    bp = F.pad(b[:, None], (radius, radius, radius, radius), mode='replicate')
    cand = F.unfold(bp, k).view(N, k * k, H, W)
    d = (a[:, None] - cand).abs()
    grid = F.avg_pool2d(d, block, ceil_mode=True)                           # [N, k*k, hb, wb] in grid order
    vec, _ = block_motion(cur, prev, block, radius)                          # same winner as the search-order rule
    hb, wb = grid.shape[-2:]
    g = grid.view(N, k, k, hb, wb)
    iy, ix = vec[:, 0] + radius, vec[:, 1] + radius                          # [N,hb,wb]

    def at(dy, dx):
        y = (iy + dy).clamp(0, k - 1); x = (ix + dx).clamp(0, k - 1)
        idx = (y * k + x)[:, None]
        return grid.gather(1, idx)[:, 0]
    s0 = at(0, 0)
    fr, ok = [], torch.ones_like(s0, dtype=torch.bool)
    for (m, p), inside in (((at(-1, 0), at(1, 0)), (iy > 0) & (iy < k - 1)), ((at(0, -1), at(0, 1)), (ix > 0) & (ix < k - 1))):
        # equiangular (V) fit: SAD is V-shaped around the true shift, a parabola underestimates the offset
        rise = torch.maximum(m, p) - s0
        f = torch.where(rise > 1e-9, 0.5 * (m - p) / rise.clamp_min(1e-9), torch.zeros_like(rise))
        good = inside & (rise > 1e-9)
        fr.append(torch.where(good, f.clamp(-0.5, 0.5), torch.zeros_like(f)))
        ok = ok & good
    exact = s0 <= 1e-6                     # perfect match: no fractional motion (keeps still content exactly locked)
    ok = ok & ~exact
    fr = [torch.where(ok, f_, torch.zeros_like(f_)) for f_ in fr]
    block_motion_frac.last_sad = s0        # mean |luma difference| of the winning match per block (0-1 units)
    return vec, torch.stack(fr, 1), ok[:, None]


class Trajectory:
    """Carries each block's fractional motion along its trajectory, so the memory is shifted by whole pixels only when
    the accumulated sub-pixel motion crosses 0.5: stored detail is never more than 0.5 px off and never resampled."""

    def __init__(self):
        self.rem = None

    def reset(self):
        self.rem = None

    def step(self, cur, prev, block=BLOCK):
        vec, frac, ok = block_motion_frac(cur, prev, block)
        N, _, hb, wb = vec.shape
        if self.rem is None:
            inh = torch.zeros_like(frac)
        else:   # inherit the remainder of the previous-frame block that contains this block's matched centre
            cy = (torch.arange(hb, device=vec.device) * block + block // 2)[None, :, None] + vec[:, 0]
            cx = (torch.arange(wb, device=vec.device) * block + block // 2)[None, None, :] + vec[:, 1]
            by = torch.div(cy, block, rounding_mode='floor').clamp(0, hb - 1)
            bx = torch.div(cx, block, rounding_mode='floor').clamp(0, wb - 1)
            idx = (by * wb + bx).reshape(N, 1, hb * wb).expand(N, 2, hb * wb)
            inh = self.rem.reshape(N, 2, hb * wb).gather(2, idx).reshape(N, 2, hb, wb)
        total = vec.to(frac.dtype) + torch.where(ok, frac + inh, torch.zeros_like(frac))   # exact/ambiguous: clear
        shift = total.round()
        self.rem = torch.where(ok, total - shift, torch.zeros_like(total))
        return shift.long()
