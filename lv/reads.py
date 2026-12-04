"""Direct reads of the original low-res frames along motion trajectories .

For every pixel of frame t we follow its block's sub-pixel motion back 1 and 8 frames (composing the per-frame block
motion fields along the path) and read the 4 neighbouring RGB samples of the original LR frame there, plus the
fractional phase, the match confidence and a valid flag: 16 planes per age, 32 in all. Nothing is resampled or
blurred; on still content the reads are the same pixels every frame, so they settle exactly."""
import math
import torch
from .motion import block_motion_frac, BLOCK

AGES = (1, 8)
N_PLANES = 16 * len(AGES)


class Reader:
    def __init__(self, ages=AGES, sigma=4.0 / 255):
        self.ages, self.sigma = ages, sigma
        self.frames, self.fields, self.confs = [], [], []   # newest last

    def _gather(self, img, y, x):
        N, C, H, W = img.shape
        inside = (y >= 0) & (y <= H - 1) & (x >= 0) & (x <= W - 1)
        idx = (y.clamp(0, H - 1) * W + x.clamp(0, W - 1)).reshape(N, 1, -1).expand(N, C, -1)
        v = img.reshape(N, C, H * W).gather(2, idx).reshape(N, C, *y.shape[-2:])
        return v * inside[:, None].to(v.dtype), inside

    @torch.no_grad()
    def step(self, cur, prev=None):
        """cur: [N,3,H,W] frame t; prev: frame t-1 (None at t=0). Returns [N, 32, H, W]."""
        N, _, H, W = cur.shape
        if prev is not None:
            vec, frac, ok = block_motion_frac(cur, prev)
            disp = vec.to(cur.dtype) + frac
            conf = torch.exp(-block_motion_frac.last_sad / self.sigma)[:, None]
            self.fields.append(disp); self.confs.append(conf)
        self.frames.append(cur)
        keep = max(self.ages) + 1
        self.frames, self.fields, self.confs = self.frames[-keep:], self.fields[-(keep - 1):], self.confs[-(keep - 1):]
        yy = torch.arange(H, device=cur.device, dtype=cur.dtype)[None, :, None].expand(N, H, W)
        xx = torch.arange(W, device=cur.device, dtype=cur.dtype)[None, None, :].expand(N, H, W)
        out = []
        for age in self.ages:
            if len(self.frames) <= age:
                out.append(torch.zeros(N, 16, H, W, device=cur.device, dtype=cur.dtype)); continue
            py, px = yy.clone(), xx.clone()
            c = torch.ones(N, H, W, device=cur.device, dtype=cur.dtype)
            for j in range(age):                     # field[-1-j] maps frame t-j to frame t-j-1
                f, cf = self.fields[-1 - j], self.confs[-1 - j]
                hb, wb = f.shape[-2:]
                by = torch.div(py.round().long().clamp(0, H - 1), BLOCK, rounding_mode='floor').clamp(0, hb - 1)
                bx = torch.div(px.round().long().clamp(0, W - 1), BLOCK, rounding_mode='floor').clamp(0, wb - 1)
                idx = (by * wb + bx).reshape(N, 1, -1)
                d = f.reshape(N, 2, hb * wb).gather(2, idx.expand(N, 2, -1)).reshape(N, 2, H, W)
                cc = cf.reshape(N, 1, hb * wb).gather(2, idx).reshape(N, H, W)
                py, px, c = py + d[:, 0], px + d[:, 1], torch.minimum(c, cc)
            img = self.frames[-1 - age]
            y0, x0 = py.floor(), px.floor()
            fy, fx = py - y0, px - x0
            y0, x0 = y0.long(), x0.long()
            samples, valid = [], torch.ones_like(c, dtype=torch.bool)
            for dy in (0, 1):
                for dx in (0, 1):
                    v, ins = self._gather(img, y0 + dy, x0 + dx)
                    samples.append(v); valid = valid & ins
            vf = valid.to(cur.dtype)
            planes = torch.cat(samples + [fy[:, None] * vf[:, None], fx[:, None] * vf[:, None], (c * vf)[:, None],
                                          vf[:, None]], 1)
            out.append(planes * vf[:, None])
        return torch.cat(out, 1)
