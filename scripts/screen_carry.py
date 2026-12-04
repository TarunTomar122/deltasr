"""Motion matching around composed flow for alternate recurrent reads."""

import torch
import torch.nn.functional as F

from lv.flow import flow_warp


def match_refine(ref, supp, G, R, P=5, tie=1e-3, return_cost=False):
    """Direct match around the composed position: d in [-R, R]^2, cost = box-summed (PxP) RGB SAD (0-255) of ref vs supp
    sampled bilinearly at p + G + d (+ tie * |d|_1, prefers the composed position on flat cost). Returns (integer-only
    flow, sub-pixel flow): parabola fit per axis through the costs at d* -/+ 1 (no refinement at the window edge).
    return_cost=True (LiveVSR6 pick ranking) also returns the winning cost c0 [B,1,H,W] (box SAD + tie term); the two
    flows are unchanged."""
    n = 2 * R + 1
    costs = []
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            off = torch.tensor([dx, dy], dtype=G.dtype, device=G.device).view(1, 2, 1, 1)
            s = flow_warp(supp, G + off)
            e = (ref - s).abs().sum(1, keepdim=True) * 255
            costs.append(F.avg_pool2d(e, P, 1, P // 2, count_include_pad=False) * P * P + tie * (abs(dx) + abs(dy)))
    C = torch.cat(costs, 1)                                     # [B, n*n, H, W], index = (dy+R)*n + (dx+R)
    return match_select(C, G, R, return_cost)


def match_select(C, G, R, return_cost=False):
    """match_refine's selection on the cost volume C [B, n*n, H, W] (index (dy+R)*n + (dx+R)): first argmin, parabola
    sub-pixel step per axis (none at the window edge)."""
    n = 2 * R + 1
    i = C.argmin(1, keepdim=True)
    iy, ix = i // n, i % n
    c0 = C.gather(1, i)

    def nb(jy, jx):
        return C.gather(1, (jy.clamp(0, n - 1) * n + jx.clamp(0, n - 1)))

    def para(cm, cp, inner):
        den = cm - 2 * c0 + cp
        s = torch.where(den > 1e-9, 0.5 * (cm - cp) / den.clamp(min=1e-9), torch.zeros_like(den)).clamp(-0.5, 0.5)
        return s * inner.to(s.dtype)

    sx = para(nb(iy, ix - 1), nb(iy, ix + 1), (ix > 0) & (ix < n - 1))
    sy = para(nb(iy - 1, ix), nb(iy + 1, ix), (iy > 0) & (iy < n - 1))
    d_int = torch.cat([ix - R, iy - R], 1).to(G.dtype)
    if return_cost:
        return G + d_int, G + d_int + torch.cat([sx, sy], 1), c0
    return G + d_int, G + d_int + torch.cat([sx, sy], 1)


def match_costs_batched(ref, supp, G, R, P=5, tie=1e-3):
    """match_refine's cost volume with the (2R+1)^2 offsets folded into the batch axis: one bilinear sample, one
    channel sum, one box filter for all offsets (instead of a Python loop of (2R+1)^2 x ~5 small kernels). Same
    elementwise arithmetic per offset as the loop (bit-identical: scripts/test_v6.py). Returns C [B, n*n, H, W]
    (a permuted view)."""
    n = 2 * R + 1
    B, Cc, H, W = supp.shape
    offs = [(dx, dy) for dy in range(-R, R + 1) for dx in range(-R, R + 1)]
    off = torch.tensor(offs, dtype=G.dtype, device=G.device).view(n * n, 1, 2, 1, 1)
    tiev = torch.tensor([tie * (abs(dx) + abs(dy)) for dx, dy in offs], dtype=torch.float32, device=G.device)
    Gb = (G[None] + off).reshape(n * n * B, 2, H, W)
    s = flow_warp(supp[None].expand(n * n, B, Cc, H, W).reshape(n * n * B, Cc, H, W), Gb)
    e = (ref[None] - s.view(n * n, B, Cc, H, W)).abs().sum(2, keepdim=True) * 255
    c = F.avg_pool2d(e.view(n * n * B, 1, H, W), P, 1, P // 2, count_include_pad=False) * P * P
    c = c.view(n * n, B, H, W) + tiev.to(c.dtype).view(n * n, 1, 1, 1)
    return c.permute(1, 0, 2, 3)


def match_refine_multi(ref, supps, Gs, Rs, P=5, tie=1e-3):
    """match_refine(ref, supps[i], Gs[i], Rs[i], P, tie, return_cost=True) for every i, batched: one batched cost
    volume (match_costs_batched) + one selection per distinct radius, all candidates of that radius stacked along the
    batch axis. Returns [(integer flow, sub-pixel flow, c0)] in input order, bit-identical to the per-candidate calls."""
    out = [None] * len(supps)
    B = ref.shape[0]
    for R in sorted(set(Rs)):
        ids = [i for i, r in enumerate(Rs) if r == R]
        A = len(ids)
        G = torch.cat([Gs[i] for i in ids])
        C = match_costs_batched(ref.repeat(A, 1, 1, 1), torch.cat([supps[i] for i in ids]), G, R, P, tie)
        gi, g, c0 = match_select(C, G, R, True)
        for k, i in enumerate(ids):
            out[i] = (gi[k * B:(k + 1) * B], g[k * B:(k + 1) * B], c0[k * B:(k + 1) * B])
    return out
