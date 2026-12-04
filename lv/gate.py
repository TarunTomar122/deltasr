"""Tile skipping (simulation): which 4x4 low-res tiles must be recomputed this frame, and what a skipped tile reuses.

Per frame t (causal):
  v      = block motion t vs t-1 (whole pixels)
  ref    = each tile's last-refreshed input, slid along v;  out = cached sharp output, slid along 4v
  active = tiles whose mean |input - ref| > tau (0-255 units), grown by `border` tiles
  active tiles take the model's new output and memory; skipped tiles keep the slid output and the slid memory
Work is counted as the active share of the dense per-frame work (the dense model is run and masked here, so this
simulates the quality of skipping; a packed tile engine is needed for real speed)."""
import torch
import torch.nn.functional as F
from .motion import block_motion, warp_int


def model_tile_tau(model, tau):
    log_scale = getattr(model, 'tile_log_scale', None)
    return tau if log_scale is None else tau * log_scale.clamp(-3, 3).exp()


def tile_mask(x, ref, tau, tile=4, border=1, straight_through=False):
    d = (x - ref).abs().mean(1, keepdim=True) * 255
    score = F.avg_pool2d(d, tile, ceil_mode=True)
    if straight_through:
        # Max on the score is the same hard halo as max on the thresholded mask.
        if border:
            score = F.max_pool2d(score, 2 * border + 1, 1, border)
        hard = score > tau
        soft = torch.sigmoid((score - tau) / 0.5)
        return hard, hard.float() + (soft - soft.detach())
    m = score > tau
    if border:
        m = F.max_pool2d(m.float(), 2 * border + 1, 1, border) > 0
    return m   # [B,1,H/tile,W/tile] bool, True = recompute


def up_mask(m, f, H, W):
    return m.repeat_interleave(f, 2).repeat_interleave(f, 3)[:, :, :H, :W]


def clear_tile_history(x, prev, rfeat, out, bank, fls, tiles):
    """Blank v4 history on the expanded refresh mask before the usual recurrent step."""
    h, w = x.shape[-2:]
    lo = up_mask(tiles, 4, h, w)
    hi = up_mask(tiles, 16, 4*h, 4*w)
    # Matching prev to x makes v4 disable flow and learned offsets on these tiles.
    return (torch.where(lo, x, prev), rfeat.masked_fill(lo, 0), out.masked_fill(hi, 0),
            [r.masked_fill(lo, 0) for r in bank], [fl.masked_fill(lo, 0) for fl in fls])


@torch.no_grad()
def _live_flow(model, x, prev, flows, t):
    if not (getattr(model, 'wide', False) or getattr(model, 'flowfuse', False)) or prev is None:
        return None
    if flows is not None:
        return flows[t:t + 1].to(x.device)
    from .flow import flow_half, get_spynet
    return flow_half(get_spynet(x.device), x, prev)


def run_clip_gated(model, lr, tau, tile=4, border=1, dev='cuda', flows=None):
    """lr: [T,3,H,W]. Returns sr [T,3,4H,4W] (cpu) and the per-frame active tile share (frame 0 = 1.0). Skipped tiles
    keep the slid previous output, memory and reconstruction features; the next frame sees the composited output."""
    tau = model_tile_tau(model, tau)
    st = model.init_state(lr[:1])
    outs, act = [], []
    prev = ref = out = None
    from .reads import Reader
    reader = Reader() if getattr(model, 'reads', False) else None
    for t in range(lr.shape[0]):
        x = lr[t:t + 1].to(dev)
        aux = reader.step(x, prev) if reader is not None else None
        H, W = x.shape[-2:]
        if t == 0:
            sr, st, _ = model.step(x, st, None, aux)
            ref, out = x, sr.clamp(0, 1)
            st = dict(st, out=out)
            act.append(1.0)
        else:
            v, _ = block_motion(x, prev)
            fl = _live_flow(model, x, prev, flows, t)
            ref_w = warp_int(ref, v)
            out_w = warp_int(out, v, scale=4)
            m = tile_mask(x, ref_w, tau, tile, border)
            sr_d, st_d, info = model.step(x, st, v, aux, fl)
            mlo = up_mask(m, tile, H, W)
            sr = torch.where(up_mask(m, 4 * tile, 4 * H, 4 * W), sr_d, out_w)
            out = sr.clamp(0, 1)
            if hasattr(model, 'gated_merge'):   # v4: no memory; bank state handled by the model
                st = model.gated_merge(st, st_d, mlo, v, x, out)
            else:
                mem = torch.where(mlo, st_d['mem'], info['mem_prev'])
                rf = st_d.get('rfeat')
                if rf is not None and st.get('rfeat') is not None:
                    rf = torch.where(mlo, rf, warp_int(st['rfeat'], v))
                st = dict(mem=mem, t=st_d['t'], prev=x, rfeat=rf, out=out)
            ref = torch.where(mlo, x, ref_w)
            act.append(float(m.float().mean()))
        outs.append(out.cpu())
        prev = x
    return torch.cat(outs), act


@torch.no_grad()
def run_clip_spiking(model, lr, tau, dev='cuda', flows=None):
    """Tile skipping + charge neurons, causal, one clip. flows: cached [T,2,H,W] or None (live SPyNet for wide/flow
    models). Returns sr [T,3,4H,4W] (cpu), simulated work fraction over all frames (frame 0 counted dense; fixed flow
    cost not included -- see bench/cost reports), active-tile share (frames >= 1)."""
    x = lr.to(dev)
    v = torch.zeros(x.shape[0], 2, -(-x.shape[2] // 8), -(-x.shape[3] // 8), dtype=torch.long, device=dev)
    fl = None
    if getattr(model, 'wide', False) or getattr(model, 'flowfuse', False):
        fl = torch.zeros(x.shape[0], 2, *x.shape[-2:], device=dev)
    for t in range(1, x.shape[0]):
        v[t] = block_motion(x[t:t + 1], x[t - 1:t])[0][0]
        if fl is not None:
            fl[t] = _live_flow(model, x[t:t + 1], x[t - 1:t], flows, t)[0]
    was = model.training
    model.eval()
    srs, _, _, hard, act = model.forward_spiking(x[None], v[None], tau, None if fl is None else fl[None])
    model.train(was)
    T = x.shape[0]
    work = (1.0 + hard * (T - 1)) / T
    return srs[0].clamp(0, 1).cpu(), work, act
