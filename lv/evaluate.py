"""Causal evaluation: frames go in one at a time; frame t is produced before frame t+1 is read.

- quality(model, clips): per-frame PSNR/SSIM (mmagic protocol, via lv.metrics_data) averaged per clip then over clips.
- settle(model, frame): feed one frame N times; per frame, the fraction of memory codes and of all neuron (conv-input)
  codes that changed since the previous frame.
- causality_check(model, lr): perturbing frames > t must leave outputs <= t bit-identical."""
import numpy as np
import torch
from . import metrics_data as md
from .motion import block_motion, Trajectory
from .reads import Reader
from .quant import ActQ


@torch.no_grad()
def run_clip(model, lr, mv=None, dev='cuda', flows=None):
    """lr: [T,3,H,W]; mv: [T,2,hb,wb] or None (computed causally from frames t-1, t). Returns sr [T,3,4H,4W] on cpu."""
    st = model.init_state(lr[:1])
    outs = []
    prev = None
    traj = Trajectory() if getattr(model, 'traj', False) else None
    reader = Reader() if getattr(model, 'reads', False) else None
    for t in range(lr.shape[0]):
        x = lr[t:t + 1].to(dev)
        aux = reader.step(x, prev) if reader is not None else None
        fl = None
        if (getattr(model, 'flowfuse', False) or getattr(model, 'wide', False)) and t > 0:
            if flows is not None:
                fl = flows[t:t + 1].to(dev)
            else:   # live causal flow from frames t-1 and t, shared frozen SPyNet on the same device
                from .flow import flow_half, get_spynet
                fl = flow_half(get_spynet(x.device), x, prev)
        if t == 0:
            v = None
        elif traj is not None:
            v = traj.step(x, prev)
        elif mv is not None:
            v = mv[t:t + 1].to(dev)
        else:
            v, _ = block_motion(x, prev)
        sr, st, _ = model.step(x, st, v, aux, fl)
        outs.append(sr.clamp(0, 1).cpu())
        prev = x
    return torch.cat(outs)


@torch.no_grad()
def quality(model, clips, y=False, dev='cuda', ssim=False):
    """clips: list of (name, lr [T,3,H,W], gt [T,3,4H,4W], mv or None)."""
    res = {}
    for item in clips:
        name, lr, gt, mv = item[:4]
        sr = run_clip(model, lr, mv, dev, item[4] if len(item) > 4 else None)
        r = dict(psnr=float(np.mean(md.psnr_frames(sr, gt, y))), frames=lr.shape[0])
        if ssim:
            r['ssim'] = float(np.mean(md.ssim_frames(sr, gt, y)))
        res[name] = r
    res['mean_psnr'] = float(np.mean([r['psnr'] for k, r in res.items() if k != 'mean_psnr']))
    return res


@torch.no_grad()
def settle(model, frame, n=30, dev='cuda'):
    """frame: [1,3,H,W] fed n times (static input: zero block motion and, for flow models, zero flow). Returns per-frame
    fractions of changed memory codes, changed neuron codes and changed reconstruction-feature codes, plus the output
    drift (mean |output_t - output_t-1|, 0-255) -- measured separately, since output feedback can keep changing even
    when the memory has settled."""
    mq = getattr(model, 'mem_q', None)   # v4 has no memory: memory-change entries are None
    aqs = [m for m in model.modules() if isinstance(m, ActQ) and m is not mq]
    prev, cur = {}, {}
    hooks = [m.register_forward_hook(lambda m, i, o: cur.__setitem__(m, m.codes(i[0]))) for m in aqs]
    st = model.init_state(frame)
    x = frame.to(dev)
    mem_prev, mem_ch, neu_ch, rec_ch, drift = None, [], [], [], []
    zero = torch.zeros(1, 2, -(-x.shape[2] // 8), -(-x.shape[3] // 8), dtype=torch.long, device=dev)
    zflow = torch.zeros(1, 2, *x.shape[-2:], device=dev) if (getattr(model, 'wide', False) or
                                                             getattr(model, 'flowfuse', False)) else None
    sr_prev = rf_prev = None
    for t in range(n):
        cur.clear()
        sr, st, info = model.step(x, st, None if t == 0 else zero, None, None if t == 0 else zflow)
        if st.get('out', None) is None and getattr(model, 'wide', False):
            st = dict(st, out=sr.clamp(0, 1))
        mc = mq.codes(info['mem']) if info.get('mem') is not None else None
        rf = st.get('rfeat')
        rfc = model.up1.aq.codes(rf) if rf is not None else None
        if t > 0:
            mem_ch.append(float((mc != mem_prev).float().mean()) if mc is not None else None)
            both = [m for m in aqs if m in cur and m in prev]
            ch = sum(float((cur[m] != prev[m]).sum()) for m in both)
            tot = sum(cur[m].numel() for m in both)
            neu_ch.append(ch / tot)
            if rfc is not None and rf_prev is not None:
                rec_ch.append(float((rfc != rf_prev).float().mean()))
            drift.append(float((sr.clamp(0, 1) - sr_prev).abs().mean() * 255))
        mem_prev, prev, rf_prev, sr_prev = mc, dict(cur), rfc, sr.clamp(0, 1)
    for h in hooks:
        h.remove()
    return dict(mem_changed=mem_ch, neurons_changed=neu_ch, rec_changed=rec_ch, out_drift=drift)


@torch.no_grad()
def causality_check(model, lr, t_cut=None, dev='cuda'):
    T = lr.shape[0]
    t_cut = t_cut or T // 2
    a = run_clip(model, lr, None, dev)
    lr2 = lr.clone()
    lr2[t_cut + 1:] = torch.rand_like(lr2[t_cut + 1:])
    b = run_clip(model, lr2, None, dev)
    return bool(torch.equal(a[:t_cut + 1], b[:t_cut + 1]))
