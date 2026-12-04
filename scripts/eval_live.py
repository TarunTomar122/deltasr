"""Full causal evaluation of a checkpoint (or bicubic with --bicubic): REDS4 (RGB), Vid4 BI (Y), video calls (Y).
Motion is computed causally from frames t-1 and t. Also: MACs per 180x320 frame (dense, every tile on), the causality
check, and the settle test. Writes runs/<name>/eval.json."""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv.model import LiveVSR, build
from lv import evaluate as ev, metrics_data as md
from lv.macs import MacCounter

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default='')
p.add_argument('--name', required=True)
p.add_argument('--sets', default='REDS4,Vid4BI,Calm')
p.add_argument('--bicubic', type=int, default=0)
p.add_argument('--max_frames', type=int, default=0)
p.add_argument('--weights', default='auto')   # auto (= what training dev used) | ema | raw
a = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
res = dict(args=vars(a))
if not a.bicubic:
    from lv.ckpt import load_eval_model
    model, ck, wlabel, done_ = load_eval_model(a.ckpt, dev, a.weights)
    ar = ck['args']
    res['it'] = done_; res['weights'] = wlabel
    # per-frame cost (dense, every tile on): frame 0 and a recurrent frame separately, plus live SPyNet on recurrent
    # frames; the 116 G cap applies to the maximum single frame, not an average
    from lv.flow import get_spynet
    per = []
    mc = MacCounter(model)
    uses_flow = bool(getattr(model, 'wide', False) or getattr(model, 'flowfuse', False))
    ms = MacCounter(get_spynet(dev)) if uses_flow else None
    xs = torch.rand(3, 3, 180, 320)
    with torch.no_grad():
        for t in range(3):
            mc.reset()
            if ms is not None:
                ms.reset()
            ev.run_clip(model, xs[:t + 1], None, dev)          # frames 0..t; keep only the last frame's increment
            per.append(mc.total + (ms.total if ms is not None else 0))
    inc = [per[0]] + [per[i] - per[i - 1] for i in range(1, 3)]
    res['gmacs'] = dict(frame0=inc[0] / 1e9, recurrent=inc[2] / 1e9, max_single_frame=max(inc) / 1e9,
                        includes_spynet=uses_flow, cap_116_ok=max(inc) / 1e9 <= 116.0)
    mc.remove()
    if ms is not None:
        ms.remove()
    lr0, _ = md.load_clip('REDS4', '000', 12)
    res['causal'] = ev.causality_check(model, lr0, 5, dev)
    res['settle'] = ev.settle(model, lr0[:1], 30, dev)
for set_ in a.sets.split(','):
    s = md.SETS[set_]
    out = {}
    for clip in s['clips']:
        lr, gt = md.load_clip(set_, clip, a.max_frames or None)
        if a.bicubic:
            sr = F.interpolate(lr, scale_factor=4, mode='bicubic', align_corners=False).clamp(0, 1)
        else:
            sr = ev.run_clip(model, lr, None, dev)
        out[clip] = dict(psnr=float(np.mean(md.psnr_frames(sr, gt, s['y']))),
                         ssim=float(np.mean(md.ssim_frames(sr, gt, s['y']))), frames=lr.shape[0])
        print(set_, clip, out[clip], flush=True)
    res[set_] = dict(clips=out, psnr=float(np.mean([v['psnr'] for v in out.values()])),
                     ssim=float(np.mean([v['ssim'] for v in out.values()])))
    print(set_, res[set_]['psnr'], res[set_]['ssim'], flush=True)
od = os.path.join('runs', a.name); os.makedirs(od, exist_ok=True)
json.dump(res, open(os.path.join(od, 'eval.json'), 'w'), indent=1)
print(json.dumps({k: (v['psnr'] if isinstance(v, dict) and 'psnr' in v else v) for k, v in res.items() if k != 'settle'}))
