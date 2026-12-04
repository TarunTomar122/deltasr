"""Tile-skipping sweep for one checkpoint: for each tau, quality and active-tile share vs the same model with every
tile on. Sets: dev (4 held-out REDS clips), REDS4, Calm (video calls). Writes runs/<name>/gate.json."""
import argparse, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv.model import LiveVSR, build
from lv import evaluate as ev, metrics_data as md
from lv.gate import run_clip_gated, run_clip_spiking
from lv.data import load_full, DEV

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True)
p.add_argument('--name', required=True)
p.add_argument('--taus', default='1,2,3,4')
p.add_argument('--sets', default='dev,Calm')
p.add_argument('--max_frames', type=int, default=0)
p.add_argument('--data', default='assets/reds')
p.add_argument('--weights', default='auto')   # auto (= what training dev used) | ema | raw
p.add_argument('--spiking', type=int, default=1)   # also run tile skipping + charge neurons (thresholds from the checkpoint, 2 codes if untrained)
a = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
from lv.ckpt import load_eval_model
model, ck, wlabel, done_ = load_eval_model(a.ckpt, dev, a.weights)
ar = ck['args']
res = dict(args=vars(a), it=done_, weights=wlabel)
for set_ in a.sets.split(','):
    if set_ == 'dev':
        clips = [(str(c), *load_full(a.data, c, a.max_frames or None)[:2]) for c in DEV]
        y = False
    else:
        s = md.SETS[set_]; y = s['y']
        clips = [(c, *md.load_clip(set_, c, a.max_frames or None)) for c in s['clips']]
    r = {}
    dense = [float(np.mean(md.psnr_frames(ev.run_clip(model, lr, None, dev), gt, y))) for _, lr, gt in clips]
    r['dense_psnr'] = float(np.mean(dense))
    for tau in [float(t) for t in a.taus.split(',')]:
        ps, ac = [], []
        for _, lr, gt in clips:
            sr, act = run_clip_gated(model, lr, tau, dev=dev)
            ps.append(float(np.mean(md.psnr_frames(sr, gt, y)))); ac.append(float(np.mean(act)))
        r[f'tau{tau:g}'] = dict(psnr=float(np.mean(ps)), loss_db=r['dense_psnr'] - float(np.mean(ps)), active=float(np.mean(ac)),
                                clip_active={n: a_ for (n, _, _), a_ in zip(clips, ac)})
        if a.spiking:
            ps2, wk2 = [], []
            for _, lr, gt in clips:
                sr, wk, _ = run_clip_spiking(model, lr, tau, dev)
                ps2.append(float(np.mean(md.psnr_frames(sr, gt, y)))); wk2.append(wk)
            r[f'tau{tau:g}'].update(spk_psnr=float(np.mean(ps2)), spk_loss_db=r['dense_psnr'] - float(np.mean(ps2)),
                                    spk_work=float(np.mean(wk2)), spk_clip_work={n: w_ for (n, _, _), w_ in zip(clips, wk2)})
        print(set_, tau, r[f'tau{tau:g}'], flush=True)
    res[set_] = r
od = os.path.join('runs', a.name); os.makedirs(od, exist_ok=True)
json.dump(res, open(os.path.join(od, 'gate.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
