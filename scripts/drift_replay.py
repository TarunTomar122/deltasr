"""Measure repeated-frame output drift with recurrent reads enabled and ablated.

Runs lv.evaluate.settle (the trainer's own drift measurement: dev clip 240 LR frame 0 held for 30 frames, dense
LiveVSR4.step, out_drift = mean |out_t - out_t-1| in 0-255) on each checkpoint, EMA and raw weights, with g_o intact and
with g_o zeroed (out_q forward hook returns zeros, as goq_replay's 'zero' arm). Strict fp32 (TF32 off).
Also deployed spiking mode (lv.gate.run_clip_spiking on the frame held --n times, zero motion/flow) per --taus.
Also records each checkpoint's effective out_q step and sha256. Strict fp32 here; the trainer's dev eval runs with TF32 on.
usage (cluster): drift_replay.py --ckpts runs/v4-spkA3/snap_55000.pt,runs/v4/snap_55000.pt --out parity/drift-replay-A3-55k"""
import argparse, hashlib, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv.ckpt import load_eval_model
from lv.data import load_full, DEV
from lv import evaluate as ev
from lv.gate import run_clip_spiking

p = argparse.ArgumentParser()
p.add_argument('--ckpts', required=True); p.add_argument('--data', default='assets/reds')
p.add_argument('--n', type=int, default=30); p.add_argument('--taus', default='1,-1'); p.add_argument('--blank_old', type=int, default=0); p.add_argument('--weights', default='ema,raw'); p.add_argument('--device', default=''); p.add_argument('--out', required=True)
a = p.parse_args()
dev = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
out_path = os.path.join('runs', a.out + '.json'); os.makedirs(os.path.dirname(out_path), exist_ok=True)
frame = load_full(a.data, DEV[0], 1)[0][:1]   # = train.py settle_frame (dev_clips[0][1][:1])
ZERO = {'on': False}


def hook(mod, inp, out):
    return torch.zeros_like(out) if ZERO['on'] else None


res = dict(item='r23 cross drift replay (A3 g_o intact vs zeroed)', args=vars(a), rows=[])
t0 = time.time()
for path in [c for c in a.ckpts.split(',') if c]:
    sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    for w in [x for x in a.weights.split(',') if x]:
        m, ck, wl, done = load_eval_model(path, dev, w)
        m.ckpt = False; m.requires_grad_(False).eval()
        m.blank_old = bool(a.blank_old)   # older (t-2/t-4) reads blanked, latest feature / g_o / charge kept
        h = m.out_q.register_forward_hook(hook)
        row = dict(ckpt=path, sha256=sha, weights=wl, done=done, blank_old=bool(a.blank_old),
                   out_q_step_effective=float(m.out_q.step.detach().abs() + 1e-6))
        for arm in ('intact', 'zero'):
            ZERO['on'] = arm == 'zero'
            s = ev.settle(m, frame, a.n, dev)
            row[arm] = dict(out_drift_last=s['out_drift'][-1], out_drift_last5=float(sum(s['out_drift'][-5:]) / 5),
                            neurons_changed_last=s['neurons_changed'][-1], rec_changed_last=(s['rec_changed'][-1] if s['rec_changed'] else None),
                            out_drift=[round(x, 4) for x in s['out_drift']])
        ZERO['on'] = False
        # deployed spiking mode on the same held frame (block motion 0, tile skipping + charge neurons, cached flow 0)
        for tau in [float(t) for t in a.taus.split(',') if t]:
            for arm in ('intact', 'zero'):
                ZERO['on'] = arm == 'zero'
                with torch.no_grad():
                    sr, wk, ac = run_clip_spiking(m, frame.repeat(a.n, 1, 1, 1), tau, dev, torch.zeros(a.n, 2, *frame.shape[-2:]).to(dev))
                d = [(sr[t] - sr[t - 1]).abs().mean().item() * 255 for t in range(1, a.n)]
                row[f'spk_tau{tau:g}_{arm}'] = dict(out_drift_last=d[-1], out_drift_last5=float(sum(d[-5:]) / 5), work=wk,
                                                    active=ac, out_drift=[round(x, 4) for x in d])
            ZERO['on'] = False
            print(f"  spiking tau {tau:g}: drift intact {row[f'spk_tau{tau:g}_intact']['out_drift_last']:.4f} zero "
                  f"{row[f'spk_tau{tau:g}_zero']['out_drift_last']:.4f} work {row[f'spk_tau{tau:g}_intact']['work']:.3f}", flush=True)
        h.remove()
        i, z = row['intact']['out_drift_last'], row['zero']['out_drift_last']
        row['zero_over_intact'] = z / i if i > 0 else None
        res['rows'].append(row)
        print(path, wl, f"step {row['out_q_step_effective']:.3g} drift intact {i:.4f} zero {z:.4f}", flush=True)
res['min'] = (time.time() - t0) / 60
json.dump(res, open(out_path, 'w'), indent=1)
print('wrote', out_path)
