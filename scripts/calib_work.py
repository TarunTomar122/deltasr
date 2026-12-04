"""Calibrate the hinge work target for spiking training .

For a checkpoint (EMA and raw weights), set every charge threshold to k (default 2 codes) and the tile threshold to tau
(default 1), then measure the normalised hard work (events x fan-out / dense, frames >= 1: the quantity train.py logs as
work_hard and price90.py reports as work) and the soft work (work_soft):
  train: N batches of training windows drawn exactly as train.py draws them (REDSWindows with the checkpoint's T, crop,
         p_rep, seed and flow source; samples done*batch .. = the windows a fork from this checkpoint trains on first),
         training mode, no gradients, bf16 autocast on cuda (as the trainer), TF32 on (as the trainer);
  dev:   the 4 dev clips x --dev_frames frames, as price90.py (eval mode, fp32, TF32 off); also under bf16 for reference.
Prints target_train = train_mean_hard + (dev_target - dev_mean_hard): the training-window target whose dev equivalent
is dev_target (0.76 at v4 50k EMA, tau 1, k 2 = 86.4 G). Writes runs/<out>.json.
usage: calib_work.py --ckpt runs/v4/snap_50000.pt --out parity/calib-work-v4-50k"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.data import DataLoader
from lv.ckpt import load_eval_model
from lv.data import REDSWindows, DEV
from lv.motion import block_motion

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default='runs/v4/snap_50000.pt')
p.add_argument('--weights', default='both')            # ema | raw | both
p.add_argument('--n_batches', type=int, default=200)
p.add_argument('--batch', type=int, default=-1)        # -1 = the checkpoint's training batch size
p.add_argument('--start', type=int, default=-1)        # first sample index; -1 = done * batch (as a fork resumes)
p.add_argument('--data', default='assets/reds')        # training windows (same clip set as the trainer's --data)
p.add_argument('--dev_data', default='')               # dev clips ('' = --data)
p.add_argument('--dev_clips', default=','.join(str(c) for c in DEV))
p.add_argument('--dev_frames', type=int, default=100)
p.add_argument('--dev_target', type=float, default=0.76)
p.add_argument('--k', type=float, default=2.0)
p.add_argument('--tau', type=float, default=1.0)
p.add_argument('--amp', type=int, default=1)           # bf16 autocast on the training windows (cuda only, as train.py)
p.add_argument('--workers', type=int, default=4)
p.add_argument('--out', default='parity/calib-work-v4-50k')
p.add_argument('--device', default='cuda')
a = p.parse_args()
dev = a.device
if dev.startswith('cuda') and not torch.cuda.is_available():
    sys.exit('no cuda device: pass --device cpu')
ck_args = torch.load(a.ckpt, map_location='cpu', weights_only=False)
ar, done = ck_args['args'], int(ck_args['done']) if 'done' in ck_args else int(ck_args['it'])
del ck_args
B = a.batch if a.batch > 0 else int(ar.get('batch', 8))
start = a.start if a.start >= 0 else done * B
NB = int(ar.get('burn_in', 0))
use_flow = bool(ar.get('flowfuse') or ar.get('wide') or ar.get('arch') in ('v4', 'v5'))
ds = REDSWindows(a.data, T=int(ar.get('T', 15)) + NB, crop=int(ar.get('crop', 64)), p_rep=float(ar.get('p_rep', 0.2)),
                 seed=int(ar.get('seed', 0)) * 1000003, flow=ar.get('flow_src', 'lr') if use_flow else '', teacher=0,
                 hr_from=NB)
draw = dict(T=ds.T, crop=ds.crop, p_rep=ds.p_rep, seed=ds.seed, flow=ds.flow_src, batch=B, start_sample=start,
            n_batches=a.n_batches, train_clips=len(ds.ids), data=a.data)
print('training windows:', json.dumps(draw), flush=True)
assert ds.ids, f'no training clips under {a.data}'


def set_k(m):
    n = 0
    for q in m.modules():
        if hasattr(q, 'theta'):
            q.theta.data.fill_(a.k); n += 1
    return n


def stats(v):
    v = np.asarray(v, dtype=np.float64)
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                se=float(v.std(ddof=1) / len(v) ** 0.5) if len(v) > 1 else 0.0, min=float(v.min()), max=float(v.max()),
                n=len(v))


def train_windows(m):
    """Per-batch normalised hard / soft work on the training stream (train.py's forward_spiking call)."""
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    m.train()
    dl = DataLoader(ds, batch_size=B, sampler=range(start, start + a.n_batches * B), num_workers=a.workers)
    hard, soft, act, rep = [], [], [], []
    amp = bool(a.amp) and dev.startswith('cuda')
    t0 = time.time()
    with torch.no_grad():
        for i, batch in enumerate(dl):
            lr, hr, mv, rp = batch[:4]
            fl = batch[4].to(dev) if use_flow else None
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                _, _, ws, wh, ac = m.forward_spiking(lr.to(dev), mv.to(dev), a.tau, fl)
            hard.append(float(wh)); soft.append(float(ws)); act.append(float(ac)); rep.append(float(rp.float().mean()))
            if i % 50 == 0:
                print(f'  batch {i}: hard {wh:.4f} soft {float(ws):.4f} active {ac:.3f} ({time.time() - t0:.0f} s)',
                      flush=True)
    return dict(hard=stats(hard), soft=stats(soft), active=stats(act), rep_share=float(np.mean(rep)),
                hard_rep_free=stats([h for h, r in zip(hard, rep) if r == 0.0]) if any(r == 0.0 for r in rep) else None,
                per_batch_hard=hard, per_batch_soft=soft, s=round(time.time() - t0, 1))


def load_dev(root, c, n):
    """LR frames, flow and block motion for one dev clip (as price90.py; HR not needed)."""
    d = os.path.join(root, f'{int(c):03d}')
    lr = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(d, 'lr.npy'), mmap_mode='r')[:n]))
    x = (lr.permute(0, 3, 1, 2).float() / 255).to(dev)
    fl = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(d, 'flow.npy'), mmap_mode='r')[:n]).astype(np.float32))
    T = x.shape[0]
    v = torch.zeros(T, 2, -(-x.shape[2] // 8), -(-x.shape[3] // 8), dtype=torch.long, device=dev)
    for t in range(1, T):
        v[t] = block_motion(x[t:t + 1], x[t - 1:t])[0][0]
    return x, v, fl.to(dev)


dev_root = a.dev_data or a.data
dev_clips = [(c, *load_dev(dev_root, c, a.dev_frames)) for c in a.dev_clips.split(',')]


def dev_work(m, bf16):
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False   # as price90.py
    m.eval()
    out = {}
    with torch.no_grad():
        for c, x, v, fl in dev_clips:
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                _, _, ws, wh, ac = m.forward_spiking(x[None], v[None], tau=a.tau, flows=fl[None])
            out[c] = dict(hard=float(wh), soft=float(ws), active=float(ac))
    return dict(clips=out, mean_hard=float(np.mean([r['hard'] for r in out.values()])),
                mean_soft=float(np.mean([r['soft'] for r in out.values()])))


res = dict(ckpt=a.ckpt, done=done, k=a.k, tau=a.tau, dev_target=a.dev_target, draw=draw, dev_data=dev_root,
           dev_frames=a.dev_frames, amp_train=bool(a.amp) and dev.startswith('cuda'), weights={})
for w in (('ema', 'raw') if a.weights == 'both' else (a.weights,)):
    m, _, label, _ = load_eval_model(a.ckpt, dev, w)
    m.ckpt = False
    n_th = set_k(m)
    print(f'[{label}] {n_th} threshold vectors set to k={a.k}, tau={a.tau}', flush=True)
    r = dict(label=label)
    r['dev_fp32'] = dev_work(m, False)
    print(f'[{label}] dev fp32 mean hard {r["dev_fp32"]["mean_hard"]:.4f} soft {r["dev_fp32"]["mean_soft"]:.4f}',
          json.dumps({c: round(v['hard'], 4) for c, v in r['dev_fp32']['clips'].items()}), flush=True)
    if dev.startswith('cuda'):
        r['dev_bf16'] = dev_work(m, True)
        print(f'[{label}] dev bf16 mean hard {r["dev_bf16"]["mean_hard"]:.4f}', flush=True)
    r['train'] = train_windows(m)
    th, dh = r['train']['hard']['mean'], r['dev_fp32']['mean_hard']
    r['target_train'] = th + (a.dev_target - dh)
    r['train_minus_dev_hard'] = th - dh
    r['soft_minus_hard_train'] = r['train']['soft']['mean'] - th
    print(f'[{label}] train hard {th:.4f} +- {r["train"]["hard"]["std"]:.4f} (se {r["train"]["hard"]["se"]:.4f}), '
          f'soft {r["train"]["soft"]["mean"]:.4f} +- {r["train"]["soft"]["std"]:.4f}, rep share '
          f'{r["train"]["rep_share"]:.3f}; dev hard {dh:.4f} -> target_train = {r["target_train"]:.4f}', flush=True)
    res['weights'][label] = r
    del m
os.makedirs(os.path.dirname(os.path.join('runs', a.out)) or 'runs', exist_ok=True)
json.dump(res, open(os.path.join('runs', a.out + '.json'), 'w'), indent=1)
print('wrote', os.path.join('runs', a.out + '.json'))
for lab, r in res['weights'].items():
    print(f'target_train[{lab}] = {r["target_train"]:.4f}')
