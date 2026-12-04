"""What does reaching the 90 G average cost in quality?

For a checkpoint (EMA weights by default) and the 4 dev clips (100 frames, cached flow, memory reset per clip), run the
spiking path with tile threshold tau (0-255 units; -1 = every tile active) and one charge threshold k for every input
channel (codes; 1 = exact). Report per clip and mean: PSNR (uint8 RGB), work fraction of the recurrent student
(events x fan-out / dense, frames >= 1), active-tile share, and the average G per frame over the clip:
  (frame 0 dense + sum_t>=1 [SPyNet + student x work_t]) / frames.
Dense reference = tau -1, k 1 (exactly equal to the dense model after the layout fix). Writes runs/<out>.json.
Per frame (r16 bar '<= 116 G every frame incl. resets'): each clip also records work_frames (hard work fraction of every
recurrent frame t >= 1, read from the charge context right after each spiking step; the forward itself is untouched)
and g_frames (frame 0 = reset: g_reset; t >= 1: g_flow + g_student x work_t), with g_frame_max per clip and per row.
--theta_fill X (dry runs only): set every threshold to X before reading the checkpoint's thresholds, so 'tau:L' scores X.
The JSON records the scored file's full sha256 ('sha256', hashed before loading, as pair_replay.py) and its step ('done'),
so scripts/gate_summary.py can check that the priced file is the one its trainer logged.
usage: price90.py --ckpt runs/v3s-int/snap_25000.pt --out price90-25k"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv.ckpt import load_eval_model
from lv.data import load_full, load_flow, DEV
from lv.motion import block_motion
from lv import metrics_data as md
from lv import charge as ch

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True)
p.add_argument('--weights', default='auto'); p.add_argument('--frames', type=int, default=100)
p.add_argument('--data', default='assets/reds')
p.add_argument('--grid', default='-1:1,-1:2,-1:4,1:1,2:1,3:1,1:2,2:2,3:2,1:4,2:4,3:4')   # tau:k pairs
p.add_argument('--g_student', type=float, default=109.8261504); p.add_argument('--g_flow', type=float, default=4.9120344)
p.add_argument('--g_reset', type=float, default=-1)   # frame-0 (reset) cost; -1 = g_student (old behaviour). v4: 104.385
p.add_argument('--theta_fill', type=float, default=-1)   # > 0: dry run, every threshold set to this before 'L' is read
p.add_argument('--device', default='cuda')               # cpu only for local tests on assets/reds_fake
a = p.parse_args()
dev = a.device
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False


def sha256(f):   # = pair_replay.sha256 (full hex digest of the file as scored)
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


ck_sha = sha256(a.ckpt)
m, ck, wl, done = load_eval_model(a.ckpt, dev, a.weights); m.ckpt = False
clips = []
for c in DEV:
    lr, hr, _ = load_full(a.data, c, a.frames)
    fl = load_flow(a.data, c, a.frames)
    x = lr.to(dev); T = x.shape[0]
    v = torch.zeros(T, 2, -(-x.shape[2] // 8), -(-x.shape[3] // 8), dtype=torch.long, device=dev)
    for t in range(1, T):
        v[t] = block_motion(x[t:t + 1], x[t - 1:t])[0][0]
    clips.append((c, x, hr, v, fl.to(dev)))
thetas = [q for q in m.modules() if hasattr(q, 'theta')]
res = dict(ckpt=a.ckpt, sha256=ck_sha, weights=wl, done=done, frames=a.frames, rows=[])
if a.theta_fill > 0:
    for q in thetas:
        q.theta.data.fill_(a.theta_fill)
    res['theta_fill'] = a.theta_fill
# per-frame work: wrap the instance's spiking step (forward_spiking calls self._step_spk once per frame t >= 1 and
# then reads ch.CX.cost_hard / ch.CX.dense of that frame); the wrapper only reads them, so every output is unchanged
FRAMES = []
_step_spk0 = m._step_spk


def _step_spk_rec(*args_):
    out_ = _step_spk0(*args_)
    FRAMES.append((float(ch.CX.cost_hard), float(ch.CX.dense)))
    return out_


m._step_spk = _step_spk_rec
theta0 = [q.theta.data.clone() for q in thetas]   # the checkpoint's (possibly learned) thresholds
res['theta_ckpt'] = dict(n=len(thetas), mean=float(torch.cat([t.flatten() for t in theta0]).mean()) if thetas else None,
                         min=float(min(t.min() for t in theta0)) if thetas else None,
                         max=float(max(t.max() for t in theta0)) if thetas else None)
for pair in a.grid.split(','):   # 'tau:k' fills every theta with k; 'tau:L' scores the checkpoint's own thresholds
    tau, kk = float(pair.split(':')[0]), pair.split(':')[1]
    k = kk if kk == 'L' else float(kk)
    for q, t0 in zip(thetas, theta0):
        if k == 'L':
            q.theta.data.copy_(t0)
        else:
            q.theta.data.fill_(k)
    t0 = time.time(); row = dict(tau=tau, k=k, clips={})
    for c, x, hr, v, fl in clips:
        FRAMES.clear()
        with torch.no_grad():
            ys, _, _, hard, act = m.forward_spiking(x[None], v[None], tau=tau, flows=fl[None])
        pf = [float(q) for q in md.psnr_frames(ys[0].clamp(0, 1).cpu(), hr)]
        ps = float(np.mean(pf))
        T = x.shape[0]
        g0 = a.g_reset if a.g_reset > 0 else a.g_student
        g = (g0 + (T - 1) * (a.g_flow + a.g_student * hard)) / T
        row['clips'][str(c)] = dict(psnr=ps, f75_99=float(np.mean(pf[75:])) if T > 75 else None, work=hard, active=act,
                                    g_avg=g, psnr_frames=pf)
        if len(FRAMES) == T - 1:
            wf = [h_ / max(d_, 1.0) for h_, d_ in FRAMES]
            gf = [g0] + [a.g_flow + a.g_student * w_ for w_ in wf]
            row['clips'][str(c)].update(work_frames=wf, g_frames=gf, g_frame_max=max(gf),
                                        g_frame_argmax=int(np.argmax(gf)))
    for key in ('psnr', 'work', 'active', 'g_avg'):
        row[key] = float(np.mean([r[key] for r in row['clips'].values()]))
    row['g_avg_max_clip'] = max(r['g_avg'] for r in row['clips'].values())
    if all('g_frame_max' in r for r in row['clips'].values()):
        row['g_frame_max'] = max(r['g_frame_max'] for r in row['clips'].values())
        row['frames_le_116'] = row['g_frame_max'] <= 116
    if all(r['f75_99'] is not None for r in row['clips'].values()):
        row['f75_99'] = float(np.mean([r['f75_99'] for r in row['clips'].values()]))
    row['s'] = round(time.time() - t0, 1)
    res['rows'].append(row)
    print(json.dumps({k_: row.get(k_) for k_ in ('tau', 'k', 'psnr', 'work', 'active', 'g_avg', 'g_avg_max_clip', 'g_frame_max', 's')}), flush=True)
ref = next(r for r in res['rows'] if r['tau'] < 0 and r['k'] == 1.0)
for r in res['rows']:
    r['loss_db'] = ref['psnr'] - r['psnr']
ok = [r for r in res['rows'] if r['g_avg'] <= 90 and r['g_avg_max_clip'] <= 90]   # r16: every clip <= 90 G
res['best_at_90'] = min(ok, key=lambda r: r['loss_db']) if ok else None
print('best at <= 90 G:', json.dumps({k_: res['best_at_90'][k_] for k_ in ('tau', 'k', 'psnr', 'loss_db', 'g_avg')}) if ok else 'unreached')
fm = [r['g_frame_max'] for r in res['rows'] if 'g_frame_max' in r]
res['g_frame_max_all_rows'] = max(fm) if fm else None
json.dump(res, open(os.path.join('runs', a.out + '.json'), 'w'), indent=1)
