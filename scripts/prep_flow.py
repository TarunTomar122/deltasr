"""Cache SPyNet flow for every REDS clip: flow.npy [100,2,180,320] float16 (current-to-previous, LR pixels, half-LR
SPyNet; frame 0 = 0) and, for the oracle arm, flow_sharp.npy (SPyNet on the sharp 720p frames, resized to LR, /4)."""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv.flow import load_spynet, flow_half

root, ck = sys.argv[1], sys.argv[2]
dev = 'cuda'
net = load_spynet(ck).to(dev)
for c in sorted(os.listdir(root)):
    d = os.path.join(root, c)
    if os.path.exists(os.path.join(d, 'flow_sharp.npy')) or not os.path.exists(os.path.join(d, 'lr.npy')):
        continue
    try:   # one job per clip when several run in parallel
        os.close(os.open(os.path.join(d, 'flow.lock'), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        continue
    t0 = time.time()
    lr = torch.from_numpy(np.load(os.path.join(d, 'lr.npy'))).permute(0, 3, 1, 2).float().div(255)
    out = np.zeros((lr.shape[0], 2) + tuple(lr.shape[-2:]), np.float16)
    for t in range(1, lr.shape[0]):
        out[t] = flow_half(net, lr[t:t + 1].to(dev), lr[t - 1:t].to(dev))[0].cpu().numpy()
    np.save(os.path.join(d, 'flow.npy'), out)
    hr = np.load(os.path.join(d, 'hr.npy'), mmap_mode='r')
    outs = np.zeros_like(out)
    with torch.no_grad():
        for t in range(1, hr.shape[0]):
            a = torch.from_numpy(np.ascontiguousarray(hr[t])).permute(2, 0, 1)[None].float().div(255).to(dev)
            b = torch.from_numpy(np.ascontiguousarray(hr[t - 1])).permute(2, 0, 1)[None].float().div(255).to(dev)
            f = net(a, b)
            outs[t] = (F.interpolate(f, size=tuple(lr.shape[-2:]), mode='bilinear', align_corners=False) / 4)[0].cpu().numpy()
    np.save(os.path.join(d, 'flow_sharp.npy'), outs)
    print(c, f'{time.time() - t0:.1f}s', flush=True)
print('FLOW_OK')
