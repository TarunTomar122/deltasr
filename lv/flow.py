"""SPyNet optical flow (pretrained, taken from the official BasicVSR++ REDS checkpoint), used frozen.

flow(cur, prev) returns the current-to-previous flow [N,2,H,W] (channel 0 = dx, 1 = dy, LR pixels): warping the
previous frame (or anything aligned with it) by this flow lines it up with the current frame. Computed on half-
resolution frames (~5 G per frame), upsampled and doubled."""
import math
import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F


def flow_warp(x, flow, padding_mode='border'):
    """x: [N,C,H,W]; flow: [N,2,H,W] (dx, dy). Bilinear sample of x at p + flow(p)."""
    _, _, h, w = x.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                            torch.arange(w, device=x.device, dtype=x.dtype), indexing='ij')
    vx = (gx[None] + flow[:, 0]) / max(w - 1, 1) * 2 - 1
    vy = (gy[None] + flow[:, 1]) / max(h - 1, 1) * 2 - 1
    return F.grid_sample(x, torch.stack([vx, vy], -1), mode='bilinear', padding_mode=padding_mode, align_corners=True)


class _Basic(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.Sequential(
            nn.Conv2d(8, 32, 7, 1, 3), nn.ReLU(), nn.Conv2d(32, 64, 7, 1, 3), nn.ReLU(),
            nn.Conv2d(64, 32, 7, 1, 3), nn.ReLU(), nn.Conv2d(32, 16, 7, 1, 3), nn.ReLU(), nn.Conv2d(16, 2, 7, 1, 3))

    def forward(self, x):
        return self.basic_module(x)


class SpyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.ModuleList([_Basic() for _ in range(6)])
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _process(self, ref, supp):
        ref = [(ref - self.mean) / self.std]; supp = [(supp - self.mean) / self.std]
        for _ in range(5):
            ref.insert(0, F.avg_pool2d(ref[0], 2, 2, count_include_pad=False))
            supp.insert(0, F.avg_pool2d(supp[0], 2, 2, count_include_pad=False))
        flow = ref[0].new_zeros([ref[0].size(0), 2, ref[0].size(2) // 2, ref[0].size(3) // 2])
        for lv in range(len(ref)):
            up = F.interpolate(flow, scale_factor=2, mode='bilinear', align_corners=True) * 2.0
            if up.size(2) != ref[lv].size(2):
                up = F.pad(up, [0, 0, 0, 1], mode='replicate')
            if up.size(3) != ref[lv].size(3):
                up = F.pad(up, [0, 1, 0, 0], mode='replicate')
            flow = self.basic_module[lv](torch.cat([ref[lv], flow_warp(supp[lv], up), up], 1)) + up
        return flow

    def forward(self, ref, supp):
        h, w = ref.shape[-2:]
        hf, wf = max(64, math.ceil(h / 32) * 32), max(64, math.ceil(w / 32) * 32)   # 5-level pyramid needs >= 64
        r = F.interpolate(ref, size=(hf, wf), mode='bilinear', align_corners=False)
        s = F.interpolate(supp, size=(hf, wf), mode='bilinear', align_corners=False)
        flow = F.interpolate(self._process(r, s), size=(h, w), mode='bilinear', align_corners=False)
        flow[:, 0] *= w / wf
        flow[:, 1] *= h / hf
        return flow


def load_spynet(path):
    """SPyNet weights out of an official OpenMMLab BasicVSR++ checkpoint."""
    sd = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
    out = {}
    for k, v in sd.items():
        m = re.match(r'generator\.spynet\.basic_module\.(\d+)\.basic_module\.(\d+)\.conv\.(weight|bias)', k)
        if m:
            out[f'basic_module.{m.group(1)}.basic_module.{2 * int(m.group(2))}.{m.group(3)}'] = v
        elif k in ('generator.spynet.mean', 'generator.spynet.std'):
            out[k.split('.')[-1]] = v.view(1, 3, 1, 1)
    net = SpyNet()
    miss, unexp = net.load_state_dict(out, strict=False)
    assert not [k for k in miss if k not in ('mean', 'std')] and not unexp, (miss, unexp)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def flow_half(net, cur, prev):
    """Current-to-previous flow from SPyNet on half-resolution frames, returned at full LR resolution."""
    h, w = cur.shape[-2:]
    c2 = F.interpolate(cur, scale_factor=0.5, mode='bilinear', align_corners=False, antialias=True)
    p2 = F.interpolate(prev, scale_factor=0.5, mode='bilinear', align_corners=False, antialias=True)
    f = net(c2, p2)
    return F.interpolate(f, size=(h, w), mode='bilinear', align_corners=False) * 2.0


_SPY = {}


def spynet_path():
    """Use LV_SPYNET or the BasicVSR++ REDS checkpoint under assets/."""
    cands = [os.environ.get('LV_SPYNET', ''),
             os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          'assets', 'basicvsrpp_reds4.pth')]
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError('SPyNet weights not found; set LV_SPYNET')


def get_spynet(dev):
    """One shared frozen SPyNet per device. Never registered on a student model, so it stays out of its state_dict,
    optimizer and EMA, and old student checkpoints load unchanged."""
    key = str(dev)
    if key not in _SPY:
        _SPY[key] = load_spynet(spynet_path()).to(dev)
    return _SPY[key]


_SHA = {}


def _sha256(path):
    if path not in _SHA:
        import hashlib
        h = hashlib.sha256()
        with open(path, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 22), b''):
                h.update(b)
        _SHA[path] = h.hexdigest()
    return _SHA[path]


@torch.no_grad()
def live_lr_flows(x, root=None, cid=None, max_frames=None):
    """Deployed live LR flow of one clip, for strict scoring .
    x: [T,3,H,W] fp32 LR frames in [0,1] (uint8 / 255), on the scoring device. Frame t >= 1 = flow_half(get_spynet(dev),
    x[t], x[t-1]), each frame alone at batch 1, exactly the call lv.evaluate.run_clip / lv.gate make when no cached flow
    is given (and the fp32 flows of scripts/bench_v6.py); frame 0 = zeros (never read: the replays pass no flow at t=0).
    Returns (flows [T,2,H,W] fp32 on x's device, info): info = SPyNet weights path + sha256 and, when root / cid name a
    clip with a cached flow.npy, vs_cached = |live - cached| over frames >= 1 (LR px: mean / p99 / max abs per
    component, mean / max end-point error, mean cached magnitude), else None."""
    assert x.dtype == torch.float32 and x.dim() == 4, 'live_lr_flows: fp32 [T,3,H,W]'
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32, 'live flow: TF32 must be off'
    spy = get_spynet(x.device)
    assert all(p_.dtype == torch.float32 for p_ in spy.parameters()) and not spy.training
    T, _, H, W = x.shape
    fl = torch.zeros(T, 2, H, W, device=x.device, dtype=torch.float32)
    for t in range(1, T):
        fl[t] = flow_half(spy, x[t:t + 1], x[t - 1:t])[0]
    path = spynet_path()
    info = dict(spynet=path, spynet_sha256=_sha256(path), vs_cached=None)
    if root is not None and cid is not None and T > 1 and \
            os.path.exists(os.path.join(root, f'{int(cid):03d}', 'flow.npy')):
        import numpy as np   # = lv.data.load_flow (which also opens hr.npy / mv.npy through Clip)
        cf = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(root, f'{int(cid):03d}', 'flow.npy'),
                                                           mmap_mode='r')[:T]).astype(np.float32))
        d = (fl[1:].cpu().double() - cf[1:].double())
        ad = d.abs().numpy()
        epe = d.pow(2).sum(1).sqrt()
        info['vs_cached'] = dict(frames=T - 1, mean_abs=float(ad.mean()), p99_abs=float(np.percentile(ad, 99)),
                                 max_abs=float(ad.max()), epe_mean=float(epe.mean()), epe_max=float(epe.max()),
                                 cached_mag_mean=float(cf[1:].double().pow(2).sum(1).sqrt().mean()))
    return fl, info
