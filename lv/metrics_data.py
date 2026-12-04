"""Test clips and the standard VSR metrics (mmagic protocol: per-frame PSNR/SSIM, mean per clip, mean over clips;
REDS4 on RGB, Vid4/UDM10 on the Y channel of ITU-R BT.601 YCbCr, no border crop)."""
import os, glob
import numpy as np
import torch
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets', 'data')

SETS = {
    'REDS4': dict(lq='REDS4/lq', gt='REDS4/gt', clips=['000', '011', '015', '020'], y=False),
    'REDScal': dict(lq='REDScal/lq', gt='REDScal/lq', clips=['001', '002'], y=False),   # calibration only (LQ)
    'Calm': dict(lq='Calm/lq', gt='Calm/gt', clips=['FourPeople', 'Johnny', 'KristenAndSara', 'vidyo1', 'vidyo3', 'vidyo4'],
                 y=True),   # static-camera conferencing clips, x4 BI (PIL bicubic), first 100 frames
    'Vid4BI': dict(lq='Vid4/BIx4', gt='Vid4/GT', clips=['calendar', 'city', 'foliage', 'walk'], y=True),
    'Vid4BD': dict(lq='Vid4/BDx4', gt='Vid4/GT', clips=['calendar', 'city', 'foliage', 'walk'], y=True),
}


def _load_dir(d, max_frames=None):
    files = sorted(glob.glob(os.path.join(d, '*.png')))
    if max_frames:
        files = files[:max_frames]
    arr = np.stack([np.asarray(Image.open(f).convert('RGB')) for f in files])  # T,H,W,3 uint8
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0


def load_clip(set_name, clip, max_frames=None):
    s = SETS[set_name]
    lq = _load_dir(os.path.join(ROOT, s['lq'], clip), max_frames)
    gt = _load_dir(os.path.join(ROOT, s['gt'], clip), max_frames)
    return lq, gt


def to_y(img):
    """img: [...,3,H,W] in [0,1] -> Y in [0,255] (BT.601, as mmagic/BasicSR 'y')."""
    r, g, b = img[..., 0, :, :], img[..., 1, :, :], img[..., 2, :, :]
    return 16.0 + (65.481 * r + 128.553 * g + 24.966 * b)


def quantize_u8(x):
    return (x.clamp(0, 1) * 255.0).round() / 255.0


def psnr_frames(sr, gt, y=False):
    """sr, gt: [T,3,H,W] in [0,1]; returns per-frame PSNR (sr quantized to uint8 first)."""
    if sr.shape[0] > 1:
        return [v for i in range(sr.shape[0]) for v in psnr_frames(sr[i:i + 1], gt[i:i + 1], y)]
    sr = quantize_u8(sr).double(); gt = gt.double()
    if y:
        a, b = to_y(sr), to_y(gt)
    else:
        a, b = sr * 255.0, gt * 255.0
    mse = ((a - b) ** 2).flatten(1).mean(1)
    return (10 * torch.log10(255.0 ** 2 / mse)).tolist()


def _ssim_ch(img1, img2):
    import torch.nn.functional as F
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    import math
    g = torch.tensor([math.exp(-(x - 5) ** 2 / (2 * 1.5 ** 2)) for x in range(11)], dtype=torch.float64)
    g = (g / g.sum())
    w = (g[:, None] @ g[None, :])[None, None]
    def f(x):
        return F.conv2d(x, w.to(x), padding=0)
    mu1, mu2 = f(img1), f(img2)
    s1, s2, s12 = f(img1 * img1) - mu1 ** 2, f(img2 * img2) - mu2 ** 2, f(img1 * img2) - mu1 * mu2
    m = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))
    return m.flatten(1).mean(1)


def ssim_frames(sr, gt, y=False):
    if sr.shape[0] > 1:   # frame by frame keeps host memory small at 720p
        return [v for i in range(sr.shape[0]) for v in ssim_frames(sr[i:i + 1], gt[i:i + 1], y)]
    sr = quantize_u8(sr).double() * 255.0; gt = gt.double() * 255.0
    if y:
        a, b = to_y(sr / 255.0)[:, None], to_y(gt / 255.0)[:, None]
        return _ssim_ch(a, b).tolist()
    vals = torch.stack([_ssim_ch(sr[:, c:c + 1], gt[:, c:c + 1]) for c in range(3)]).mean(0)
    return vals.tolist()
