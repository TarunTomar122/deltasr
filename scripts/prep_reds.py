"""Turn the official REDS zips (sharp + sharp_bicubic, train + val) into per-clip uint8 arrays for fast random crops:
assets/reds/<clip>/lr.npy [100,180,320,3], hr.npy [100,720,1280,3], mv.npy [100,2,23,40] int8 block motion (t vs t-1,
frame 0 = zeros). Val clips 000-029 become 240-269 (standard REDS4 protocol). Usage: prep_reds.py ZIPDIR OUTDIR [first last]
"""
import io, os, sys, zipfile, time
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv.motion import block_motion

zd, out = sys.argv[1], sys.argv[2]
lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 269)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def frames(z, names):
    return np.stack([np.asarray(Image.open(io.BytesIO(z.read(n))).convert('RGB')) for n in names])


for split, off in (('train', 0), ('val', 240)):
    zl = zipfile.ZipFile(os.path.join(zd, f'{split}_sharp_bicubic.zip'))
    zh = zipfile.ZipFile(os.path.join(zd, f'{split}_sharp.zip'))
    ln = sorted(n for n in zl.namelist() if n.endswith('.png'))
    hn = sorted(n for n in zh.namelist() if n.endswith('.png'))
    clips = sorted({n.split('/')[-2] for n in ln})
    for c in clips:
        cid = int(c) + off
        if not lo <= cid <= hi:
            continue
        d = os.path.join(out, f'{cid:03d}')
        if os.path.exists(os.path.join(d, 'mv.npy')):
            continue
        t0 = time.time()
        os.makedirs(d, exist_ok=True)
        lr = frames(zl, [n for n in ln if n.split('/')[-2] == c])
        hr = frames(zh, [n for n in hn if n.split('/')[-2] == c])
        assert lr.shape[0] == hr.shape[0] == 100 and hr.shape[1] == 4 * lr.shape[1], (c, lr.shape, hr.shape)
        x = torch.from_numpy(lr).permute(0, 3, 1, 2).float().to(dev) / 255
        mv, _ = block_motion(x[1:], x[:-1])
        mv = torch.cat([torch.zeros_like(mv[:1]), mv]).cpu().numpy().astype(np.int8)
        np.save(os.path.join(d, 'lr.npy'), lr); np.save(os.path.join(d, 'hr.npy'), hr)
        np.save(os.path.join(d, 'mv.npy'), mv)
        print(cid, f'{time.time() - t0:.1f}s', flush=True)
print('PREP_OK')
