#!/usr/bin/env python3
"""Score upscaled frames against high-res frames with the protocol used for every DeltaSR result.

Y-PSNR: BT.601 luma, full frame, no border crop, per frame, averaged over the clip.

usage:
  score_frames.py SR_DIR HR_DIR          # two folders of same-named PNG frames (1280x720 RGB)
  score_frames.py SR.npy HR.npy          # uint8 arrays shaped [frames, 720, 1280, 3]
Prints per-frame and mean Y-PSNR / RGB-PSNR as JSON. Needs numpy and pillow.
"""
import json
import sys
from math import log10
from pathlib import Path

import numpy as np

Y601 = np.array([65.481, 128.553, 24.966]) / 255


def luma(rgb):
    return 16 + np.einsum("...c,c->...", rgb, Y601)


def psnr(err):
    mse = float(np.square(err).mean())
    return float("inf") if mse == 0 else 10 * log10(255**2 / mse)


def frames(path):
    p = Path(path)
    if p.suffix == ".npy":
        yield from np.load(p, mmap_mode="r")
        return
    from PIL import Image
    for f in sorted(p.glob("*.png")):
        yield np.asarray(Image.open(f).convert("RGB"))


def main(sr_path, hr_path):
    rows = []
    for i, (sr, hr) in enumerate(zip(frames(sr_path), frames(hr_path), strict=True)):
        if sr.shape != hr.shape or sr.dtype != np.uint8 or hr.dtype != np.uint8:
            raise SystemExit(f"frame {i}: need two uint8 frames of the same shape, got {sr.shape}/{sr.dtype} and {hr.shape}/{hr.dtype}")
        a, b = sr.astype(np.float64), hr.astype(np.float64)
        rows.append(dict(frame=i, y_psnr=psnr(luma(a) - luma(b)), rgb_psnr=psnr(a - b)))
    print(json.dumps(dict(frames=len(rows), y_psnr=float(np.mean([r["y_psnr"] for r in rows])),
                          rgb_psnr=float(np.mean([r["rgb_psnr"] for r in rows])), per_frame=rows), indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
