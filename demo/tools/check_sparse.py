"""Tile-sparse Metal path vs the exact spiking reference, and speed on three kinds of scene.

For each clip: run the reference (bench_scenes.v4.V4, spiking, bit-exact fast ops) and SparseV4 on the same 320x180
frames with the same GPU flow and block motion; report per-frame PSNR of the 720p outputs, max pixel difference,
event G difference, tile-mask agreement, and the steady-state ms/frame of each path.

usage: check_sparse.py [frames] [clip ...]"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

import engine

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
CLIPS = sys.argv[2:] or [str(engine.REPO / p) for p in (
    "docs/onepager/clips/calls_Johnny.mp4",         # still, webcam-like
    "docs/onepager/clips/doorbells_largo.mp4",      # doorbell
    "docs/onepager/clips/reds-dev_240.mp4")]        # busy street


def frames_of(clip):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", clip, "-frames:v", str(N), "-vf",
                                   "scale=320:180:flags=bicubic", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
    return np.frombuffer(raw, np.uint8).copy().reshape(-1, 180, 320, 3)


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def sync():
    torch.mps.synchronize()


live = engine.Live(compile_ops=False)
live.set_mode("exact")
refs = {}
for clip in CLIPS:   # exact references first, then release that memory before building the sparse path
    fr = frames_of(clip)
    live.reset()
    ref, ref_ms = [], []
    for f in fr:
        img, m, s = live.step(f)
        ref.append((img, m.copy(), s["g"])); ref_ms.append(s["ms"])
        torch.mps.empty_cache()   # keep the reference under the memory cap
    refs[clip] = (fr, ref, ref_ms)
live.reset(); torch.mps.empty_cache()
t = time.perf_counter()
sparse = live.build_sparse()
print(f"sparse path built in {time.perf_counter() - t:.1f}s", flush=True)

for clip in CLIPS:
    fr, ref, ref_ms = refs[clip]
    name = Path(clip).stem
    sparse.reset()
    out, ms = [], []
    for f in fr:
        sync(); t = time.perf_counter()
        x = torch.from_numpy(f).to("mps").permute(2, 0, 1).float().mul_(1 / 255)[None].contiguous()
        o, info = sparse.step(x)
        img = (o[0] * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        g = sparse.event_macs(live.calib, info) / 1e9
        ms.append((time.perf_counter() - t) * 1000)
        mask = info["mask"]
        mk = np.ones((45, 80), np.uint8) if mask is None else mask[0, 0].to(torch.uint8).cpu().numpy()
        out.append((img, mk, g))
    p = [psnr(a[0], b[0]) for a, b in zip(ref, out)]
    px = max(int(np.abs(a[0].astype(int) - b[0].astype(int)).max()) for a, b in zip(ref, out))
    gd = max(abs(a[2] - b[2]) / max(a[2], 1e-9) for a, b in zip(ref, out))
    flips = sum(int((a[1] != b[1]).sum()) for a, b in zip(ref, out))
    act = np.mean([b[1].mean() for b in out[1:]]) * 100
    print(f"{name}: {len(fr)} frames, active {act:.0f}% | PSNR vs exact mean {np.mean(p):.1f} dB, min {min(p):.1f} dB, "
          f"max px diff {px}, max G rel diff {gd:.2e}, tile flips {flips} | "
          f"exact {np.median(ref_ms[5:]):.0f} ms, sparse {np.median(ms[5:]):.1f} ms "
          f"({1000 / np.median(ms[5:]):.1f} fps)", flush=True)
    print("   per-frame PSNR:", " ".join(f"{v:.0f}" for v in p), flush=True)
