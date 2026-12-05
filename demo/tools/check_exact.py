"""Compare fast paths against the unpatched model: per-frame max pixel difference, event G and active tiles, and speed."""
import os, sys, time, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
import engine, fast
N = int(sys.argv[1]) if len(sys.argv) > 1 else 24
clip = sys.argv[2] if len(sys.argv) > 2 else str(engine.REPO / "docs/onepager/clips/calls_Johnny.mp4")
raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", clip, "-frames:v", str(N), "-vf", "scale=320:180:flags=bicubic",
                               "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
frames = np.frombuffer(raw, np.uint8).copy().reshape(-1, 180, 320, 3)
live = engine.Live(fast_ops=False)
def run(label):
    live.reset(); outs = []; ts = []
    for f in frames:
        img, m, s = live.step(f); outs.append((img, m, s["g"])); ts.append(s["ms"])
        torch.mps.empty_cache()   # stay under a memory cap
    print(f"{label}: {np.mean(ts[4:]):.0f} ms/frame ({1000/np.mean(ts[4:]):.1f} fps)", flush=True)
    return outs
def cmp(outs):
    px = max(int(np.abs(a[0].astype(int) - b[0].astype(int)).max()) for a, b in zip(ref, outs))
    nbad = sum(int((a[0] != b[0]).any()) for a, b in zip(ref, outs))
    g = max(abs(a[2] - b[2]) / b[2] for a, b in zip(ref, outs))
    tiles = sum(int((a[1] != b[1]).sum()) for a, b in zip(ref, outs))
    print(f"  vs reference: max pixel diff {px}, frames differing {nbad}/{len(outs)}, max G rel diff {g:.2e}, tile flips {tiles}", flush=True)
live.full_ledger = True
ref = run("reference: original ops + full ledger")
live.full_ledger = False
cmp(run("original ops + calibrated ledger"))
fast.enable(False); cmp(run("fast eager + calibrated ledger"))
if os.environ.get("COMPILE", "1") == "1":
    fast.enable(True); run("fast compiled (warm-up)"); cmp(run("fast compiled + calibrated ledger"))
