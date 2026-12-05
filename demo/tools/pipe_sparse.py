"""Offline live pipeline: CPU prep (Core ML SPyNet + block motion) one frame ahead, GPU step, JPEG encode on threads.
Reports delivered fps and the stage times. usage: pipe_sparse.py clip [frames] [mode]"""
import sys, time, subprocess, threading, queue, io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from PIL import Image
import engine


def main():
    clip = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 90; mode = sys.argv[3] if len(sys.argv) > 3 else "sparse"
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", clip, "-frames:v", str(N), "-vf", "scale=320:180:flags=bicubic",
                                   "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
    fr = np.frombuffer(raw, np.uint8).copy().reshape(-1, 180, 320, 3)
    live = engine.Live(compile_ops=False); live.set_mode(mode)
    import os
    if os.environ.get("PROC") == "1":
        from prep_proc import PrepProcess
        prep = PrepProcess(live.spy)
    else:
        prep = engine.Prep(live.spy)
        prep.with_motion = mode != "sparse"
    jpeg = ThreadPoolExecutor(2)
    def encode(img):
        b = io.BytesIO(); Image.fromarray(img).save(b, "JPEG", quality=88); return len(b.getvalue())
    q = queue.Queue(maxsize=1); prep_ms = []
    import os
    PRE = os.environ.get("PRE") == "1"; NOJPEG = os.environ.get("NOJPEG") == "1"
    pre_items = [prep(f) for f in fr] if PRE else None
    if os.environ.get("SWITCH"): sys.setswitchinterval(float(os.environ["SWITCH"]))
    QOS = os.environ.get("QOS")
    MAINQOS = os.environ.get("MAINQOS")
    if MAINQOS: engine.set_thread_qos(MAINQOS)
    def producer():
        if QOS: engine.set_thread_qos(QOS)
        for i, f in enumerate(fr):
            t = time.perf_counter(); item = pre_items[i] if PRE else prep(f)
            prep_ms.append((time.perf_counter() - t) * 1000); q.put(item)
        q.put(None)
    for warm in fr[:3]: live.step(warm)
    live.reset(); prep.prev = None; prep.count = 0 if not PRE else prep.count
    if PRE: live.last_id = None
    th = threading.Thread(target=producer); th.start()
    step_ms, used, act, futs, done = [], 0, [], [], []
    t0 = time.perf_counter()
    while (item := q.get()) is not None:
        img, m, s = live.step(item["rgb"], item); step_ms.append(s["ms"]); used += s["cpu_flow"]; act.append(s["active"])
        if not NOJPEG: futs.append(jpeg.submit(encode, img))
        done.append(time.perf_counter())
    for f in futs: f.result()
    el = done[-1] - done[10]
    print(f"PROC={os.environ.get('PROC')} SWITCH={sys.getswitchinterval()} QOS={QOS} MAINQOS={MAINQOS} PRE={int(PRE)} NOJPEG={int(NOJPEG)} {Path(clip).stem} [{mode}]: {(len(done) - 11) / el:.1f} fps delivered | GPU step median {np.median(step_ms[10:]):.1f} ms, "
          f"CPU prep median {np.median(prep_ms[10:]):.1f} ms, active {np.mean(act[1:]) * 100:.0f}%, cpu flow {used}/{len(step_ms)}")


if __name__ == "__main__":
    main()
