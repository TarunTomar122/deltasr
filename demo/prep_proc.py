"""SPyNet flow (Core ML, CPU) in a child process, so it shares no interpreter lock with the GPU dispatch thread."""
import multiprocessing as mp
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _serve(conn, model_path):
    import coremltools as ct
    ml = ct.models.MLModel(str(model_path), compute_units=ct.ComputeUnit.CPU_ONLY)
    prev = None
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        x = (np.frombuffer(msg, np.uint8).reshape(180, 320, 3).transpose(2, 0, 1)[None].astype(np.float32) / 255)
        flow = None
        if prev is not None:
            flow = np.asarray(ml.predict({"cur": x, "prev": prev})["flow"], dtype=np.float32).tobytes()
        prev = x
        conn.send(flow)


class PrepProcess:
    """Same interface as engine.Prep (flow only; block motion is computed on the GPU)."""

    def __init__(self, spy, cache_dir=HERE / ".cache"):
        import engine
        local = engine.Prep(spy, cache_dir)   # builds/caches the Core ML package
        self.available = local.available
        self.with_motion = False
        self.count, self.prev_id = 0, None
        if not self.available:
            return
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, Path(cache_dir) / "spynet_320x180.mlpackage"), daemon=True)
        self.proc.start()
        assert self.conn.recv() == "ready"

    def __call__(self, rgb):
        import torch
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self.conn.send(rgb.tobytes())
        flow = self.conn.recv()
        self.count += 1
        item = dict(id=self.count, prev_id=self.prev_id, rgb=rgb, motion=None,
                    flow=None if flow is None else torch.from_numpy(np.frombuffer(flow, np.float32).reshape(1, 2, 180, 320).copy()))
        self.prev_id = self.count
        return item

    @property
    def prev(self):
        return None

    @prev.setter
    def prev(self, value):   # reset hook used by the benchmarks
        pass

    def close(self):
        if self.available:
            self.conn.send(None)
            self.proc.join(timeout=2)
