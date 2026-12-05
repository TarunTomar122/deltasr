"""One stateful DeltaSR stream for live input: feed a 320x180 frame, get the 1280x720 frame and its event ledger."""
from dataclasses import replace
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def find_repo():
    for c in (os.environ.get("DELTASR_REPO"), HERE.parent, HERE.parent.parent):
        if c and (Path(c) / "bench_scenes/v4.py").is_file() and (Path(c) / "lv").is_dir():
            return Path(c).resolve()
    raise SystemExit("DeltaSR repository not found; set DELTASR_REPO")


REPO = find_repo()
sys.path.insert(0, str(REPO))

if os.environ.get("DEMO_MEM_FRACTION") and torch.backends.mps.is_available():
    torch.mps.set_per_process_memory_fraction(float(os.environ["DEMO_MEM_FRACTION"]))

from lv import motion  # noqa: E402

_warp_gather = motion.warp_int


def warp_int(x, vec, block=motion.BLOCK, scale=1):
    """Same result as lv.motion.warp_int (index_select instead of an expanded gather: ~10x faster on MPS)."""
    n, c, h, w = x.shape
    if n != 1:
        return _warp_gather(x, vec, block, scale)
    v = vec.repeat_interleave(block * scale, 2).repeat_interleave(block * scale, 3)[:, :, :h, :w] * scale
    yy = (torch.arange(h, device=x.device)[:, None] + v[0, 0]).clamp_(0, h - 1)
    xx = (torch.arange(w, device=x.device)[None, :] + v[0, 1]).clamp_(0, w - 1)
    return x.reshape(c, h * w).index_select(1, (yy * w + xx).reshape(h * w)).reshape(1, c, h, w)


def _patch_warp():
    import importlib
    for name in ("lv.motion", "lv.charge", "lv.gate", "lv.model", "bench_scenes.v4"):
        mod = importlib.import_module(name)
        if getattr(mod, "warp_int", None) is _warp_gather:
            mod.warp_int = warp_int


_patch_warp()

import bench_scenes.v4 as _v4  # noqa: E402
from bench_scenes.v4 import CHECKPOINT, Setting, V4, load_v4, stream_v4_ledger  # noqa: E402

# Precomputed per-frame inputs (fast mode): optical flow and block motion from the CPU stage (Prep).
_INJECT = {}
_flow_half, _block_motion = _v4.flow_half, _v4.block_motion


def _flow_injected(net, cur, prev):
    flow = _INJECT.pop("flow", None)
    return _flow_half(net, cur, prev) if flow is None else flow


def _motion_injected(cur, prev, *args, **kwargs):
    motion = _INJECT.pop("motion", None)
    return _block_motion(cur, prev, *args, **kwargs) if motion is None or args or kwargs else motion


_v4.flow_half, _v4.block_motion = _flow_injected, _motion_injected

W, H = 320, 180
TILES = (H // 4) * (W // 4)


def default_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def spynet_weights():
    for c in (os.environ.get("LV_SPYNET"), REPO / "assets/basicvsrpp_reds4.pth"):
        if c and Path(c).is_file():
            os.environ["LV_SPYNET"] = str(c)
            return str(c)
    raise SystemExit("SPyNet weights not found: set LV_SPYNET to the BasicVSR++ REDS4 checkpoint (see the DeltaSR README)")


class _Feed:
    """Iterator that hands stream_v4_ledger exactly one pending frame per pull."""
    def __init__(self):
        self.frame = None

    def __iter__(self):
        return self

    def __next__(self):
        if self.frame is None:
            raise StopIteration
        frame, self.frame = self.frame, None
        return frame, None


def set_thread_qos(name="utility"):
    """macOS: set the calling thread's QoS class (work it dispatches inherits it). No-op elsewhere."""
    if sys.platform != "darwin":
        return False
    import ctypes
    classes = dict(user_interactive=0x21, user_initiated=0x19, default=0x15, utility=0x11, background=0x09)
    libc = ctypes.CDLL("/usr/lib/libSystem.dylib")
    return libc.pthread_set_qos_class_self_np(classes[name], 0) == 0


class Prep:
    """CPU stage of the fast pipeline: SPyNet flow (a fixed-size Core ML program on the CPU) and block motion for a frame
    against the frame before it, computed while the GPU runs the previous frame. Every frame passes through it in the
    order the model sees them; ids let the model check that a result belongs to its own previous frame."""

    def __init__(self, spy, cache_dir=HERE / ".cache"):
        from concurrent.futures import ThreadPoolExecutor
        self.with_motion = True   # False: flow only (the sparse path computes block motion on the GPU)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="motion")
        self.ml = None
        self.prev = None
        self.prev_id = None
        self.count = 0
        try:
            import coremltools as ct
            from spynet_coreml import convert
        except ImportError:
            return
        path = Path(cache_dir) / "spynet_320x180.mlpackage"
        try:
            if path.exists():
                self.ml = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                self.ml = convert(spy, path, "CPU_ONLY")
        except Exception as exc:  # keep the GPU flow
            print(f"Core ML flow unavailable ({type(exc).__name__}: {exc}); using the GPU", flush=True)
            self.ml = None

    @property
    def available(self):
        return self.ml is not None

    @staticmethod
    def _motion(x, prev):
        with torch.inference_mode():
            return _block_motion(x, prev)

    def __call__(self, rgb):
        x = torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).permute(2, 0, 1)[None].float().mul_(1 / 255)
        self.count += 1
        item = dict(id=self.count, prev_id=self.prev_id, rgb=rgb, flow=None, motion=None)
        if self.prev is not None and self.ml is not None:
            prev = self.prev
            motion = self.pool.submit(self._motion, x, prev) if self.with_motion else None   # side by side
            out = self.ml.predict({"cur": x.numpy(), "prev": prev.numpy()})
            item["flow"] = torch.from_numpy(np.asarray(out["flow"], dtype=np.float32))
            item["motion"] = motion.result() if motion is not None else None
        self.prev, self.prev_id = x, self.count
        return item


class Live:
    """One recurrent DeltaSR stream. The first warm frame runs the repository's full event ledger
    (bench_scenes.v4.stream_v4_ledger) to calibrate the shape-only terms (dense conv MACs, fixed convs, resampling taps,
    per-layer fan-out); later frames add the counted charge sends to those terms, which gives the same event MACs
    without the per-op counting hooks (tools/check_exact.py compares both)."""

    def __init__(self, device=None, checkpoint=None, tau=2.0, fast_ops=True, compile_ops=None):
        spynet_weights()
        self.device = device or default_device()
        cwd = os.getcwd()
        os.chdir(REPO)
        try:
            self.student, self.spy, self.meta = load_v4(checkpoint or CHECKPOINT, self.device)
        finally:
            os.chdir(cwd)
        cfg = Setting("live", tau=tau, reuse=True, sends=True, still_refresh=16, refresh_frac=0.5)
        self.exact_model = V4(self.student, self.spy, cfg, dense_cold=True).eval()
        # Fast mode: the same tile gating, reuse and still refresh, with the charge neurons off (dense student convs).
        self.fast_model = V4(self.student, self.spy, replace(cfg, name="live-fast", sends=False),
                             dense_cold=True).eval()
        self.model = self.exact_model
        self.sparse = None   # tile-sparse Metal path (sparse.SparseV4), built on first use
        if fast_ops:
            import fast
            fast.enable(compile_ops=self.device == "mps" if compile_ops is None else compile_ops)
        self.lock = threading.Lock()
        self.full_ledger = False
        self.calibrate()
        self.reset()

    @property
    def tau(self):
        return self.model.setting.tau

    @property
    def mode(self):
        if self.model is self.sparse and self.sparse is not None:
            return "sparse"
        return "exact" if self.model is self.exact_model else "fast"

    def build_sparse(self):
        if self.sparse is None and self.device == "mps":
            from sparse import SparseV4
            self.sparse = SparseV4(self.student, self.spy, self.exact_model.setting, self.device)
        return self.sparse

    def set_tau(self, tau):
        tau = float(min(8.0, max(1.0, tau)))
        for model in (self.exact_model, self.fast_model, self.sparse):
            if model is not None:
                model.setting = replace(model.setting, tau=tau)
        return tau

    def set_mode(self, mode):
        with self.lock:
            if mode == "sparse" and self.build_sparse() is not None:
                model = self.sparse
            else:
                model = self.exact_model if mode == "exact" else self.fast_model
            if model is not self.model:
                self.model = model
                self.reset()
                if self.device == "mps":
                    torch.mps.empty_cache()
        return self.mode

    def reset(self):
        self.last_id = None
        self.state = None
        if self.sparse is not None:
            self.sparse.reset()
        self.stream = None
        self.feed = _Feed()
        self.frames = 0

    def calibrate(self):
        """Run the full ledger on a cold and a warm synthetic frame to learn the content-independent terms."""
        gen = torch.Generator().manual_seed(0)
        a = torch.rand(3, H, W, generator=gen)
        b = (a + 0.1 * torch.rand(3, H, W, generator=gen)).clamp(0, 1)
        feed = _Feed()
        stream = stream_v4_ledger(self.model, feed)
        rows = []
        for x in (a, b):
            feed.frame = x.to(self.device)
            rows.append(next(stream)[1])
        stream.close()
        del stream, feed
        if self.device == "mps":
            torch.mps.empty_cache()   # the full ledger's temporaries are large; release them
        cold, warm = rows
        self.calib = dict(cold=cold["dense_macs"], dense=warm["dense_macs"],
                          fixed=warm["fixed_conv_macs"] + warm["interpolation_macs"],
                          fanouts=[layer["fanout"] for layer in warm["student_layers"].values()])

    def _ledger_step(self, x):
        if self.stream is None:
            self.stream = stream_v4_ledger(self.model, self.feed)
        self.feed.frame = x
        return next(self.stream)

    def _light_step(self, x):
        from lv import charge
        core = charge._CORE["fn"]
        sends = []

        def counting(*args):
            result = core(*args)
            sends.append(result[3])
            return result

        first = self.state is None
        charge._CORE["fn"] = counting
        try:
            with torch.inference_mode():
                out, self.state = self.model.step(x[None], self.state)
        finally:
            charge._CORE["fn"] = core
        refresh = self.model.refresh
        refreshed = bool(refresh is not None and refresh.refreshed)
        calib = self.calib
        if first or refreshed:
            event = calib["cold"]
        elif self.model is self.fast_model:
            # Charge neurons off: price the active tiles densely (an upper bound on the event count).
            mask = self.model.tile_activity
            share = 1.0 if mask is None else float(mask.float().mean())
            event = calib["fixed"] + share * (calib["dense"] - calib["fixed"])
        elif len(sends) != len(calib["fanouts"]):
            raise RuntimeError(f"{len(sends)} charge layers ran, calibration has {len(calib['fanouts'])}")
        else:
            counts = torch.stack(sends).to(torch.int64).tolist()
            event = calib["fixed"] + sum(c * f for c, f in zip(counts, calib["fanouts"]))
        return out, dict(reset=first or refreshed, refresh=refreshed, event_macs=event,
                         dense_macs=calib["cold"] if first or refreshed else calib["dense"])

    def _sparse_step(self, rgb, pre, t0):
        x = torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).to(self.device)
        x = x.permute(2, 0, 1).float().mul_(1 / 255)[None].contiguous()
        flow = motion = None
        used = (pre is not None and pre["flow"] is not None and pre["prev_id"] is not None
                and pre["prev_id"] == self.last_id)
        if used:
            flow = pre["flow"].to(self.device)
            motion = pre["motion"]   # None: computed on the GPU
        self.last_id = None if pre is None else pre["id"]
        out, info = self.sparse.step(x, flow, motion)
        with torch.inference_mode():
            img = (out[0] * 255).round().to(torch.uint8).permute(1, 2, 0).contiguous()
            mask = info["mask"]
            full = mask is None
            m = np.ones((H // 4, W // 4), np.uint8) if full else mask[0, 0].to(torch.uint8).cpu().numpy()
            img = img.cpu().numpy()
        event = self.sparse.event_macs(self.calib, info)
        self.frames += 1
        ms = (time.perf_counter() - t0) * 1000
        return img, m, dict(g=event / 1e9, dense_g=self.calib["dense"] / 1e9, active=float(m.mean()),
                            reset=bool(info["cold"]), refresh=bool(info["refreshed"]), full=full, ms=ms,
                            frame=self.frames, tau=self.tau, mode="sparse", cpu_flow=used)

    def step(self, rgb, pre=None):
        """rgb: uint8 [180, 320, 3]; pre: optional Prep result for this frame. Returns (uint8 [720, 1280, 3],
        uint8 [45, 80] active-tile mask, stats)."""
        with self.lock:
            t0 = time.perf_counter()
            _INJECT.clear()
            used = False
            if self.sparse is not None and self.model is self.sparse:
                return self._sparse_step(rgb, pre, t0)
            if (pre is not None and self.model is self.fast_model and pre["flow"] is not None
                    and pre["prev_id"] is not None and pre["prev_id"] == self.last_id):
                _INJECT.update(flow=pre["flow"].to(self.device))
                if pre["motion"] is not None:
                    vec, sads = pre["motion"]
                    _INJECT.update(motion=(vec.to(self.device), sads))
                used = True
            self.last_id = None if pre is None else pre["id"]
            x = torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).to(self.device)
            x = x.permute(2, 0, 1).float().mul_(1 / 255)
            try:
                out, row = self._ledger_step(x) if self.full_ledger else self._light_step(x)
            finally:
                _INJECT.clear()
            with torch.inference_mode():
                img = (out[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).contiguous()
                mask = self.model.tile_activity
                full = mask is None
                m = (np.ones((H // 4, W // 4), np.uint8) if full else mask[0, 0].to(torch.uint8).cpu().numpy())
                img = img.cpu().numpy()
            self.frames += 1
            ms = (time.perf_counter() - t0) * 1000
            stats = dict(g=row["event_macs"] / 1e9, dense_g=row["dense_macs"] / 1e9,
                         active=float(m.mean()), reset=bool(row["reset"]), refresh=bool(row.get("refresh")),
                         full=full, ms=ms, frame=self.frames, tau=self.tau, mode=self.mode, cpu_flow=used)
            return img, m, stats
