"""Build the local one-pager spike demos. Run from the repo root.

uv run --no-project --with torch --with numpy --with pillow --with scipy \
    python -m scripts.spike_demo infer bear webcam
uv run --no-project --with torch --with numpy --with pillow --with scipy \
    python -m scripts.spike_demo render bear webcam
uv run --no-project --with torch --with numpy --with pillow --with scipy \
    python -m scripts.spike_demo parity bear webcam
"""
import argparse
import base64
from dataclasses import asdict
from fractions import Fraction
from itertools import groupby
import json
import math
import os
import subprocess
from pathlib import Path
from time import perf_counter
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

from bench_scenes.manifest import download, frame_hash, prepare_video, sources
from bench_scenes.run import host_clip
from bench_scenes.v4 import CHECKPOINT, V4, count_v4, load_v4, settings
from lv import charge

BENCH = Path("assets/bench_scenes")
ASSETS = Path("assets/spike_demo")
WORK = Path("runs/spike_demo")
OUT = Path("docs/onepager/demo")
DEMOS = Path("demos")
REFERENCE = Path("runs/still-refresh2/tau2-r16f05")
CLIPS = {"bear": ("doorbells", "bear"), "webcam": ("webcams", "2242e0be")}
ROWS, COLS = 45, 80


def prepare_bear():
    dest = ASSETS / "bear"
    manifest = dest / "manifest.json"
    if not manifest.exists():
        source = next(row for row in sources("doorbells") if row["id"] == "bear")
        video = download(source["url"], ASSETS / "bear-source.webm")
        with tempfile.TemporaryDirectory(dir=ASSETS) as scratch:
            prepared = Path(scratch) / "bear"
            meta = prepare_video(video, prepared, source, frames=450)
            (prepared / "hr.npy").unlink()
            (prepared / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
            prepared.rename(dest)
    return dest / "lr.npy", json.loads(manifest.read_text())


def input_clip(name):
    if name == "bear":
        return prepare_bear()
    source = next(row for row in sources("webcams") if row["id"] == CLIPS[name][1])
    return BENCH / "webcams" / source["id"] / "lr.npy", dict(source, nominal_fps="30/1")


def rle(raw):
    """Base64 of [run length, value] byte pairs, row-major."""
    packed = bytearray()
    for value, run in groupby(raw.tobytes()):
        length = sum(1 for _ in run)
        while length > 255:
            packed.extend((255, value))
            length -= 255
        packed.extend((length, value))
    return base64.b64encode(packed).decode("ascii")


class DemoV4(V4):
    """Observe the actual reset mask, charge changes and SR during count_v4's replay."""
    def step(self, frame, state=None):
        index = len(self.observed)
        core = charge._CORE["fn"]
        tile_counts = None
        tile_capacity = 0
        mask = None

        def observe(*args):
            nonlocal tile_counts, tile_capacity, mask
            result = core(*args)
            previous = args[3]
            receiver = result[1]
            _, channels, height, width = receiver.shape
            assert height % ROWS == width % COLS == 0
            tile_h, tile_w = height // ROWS, width // COLS
            # A hard send always changes the integer receiver code: thresholds are >= 1.
            # Pool with divisor 1 to recover exact counts for every 4x4 LR tile.
            pixels = (previous != receiver).sum(dim=1, dtype=torch.float32)
            local = F.avg_pool2d(pixels, (tile_h, tile_w), divisor_override=1)[0]
            if tile_counts is None:
                tile_counts = local
                mask = charge.CX.mask
            else:
                tile_counts += local
            tile_capacity += channels * tile_h * tile_w
            return result

        if self.sr_frames is not None:
            charge._CORE["fn"] = observe
        try:
            sr, next_state = super().step(frame, state)
        finally:
            charge._CORE["fn"] = core

        record = {}
        if self.sr_frames is not None:
            counts = tile_counts.cpu().numpy()
            recomputed = np.ones((ROWS, COLS), dtype=bool) if mask is None else mask[0, 0].cpu().numpy()
            assert recomputed.shape == (ROWS, COLS) and not counts[~recomputed].any()
            density = np.rint(255 * counts / tile_capacity).astype(np.uint8)
            density[(counts > 0) & (density == 0)] = 1
            self.sr_frames[index] = (sr[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            record = dict(recomputed_tiles=base64.b64encode(np.packbits(recomputed).tobytes()).decode("ascii"),
                          spike_density=rle(density), active_tiles=int(recomputed.sum()),
                          charge_sends=int(counts.sum(dtype=np.int64)))
        self.observed.append(record)
        if (index + 1) % 25 == 0:
            print(f"  {index + 1} frames in {perf_counter() - self.started:.1f}s", flush=True)
        return sr, next_state


def replay(model, lr, device, sr_frames=None):
    if lr.dtype != np.uint8 or lr.shape[1:] != (180, 320, 3):
        raise ValueError("Expected uint8 LR frames [T, 180, 320, 3]")
    # CUDA scalar division used by the frozen benchmark multiplies by the FP32 reciprocal.
    frames = host_clip(lr).to(device).float().mul_(1 / 255)
    model.sr_frames = sr_frames
    model.observed = []
    model.started = perf_counter()
    ledger = count_v4(model, frames)
    records = []
    for step, observed in zip(ledger, model.observed, strict=True):
        if observed:
            assert observed["charge_sends"] == sum(layer["sends"] for layer in step["student_layers"].values())
        records.append(dict(event_macs=step["event_macs"], event_gmacs=step["event_macs"] / 1e9,
                            refresh=step["refresh"], **observed))
    return records, perf_counter() - model.started


def verify_parity(model, name, weights, device, lr, measured, seconds):
    scene, clip = CLIPS[name]
    ref_file = REFERENCE / scene / "v4-spk-tau2-refresh16-frac0.5.json"
    reference = json.loads(ref_file.read_text())
    expected = next(item for item in reference["clips"] if item["clip"] == clip)
    assert reference["weights"] == weights
    assert reference["setting"] == asdict(model.setting)
    assert frame_hash(lr) == expected["lr_sha256"]
    wanted = expected["macs_by_frame"]
    errors = [abs(a["event_macs"] - b["event_macs"]) / b["event_macs"]
              for a, b in zip(measured, wanted, strict=True)]
    worst = int(np.argmax(errors))
    refresh_match = all(a["refresh"] == b["refresh"] for a, b in zip(measured, wanted, strict=True))
    result = dict(frames=len(errors), max_relative_error=errors[worst], worst_frame=worst,
                  measured_gmacs=measured[worst]["event_gmacs"], reference_gmacs=wanted[worst]["event_macs"] / 1e9,
                  frames_over_tolerance=sum(error > .005 for error in errors),
                  refresh_match=refresh_match, runtime_seconds=round(seconds, 3),
                  reference=str(ref_file))
    (WORK / f"{name}-parity-{device}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return result


def infer(model, name, args, weights):
    lr_path, source = input_clip(name)
    lr = np.load(lr_path, mmap_mode="r")
    target = WORK / f"{name}-sr.npy"
    temporary = target.with_suffix(".npy.tmp")
    sr = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(len(lr), 720, 1280, 3))
    print(f"{name} demo ({len(lr)} frames, {args.device})", flush=True)
    try:
        records, seconds = replay(model, lr, args.device, sr)
        sr.flush()
    finally:
        del sr
        model.sr_frames = None
    temporary.replace(target)
    fps = source["nominal_fps"]
    payload = dict(schema_version=1, clip=name, fps=float(Fraction(fps)), native_fps=fps,
                   tau=args.tau, still_refresh_frames=16, still_refresh_inactive_fraction=.5,
                   weights=weights, device=args.device, runtime_seconds=round(seconds, 3), source=source,
                   tile_map=dict(rows=ROWS, cols=COLS, lr_tile_size=4,
                                 recomputed_tiles="base64, row-major, 1=recomputed, MSB-first",
                                 spike_density="base64 [run length, uint8 value] pairs, row-major, value / 255 approximates the fraction of charge neurons that sent"),
                   frames=records)
    if name == "webcam" and args.tau == 2:
        payload["parity"] = verify_parity(model, name, weights, args.device, lr, records, seconds)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    staging = path.with_suffix(".json.tmp")
    staging.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    staging.replace(path)
    print(f"{name} inference: {seconds:.2f}s ({len(lr)/seconds:.2f} fps)", flush=True)


PAPER = "#fdfbf7"
INK = "#2f2c28"
ORANGE = "#c0562b"
MUTED = "#6f655a"
RULE = "#e0d9ce"
WIDTH, HEIGHT = 1280, 720
PANEL = (608, 342)
LEFT, RIGHT, TOP = 24, 648, 101
PLOT = (72, 513, 1044, 666)


def unpack_density(encoded):
    runs = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8).reshape(-1, 2)
    values = np.repeat(runs[:, 1], runs[:, 0])
    return values.reshape(ROWS, COLS)


def encode_video(path, fps, frames):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{WIDTH}x{HEIGHT}", "-r", fps, "-i", "-", "-c:v", "libx264", "-preset", "fast",
               "-crf", "20", "-maxrate", "3500k", "-bufsize", "3500k", "-bf", "0",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        for frame in frames:
            ffmpeg.stdin.write(frame.tobytes())
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise subprocess.CalledProcessError(ffmpeg.returncode, command)


def demo_font(size, bold=False):
    font_path = os.environ.get("DELTASR_FONT")
    if font_path:
        return ImageFont.truetype(font_path, size)
    avenir = Path("/System/Library/Fonts/Avenir Next.ttc")
    if avenir.exists():
        return ImageFont.truetype(str(avenir), size, index=2 if bold else 5)
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def render_frames(lr, sr, rows, fps, title, output_label, *, alertness=False, previews=None):
    assert len(rows) == len(sr) and len(rows) > 1
    bold = demo_font(30, True)
    regular = demo_font(17)
    medium = demo_font(20, True)
    small = demo_font(15)
    base = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(base)
    draw.text((LEFT, 28), title, fill=INK, font=bold)
    for x, label in ((LEFT, "Input · 320 × 180"), (RIGHT, output_label)):
        draw.text((x, 87), label, anchor="lb", fill=INK, font=medium)
    draw.rounded_rectangle((1093, 73, 1106, 86), radius=3, fill=ORANGE)
    draw.text((1115, 87), "Charge spikes", anchor="lb", fill=MUTED, font=regular)

    x0, y0, x1, y1 = PLOT
    if alertness:
        y0 += 12
    max_g = max(80, 20 * math.ceil(max(row["event_gmacs"] for row in rows) / 20))

    def plot_y(gmacs):
        return round(y1 - gmacs / max_g * (y1 - y0))

    draw.line((LEFT, 460, WIDTH - LEFT, 460), fill=RULE)
    draw.text((LEFT, 478), "Event GMACs per frame", font=medium, fill=INK)
    for g in [0, max_g // 2, max_g]:
        y = plot_y(g)
        draw.line((x0, y, x1, y), fill=RULE)
        draw.text((x0 - 10, y), str(g), font=small, fill=MUTED, anchor="rm")
    for g, label in [(27.3, "Mobile RRN  27.3 G"), (63.6, "FRVSR  63.6 G")]:
        y = plot_y(g)
        for x in range(x0, x1, 13):
            draw.line((x, y, min(x + 7, x1), y), fill="#8b8176")
        draw.text((x1 + 14, y), label, font=small, fill=MUTED, anchor="lm")
    duration = (len(rows) - 1) / fps
    tick = 3 if duration >= 10 else 1
    for t in range(0, math.floor(duration) + 1, tick):
        x = round(x0 + t / duration * (x1 - x0))
        draw.line((x, y1, x, y1 + 5), fill=RULE)
        draw.text((x, y1 + 10), f"{t} s", font=small, fill=MUTED, anchor="mt")

    orange = Image.new("RGB", PANEL, ORANGE)
    heat = np.zeros((ROWS, COLS), dtype=np.float32)
    points = [(round(x0 + i * (x1 - x0) / (len(rows) - 1)), plot_y(row["event_gmacs"]))
              for i, row in enumerate(rows)]
    if alertness:
        for i, row in enumerate(rows):
            if i == 0 or row["tau"] != rows[i - 1]["tau"]:
                x = points[i][0]
                draw.line((x, y0, x, y1), fill="#c1a99a")
                draw.text((x + 4, y0 - 3), f"τ{row['tau']:g}", anchor="lb", fill=MUTED, font=small)

    for i, (low, high, row) in enumerate(zip(lr, sr, rows, strict=True)):
        frame = base.copy()
        frame.paste(Image.fromarray(low).resize(PANEL, Image.Resampling.BILINEAR), (LEFT, TOP))
        panel = Image.fromarray(high).resize(PANEL, Image.Resampling.LANCZOS)
        density = unpack_density(row["spike_density"])
        if alertness:
            # Keep sparse spikes visible while preserving differences between high densities.
            opacity = .62 * (density / 255) ** .25
        else:
            if i == 0 or row["refresh"]:
                heat.fill(0)
            else:
                # Short afterglow at native rate, with a square root display scale for sparse tiles.
                np.maximum(heat * .30, np.sqrt(density / 255), out=heat)
            opacity = np.minimum(.62, heat * 1.30)
        alpha = Image.fromarray(np.rint(opacity * 255).astype(np.uint8))
        frame.paste(Image.composite(orange, panel, alpha.resize(PANEL, Image.Resampling.NEAREST)),
                    (RIGHT, TOP))
        pen = ImageDraw.Draw(frame)
        if i == 0 or row["refresh"]:
            badge = "Memory refresh" if row["refresh"] else "Cold start"
            pen.rounded_rectangle((RIGHT + 12, TOP + 12, RIGHT + 146, TOP + 40), 6, fill=PAPER)
            pen.text((RIGHT + 79, TOP + 26), badge, anchor="mm", fill=INK, font=small)
        active = 100 * row["active_tiles"] / (ROWS * COLS)
        if alertness:
            pen.text((WIDTH - LEFT, 12), f"Alertness τ{row['tau']:g}", anchor="ra", fill=INK, font=bold)
        pen.text((WIDTH - LEFT, 47 if alertness else 478),
                 f"This frame: {row['event_gmacs']:.2f} G  ·  Tiles active: {active:.1f}%",
                 anchor="ra", fill=INK, font=regular if alertness else medium)
        x, y = points[i]
        pen.line((x, y0, x, y1), fill="#d4ae99", width=1)
        if i:
            pen.line(points[:i + 1], fill=ORANGE, width=2, joint="curve")
        pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill=ORANGE)
        if previews and i in previews:
            frame.save(previews[i])
        yield frame


def encode_pair(name, native_fps, frames):
    output_dir = OUT if name == "webcam" else DEMOS
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.mp4"
    half = output_dir / f"{name}_half.mp4"
    with tempfile.TemporaryDirectory(dir=output_dir) as scratch:
        native_tmp = Path(scratch) / path.name
        half_tmp = Path(scratch) / half.name
        encode_video(native_tmp, native_fps, frames)
        # Double the timestamps and durations of the very same H.264 frames.
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(native_tmp), "-c", "copy",
                        "-bsf:v", "setts=pts=2*PTS:dts=2*DTS:duration=2*DURATION",
                        "-movflags", "+faststart", str(half_tmp)], check=True)
        for temporary, output in [(native_tmp, path), (half_tmp, half)]:
            if temporary.stat().st_size > 8_000_000:
                raise ValueError(f"{output} exceeds 8 MB")
        for temporary, output in [(native_tmp, path), (half_tmp, half)]:
            temporary.replace(output)


def render(name):
    started = perf_counter()
    lr_path, _ = input_clip(name)
    lr = np.load(lr_path, mmap_mode="r")
    sr = np.load(WORK / f"{name}-sr.npy", mmap_mode="r")
    meta = json.loads((OUT / f"{name}.json").read_text())
    fps = meta["fps"]
    title = "Bear crossing a driveway" if name == "bear" else "Webcam hand movement"
    previews = {round(2 * fps): OUT / "bear_before.png",
                round(7.84 * fps): OUT / "bear_during.png"} if name == "bear" else None
    frames = render_frames(lr, sr, meta["frames"], fps, title, "Spiking VSR · 1,280 × 720", previews=previews)
    encode_pair(name, meta["native_fps"], frames)
    print(f"{name} render: {perf_counter() - started:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("infer", "parity", "render"))
    parser.add_argument("clips", nargs="+", choices=CLIPS)
    parser.add_argument("--tau", type=float, default=2)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if not math.isfinite(args.tau) or args.tau < 0:
        parser.error("--tau must be finite and nonnegative")
    if args.action == "parity" and args.tau != 2:
        parser.error("Reference parity uses tau 2")
    if args.action == "render":
        for name in args.clips:
            render(name)
        return
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    student, spy, weights = load_v4(CHECKPOINT, args.device)
    cfg = settings((args.tau,), 16, refresh_frac=.5)[-1]
    model = DemoV4(student, spy, cfg).eval()
    WORK.mkdir(parents=True, exist_ok=True)
    failed = False
    for name in args.clips:
        if args.action == "infer":
            infer(model, name, args, weights)
        else:
            scene, clip = CLIPS[name]
            lr = np.load(BENCH / scene / clip / "lr.npy", mmap_mode="r")
            print(f"{name} benchmark parity ({args.device})", flush=True)
            measured, seconds = replay(model, lr, args.device)
            report = verify_parity(model, name, weights, args.device, lr, measured, seconds)
            failed |= bool(report["frames_over_tolerance"] or not report["refresh_match"])
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
