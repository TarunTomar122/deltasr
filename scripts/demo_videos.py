"""Build the DeltaSR one-pager videos from the repo root.

Use the spike_demo Python environment and run
    python -m scripts.demo_videos infer-alertness
    python -m scripts.demo_videos render bear alertness
"""
import argparse
from fractions import Fraction
from itertools import repeat
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch

from bench_scenes.manifest import frame_hash
from bench_scenes.score import luma, psnr
from bench_scenes.v4 import CHECKPOINT, load_v4, settings, stream_v4_ledger
from scripts.spike_demo import (
    ASSETS, BENCH, HEIGHT, INK, MUTED, ORANGE, DEMOS, OUT, PAPER, RULE, WIDTH, WORK,
    DemoV4, demo_font, encode_pair, encode_video, host_clip, input_clip, render_frames,
)

CALL = BENCH / "calls" / "FourPeople"
TAUS = (1, 2, 4, 8)
FPS = 30
RIVALS = (("Mobile RRN", 27.3), ("FRVSR", 63.6), ("CDA-VSR", 78.7))
GREY = "#9d968e"
MARGIN = 28


def call_clip():
    return CALL if CALL.is_dir() else ASSETS / CALL.name


def infer_alertness(device):
    torch.set_num_threads(6)
    clip = call_clip()
    lr, hr = (np.load(clip / f"{key}.npy", mmap_mode="r") for key in ("lr", "hr"))
    for key, frames, shape in (("LR", lr, (100, 180, 320, 3)), ("HR", hr, (100, 720, 1280, 3))):
        if frames.dtype != np.uint8 or frames.shape != shape:
            raise ValueError(f"FourPeople {key} must contain uint8 frames of shape {shape}")
    frames = host_clip(lr).to(device).float().mul_(1 / 255)
    student, spy, weights = load_v4(CHECKPOINT, device)
    configs = settings(TAUS, 16, refresh_frac=.5)[-len(TAUS):]
    model = DemoV4(student, spy, configs[0]).eval()
    indices = np.arange(len(lr))
    sources = np.concatenate((indices, indices[::-1], indices, indices[::-1]))
    rows = []

    def stream_inputs():
        for i, source in enumerate(sources):
            config = configs[i // len(lr)]
            # The ledger owns recurrent state across this iterator, including at dial changes.
            model.setting = model.refresh.setting = config
            yield frames[int(source)], None

    WORK.mkdir(parents=True, exist_ok=True)
    target = WORK / "alertness-sr.npy"
    staging = target.with_suffix(".npy.tmp")
    sr = np.lib.format.open_memmap(staging, mode="w+", dtype=np.uint8, shape=(len(sources), *hr.shape[1:]))
    model.sr_frames = sr
    model.observed = []
    model.started = perf_counter()
    try:
        for i, (_, ledger) in enumerate(stream_v4_ledger(model, stream_inputs())):
            source = int(sources[i])
            observed = model.observed[i]
            assert observed["charge_sends"] == sum(layer["sends"] for layer in ledger["student_layers"].values())
            rows.append(dict(event_macs=ledger["event_macs"],
                             event_gmacs=ledger["event_macs"] / 1e9,
                             reset=ledger["reset"], refresh=ledger["refresh"],
                             y_psnr=psnr(luma(sr[i]) - luma(hr[source])),
                             tau=model.setting.tau, source_frame=source, **observed))
        sr.flush()
    finally:
        model.sr_frames = None
        del sr

    assert len(rows) == len(sources)
    assert sum(row["reset"] and not row["refresh"] for row in rows) == 1
    segments = []
    for tau in TAUS:
        group = [row for row in rows if row["tau"] == tau]
        assert len(group) == len(lr)
        segments.append(dict(tau=tau, frames=len(group),
                             y_psnr=float(np.mean([row["y_psnr"] for row in group])),
                             event_gmacs=float(np.mean([row["event_gmacs"] for row in group]))))
    staging.replace(target)
    result = dict(clip="FourPeople", device=device, weights=weights, lr_sha256=frame_hash(lr),
                  hr_sha256=frame_hash(hr), online=True, still_refresh_frames=16,
                  still_refresh_inactive_fraction=.5, segments=segments, frames=rows)
    report = WORK / "alertness.json"
    staging_report = report.with_suffix(".json.tmp")
    staging_report.write_text(json.dumps(result, indent=2) + "\n")
    staging_report.replace(report)
    print(json.dumps(segments, indent=2), flush=True)


def centered_card(message):
    card = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    ImageDraw.Draw(card).text((WIDTH // 2, HEIGHT // 2), message, anchor="mm", font=demo_font(31, True), fill=INK)
    return card


def end_card(average):
    card = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(card)
    draw.text((136, 133), "Average compute over the bear clip", font=demo_font(42, True), fill=INK)
    draw.text((136, 197), "G / frame", font=demo_font(25), fill=MUTED)
    for i, (label, cost) in enumerate((("DeltaSR", average), *RIVALS)):
        y = 280 + i * 63
        color = ORANGE if i == 0 else GREY
        right = 385 + round(cost * 8)
        draw.text((136, y), label, font=demo_font(29, i == 0), fill=INK, anchor="lm")
        draw.rectangle((385, y - 15, right, y + 15), fill=color)
        draw.text((right + 16, y), f"{cost:.2f}" if i == 0 else f"{cost:.1f}",
                  font=demo_font(27, True), fill=INK, anchor="lm")
    draw.text((136, 582), "DeltaSR: spiking ×4 video upscaling", font=demo_font(30, True), fill=INK)
    return card


def compute_trace(rows, legend_y):
    chart = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(chart)
    x0, y0, x1, y1 = 67, 551, 1045, 674
    largest = max(row["event_gmacs"] for row in rows)
    scale = max(90, 10 * math.ceil(largest / 10))

    def y(g):
        return round(y1 - (y1 - y0) * g / scale)

    def x(index):
        return round(x0 + (x1 - x0) * index / (len(rows) - 1))

    draw.text((x0, y0 - 8), "G / frame", font=demo_font(22), fill=MUTED, anchor="lb")
    draw.rectangle((805, legend_y + 7, 818, legend_y + 23), fill=GREY)
    draw.text((829, legend_y), "memory refresh (counted in full)", font=demo_font(22), fill=MUTED)
    for g in (0, scale // 2, scale):
        draw.line((x0, y(g), x1, y(g)), fill=RULE)
        draw.text((x0 - 10, y(g)), str(g), font=demo_font(22), fill=MUTED, anchor="rm")
    label_y = y1 + 24
    for label, cost in RIVALS:
        line_y = y(cost)
        for start in range(x0, x1, 13):
            draw.line((start, line_y, min(start + 7, x1), line_y), fill=GREY)
        label_y = min(line_y, label_y - 25)
        draw.text((x1 + 12, label_y), f"{label}  {cost:.1f} G", font=demo_font(22), fill=MUTED, anchor="lm")
    for t in range(0, (len(rows) - 1) // FPS + 1, 3):
        tick = x(t * FPS)
        draw.line((tick, y1, tick, y1 + 5), fill=RULE)
        draw.text((tick, y1 + 10), f"{t} s", font=demo_font(22), fill=MUTED, anchor="mt")
    draw.text((WIDTH - MARGIN, y1 + 10), "Footage time", font=demo_font(22), fill=MUTED, anchor="rt")
    previous = None

    def add(index):
        nonlocal previous
        row = rows[index]
        point = (x(index), y(row["event_gmacs"]))
        if index == 0 or row["refresh"]:
            draw.line((*point, point[0], y1), fill=GREY, width=3)
            previous = None
        else:
            if previous is None:
                draw.point(point, fill=ORANGE)
            else:
                draw.line((previous, point), fill=ORANGE, width=2)
            previous = point
        frame = chart.copy()
        if previous is not None:
            px, py = point
            ImageDraw.Draw(frame).ellipse((px - 4, py - 4, px + 4, py + 4), fill=ORANGE)
        return frame

    return add


def render_bear_frames(lr, sr, rows):
    readout_y = 455
    graph = compute_trace(rows, readout_y)
    text = demo_font(22)
    title = demo_font(31, True)
    live = demo_font(28, True)
    cum_g = 0
    for i, (output, row) in enumerate(zip(sr, rows, strict=True)):
        frame = graph(i)
        draw = ImageDraw.Draw(frame)
        high = Image.fromarray(output)
        cost = row["event_gmacs"]
        cum_g += cost
        draw.text((MARGIN, 16), "Doorbell camera at night: DeltaSR works where something moves", font=title, fill=INK)
        draw.text((MARGIN, 63), "Input · 320 × 180", font=text, fill=INK)
        draw.text((652, 63), "DeltaSR · 1,280 × 720 (×4)", font=text, fill=INK)
        panel = (600, 337)
        low = Image.fromarray(lr[i])
        frame.paste(low.resize(panel, Image.Resampling.BILINEAR), (MARGIN, 96))
        frame.paste(high.resize(panel, Image.Resampling.LANCZOS), (652, 96))
        draw.text((348, readout_y), f"Average so far: {cum_g / (i + 1):.2f} G", font=live, fill=INK)
        draw.text((MARGIN, readout_y), f"This frame: {cost:.2f} G", font=live, fill=INK)
        yield frame


def render_alertness():
    clip = call_clip()
    lr = np.load(clip / "lr.npy", mmap_mode="r")
    sr = np.load(WORK / "alertness-sr.npy", mmap_mode="r")
    meta = json.loads((WORK / "alertness.json").read_text())
    fps = json.loads((clip / "manifest.json").read_text())["nominal_fps"]
    rows = meta["frames"]
    frames = render_frames(
        (lr[row["source_frame"]] for row in rows), sr, rows, float(Fraction(fps)),
        "Video call: one dial (alertness τ) trades compute for quality", "DeltaSR · 1,280 × 720",
        alertness=True,
    )
    encode_pair("deltasr_alertness", fps, frames)


def render_bear():
    lr_path, _ = input_clip("bear")
    lr = np.load(lr_path, mmap_mode="r")
    meta = json.loads((OUT / "bear.json").read_text())
    rows = meta["frames"]
    sr = np.load(WORK / "bear-sr.npy", mmap_mode="r")
    assert len(lr) == len(sr) == len(rows) and len(rows) > 1
    average = sum(row["event_gmacs"] for row in rows) / len(rows)
    intro = centered_card("A still doorbell camera. Watch the compute when the bear walks in.")
    end = end_card(average)

    def timed_frames(slow):
        yield from repeat(intro, 2 * FPS)
        for frame in render_bear_frames(lr, sr, rows):
            yield from repeat(frame, 2 if slow else 1)
        yield from repeat(end, 3 * FPS)

    DEMOS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEMOS) as scratch:
        videos = []
        for suffix in ("", "_half"):
            path = DEMOS / f"deltasr_bear{suffix}.mp4"
            temporary = Path(scratch) / path.name
            encode_video(temporary, str(FPS), timed_frames(bool(suffix)))
            if temporary.stat().st_size > 8_000_000:
                raise ValueError(f"{path} exceeds 8 MB")
            videos.append((temporary, path))
        for temporary, path in videos:
            temporary.replace(path)
            print(f"{path} · {path.stat().st_size:,} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    inference = commands.add_parser("infer-alertness")
    inference.add_argument("--device", choices=("mps", "cpu"), default="mps")
    rendering = commands.add_parser("render")
    rendering.add_argument("clips", nargs="+", choices=("bear", "alertness"))
    args = parser.parse_args()
    if args.action == "infer-alertness":
        infer_alertness(args.device)
    else:
        for name in args.clips:
            if name == "bear":
                render_bear()
            else:
                render_alertness()


if __name__ == "__main__":
    main()
