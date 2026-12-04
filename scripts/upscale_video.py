#!/usr/bin/env python3
"""Upscale 320×180 video fourfold with the streaming v4 EMA model."""
import argparse
from contextlib import closing
from fractions import Fraction
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench_scenes.v4 import CHECKPOINT, Setting, V4, load_v4, stream_v4_ledger

WIDTH, HEIGHT = 320, 180
CODEC_CHECKPOINT = "release/deltasr-c-140k.pt"
DECODER = ROOT / "assets/bench_scenes/codec/cda-decode"
FFMPEG = ["ffmpeg", "-v", "error", "-nostdin", "-xerror"]


def probe(path):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path),
    ]))
    streams = [s for s in data["streams"] if s["codec_type"] == "video"
               and not s.get("disposition", {}).get("attached_pic")]
    if not streams:
        raise ValueError("Input has no video stream")
    stream = streams[0]
    for key in ("avg_frame_rate", "r_frame_rate"):
        rate = stream.get(key, "0/0")
        if rate not in ("0/0", "0") and Fraction(rate) > 0:
            return stream, rate
    raise ValueError("Input video has no usable frame rate")


def decoded_frames(command, *, codec=False):
    pixels = WIDTH * HEIGHT
    # Native-endian records match bench_scenes/codec/decode.c.
    record = np.dtype([
        ("header", "=u8", (5,)), ("rgb", "u1", (HEIGHT, WIDTH, 3)),
        ("mv", "=i2", (HEIGHT, WIDTH, 2)), ("maps", "u1", (2, HEIGHT, WIDTH)),
    ])
    size = record.itemsize if codec else pixels * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        try:
            while raw := decoder.stdout.read(size):
                if len(raw) != size:
                    raise ValueError("Decoder returned a truncated frame")
                if codec:
                    row = np.frombuffer(raw, dtype=record)[0]
                    mv = torch.from_numpy(row["mv"].copy()).permute(2, 0, 1)
                    maps = torch.from_numpy(row["maps"].copy())
                    yield row["rgb"], (bool(row["header"][0]), mv, maps)
                else:
                    yield np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH, 3), None
            if decoder.wait():
                raise ValueError("Video decoder failed")
        finally:
            if decoder.poll() is None:
                decoder.terminate()


def video_frames(path, stream, make_lr):
    command = FFMPEG + ["-noautorotate", "-i", str(path), "-map", f"0:{stream['index']}"]
    if make_lr:
        command += ["-vf", f"scale={WIDTH}:{HEIGHT}:flags=bicubic"]
    return decoded_frames(command + ["-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])


def npy_frames(path, make_lr):
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("--lr-npy expects uint8 RGB [frames, height, width, 3]")
    target = (HEIGHT, WIDTH)
    if frames.shape[1:3] != target and not make_lr:
        raise ValueError("Expected 320×180 LR frames. Use --make-lr to downscale.")
    if make_lr and (frames.shape[1] < HEIGHT or frames.shape[2] < WIDTH):
        raise ValueError("--make-lr requires input at least 320×180")
    for frame in frames:
        if frame.shape[:2] != target:
            from PIL import Image

            frame = np.asarray(Image.fromarray(frame).resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC))
        yield frame, None


def source_frames(args, temp):
    if args.lr_npy:
        return npy_frames(args.lr_npy, args.make_lr), str(args.fps), False
    stream, fps = probe(args.input)
    width, height = stream["width"], stream["height"]
    if (width, height) != (WIDTH, HEIGHT) and not args.make_lr:
        raise ValueError("Expected 320×180 LR video. Use --make-lr to downscale.")
    if args.make_lr and (width < WIDTH or height < HEIGHT):
        raise ValueError("--make-lr requires input at least 320×180")
    decoder = Path(os.environ.get("LV_CODEC_DECODER", DECODER)).resolve()
    if (args.codec and not args.make_lr and os.access(decoder, os.X_OK) and decoder.is_file()
            and stream.get("codec_name") == "h264" and stream.get("has_b_frames") == 0
            and stream.get("pix_fmt") in ("yuv420p", "yuv444p")
            and stream.get("field_order") in (None, "unknown", "progressive")):
        # The patched decoder accepts one H.264 stream. Copy it without re-encoding.
        single = temp / "input.mp4"
        subprocess.run(FFMPEG + ["-i", str(args.input), "-map", f"0:{stream['index']}",
                                 "-c:v", "copy", str(single)], check=True)
        return decoded_frames([str(decoder), str(single), "--validity"], codec=True), fps, True
    return video_frames(args.input, stream, args.make_lr), fps, False


def upscale(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    if ((device == "cuda" and not torch.cuda.is_available())
            or (device == "mps" and not torch.backends.mps.is_available())):
        raise ValueError(f"{device} is unavailable")
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    checkpoint = args.checkpoint or ROOT / (CODEC_CHECKPOINT if args.codec else CHECKPOINT)
    infile = args.lr_npy or args.input
    destinations = [infile.resolve(), checkpoint.resolve(), args.output.resolve()]
    if args.stats:
        destinations.append(args.stats.resolve())
    if len(set(destinations)) != len(destinations):
        raise ValueError("Input, checkpoint, output video and stats must be different files")

    with TemporaryDirectory(prefix=".upscale-", dir=args.output.resolve().parent) as directory:
        temp = Path(directory)
        frames, fps, use_codec = source_frames(args, temp)
        flow = "codec" if use_codec else "spynet"
        if args.codec and not use_codec:
            print("Decoder priors unavailable for this input. Using SPyNet.", file=sys.stderr)
        student, spy, metadata = load_v4(checkpoint, device, flow=flow)
        cfg = Setting("upscale", tau=args.tau, reuse=True, sends=True,
                      still_refresh=0 if use_codec else 16, refresh_frac=0.5)
        model = V4(student, spy, cfg, flow=flow, dense_cold=True).eval()
        command = FFMPEG + [
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{4*WIDTH}x{4*HEIGHT}",
            "-framerate", fps, "-i", "pipe:0",
        ]
        if args.input:
            command += ["-i", str(args.input), "-map", "0:v:0", "-map", "1:a?", "-c:a", "aac"]
        output = temp / "output.mp4"
        command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]

        tiles = (HEIGHT // 4) * (WIDTH // 4)
        rows = []
        count = 0
        inputs = ((torch.from_numpy(rgb.copy()).permute(2, 0, 1).to(device, torch.float32) / 255, priors)
                  for rgb, priors in frames)
        start = perf_counter()
        with closing(frames), closing(stream_v4_ledger(model, inputs)) as stream, \
                subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for index, (image, ledger) in enumerate(stream):
                pixels = (image[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0)
                mask = model.tile_activity
                if args.stats:
                    rows.append(dict(frame=index, event_g=ledger["event_macs"] / 1e9,
                                     tiles_active=tiles if mask is None else int(mask.sum().item()),
                                     tiles_total=tiles, reset=ledger["reset"]))
                encoder.stdin.write(pixels.contiguous().cpu().numpy().tobytes())
                count += 1
            encoder.stdin.close()
            if count == 0:
                raise ValueError("Input contains no video frames")
            if encoder.wait():
                raise ValueError("FFmpeg output encoding failed")
        elapsed = perf_counter() - start
        if args.stats:
            stats = dict(device=device, flow=flow, tau=args.tau, **metadata,
                         seconds=elapsed, fps=count / elapsed, frames=rows)
            with TemporaryDirectory(prefix=".upscale-stats-", dir=args.stats.resolve().parent) as stats_directory:
                stats_file = Path(stats_directory) / "stats.json"
                stats_file.write_text(json.dumps(stats, indent=2) + "\n")
                stats_file.replace(args.stats)
        output.replace(args.output)
    print(f"{count} frames in {elapsed:.2f}s ({count/elapsed:.2f} fps) on {device} [{flow}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", help="320×180 input video")
    parser.add_argument("output", type=Path, help="Upscaled MP4")
    parser.add_argument("--lr-npy", type=Path, help="Use a uint8 RGB NumPy clip instead of positional input")
    parser.add_argument("--make-lr", action="store_true", help="Downscale the input to 320×180")
    parser.add_argument("--fps", type=Fraction, default=Fraction(30), help="Output frame rate for NumPy clips")
    parser.add_argument("--tau", type=float, default=2, help="Tile change threshold (default: 2)")
    parser.add_argument("--codec", action="store_true", help="Use the codec checkpoint and H.264 decoder priors")
    parser.add_argument("--checkpoint", type=Path, help="Override the EMA checkpoint")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--stats", type=Path, help="Write per-frame event GMAC and active tiles to JSON")
    args = parser.parse_args()
    if (args.input is None) == (args.lr_npy is None):
        parser.error("provide input video or --lr-npy PATH")
    if not isfinite(args.tau) or args.tau < 0 or args.fps <= 0:
        parser.error("tau must be finite and nonnegative, and fps must be positive")
    try:
        upscale(args)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
