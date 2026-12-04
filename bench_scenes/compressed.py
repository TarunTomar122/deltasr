"""Freeze paired compressed inputs and their per-frame H.264 decoder metadata."""
from fractions import Fraction
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from .manifest import downsample, frame_hash, read_manifest, resize_weights, sha256


def encode(lr, path, crf, fps, *, encoder=None):
    _, h, w, _ = lr.shape
    command = [
        str(encoder or "ffmpeg"), "-nostdin", "-v", "error", "-xerror", "-filter_threads", "1",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
        "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "medium", "-tune", "zerolatency", "-threads", "1", "-bf", "0",
        "-refs", "1", "-g", "30", "-sc_threshold", "0", "-crf", str(crf),
        "-maxrate", "1000k", "-bufsize", "1000k", "-pix_fmt", "yuv420p",
        "-vf", "scale=out_color_matrix=bt601:in_range=full:out_range=limited:flags=bilinear+accurate_rnd",
        "-colorspace", "smpte170m", "-color_range", "tv", str(path),
    ]
    subprocess.run(command, input=memoryview(np.ascontiguousarray(lr)).cast("B"), check=True)
    return command[:-1] + ["input.mp4"]


def encode_paper(lr, path, scene, crf, encoder):
    _, h, w, _ = lr.shape
    fps = 24 if scene == "reds4" else 10
    base = [str(encoder or "ffmpeg"), "-nostdin", "-v", "error", "-xerror"]
    raw = ["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
           "-framerate", str(fps), "-i", "pipe:0"]
    data = memoryview(np.ascontiguousarray(lr)).cast("B")
    commands = []
    if scene == "reds4":
        cap = {18: 1000, 23: 500, 28: 300}[crf]
        options = ["-preset", "medium", "-maxrate", f"{cap}k", "-bufsize", f"{2 * cap}k",
                   "-keyint_min", "25", "-g", "25", "-bf", "0", "-sc_threshold", "0"]
    else:
        # COMISR's sample first encodes a lossless H.264 intermediate.
        lossless = path.with_name("lossless.mp4")
        prepare = base + raw + ["-c:v", "libx264", "-pix_fmt", "yuv444p", "-crf", "0", str(lossless)]
        subprocess.run(prepare, input=data, check=True)
        commands.append(prepare[:-1] + [lossless.name])
        raw = ["-i", str(lossless)]
        data = None
        options = ["-bf", "0", "-refs", "1"]
    command = base + raw + ["-c:v", "libx264", "-pix_fmt", "yuv444p", *options, "-crf", str(crf), str(path)]
    subprocess.run(command, input=data, check=True)
    if scene == "vid4":
        lossless.unlink()
        command[command.index("-i") + 1] = lossless.name
    return commands + [command[:-1] + [path.name]]


def decode(decoder, path, shape, *, validity=False):
    n, h, w, _ = shape
    fields = [("header", "=u8", (5,)), ("lr", "u1", (h, w, 3)),
                        ("mv", "=i2", (h, w, 2)), ("residual", "u1", (h, w))]
    if validity:
        fields.append(("validity", "u1", (h, w)))
    records = np.dtype(fields)
    start = perf_counter()
    command = [str(decoder.resolve()), str(path)]
    if validity:
        command.append("--validity")
    raw = subprocess.check_output(command)
    wall = (perf_counter() - start) * 1000
    if len(raw) != n * records.itemsize:
        raise ValueError(f"{path}: expected {n} output frames of {w}×{h}")
    frames = np.frombuffer(raw, dtype=records)
    is_i, decode_us, export_us, blocks, rgb_us = frames["header"].T
    if is_i[0] != 1 or np.any(is_i > 1):
        raise ValueError(f"{path}: expected an initial I-frame and I/P only")
    work = dict(
        decode_with_export_ms_by_frame=(decode_us / 1000).tolist(),
        mv_residual_export_ms_by_frame=(export_us / 1000).tolist(),
        rgb_and_side_data_read_ms_by_frame=(rgb_us / 1000).tolist(),
        process_wall_ms=wall, inter_macroblocks_by_frame=blocks.tolist(),
        residual_abs_subtractions_by_frame=(blocks * 256).tolist(),
        mv_component_writes_by_frame=(blocks * 512).tolist(), metadata_bytes_per_frame=h * w * (5 + validity) + 1,
    )
    result = frames["lr"], frames["mv"], frames["residual"], is_i.astype(np.uint8), work
    if validity:
        return (*result, frames["validity"])
    return result


def freeze_compressed(root, scene, crf, decoder, *, encoder=None):
    from .manifest import PAPER_TRACKS, compressed_scene

    name = compressed_scene(scene, crf)
    destination = root / name
    base = read_manifest(root, scene, verify=True)
    base_hash = sha256(root / scene / "manifest.json")
    if destination.exists():
        existing = read_manifest(root, name, verify=True)
        if existing["source_manifest_sha256"] != base_hash:
            raise ValueError(f"{name}: source manifest changed")
        return
    decoder = decoder.resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        target = Path(work) / name
        target.mkdir()
        rows = []
        encoder_version = subprocess.check_output([str(encoder or "ffmpeg"), "-version"], text=True).splitlines()[0]
        for source in base["clips"]:
            origin = root / scene / source["id"]
            clip = target / source["id"]
            clip.mkdir()
            hr = np.load(origin / "hr.npy", mmap_mode="r")
            lr = np.load(origin / "lr.npy", mmap_mode="r")
            # The legacy PIL diagnostic is frozen separately from this BI track.
            if source["degradation"] == "legacy-pil-bicubic-x4":
                v, h = (resize_weights(size) for size in hr.shape[1:3])
                lr = np.stack([downsample(frame, v, h) for frame in hr])
            fps = Fraction(source["nominal_fps"] if source["nominal_fps"] != "unknown" else 30)
            if fps <= 0:
                raise ValueError(f"{scene}/{source['id']}: invalid nominal frame rate")
            bitstream = clip / "input.mp4"
            if scene in PAPER_TRACKS:
                commands = encode_paper(lr, bitstream, scene, crf, encoder)
            else:
                commands = [encode(lr, bitstream, crf, fps, encoder=encoder)]
            decoded, mv, residual, is_i, work = decode(decoder, bitstream, lr.shape)
            if scene == "reds4" and np.flatnonzero(is_i).tolist() != list(range(0, len(lr), 25)):
                raise ValueError(f"{bitstream}: expected one I-frame every 25 frames")
            (clip / "hr.npy").hardlink_to(origin / "hr.npy")
            np.save(clip / "lr.npy", decoded)
            for key, value in (("mv", mv), ("residual", residual), ("is_i", is_i)):
                np.save(clip / (key + ".npy"), value)
            artifacts = {file: sha256(clip / file) for file in ("input.mp4", "mv.npy", "residual.npy", "is_i.npy")}
            row = dict(source, degradation=("gaussian-bd-x4-then-h264" if scene == "vid4" else "bicubic-x4-then-h264"),
                       clean_lr_sha256=frame_hash(lr), lr_sha256=frame_hash(decoded), codec_artifacts=artifacts,
                       encoder_argv=commands[-1], encoded_fps=str(fps), extraction=work)
            if len(commands) > 1:
                row["encoder_prep_argv"] = commands[0]
            rows.append(row)
        manifest = dict(version=2, type=name, track="compressed", crf=crf, source_type=scene,
                        source_manifest_sha256=base_hash, ffmpeg=encoder_version,
                        decoder="FFmpeg 7.1.3 native H.264 with bench_scenes/codec/ffmpeg-priors.patch",
                        decoder_sha256=sha256(decoder), extraction_host=platform.platform(), clips=rows)
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        target.rename(destination)
