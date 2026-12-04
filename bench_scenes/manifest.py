"""Freeze one manifest per scene type. Frame hashes are over C-order RGB uint8 bytes."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import quote
import zipfile

import numpy as np


XIPH = "https://media.xiph.org/video/derf/y4m/"
VCD = "https://vcdpublic.blob.core.windows.net/vcd1/yuv420/th/"
GAMES = "https://arete.tele.agh.edu.pl/hd-dsequa/videos/"
REDS = "https://huggingface.co/datasets/snah/REDS/resolve/main/"
VID4 = "https://storage.googleapis.com/gresearch/comisr/data/"
VID4_CLIPS = {"calendar": (41, 576, 720), "city": (34, 576, 704),
              "foliage": (49, 480, 720), "walk": (47, 480, 720)}
REDS4_CLIPS = ("000", "011", "015", "020")
PAPER_TRACKS = {"reds4": "cdaproto", "vid4": "comisr-causal"}
WEBCAMS = (
    "54e9f7b6a15b07e90b4836eb6ffb58ae", "2326ac1d3e069fbd86e2ca79082e19f9",
    "fbdfa436d72b83ff284396579bcd6da5", "8bff85c461e9f6ae39f3900d581b1d05",
    "0380a333cb0fef69001fb4260e2a705f", "2242e0be13a37cf78b00aaeafa54d4a7",
)
RING = {
    "largo": ("2025 Largo, FL tornado flips mobile home.webm", ""),
    "bear": ("Surveillance camera captures bear in Franklin County for first time in nearly 20 years.webm", "license review needed"),
    "hilliard": ("Home surveillance camera captures Hilliard shooting.webm", "license review needed"),
    "fuentes": ("CC-TV Footage Shows Triple Homicide Suspect Standing Near Nick Fuentes' Door - Part 1.webm", ""),
    "encounter": ("Doorbell Chud - Full Original Unedited Ring Doorbell Encounter Without Commentary.webm",
                  "license review needed; personality rights; de minimis"),
}
STUBS = {
    "pevid": "https://www.epfl.ch/labs/mmspg/downloads/pevid-hd/",
    "virat": "https://viratdata.org/",
    "cityflow": "https://www.aicitychallenge.org/ai-city-challenge-dataset-access/",
}
REVIEWED_TYPES = ("webcams-vcd2", "cctv-meva")
TYPES = ("calls", "webcams", "doorbells", "gameplay", "reds-dev", *PAPER_TRACKS, *REVIEWED_TYPES)
LEGACY = ("calls-legacy", "reds-dev-official")
CRFS = (18, 23, 28)


def compressed_scene(scene, crf):
    if scene not in TYPES + LEGACY or crf not in CRFS:
        raise ValueError(f"Unsupported compressed track: {scene} CRF {crf}")
    name = f"{scene}-crf{crf}"
    return f"{name}-{PAPER_TRACKS[scene]}" if scene in PAPER_TRACKS else name


def sources(scene):
    if scene == "calls":
        for name in ("FourPeople", "Johnny", "KristenAndSara", "vidyo1", "vidyo3", "vidyo4"):
            suffix = "_720p_60fps" if name.startswith("vidyo") else "_1280x720_60"
            yield dict(id=name, url=XIPH + name + suffix + ".y4m", licence="public domain")
    elif scene == "webcams":
        for name in WEBCAMS:
            yield dict(id=name[:8], url=VCD + name + "_1920x1080_30.yuv", licence="CDLA-Permissive-2.0",
                       raw_yuv=True)
    elif scene == "doorbells":
        for name, (file, terms) in RING.items():
            file = file.replace(" ", "_")
            h = hashlib.md5(file.encode()).hexdigest()
            yield dict(id=name, url=f"https://upload.wikimedia.org/wikipedia/commons/{h[0]}/{h[:2]}/{quote(file)}",
                       page=f"https://commons.wikimedia.org/wiki/File:{quote(file)}", licence="PD-automated",
                       rights_notes=terms)
    elif scene == "gameplay":
        for name in ("GTAV", "STARCRAFT", "WITCHER3", "RUST_lake"):
            yield dict(id=name, url=GAMES + name + ".y4m", licence="game-content rights vary; no blanket licence")


def sha256(path):
    with open(path, "rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(2**20), b""):
            digest.update(block)
        return digest.hexdigest()


def frame_hash(frames):
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(np.ascontiguousarray(frame))
    return digest.hexdigest()


def download(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(["curl", "-fL", "--retry", "3", "-A",
                        "deltasr-benchmark/1.0 (research reproducibility)",
                        "-o", str(partial), url], check=True)
        partial.replace(dest)
    return dest


def resize_weights(length):
    # MATLAB imresize cubic (Keys a=-0.5), half-pixel centers, symmetric edges.
    scale = 0.25
    center = (np.arange(length // 4) + 0.5) / scale - 0.5
    indices = np.floor(center[:, None]).astype(int) + np.arange(-7, 9)
    x = np.abs((center[:, None] - indices) * scale)
    weights = np.where(x <= 1, (1.5*x - 2.5)*x*x + 1,
                       np.where(x < 2, ((-0.5*x + 2.5)*x - 4)*x + 2, 0))
    weights /= weights.sum(axis=-1, keepdims=True)
    indices %= 2 * length
    return np.minimum(indices, 2 * length - 1 - indices), weights


def downsample(frame, vertical, horizontal):
    iy, wy = vertical
    ix, wx = horizontal
    temp = np.einsum("ot,otwc->owc", wy, frame[iy])
    result = np.einsum("ot,hotc->hoc", wx, temp[:, ix])
    return np.floor(result + 0.5).clip(0, 255).astype(np.uint8)


def prepare_video(path, dest, source, frames=100, height=720, width=1280, *, start_frame=0):
    raw = ["-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", "1920x1080",
           "-framerate", "30"] if source.get("raw_yuv") else []
    stream = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", *raw, "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)
    ]))["streams"][0]
    h, w = stream["height"], stream["width"]
    if height % 4 or width % 4 or h < height or w < width:
        raise ValueError(f"{path}: {w}x{h} cannot supply {width}x{height} x4 crop")
    y, x = (h - height) // 2, (w - width) // 2
    matrix = stream.get("color_space", "unknown")
    color_range = stream.get("color_range", "unknown")
    is_rgb = stream["pix_fmt"].startswith(("rgb", "bgr", "gbr"))
    # Untagged YUV uses BT.601/limited, matching FFmpeg swscale's default matrix.
    matrices = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601",
                "smpte240m": "smpte240m", "fcc": "fcc", "bt2020nc": "bt2020",
                "unknown": "bt601", "unspecified": "bt601"}
    in_matrix = None if is_rgb else matrices[matrix]
    in_range = "full" if is_rgb or color_range == "pc" or stream["pix_fmt"].startswith("yuvj") else "limited"
    scale = "" if is_rgb else f",scale=in_color_matrix={in_matrix}:in_range={in_range}:out_range=full:flags=bilinear+accurate_rnd"
    dest.mkdir()
    hr = np.lib.format.open_memmap(dest / "hr.npy", "w+", np.uint8, (frames, height, width, 3))
    lr = np.lib.format.open_memmap(dest / "lr.npy", "w+", np.uint8, (frames, height // 4, width // 4, 3))
    vertical, horizontal = resize_weights(height), resize_weights(width)
    decoded = hashlib.sha256()
    trim = f"trim=start_frame={start_frame}," if start_frame else ""
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-xerror", "-threads", "1", "-filter_threads", "1",
               *raw, "-noautorotate", "-i", str(path), "-map", "0:v:0",
               "-vf", f"{trim}showinfo{scale},format=rgb24", "-frames:v", str(frames),
               "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "pipe:1"]
    with tempfile.TemporaryFile() as log, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as proc:
        for i in range(frames):
            data = proc.stdout.read(h * w * 3)
            if len(data) != h * w * 3:
                log.seek(0)
                raise ValueError(f"{path}: expected {frames} frames, got {i}. {log.read().decode(errors='replace')[-1500:]}")
            decoded.update(data)
            native = np.frombuffer(data, np.uint8).reshape(h, w, 3)
            hr[i] = native[y:y+height, x:x+width]
            lr[i] = downsample(hr[i], vertical, horizontal)
        if proc.wait():
            log.seek(0)
            raise RuntimeError(log.read().decode(errors="replace")[-1500:])
        log.seek(0)
        timestamps = [int(p) for p in re.findall(rb"\bn:\s*\d+\s+pts:\s*(-?\d+)", log.read())][:frames]
    if len(timestamps) != frames:
        raise ValueError(f"{path}: missing native PTS")
    hr.flush()
    lr.flush()
    return dict(source, source_sha256=sha256(path), decoded_sha256=decoded.hexdigest(),
                hr_sha256=frame_hash(hr), lr_sha256=frame_hash(lr), frames=frames, pts=timestamps,
                time_base=stream["time_base"], native_size=[w, h], codec=stream["codec_name"],
                pix_fmt=stream["pix_fmt"], nominal_fps=stream["r_frame_rate"],
                color_matrix=matrix, color_range=color_range, decode_matrix=in_matrix, decode_range=in_range,
                color_primaries=stream.get("color_primaries"), color_transfer=stream.get("color_transfer"),
                crop=[x, y, width, height], degradation="matlab-compatible-bicubic-x4-aa")


def reds_archives(root):
    paths = {}
    for key in ("hr", "lr"):
        name = {"hr": "val_sharp.zip", "lr": "val_sharp_bicubic.zip"}[key]
        path = download(REDS + name, root / "sources" / "reds" / name)
        paths[key] = (path, sha256(path))
    return paths


def archived_frames(path, clip):
    import io
    from PIL import Image

    with zipfile.ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist()
                       if n.endswith(".png") and Path(n).parent.name == clip)
        return np.stack([np.asarray(Image.open(io.BytesIO(archive.read(n))).convert("RGB")) for n in names])


def prepared_arrays(scene, dest, reds, archives=None):
    from lv import data, metrics_data
    from PIL import Image

    clips = data.DEV if scene.startswith("reds") else metrics_data.SETS["Calm"]["clips"]
    for clip in clips:
        if scene.startswith("reds"):
            name = f"{clip:03d}"
            published_clip = f"{clip - 240:03d}"
            if archives is not None:
                hr = archived_frames(archives["hr"][0], published_clip)
                raw_lr = archived_frames(archives["lr"][0], published_clip)
                source_files = {path.name: digest for path, digest in archives.values()}
            else:
                arrays = data.Clip(reds, clip)
                hr, raw_lr = arrays.hr, arrays.lr
                source_files = {"hr.npy": sha256(Path(arrays.d) / "hr.npy"),
                                "lr.npy": sha256(Path(arrays.d) / "lr.npy")}
            source = dict(url=REDS + "val_sharp.zip", lr_url=REDS + "val_sharp_bicubic.zip",
                          licence="CC-BY-4.0", codec="PNG (repo-decoded arrays)",
                          published_clip=published_clip, nominal_fps="unknown")
            degradation = "official-reds-bicubic-x4"
        else:
            name = clip
            source = next(s for s in sources("calls") if s["id"] == clip)
            source_files = {}
            frames = {}
            for key in ("gt", "lq"):
                paths = sorted((Path(metrics_data.ROOT) / "Calm" / key / clip).glob("*.png"))[:100]
                if len(paths) != 100:
                    raise ValueError(f"Legacy Calm requires 100 frames in assets/data/Calm/{key}/{clip}")
                for path in paths:
                    source_files[f"{key}/{path.name}"] = sha256(path)
                frames[key] = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
            hr, raw_lr = frames["gt"], frames["lq"]
            source.update(codec="PNG (legacy repo frames)", nominal_fps="60/1")
            degradation = "legacy-pil-bicubic-x4"
        if (hr.shape != (100, 720, 1280, 3) or raw_lr.shape != (100, 180, 320, 3)
                or hr.dtype != np.uint8 or raw_lr.dtype != np.uint8):
            raise ValueError(f"{scene}/{name}: wrong frame count, size or dtype")
        target = dest / name
        target.mkdir()
        np.save(target / "hr.npy", hr)
        if scene == "reds-dev":
            v, h = resize_weights(720), resize_weights(1280)
            lr = np.stack([downsample(frame, v, h) for frame in hr])
            degradation = "matlab-compatible-bicubic-x4-aa"
        else:
            lr = raw_lr
        np.save(target / "lr.npy", lr)
        yield dict(source, id=name, source_sha256=hashlib.sha256(json.dumps(source_files, sort_keys=True).encode()).hexdigest(),
                   source_files_sha256=source_files, source_hash_kind="local artifact hash index",
                   decoded_sha256=frame_hash(hr), hr_sha256=frame_hash(hr), lr_sha256=frame_hash(lr),
                   frames=100, native_size=[1280, 720], crop=[0, 0, 1280, 720], degradation=degradation,
                   pts=list(range(100)) if scene == "calls-legacy" else None,
                   time_base=str(1 / Fraction(source["nominal_fps"])) if scene == "calls-legacy" else None,
                   color_matrix="RGB (upstream conversion unrecorded)", color_range="full")


def paper_arrays(root, scene, dest, reds4_gt):
    from PIL import Image

    if scene == "vid4":
        archives = {key: download(VID4 + f"vid4_{file}.zip", root / "sources" / "vid4" / f"vid4_{file}.zip")
                    for key, file in (("hr", "hr"), ("lr", "lr_4x"))}
        hashes = {key: sha256(path) for key, path in archives.items()}
        sizes = VID4_CLIPS
    else:
        sizes = dict.fromkeys(REDS4_CLIPS, (100, 720, 1280))

    for name, (n, h, w) in sizes.items():
        if scene == "vid4":
            hr, lr = (archived_frames(archives[key], name) for key in ("hr", "lr"))
            provenance = dict(url=VID4 + "vid4_hr.zip", lr_url=VID4 + "vid4_lr_4x.zip",
                              source_files_sha256=hashes, licence="no dataset licence located",
                              degradation="comisr-released-gaussian-bd-x4", nominal_fps="10")
        else:
            paths = sorted((reds4_gt / name).glob("*.png"))
            if len(paths) != n:
                raise ValueError(f"{reds4_gt / name}: expected {n} REDS4 PNGs, got {len(paths)}")
            hr = np.stack([np.array(Image.open(path).convert("RGB")) for path in paths])
            if hr.shape != (n, h, w, 3):
                raise ValueError(f"{scene}/{name}: unexpected REDS4 image dimensions {hr.shape}")
            v, x = resize_weights(h), resize_weights(w)
            lr = np.stack([downsample(frame, v, x) for frame in hr])
            provenance = dict(source_dir=str(reds4_gt / name), source_files_sha256={p.name: sha256(p) for p in paths},
                              licence="CC-BY-4.0", degradation="matlab-compatible-bicubic-x4-aa", nominal_fps="24")

        if hr.shape != (n, h, w, 3) or lr.shape != (n, h // 4, w // 4, 3):
            raise ValueError(f"{scene}/{name}: unexpected HR/LR dimensions {hr.shape}, {lr.shape}")
        target = dest / name
        target.mkdir()
        np.save(target / "hr.npy", hr)
        np.save(target / "lr.npy", lr)
        yield dict(provenance, id=name, hr_sha256=frame_hash(hr), lr_sha256=frame_hash(lr),
                   source_sha256=hashlib.sha256(json.dumps(provenance["source_files_sha256"], sort_keys=True).encode()).hexdigest(),
                   decoded_sha256=frame_hash(hr), frames=n, native_size=[w, h], crop=[0, 0, w, h], codec="PNG",
                   color_matrix="RGB (upstream conversion unrecorded)", color_range="full")


def read_manifest(root, scene, verify=False):
    directory = root / scene
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["type"] != scene:
        raise ValueError(f"{directory}: mismatched manifest type")
    if verify:
        for clip in manifest["clips"]:
            for pair in ("hr", "lr"):
                path = directory / clip["id"] / f"{pair}.npy"
                if frame_hash(np.load(path, mmap_mode="r")) != clip[f"{pair}_sha256"]:
                    raise ValueError(f"Frozen stream hash mismatch: {path}")
            if manifest.get("track") == "compressed":
                for file in ("input.mp4", "mv.npy", "residual.npy", "is_i.npy"):
                    path = directory / clip["id"] / file
                    if sha256(path) != clip["codec_artifacts"][file]:
                        raise ValueError(f"Frozen codec artifact hash mismatch: {path}")
    return manifest


def freeze(root, scene, reds, archives=None, *, reds4_gt=Path("assets/data/REDS4/gt")):
    if (root / scene).exists():
        read_manifest(root, scene, verify=True)
        return
    if scene in REVIEWED_TYPES:
        raise ValueError(f"{scene}: freeze the reviewed clean pairs with scripts.prep_bigtest prep first")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        target = Path(directory) / scene
        target.mkdir()
        ffmpeg = None
        if scene in PAPER_TRACKS:
            clips = list(paper_arrays(root, scene, target, reds4_gt))
        elif scene.startswith("reds") or scene == "calls-legacy":
            clips = list(prepared_arrays(scene, target, reds, archives))
        else:
            ffmpeg = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
            clips = []
            for source in sources(scene):
                suffix = Path(source["url"]).suffix
                path = download(source["url"], root / "sources" / scene / (source["id"] + suffix))
                clips.append(prepare_video(path, target / source["id"], source))
        for clip in clips:
            clip["cluster"] = clip["id"]
        manifest = dict(version=1, type=scene, ffmpeg=ffmpeg, clips=clips)
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        target.rename(root / scene)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("types", nargs="+", choices=TYPES + LEGACY + tuple(STUBS))
    parser.add_argument("--root", type=Path, default=Path("assets/bench_scenes"))
    parser.add_argument("--reds", type=Path, default=Path("assets/reds"))
    parser.add_argument("--reds4-gt", type=Path, default=Path("assets/data/REDS4/gt"),
                        help="Directory containing the REDS4 GT PNG folders 000, 011, 015, 020")
    parser.add_argument("--fetch-reds", action="store_true", help="Fetch official validation archives rather than repo arrays")
    parser.add_argument("--compressed", action="store_true",
                        help="Derive CRF 18/23/28 tracks from frozen clean pairs")
    parser.add_argument("--decoder", type=Path, help="Path to the built cda-decode executable")
    parser.add_argument("--crf", type=int, choices=CRFS, action="append",
                        help="With --compressed, freeze only the chosen CRF (repeatable)")
    parser.add_argument("--encoder", type=Path, help="FFmpeg executable for compression (default: ffmpeg on PATH)")
    args = parser.parse_args()
    if (args.crf or args.encoder) and not args.compressed:
        parser.error("--crf and --encoder require --compressed")
    archives = None
    for scene in args.types:
        if scene in STUBS:
            parser.error(f"{scene} requires owner access at {STUBS[scene]} (see bench_scenes/README.md)")
        if args.fetch_reds and scene in ("reds-dev", "reds-dev-official") and archives is None and not (args.root / scene).exists():
            archives = reds_archives(args.root)
        freeze(args.root, scene, args.reds, archives, reds4_gt=args.reds4_gt)
        print(args.root / scene / "manifest.json", flush=True)
        if args.compressed:
            from .compressed import freeze_compressed
            decoder = args.decoder or args.root / "codec" / "cda-decode"
            for crf in dict.fromkeys(args.crf or CRFS):
                freeze_compressed(args.root, scene, crf, decoder, encoder=args.encoder)
                print(args.root / compressed_scene(scene, crf) / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
