"""Catalog, review and freeze the r68 still-camera test sets before inference."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import quote, urlencode
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw

from bench_scenes.manifest import REVIEWED_TYPES, compressed_scene, download, prepare_video, read_manifest, sha256
from scripts.prep_still import frame_preview, write_json

WEBCAMS, CCTV = REVIEWED_TYPES
TARGETS = {WEBCAMS: 50, CCTV: 40}
FRAMES, WIDTH, HEIGHT = 100, 1280, 720
VCD2 = "https://vcdpublic.blob.core.windows.net/vcd2/"
VCD2_LIST = "https://raw.githubusercontent.com/microsoft/VCD/main/download/vcd2/raw_mkv_list.txt"
MEVA = "https://mevadata-public-01.s3.amazonaws.com/"
MEVA_TABLE = ("https://gitlab.kitware.com/meva/meva-data-repo/-/raw/master/"
              "metadata/meva-clip-camera-and-time-table.txt")
MEVA_PREFIX = "drops-123-r13/"
IDENTITY = ("person", "room", "take")
REVIEW_FIELDS = {WEBCAMS: IDENTITY, CCTV: ("event",)}
THUMB = (32, 18)
STAMP = (0, 24, 49, 74, 99)
POPCOUNT = np.array([n.bit_count() for n in range(256)], dtype=np.uint8)
FULL_LUMA = np.rint((np.arange(256) - 16) * 255 / 219).clip(0, 255).astype(np.uint8)


def fetch(url):
    return subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "120", url])


def load(path):
    return json.loads(path.read_text())


def rank(source_id):
    return hashlib.sha256(("r68" + source_id).encode()).hexdigest()


def vcd_catalog():
    sources = {"listing": VCD2_LIST, "metadata": VCD2 + "metadata/vcd2_metadata.csv"}
    listing, metadata = (fetch(url) for url in sources.values())
    paths = listing.decode().splitlines()
    rows = {row["relative_path"]: row for row in csv.DictReader(io.StringIO(metadata.decode("utf-8-sig")))}
    if len(paths) != len(set(paths)) or set(paths) != rows.keys():
        raise ValueError("VCD2 metadata and original download list disagree")
    candidates, exclusions = [], {}
    for path in paths:
        if not re.fullmatch(r"raw/mkv/[0-9a-f]+\.mkv", path):
            raise ValueError(f"Unexpected VCD2 original path {path}")
        source_id = Path(path).stem
        row = rows[path]
        w, h = map(int, row["video_resolution"].split("x"))
        count = int(row["video_frames"])
        if w < WIDTH or h < HEIGHT or count < FRAMES:
            exclusions[source_id] = "insufficient native resolution or frame count"
            continue
        candidates.append(dict(id=source_id, url=VCD2 + path, licence="CDLA-Permissive-2.0",
                               licence_url="https://github.com/microsoft/VCD/blob/main/LICENSE-DATA",
                               published_frames=count))
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in zip(sources, (listing, metadata))}
    return candidates, exclusions, sources, hashes


def meva_catalog():
    table_bytes = fetch(MEVA_TABLE)
    table = {}
    for line in table_bytes.decode().splitlines():
        if line.strip() and not line.startswith("#"):
            clip, slot, _, sensor_group, *_ = line.split()
            table[clip] = (slot, sensor_group)
    params = {"list-type": 2, "prefix": MEVA_PREFIX}
    sources = {"listing": MEVA + "?" + urlencode(params), "camera_times": MEVA_TABLE}
    candidates, exclusions = [], {}
    listing_hash = hashlib.sha256()
    while True:
        page = ET.fromstring(fetch(MEVA + "?" + urlencode(params)))
        for obj in page.findall("{*}Contents"):
            key = obj.findtext("{*}Key")
            if not key.endswith(".avi"):
                continue
            size = int(obj.findtext("{*}Size"))
            etag = obj.findtext("{*}ETag")
            listing_hash.update(json.dumps([key, size, etag]).encode() + b"\n")
            clip = Path(key).name.removesuffix(".r13.avi")
            fields = re.fullmatch(r"(\d{4}-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.([\w-]+)\.(G\d+)", clip)
            slot, sensor = table.get(clip, (None, None))
            if not fields or sensor is None or sensor.upper() == "IR":
                exclusions[clip] = "thermal" if sensor == "IR" else "unverified ground camera or timing"
                continue
            date, start, end, location, camera = fields.groups()
            if start >= end or not re.fullmatch(r"\d{4}-\d\d-\d\d\.\d\d-\d\d-\d\d", slot):
                exclusions[clip] = "invalid capture window"
                continue
            candidates.append(dict(id=clip, url=MEVA + quote(key), licence="CC BY 4.0",
                                   licence_url="https://mevadata.org/resources/MEVA-data-license.txt",
                                   attribution="MEVA KF1 by Kitware Inc. and IARPA",
                                   camera=camera, location=location, slot=slot, bytes=size, etag=etag,
                                   start=f"{date}.{start}", end=f"{date}.{end}"))
        if page.findtext("{*}IsTruncated") != "true":
            break
        params["continuation-token"] = page.findtext("{*}NextContinuationToken")
    return candidates, exclusions, sources, {
        "avi_key_size_etag": listing_hash.hexdigest(),
        "camera_times": hashlib.sha256(table_bytes).hexdigest(),
    }


def catalog_scene(work, scene):
    path = work / "catalog.json"
    if path.exists():
        return
    candidates, exclusions, sources, hashes = (vcd_catalog if scene == WEBCAMS else meva_catalog)()
    if len(candidates) < TARGETS[scene] or len({row["id"] for row in candidates}) != len(candidates):
        raise ValueError(f"{scene}: catalog lacks enough distinct candidates")
    for row in candidates:
        row["rank"] = rank(row["id"])
    write_json(path, dict(scene=scene, sources=sources, inventory_hashes=hashes, exclusions=exclusions,
                          candidates=sorted(candidates, key=lambda row: row["rank"])))
    print(f"{scene}: {len(candidates)} candidates, {len(exclusions)} source exclusions", flush=True)


def thumbnail(frame):
    small = cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA)
    return small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)


def hash_frames(thumbs):
    # 64 horizontal and 64 vertical gradient bits, plus a luma check at matching time.
    tiny = np.stack([cv2.resize(frame, (9, 9), interpolation=cv2.INTER_AREA) for frame in thumbs])
    horizontal = tiny[:, :8, 1:] > tiny[:, :8, :-1]
    vertical = tiny[:, 1:, :8] > tiny[:, :-1, :8]
    return np.packbits(np.concatenate([horizontal.reshape(-1, 64), vertical.reshape(-1, 64)], axis=1), axis=1)


def write_sheet(path, rows):
    sheet = Image.new("RGB", (240 * len(rows[0][1]), 157 * len(rows)), "#181818")
    label = ImageDraw.Draw(sheet)
    for i, (name, frames) in enumerate(rows):
        label.text((5, i * 157 + 3), name, fill="white")
        for j, frame in enumerate(frames):
            image = Image.fromarray(frame)
            image.thumbnail((236, 133), Image.Resampling.BOX)
            sheet.paste(image, (240*j + 2, 157*i + 20))
    sheet.save(path, quality=88)


def training_sources(reds, vcd_raw, vcd_review):
    from lv.data import DEV, TEST, train_clips

    red_ids = train_clips(reds)
    if not set(range(270)).difference(TEST, DEV) <= set(red_ids):
        raise ValueError(f"{reds}: expected all 262 staged REDS training clips")
    audit_path = vcd_review.with_name("audit.json")
    review = load(vcd_review)
    kept = {cid: row for cid, row in review["clips"].items() if row["keep"] is True}
    if len(kept) != 31 or review["audit_sha256"] != sha256(audit_path):
        raise ValueError("Expected the checked-in review of all 31 keep=true VCD clips")
    audit = load(audit_path)["clips"]
    for cid in red_ids:
        path = reds / f"{cid:03d}" / "hr.npy"
        yield f"REDS-{cid:03d}", path, None, {}
    for cid, decision in sorted(kept.items()):
        entry = audit[cid]
        labels = {key: decision[key] for key in IDENTITY}
        path = vcd_raw / entry["name"]
        if path.is_file():
            yield f"VCD-{cid}", path, entry["source_sha256"], labels
        else:
            with tempfile.TemporaryDirectory(prefix="r68-reference-") as directory:
                path = download(entry["url"], Path(directory) / entry["name"])
                yield f"VCD-{cid}", path, entry["source_sha256"], labels


def index_training(destination, reds, vcd_raw, vcd_review):
    if destination.exists():
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        target = Path(directory) / "index"
        target.mkdir()
        thumbs, refs, rows = [], [], []
        for name, path, expected_hash, labels in training_sources(reds, vcd_raw, vcd_review):
            digest = sha256(path)
            if expected_hash is None:
                native = np.load(path, mmap_mode="r")
                if native.shape != (FRAMES, HEIGHT, WIDTH, 3) or native.dtype != np.uint8:
                    raise ValueError(f"Unexpected REDS training array {path}")
                views = (native,)
                rgb = native
            else:
                h, w = 1080, 1920
                if digest != expected_hash or path.stat().st_size != 300 * h * w * 3 // 2:
                    raise ValueError(f"VCD training source differs from audit: {path}")
                raw = np.memmap(path, mode="r", dtype=np.uint8).reshape(300, h * w * 3 // 2)
                y = raw[:, :h*w].reshape(-1, h, w)
                top, left = (h - HEIGHT)//2, (w - WIDTH)//2
                views = (y, y[:, top:top+HEIGHT, left:left+WIDTH])
                rgb = [np.asarray(frame_preview(raw[i], (h, w), (236, 133), rgb=True))
                       for i in (0, 74, 149, 224, 299)]
            for view_index, view in enumerate(views):
                for i, frame in enumerate(view):
                    thumb = thumbnail(frame)
                    thumbs.append(thumb if expected_hash is None else FULL_LUMA[thumb])
                    refs.append([name, view_index, i])
            if expected_hash is None:
                rgb = [cv2.resize(rgb[i], (236, 133), interpolation=cv2.INTER_AREA) for i in STAMP]
            rows.append((name, rgb))
            if len(rows) == 12:
                write_sheet(target / f"contact-{len(refs):06d}.jpg", rows)
                rows.clear()
            (target / f"{name}.json").write_text(json.dumps(dict(sha256=digest, **labels)) + "\n")
        if rows:
            write_sheet(target / f"contact-{len(refs):06d}.jpg", rows)
        thumbs = np.stack(thumbs)
        np.save(target / "thumbs.npy", thumbs)
        np.save(target / "hashes.npy", hash_frames(thumbs))
        write_json(target / "frames.json", refs)
        write_json(target / "index.json", dict(vcd_review_sha256=sha256(vcd_review),
                   files={path.name: sha256(path) for path in sorted(target.iterdir())}))
        target.rename(destination)
        print(f"Indexed {len(refs)} training frame views", flush=True)


def open_index(directory):
    meta = load(directory / "index.json")
    for name, digest in meta["files"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Training overlap index changed: {name}")
    thumbs = np.load(directory / "thumbs.npy").astype(np.int16)
    hashes = np.load(directory / "hashes.npy")
    reviewed = [load(path) for path in directory.glob("VCD-*.json")]
    labels = {key: {row[key].strip().casefold() for row in reviewed} for key in IDENTITY}
    return thumbs, hashes, load(directory / "frames.json"), labels


def duplicates(views, index):
    refs, hashes, names, _ = index
    matches = {}
    for view_id, view in enumerate(views):
        thumbs = np.stack([thumbnail(frame) for frame in view])
        for frame, (thumb, bits) in enumerate(zip(thumbs, hash_frames(thumbs))):
            distance = POPCOUNT[np.bitwise_xor(hashes, bits)].sum(axis=1)
            nearby = np.flatnonzero(distance <= 6)
            errors = np.abs(refs[nearby] - thumb).mean(axis=(1, 2))
            for offset in np.flatnonzero(errors <= 10):
                idx = nearby[offset]
                name, ref_view, ref_frame = names[idx]
                errorscore = float(errors[offset])
                if name not in matches or errorscore < matches[name]["luma_mae"]:
                    matches[name] = dict(training_clip=name, training_view=ref_view, training_frame=ref_frame,
                                         candidate_view=view_id, candidate_frame=frame,
                                         hamming=int(distance[idx]), luma_mae=errorscore)
    return [matches[name] for name in sorted(matches)]


def motion_screen(rgb):
    """Find cuts and coherent affine motion with spatially distributed feature tracks."""
    cv2.setRNGSeed(68)
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]
    hist = np.array([np.bincount(frame.ravel() // 8, minlength=32) / frame.size for frame in gray])
    pixels = np.abs(np.diff(np.stack(gray).astype(np.int16), axis=0)).mean(axis=(1, 2))
    hist_delta = np.abs(np.diff(hist, axis=0)).sum(axis=1) / 2
    cuts = np.flatnonzero((pixels >= 28) | ((pixels >= 16) & (hist_delta >= 0.32))) + 1

    h, w = gray[0].shape
    checks, flags, maxima = 0, [], np.zeros(3)
    for i, before in enumerate(gray[:-1]):
        # Spatial coverage prevents a localized moving face or car from dominating the fit.
        points = cv2.goodFeaturesToTrack(before, 180, 0.01, 6)
        if points is None or len(points) < 12:
            continue
        for gap in (1, 10, 25, 50):
            j = i + gap
            if j >= len(gray) or (gap > 1 and i % 5):
                continue
            after, valid, _ = cv2.calcOpticalFlowPyrLK(before, gray[j], points, None)
            if after is None:
                continue
            valid = valid.ravel().astype(bool)
            source, target = points[valid, 0], after[valid, 0]
            if len(source) < 12:
                continue
            transform, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=1.25)
            if transform is None or inliers.mean() < 0.65:
                continue
            shared = source[inliers.ravel().astype(bool)]
            quadrants = (shared[:, 0] >= w/2) + 2 * (shared[:, 1] >= h/2)
            if (np.sum(np.bincount(quadrants, minlength=4) >= 3) < 3
                    or not np.all(np.ptp(shared, axis=0) >= [w/2, h/2])):
                continue
            checks += 1
            a, b = transform[0, :2]
            center = np.array([w/2, h/2])
            shift = np.linalg.norm(transform[:, :2] @ center + transform[:, 2] - center)
            values = [shift, abs(np.degrees(np.arctan2(b, a))), abs(np.hypot(a, b) - 1)]
            maxima = np.maximum(maxima, values)
            thresholds = [1.5, 0.6, 0.012] if gap == 1 else [2.5, 1.0, 0.02]
            if any(value >= limit for value, limit in zip(values, thresholds)):
                flags.append([i, j])
    return dict(cuts=cuts.tolist(), global_motion=flags, affine_checks=checks,
                max_center_shift_px=float(maxima[0]), max_rotation_degrees=float(maxima[1]),
                max_scale_change=float(maxima[2]))


def inspect_candidate(source, scene, index, destination):
    with tempfile.TemporaryDirectory(prefix="r68-raw-") as directory:
        raw = download(source["url"], Path(directory) / Path(source["url"]).name)
        info = dict(source=source)
        if "bytes" in source and raw.stat().st_size != source["bytes"]:
            raise ValueError(f"{source['id']}: object size differs from the frozen catalog")
        probe = subprocess.run(["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
                                "-count_frames", "-show_streams", "-of", "json", str(raw)],
                               capture_output=True, check=False)
        streams = json.loads(probe.stdout or "{}").get("streams", [])
        stream = streams[0] if streams else {}
        count = int(str(stream.get("nb_read_frames", "0")).replace("N/A", "0"))
        if (probe.returncode or probe.stderr or count < FRAMES or stream["width"] < WIDTH
                or stream["height"] < HEIGHT or (scene == WEBCAMS and stream["codec_name"] != "ffv1")):
            info.update(exclusion="unreadable or ineligible source video", source_sha256=sha256(raw),
                        decoded_frames=count, codec=stream.get("codec_name"),
                        probe_error=probe.stderr.decode(errors="replace")[-600:])
            return info
        start = (count - FRAMES) // 2
        data = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1", "-filter_threads", "1",
            "-noautorotate", "-i", str(raw), "-map", "0:v:0",
            "-vf", f"trim=start_frame={start},scale=320:180:flags=area,format=rgb24",
            "-frames:v", str(FRAMES), "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "pipe:1",
        ])
        preview = np.frombuffer(data, np.uint8).reshape(FRAMES, 180, 320, 3)
        screen = motion_screen(preview)
        write_sheet(destination / "contact.jpg", [(source["id"], [preview[i] for i in STAMP])])
        info.update(window=[start, start + FRAMES], decoded_frames=count, motion=screen,
                    contact_sha256=sha256(destination / "contact.jpg"))
        if screen["cuts"] or screen["global_motion"]:
            info.update(exclusion="automatic cut or global motion", source_sha256=sha256(raw))
            return info
        row = prepare_video(raw, destination / "arrays", source, start_frame=start)
        hr = np.load(destination / "arrays" / "hr.npy", mmap_mode="r")
        matches = duplicates((preview, hr), index)
        info.update(row=row, training_matches=matches)
        if matches:
            info["exclusion"] = "near-duplicate training frame"
            for key in ("hr", "lr"):
                (destination / "arrays" / f"{key}.npy").unlink()
        return info


def simultaneous(source, peer):
    return (source["slot"] == peer["slot"]
            or (source["start"] < peer["end"] and peer["start"] < source["end"]))


def select_rows(candidates, scene, target, assess):
    """Replay rank order, with MEVA location/camera diversity and time exclusions."""
    remaining = list(candidates)
    selected, visited, skipped = [], [], {}
    cameras, locations = Counter(), Counter()
    while remaining and len(selected) < target:
        if scene == CCTV:
            candidate = min(remaining, key=lambda row: (
                cameras[row["camera"]] > 0, locations[row["location"]],
                cameras[row["camera"]], row["rank"]))
        else:
            candidate = remaining[0]
        remaining.remove(candidate)
        if scene == CCTV:
            peer = next((row for row in selected if simultaneous(candidate, row)), None)
            if peer is not None:
                skipped[candidate["id"]] = f"simultaneous capture with {peer['id']}"
                continue
        visited.append(candidate["id"])
        if not assess(candidate):
            continue
        selected.append(candidate)
        if scene == CCTV:
            cameras[candidate["camera"]] += 1
            locations[candidate["location"]] += 1
    return selected, visited, skipped


def review_state(work):
    path = work / "review.json"
    if not path.exists():
        return dict(clips={}), {}, None
    content = path.read_bytes()
    review = json.loads(content)
    digest = review["audit_sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid audit digest in review.json")
    audit = work / "audits" / (digest + ".json")
    if sha256(audit) != digest:
        raise ValueError("Review does not match its audit snapshot")
    snapshot = load(audit)
    expected = set(snapshot["candidates"]) - set(snapshot["exclusions"])
    if review["clips"].keys() != expected:
        raise ValueError("Review clip IDs differ from the audit snapshot")
    return review, snapshot, hashlib.sha256(content).hexdigest()


def check_decision(cid, decision, scene, labels):
    keep = decision["keep"]
    if keep is None:
        return
    if type(keep) is not bool:
        raise ValueError(f"{cid}: keep must be true, false or null")
    if not keep and not decision["notes"].strip():
        raise ValueError(f"{cid}: record the exclusion reason in notes")
    if keep and (decision["training_overlap"] is not False or
                 any(not decision[key].strip() for key in REVIEW_FIELDS[scene])):
        raise ValueError(f"{cid}: approval requires identity/event labels and training_overlap=false")
    if keep and scene == WEBCAMS and any(
            decision[key].strip().casefold() in labels[key] for key in IDENTITY):
        raise ValueError(f"{cid}: person, room or take label overlaps reviewed training data")


def review_selection(work, training, scene, target, *, stage):
    catalog = work / "catalog.json"
    inventory = load(catalog)
    review, previous, reviewed_hash = review_state(work)
    decisions = review["clips"]
    basis = dict(scene=scene, target=target, catalog_sha256=sha256(catalog),
                 training_index_sha256=sha256(training / "index.json"))
    if previous and any(previous[key] != value for key, value in basis.items()):
        raise ValueError("Catalog, training index or target changed since review began")
    if stage:
        versions = dict(ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                        opencv=cv2.__version__)
        if previous and any(previous[key] != value for key, value in versions.items()):
            raise ValueError("FFmpeg or OpenCV changed since review began")
    index = open_index(training)
    candidates_dir = work / "candidates"
    if stage:
        candidates_dir.mkdir(exist_ok=True)
    offered, auto_excluded = {}, {}

    def assess(source):
        cid = source["id"]
        destination = candidates_dir / cid
        evidence = destination / "evidence.json"
        if not evidence.exists():
            if not stage:
                raise ValueError(f"{cid}: run select to replenish the review queue")
            with tempfile.TemporaryDirectory(dir=candidates_dir) as directory:
                building = Path(directory) / "candidate"
                building.mkdir()
                info = inspect_candidate(source, scene, index, building)
                info["training_index_sha256"] = basis["training_index_sha256"]
                info["tools"] = versions
                write_json(building / evidence.name, info)
                building.rename(destination)
            print(f"{cid}: {info.get('exclusion', 'pending blind review')}", flush=True)
        digest = sha256(evidence)
        info = load(evidence)
        if (info["source"] != source or info["training_index_sha256"] != basis["training_index_sha256"]
                or (stage and info["tools"] != versions)):
            raise ValueError(f"{cid}: staged evidence used a different source, training index or tool version")
        if previous.get("candidates", {}).get(cid, digest) != digest:
            raise ValueError(f"{cid}: staged evidence changed after review")
        offered[cid] = digest
        if "exclusion" in info:
            auto_excluded[cid] = info["exclusion"]
            return False
        if sha256(destination / "contact.jpg") != info["contact_sha256"]:
            raise ValueError(f"{cid}: review contact sheet changed")
        if cid not in decisions:
            if not stage:
                raise ValueError(f"{cid}: run select to publish the new review queue")
            decisions[cid] = dict(keep=None, training_overlap=None, notes="",
                                  **dict.fromkeys(REVIEW_FIELDS[scene], ""))
        decision = decisions[cid]
        check_decision(cid, decision, scene, index[3])
        if not stage and decision["keep"] is None:
            raise ValueError(f"{cid}: finish the blind review before preparing the scene")
        return decision["keep"] is not False

    selected, visited, skipped = select_rows(inventory["candidates"], scene, target, assess)
    if stage:
        # Keep previously reviewed rows if a rejected MEVA clip changes the diversity order.
        snapshot = dict(basis, candidates={**previous.get("candidates", {}), **offered},
                        exclusions={**previous.get("exclusions", {}), **auto_excluded},
                        catalog_exclusions=inventory["exclusions"], simultaneous_exclusions=skipped,
                        visited=visited, selection=[source["id"] for source in selected], **versions)
        audits = work / "audits"
        audits.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=audits) as directory:
            path = Path(directory) / "audit.json"
            write_json(path, snapshot)
            digest = sha256(path)
            path.replace(audits / (digest + ".json"))
        review_path = work / "review.json"
        current_hash = sha256(review_path) if review_path.exists() else None
        if current_hash != reviewed_hash:
            raise ValueError("review.json was edited during select. Rerun select to keep those edits.")
        write_json(review_path, dict(review, audit_sha256=digest))
        pending = sum(decisions[row["id"]]["keep"] is None for row in selected)
        print(f"{scene}: {len(selected)}/{target} eligible in this round, {pending} pending blind review", flush=True)
    if len(selected) != target:
        raise ValueError(f"{scene}: catalog exhausted after {len(selected)} of {target} eligible clips")
    return selected, review, previous, dict(basis, visited=visited, simultaneous_exclusions=skipped,
                                            review_sha256=reviewed_hash)


def cluster_labels(scene, selected, decisions):
    if scene == CCTV:
        events = [decisions[row["id"]]["event"].strip().casefold() for row in selected]
        if len(events) != len(set(events)):
            raise ValueError("Multiple MEVA clips share a reviewed event. Exclude the later view and rerun select.")
        return {row["id"]: row["camera"] for row in selected}

    ids = [row["id"] for row in selected]
    labels = {cid: [decisions[cid][key].strip().casefold() for key in IDENTITY] for cid in ids}
    if len({row[2] for row in labels.values()}) != len(ids):
        raise ValueError("Multiple VCD2 clips share a reviewed take. Exclude the later take and rerun select.")
    groups = {cid: cid for cid in ids}
    for i, cid in enumerate(ids):
        for peer in ids[:i]:
            if any(a == b for a, b in zip(labels[cid][:2], labels[peer][:2])):
                prior, current = sorted((groups[cid], groups[peer]))
                for member in groups:
                    if groups[member] == current:
                        groups[member] = prior
    return groups


def prep(root, work, training, scene, target):
    selected, review, audit, selection = review_selection(work, training, scene, target, stage=False)
    decisions = review["clips"]
    groups = cluster_labels(scene, selected, decisions)
    exclusions = dict(catalog=audit["catalog_exclusions"], automatic=audit["exclusions"],
                      simultaneous=selection["simultaneous_exclusions"],
                      blind_review={cid: row["notes"] for cid, row in decisions.items() if row["keep"] is False})
    exclusion_bytes = (json.dumps(exclusions, indent=2) + "\n").encode()
    provenance = dict(selection, audit_sha256=review["audit_sha256"],
                      exclusions_sha256=hashlib.sha256(exclusion_bytes).hexdigest())
    if (root / scene).exists():
        existing = read_manifest(root, scene, verify=True)
        if (existing["selection"] != provenance
                or sha256(root / scene / "exclusions.json") != provenance["exclusions_sha256"]):
            raise ValueError(f"{scene}: review differs from the frozen manifest")
        return
    with tempfile.TemporaryDirectory(dir=root) as directory:
        frozen = Path(directory) / scene
        frozen.mkdir()
        rows = []
        for source in selected:
            cid = source["id"]
            origin = work / "candidates" / cid
            dest = frozen / cid
            dest.mkdir()
            for key in ("hr", "lr"):
                (dest / f"{key}.npy").hardlink_to(origin / "arrays" / f"{key}.npy")
            info = load(origin / "evidence.json")
            rows.append(dict(info["row"], cluster=groups[cid], central_window=info["window"],
                             source_frames=info["decoded_frames"]))
        (frozen / "exclusions.json").write_bytes(exclusion_bytes)
        write_json(frozen / "manifest.json", dict(version=1, type=scene, ffmpeg=audit["ffmpeg"],
                                                 selection=provenance, clips=rows))
        read_manifest(Path(directory), scene, verify=True)
        if sha256(work / "review.json") != selection["review_sha256"]:
            raise ValueError("review.json was edited during prep. Rerun prep to use those edits.")
        frozen.rename(root / scene)
    print(f"{root / scene / 'manifest.json'}  {sha256(root / scene / 'manifest.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("assets/bench_scenes"))
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("--reds", type=Path, required=True)
    index.add_argument("--vcd-raw", type=Path, default=Path("assets/vcd-raw"))
    index.add_argument("--vcd-review", type=Path, default=Path("assets/vcd-split-audit/review.json"))
    for command in ("catalog", "select", "prep", "freeze"):
        task = commands.add_parser(command)
        task.add_argument("scene", choices=REVIEWED_TYPES)
        if command in ("select", "prep"):
            task.add_argument("--target", type=int, choices=range(30, 51), metavar="30-50")
        if command == "freeze":
            task.add_argument("--decoder", type=Path)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    jobs = args.root / "selection"
    jobs.mkdir(parents=True, exist_ok=True)
    training = jobs / "training"
    lock_name = "training" if args.command == "index" else args.scene
    with (jobs / f"{lock_name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.command == "index":
            index_training(training, args.reds, args.vcd_raw, args.vcd_review)
            return
        work = jobs / args.scene
        work.mkdir(exist_ok=True)
        if args.command == "catalog":
            catalog_scene(work, args.scene)
        elif args.command == "freeze":
            from bench_scenes.compressed import freeze_compressed
            decoder = args.decoder or args.root / "codec" / "cda-decode"
            freeze_compressed(args.root, args.scene, 23, decoder)
            path = args.root / compressed_scene(args.scene, 23) / "manifest.json"
            print(f"{path}  {sha256(path)}", flush=True)
        else:
            target = args.target or TARGETS[args.scene]
            if args.scene == WEBCAMS and target != TARGETS[WEBCAMS]:
                parser.error("webcams-vcd2 requires 50 clips")
            if args.command == "select":
                if (args.root / args.scene).exists():
                    raise ValueError(f"{args.scene} is frozen. Use a new root for another review.")
                review_selection(work, training, args.scene, target, stage=True)
            else:
                prep(args.root, work, training, args.scene, target)


if __name__ == "__main__":
    main()
