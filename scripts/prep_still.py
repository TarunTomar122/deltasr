"""Prepare reviewed original VCD and compressed REDS for the matched still-camera fine-tunes."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_scenes.compressed import decode, encode
from bench_scenes.manifest import VCD, WEBCAMS, download, frame_hash, prepare_video, sha256

LIST = 'https://raw.githubusercontent.com/microsoft/VCD/main/download/yuv_list.txt'
META = 'https://vcdpublic.blob.core.windows.net/vcd1/Video_Conferencing_Dataset.csv'
LICENSE = 'https://github.com/microsoft/VCD/blob/main/LICENSE-DATA'
RAW_SIZE = (1080, 1920)
RAW_FRAMES = 300
SCREENS = (0, 149, 299)
LICENCE = 'CDLA-Permissive-2.0'


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def catalog(raw):
    metadata = raw / 'Video_Conferencing_Dataset.csv'
    listing = raw / 'yuv_list.txt'
    with metadata.open() as f:
        rows = {row['name']: row for row in csv.DictReader(f) if row['scenario_x'] == 'th'}
    names = [Path(line).name for line in listing.read_text().splitlines() if line.startswith('yuv420/th/')]
    if len(rows) != 40 or len(names) != 40 or set(names) != set(rows):
        raise ValueError('expected all 40 original VCD talking-head YUVs in both official inventories')
    out = {}
    for name in sorted(names):
        match = re.fullmatch(r'([0-9a-f]+)_1920x1080_30\.yuv', name)
        if not match or int(rows[name]['n_frame_siti']) != 300:
            raise ValueError(f'unexpected VCD source {name}')
        out[match[1]] = dict(name=name, url=VCD + name, md5=rows[name]['yuv_md5'])
    if not set(WEBCAMS) <= out.keys():
        raise ValueError('VCD catalog lacks a benchmark holdout')
    return out


def download_sources(raw):
    download(LIST, raw / 'yuv_list.txt')
    download(META, raw / 'Video_Conferencing_Dataset.csv')
    for row in catalog(raw).values():
        path = download(row['url'], raw / row['name'])
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'md5').hexdigest()
        if digest != row['md5']:
            raise ValueError(f'{path} differs from the published MD5')
        print(path.name, flush=True)


def frame_preview(frame, shape, size, rgb=False):
    h, w = shape
    y = Image.fromarray(frame[:h*w].reshape(h, w)).resize(size, Image.Resampling.BOX)
    if not rgb:
        return y
    u, v = np.split(frame[h*w:], 2)
    uv = tuple(Image.fromarray(plane.reshape(h//2, w//2)).resize(size, Image.Resampling.BOX) for plane in (u, v))
    return Image.merge('YCbCr', (y, *uv)).convert('RGB')


def fingerprint(path, shape, screens):
    h, w = shape
    raw = np.memmap(path, mode='r', dtype=np.uint8).reshape(-1, h*w*3//2)
    hashes, thumbs = [], []
    for frame in raw:
        hashes.append(hashlib.sha256(frame).hexdigest())
        thumbs.append(np.asarray(frame_preview(frame, shape, (64, 36))))
    tiny = np.stack(thumbs).astype(np.float32)
    prev = np.abs(tiny[1:-1] - tiny[:-2]).mean((1, 2))
    nxt = np.abs(tiny[1:-1] - tiny[2:]).mean((1, 2))
    mid = np.abs(tiny[1:-1] - (tiny[:-2] + tiny[2:]) / 2).mean((1, 2))
    hints = np.flatnonzero((np.minimum(prev, nxt) >= 0.5) & (mid < 0.25 * np.minimum(prev, nxt))) + 1
    frames = [frame_preview(raw[i], shape, (216, 122), rgb=True) for i in screens]
    return hashes, tiny[::15], dict(
        adjacent_exact_repeats=[i for i in range(1, len(hashes)) if hashes[i] == hashes[i - 1]],
        midpoint_blend_candidates=hints.tolist(),
    ), frames


def duplicate_pairs(fingerprints):
    suspects = []
    for i, (left, ha, ta) in enumerate(fingerprints):
        for right, hb, tb in fingerprints[i + 1:]:
            shared = len(set(ha) & set(hb))
            distances = np.abs(ta[:, None] - tb).mean((2, 3))
            close = int(min((distances.min(axis=0) <= 2).sum(), (distances.min(axis=1) <= 2).sum()))
            if shared or close >= 3:
                suspects.append(dict(left=left, right=right, shared_exact_frames=shared, close_keyframes=close))
    return suspects


def audit_vcd(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    report = out / 'audit.json'
    if report.exists() or (out / 'review.json').exists():
        raise FileExistsError(f'{out}: audit/review already exists')
    sources = catalog(raw)
    by_id = sorted(sources, key=lambda s: (s not in WEBCAMS, s))
    sheet = Image.new('RGB', (832, 128 * len(by_id)), '#171717')
    labels = ImageDraw.Draw(sheet)
    entries, fingerprints, decisions = {}, [], {}
    for index, vid in enumerate(by_id):
        row = sources[vid]
        path = raw / row['name']
        if path.stat().st_size != np.prod(RAW_SIZE) * 3 // 2 * RAW_FRAMES:
            raise ValueError(f'{path}: invalid raw length')
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'md5').hexdigest()
        if digest != row['md5']:
            raise ValueError(f'{path}: published MD5 mismatch')
        hashes, tiny, capture, previews = fingerprint(path, RAW_SIZE, SCREENS)
        fingerprints.append((vid, hashes, tiny))
        is_holdout = vid in WEBCAMS
        entries[vid] = dict(row, holdout=is_holdout, source_sha256=sha256(path), **capture)
        decisions[vid] = dict(keep=False if is_holdout else None, person='', room='', take='', notes='')
        y = index * 128
        labels.text((5, y + 44), ('HOLDOUT ' if is_holdout else '') + vid[:8], fill='white')
        for j, image in enumerate(previews):
            sheet.paste(image, (174 + j * 219, y))
        print(vid, 'holdout' if is_holdout else 'candidate', flush=True)
    sheet.save(out / 'contact.jpg', quality=90)
    write_json(report, dict(catalog_sha256=sha256(raw / 'yuv_list.txt'), metadata_sha256=sha256(raw / 'Video_Conferencing_Dataset.csv'),
                            holdouts=list(WEBCAMS), clips=entries, duplicate_candidates=duplicate_pairs(fingerprints)))
    write_json(out / 'review.json', dict(audit_sha256=sha256(report), clips=decisions))


def reviewed_clips(audit, digest, review, sources):
    if (review['audit_sha256'] != digest
            or set(review['clips']) != set(sources) or set(audit['clips']) != set(sources)
            or set(audit['holdouts']) != set(WEBCAMS)):
        raise ValueError('need a complete review tied to the audit of the official VCD inventory')
    decisions = review['clips']
    groups = ('person', 'room', 'take')
    included = {}
    held_groups = {key: set() for key in groups}
    for vid in WEBCAMS:
        row = decisions[vid]
        if row['keep'] is not False or any(not row[k].strip() for k in groups):
            raise ValueError(f'{vid}: label the held-out person, room and take and keep the clip excluded')
        for key in groups:
            held_groups[key].add(row[key].strip().casefold())
    for vid, row in decisions.items():
        if type(row['keep']) is not bool:
            raise ValueError(f'{vid}: review must explicitly approve or exclude each clip')
        if not row['keep']:
            continue
        if any(not row[k].strip() or row[k].strip().casefold() in held_groups[k] for k in groups):
            raise ValueError(f'{vid}: incomplete identity labels or shared holdout person/room/take')
        if any(row['take'].strip().casefold() == peer['review']['take'].strip().casefold()
               for peer in included.values()):
            raise ValueError(f'{vid}: take group already approved')
        entry = audit['clips'][vid]
        if (entry['adjacent_exact_repeats'] or entry['midpoint_blend_candidates']) and not row['notes'].strip():
            raise ValueError(f'{vid}: review the flagged repeated or potentially interpolated frames')
        if any(sources[vid][k] != entry[k] for k in ('md5', 'url', 'name')):
            raise ValueError(f'{vid}: source differs from current VCD catalog')
        included[vid] = dict(entry, review=row)
    checked = set(WEBCAMS) | included.keys()
    for pair in audit['duplicate_candidates']:
        a, b = pair['left'], pair['right']
        if a in checked and b in checked and (a in included or b in included):
            raise ValueError(f'duplicate candidate {a[:8]} / {b[:8]} overlaps eligible data')
    if not included:
        raise ValueError('review approved no VCD clips')
    return included


def load_net(weights, device):
    from lv.flow import load_spynet, spynet_path
    weights = Path(weights or spynet_path()).resolve(strict=True)
    return load_spynet(weights).to(device), sha256(weights)


def motion_arrays(lr, dest, net, device):
    import torch
    from lv.flow import flow_half
    from lv.motion import block_motion

    x = torch.from_numpy(np.array(lr)).permute(0, 3, 1, 2).to(device).float().div_(255)
    n, _, h, w = x.shape
    mv = np.zeros((n, 2, -(-h // 8), -(-w // 8)), np.int8)
    flow = np.zeros((n, 2, h, w), np.float16)
    with torch.no_grad():
        for t in range(1, n):
            cur, prev = x[t:t+1], x[t-1:t]
            mv[t] = block_motion(cur, prev)[0][0].cpu().numpy()
            flow[t] = flow_half(net, cur, prev)[0].cpu().numpy()
    if not np.isfinite(flow).all():
        raise ValueError('nonfinite SPyNet flow')
    np.save(dest / 'mv.npy', mv)
    np.save(dest / 'flow.npy', flow)


def compressed_arrays(lr, dest, crf, fps, net, device):
    dest.mkdir()
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        video = Path(temp) / 'input.mp4'
        command = encode(lr, video, crf, fps)
        types = [line.strip(',') for line in subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'frame=pict_type',
            '-of', 'csv=p=0', str(video),
        ], text=True).splitlines() if line.strip(',')]
        if len(types) != len(lr) or types[0] != 'I' or set(types) - {'I', 'P'}:
            raise ValueError(f'{video}: expected {len(lr)} ordered I/P frames')
        rgb = subprocess.check_output([
            'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1', '-filter_threads', '1', '-i', str(video),
            '-vf', 'scale=in_color_matrix=bt601:in_range=limited:out_range=full:flags=bilinear+accurate_rnd,format=rgb24',
            '-fps_mode', 'passthrough', '-threads', '1', '-f', 'rawvideo', 'pipe:1',
        ])
        decoded = np.frombuffer(rgb, dtype=np.uint8).reshape(lr.shape)
        np.save(dest / 'lr.npy', decoded)
        motion_arrays(decoded, dest, net, device)
        return dict(crf=crf, frame_types=''.join(types), encoder_argv=command, bitstream_sha256=sha256(video),
                    lr_sha256=frame_hash(decoded), mv_sha256=sha256(dest / 'mv.npy'), flow_sha256=sha256(dest / 'flow.npy'))


def stage_clip(out, cid, recipe, build):
    destination = out / cid
    if destination.exists():
        row = json.loads((destination / 'manifest.json').read_text())
        if row['recipe'] != recipe:
            raise ValueError(f'{destination}: recipe changed, use a new output directory')
        return row
    with tempfile.TemporaryDirectory(dir=out) as temp:
        dest = Path(temp) / 'clip'
        row = dict(id=cid, recipe=recipe, **build(dest))
        write_json(dest / 'manifest.json', row)
        dest.rename(destination)
    print(cid, flush=True)
    return row


def prep_vcd(args):
    audit_path = args.audit / 'audit.json'
    digest = sha256(audit_path)
    audit = json.loads(audit_path.read_text())
    included = reviewed_clips(audit, digest, json.loads(args.review.read_text()), catalog(args.raw))
    args.out.mkdir(parents=True, exist_ok=True)
    net, flow_sha = load_net(args.spynet, args.device)
    rows = []
    for index, (vid, entry) in enumerate(sorted(included.items()), start=1):
        path = args.raw / entry['name']
        crf = random.Random(f'{args.seed}:vcd:{vid}').randint(18, 28)
        recipe = dict(source_sha256=entry['source_sha256'], vcd_id=vid, audit_sha256=digest,
                      review_sha256=sha256(args.review), flow_weights_sha256=flow_sha, seed=args.seed,
                      crf=crf, frames=args.frames, size=[args.width, args.height])

        def build(dest):
            if sha256(path) != entry['source_sha256']:
                raise ValueError(f'{path}: source changed after the audit')
            info = prepare_video(path, dest, dict(vcd_id=vid, licence=LICENCE, url=entry['url'], raw_yuv=True),
                                 args.frames, args.height, args.width)
            lr = np.load(dest / 'lr.npy', mmap_mode='r')
            motion_arrays(lr, dest, net, args.device)
            h264 = compressed_arrays(lr, dest / 'h264', crf, 30, net, args.device)
            (dest / 'h264' / 'hr.npy').hardlink_to(dest / 'hr.npy')
            return dict(source=info, h264=h264, mv_sha256=sha256(dest / 'mv.npy'), flow_sha256=sha256(dest / 'flow.npy'))

        rows.append(stage_clip(args.out, f'{index:03d}', recipe, build))
    write_json(args.out / 'manifest.json', dict(version=1, type='vcd-train', licence=LICENCE, licence_url=LICENSE,
                                               audit_sha256=digest, review_sha256=sha256(args.review),
                                               holdouts=list(WEBCAMS), clips=rows))


def prep_reds_h264(args):
    from lv.data import train_clips

    ids = train_clips(args.reds)
    if not ids:
        raise ValueError('no REDS training clips')
    args.out.mkdir(parents=True, exist_ok=True)
    net, flow_sha = load_net(args.spynet, args.device)
    rows = []
    for cid in ids:
        name = f'{cid:03d}'
        base = args.reds / name
        crf = random.Random(f'{args.seed}:reds:{name}').randint(18, 28)
        recipe = dict(clean_lr_sha256=sha256(base / 'lr.npy'), clean_hr_sha256=sha256(base / 'hr.npy'),
                      flow_weights_sha256=flow_sha, fps=str(args.fps), crf=crf, seed=args.seed)

        def build(dest):
            lr = np.load(base / 'lr.npy', mmap_mode='r')
            return dict(h264=compressed_arrays(lr, dest, crf, args.fps, net, args.device))

        rows.append(stage_clip(args.out, name, recipe, build))
    write_json(args.out / 'manifest.json', dict(version=1, type='reds-h264-train', clips=rows))


def prep_codec(args):
    from lv.data import train_clips, vcd_training_ids

    roots = {'reds': args.reds.resolve(strict=True), 'vcd': args.vcd.resolve(strict=True)}
    decoder = args.decoder.resolve(strict=True)
    out = args.out.resolve()
    if any(out == root or out in root.parents or root in out.parents for root in roots.values()):
        raise ValueError('codec output must be separate from the staged training roots')
    vcd_path = roots['vcd'] / 'manifest.json'
    vcd_hash = sha256(vcd_path)
    ids = {'reds': train_clips(roots['reds']), 'vcd': vcd_training_ids(json.loads(vcd_path.read_text()))}
    if not ids['reds']:
        raise ValueError('no REDS training clips')
    encoder = subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0]
    decoder_hash = sha256(decoder)
    rows = {}
    for kind, root in roots.items():
        target = out / kind
        target.mkdir(parents=True, exist_ok=True)
        rows[kind] = []
        for cid in ids[kind]:
            name = f'{cid:03d}'
            source = root / name
            fps = args.fps if kind == 'reds' else 30
            recipe = dict(clean_lr_sha256=sha256(source / 'lr.npy'), clean_hr_sha256=sha256(source / 'hr.npy'),
                          decoder_sha256=decoder_hash, encoder=encoder, crf=23, fps=str(fps))

            def build(dest):
                dest.mkdir()
                lr = np.load(source / 'lr.npy', mmap_mode='r')
                video = dest / 'input.mp4'
                command = encode(lr, video, 23, fps)
                bitstream = sha256(video)
                with tempfile.TemporaryDirectory(dir=dest) as verify:
                    second = Path(verify) / 'input.mp4'
                    encode(lr, second, 23, fps)
                    if sha256(second) != bitstream:
                        raise ValueError(f'{source}: encoding did not reproduce the bitstream')
                rgb, mv, residual, is_i, _, valid = decode(decoder, video, lr.shape, validity=True)
                if not np.array_equal(np.flatnonzero(is_i), np.arange(0, len(lr), 30)):
                    raise ValueError(f'{source}: expected an I-frame every 30 frames')
                if frame_hash(decode(decoder, video, lr.shape)[0]) != frame_hash(rgb):
                    raise ValueError(f'{source}: decoded LR did not reproduce its hash')
                for key, array in dict(lr=rgb, decoder_mv=mv, decoder_residual=residual,
                                       decoder_is_i=is_i, decoder_validity=valid).items():
                    np.save(dest / f'{key}.npy', array)
                return dict(encoder_argv=command, lr_sha256=frame_hash(rgb),
                            artifacts={file.name: sha256(file) for file in sorted(dest.iterdir())})

            row = stage_clip(target, name, recipe, build)
            clip = target / name
            files_changed = any(sha256(clip / file) != digest for file, digest in row['artifacts'].items())
            if files_changed or frame_hash(np.load(clip / 'lr.npy', mmap_mode='r')) != row['lr_sha256']:
                raise ValueError(f'{clip}: staged codec artifacts changed')
            rows[kind].append(row)
    write_json(out / 'manifest.json', dict(version=1, type='codec-crf23-train', crf=23,
                                          vcd_manifest_sha256=vcd_hash, datasets=rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest='mode', required=True)
    for name in ('download', 'audit', 'vcd', 'reds-h264'):
        cmd = modes.add_parser(name)
        if name != 'reds-h264':
            cmd.add_argument('--raw', type=Path, required=True)
        if name != 'download':
            cmd.add_argument('--out', type=Path, required=True)
        if name in ('vcd', 'reds-h264'):
            cmd.add_argument('--spynet', type=Path)
            cmd.add_argument('--device', default='cpu')
            cmd.add_argument('--seed', type=int, default=61)
        if name == 'vcd':
            cmd.add_argument('--audit', type=Path, required=True)
            cmd.add_argument('--review', type=Path, required=True)
            cmd.add_argument('--frames', type=int, default=100)
            cmd.add_argument('--height', type=int, default=720)
            cmd.add_argument('--width', type=int, default=1280)
        if name == 'reds-h264':
            cmd.add_argument('--reds', type=Path, required=True)
            cmd.add_argument('--fps', type=Fraction, default=Fraction(24))
    codec = modes.add_parser('codec')
    codec.add_argument('--reds', type=Path, required=True)
    codec.add_argument('--vcd', type=Path, required=True)
    codec.add_argument('--out', type=Path, required=True)
    codec.add_argument('--decoder', type=Path, default=Path('assets/bench_scenes/codec/cda-decode'))
    codec.add_argument('--fps', type=Fraction, default=Fraction(30))
    args = p.parse_args()
    if args.mode == 'download':
        download_sources(args.raw)
    elif args.mode == 'audit':
        audit_vcd(args.raw, args.out)
    elif args.mode == 'vcd':
        if not 2 <= args.frames <= 300 or min(args.width, args.height) < 8 or args.width % 8 or args.height % 8:
            p.error('VCD requires 2–300 frames and positive crop dimensions divisible by 8')
        prep_vcd(args)
    else:
        if args.fps <= 0:
            p.error('REDS frame rate must be positive')
        (prep_codec if args.mode == 'codec' else prep_reds_h264)(args)


if __name__ == '__main__':
    main()
