"""Paired clean REDS4 evaluation of dense and spiking checkpoints."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lv import evaluate, gate, metrics_data
from lv.ckpt import load_eval_model
from lv.data import DEV, load_full
from lv.flow import get_spynet, live_lr_flows, spynet_path

ACK = 'dev-only-selection'
RULE = 'dev clips 240/245/250/255 alone govern experiment priorities, stopping and model selection'
FRAMES = 100
STEP = 130000
DENSE = 'deltasr-dense'
SPIKING = 'deltasr-spiking'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as src:
        for chunk in iter(lambda: src.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_baselines(root, device):
    models, checkpoints = {}, {}
    for name in (DENSE, SPIKING):
        path = (Path('runs') / name / f'snap_{STEP}.pt' if name == DENSE
                else Path('release/deltasr-130k.pt'))
        checkpoints[name] = dict(path=str(path), sha256=sha256(root / path))
        model, ckpt, weights, done = load_eval_model(root / path, device, 'ema')
        if done != STEP or weights != 'ema' or ckpt['args'].get('arch') != 'v4':
            raise ValueError(f'{path} must contain the step-{STEP} v4 EMA')
        if name == SPIKING:
            if ckpt['args'].get('rep_tiles_on', 0) != 0:
                raise ValueError(f'{path} must have rep_tiles_on=0')
            if any(key.endswith('.theta') and key not in ckpt['ema'] for key, _ in model.named_parameters()):
                raise ValueError(f'{path} must contain EMA thresholds')
        model.ckpt = False
        models[name] = model.float()
    return models, checkpoints


def score_clip(lr, gt, models, device):
    if (lr.ndim != 4 or lr.shape[:2] != (FRAMES, 3)
            or gt.shape != (FRAMES, 3, 4 * lr.shape[2], 4 * lr.shape[3])):
        raise ValueError(f'expected {FRAMES} paired RGB frames at 4x scale, got {lr.shape} and {gt.shape}')
    x = lr.to(device)
    flows, _ = live_lr_flows(x)
    dense = evaluate.run_clip(models[DENSE], x, dev=device, flows=flows)
    scores = {DENSE: mean(metrics_data.psnr_frames(dense, gt))}
    del dense
    spiking, _, _ = gate.run_clip_spiking(models[SPIKING], x, tau=1, dev=device, flows=flows)
    scores[SPIKING] = mean(metrics_data.psnr_frames(spiking, gt))
    return scores


def score_sets(models, device, data):
    detail = {name: {'reds4': {}, 'dev': {}} for name in models}
    for clip in DEV:
        lr, gt, _ = load_full(data, clip, FRAMES)
        for name, score in score_clip(lr, gt, models, device).items():
            detail[name]['dev'][str(clip)] = score
    for clip in metrics_data.SETS['REDS4']['clips']:
        lr, gt = metrics_data.load_clip('REDS4', clip, FRAMES)
        for name, score in score_clip(lr, gt, models, device).items():
            detail[name]['reds4'][clip] = score
    aggregates = {}
    for name, rows in detail.items():
        reds4, dev = mean(rows['reds4'].values()), mean(rows['dev'].values())
        aggregates[name] = dict(reds4_mean_db=reds4, dev_mean_db=dev, reds4_minus_dev_db=reds4 - dev)
    return aggregates, detail


def main(argv=None, *, root=ROOT, device='cuda'):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--ack', required=True, choices=[ACK])
    parser.add_argument('--tag', required=True)
    parser.add_argument('--data', type=Path, default=root / 'assets/reds')
    parser.add_argument('--commit', default='')   # git commit of the synced code when the run dir is not a checkout
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.tag):
        parser.error('--tag must start with a letter or digit and use only letters, digits, underscores or hyphens')
    if args.tag.startswith('open-'):
        parser.error('--tag cannot start with open- because that prefix names the opening records')
    out_dir = root / 'runs/parity'
    marker = out_dir / f'reds4-open-{args.tag}.json'
    result = out_dir / f'reds4-{args.tag}.json'
    if marker.exists() or result.exists():
        parser.error(f'tag already used: {args.tag}')

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.autocast(device_type=device, enabled=False):
        models, checkpoints = load_baselines(root, device)
        spynet = spynet_path()
        get_spynet(device)
        try:   # Fallback provenance for source archives without Git history.
            head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
            stat = subprocess.check_output(['git', 'diff', '--stat', '--', 'scripts/', 'lv/'], cwd=ROOT)
        except (subprocess.CalledProcessError, FileNotFoundError):
            head = args.commit or 'unknown'
            h_ = hashlib.sha256()
            for f in sorted(list(Path(ROOT, 'lv').glob('*.py')) + list(Path(ROOT, 'scripts').glob('*.py'))):
                h_.update(f.name.encode()); h_.update(f.read_bytes())
            stat = h_.hexdigest().encode()
        record = dict(checkpoints=checkpoints, git_head=head, git_diff_stat_sha256=hashlib.sha256(stat).hexdigest(),
                      evaluator_sha256=sha256(__file__), spynet=dict(path=spynet, sha256=sha256(spynet)),
                      timestamp=datetime.now(timezone.utc).isoformat(), rule=RULE)
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            with marker.open('x') as dst:
                json.dump(record, dst, indent=2)
                dst.write('\n')
        except FileExistsError:
            parser.error(f'tag already used: {args.tag}')

        aggregates, detail = score_sets(models, device, args.data)
    payload = json.dumps(dict(aggregates, sealed_detail=detail), indent=2, allow_nan=False)
    with TemporaryDirectory(dir=out_dir) as tmp_dir:
        tmp = Path(tmp_dir) / result.name
        tmp.write_text(payload + '\n')
        tmp.replace(result)
    print(json.dumps(aggregates, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
