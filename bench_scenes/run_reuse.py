"""Sweep change-triggered output reuse on frozen calls, webcams, doorbells or REDS development pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .baselines import ConvMACs, Resampling, check_causal, count_clip, load
from .manifest import CRFS, PAPER_TRACKS, REVIEWED_TYPES, compressed_scene, read_manifest, sha256
from .reuse import HALOS, Reuse
from .run import clean_json, gpu_info, host_clip, time_clip
from .score import ClipScore, paper_protocol, paper_summary


@torch.inference_mode()
def measure_reuse(model, lr, hr, device, repeats, *, paper=None):
    host = host_clip(lr)
    frames = host.to(device).float().div_(255)
    baseline = count_clip(model.model, frames[:1])[0]
    conv = ConvMACs(model.model)
    score = ClipScore(paper=paper)
    ledger = []
    cache = None
    try:
        for frame, target in zip(frames, hr, strict=True):
            conv.reset()
            with Resampling() as samples:
                output, cache = model.step(frame[None], cache)
            sample_macs = sum(samples.counts.values())
            work = model.work
            overhead = sum(work[key] for key in ("detection_ops", "refresh_ops", "state_ops"))
            ledger.append(dict(
                work, dense_macs=baseline["dense_macs"],
                dense_conv_macs=baseline["dense_conv_macs"], event_conv_macs=conv.total,
                interpolation_macs=sample_macs, interpolation_ops=samples.counts,
                event_network_macs=conv.total + sample_macs, overhead_op_equivalents=overhead,
                event_macs=conv.total + sample_macs + overhead,
            ))
            score.add((output[0].clamp(0, 1)*255).round().byte().permute(1, 2, 0).cpu().numpy(), target)
    finally:
        conv.remove()
    averages = {key: float(np.mean([step[key] for step in ledger])) for key in (
        "dense_macs", "event_macs", "dense_conv_macs", "event_conv_macs",
        "interpolation_macs", "event_network_macs", "overhead_op_equivalents",
    )}
    result = dict(score.result(), **averages, macs_by_frame=ledger, quality_by_frame=score.quality)
    if repeats:
        result["resident_ms"] = time_clip(model, host, frames, repeats)
        result["transfer_ms"] = time_clip(model, host, frames, repeats, transfer=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(HALOS))
    parser.add_argument("scene", choices=("calls", "webcams", "doorbells", "reds-dev", *PAPER_TRACKS, *REVIEWED_TYPES))
    parser.add_argument("--root", type=Path, default=Path("assets/bench_scenes"))
    parser.add_argument("--out", type=Path, default=Path("runs/bench_scenes"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, choices=(0, 5), default=0)
    parser.add_argument("--thresholds", nargs="+", type=float, default=(0, 1, 2, 3, 4, 8))
    parser.add_argument("--refresh", type=int, default=30)
    parser.add_argument("--crf", type=int, choices=CRFS, help="Score the frozen H.264 track instead of clean input")
    args = parser.parse_args()
    if args.refresh < 1 or args.threads < 1 or any(not np.isfinite(v) or v < 0 for v in args.thresholds):
        parser.error("Need positive refresh/threads and finite nonnegative thresholds")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = gpu_info(args.device)
    if gpu and "2080 Ti" not in gpu["name"]:
        parser.error(f"Required GPU is RTX 2080 Ti, got {gpu['name']}")

    scene = args.scene if args.crf is None else compressed_scene(args.scene, args.crf)
    track = "clean" if args.crf is None else "compressed"
    manifest = read_manifest(args.root, scene, verify=True)
    if manifest.get("track", "clean") != track or manifest.get("crf") != args.crf or not manifest["clips"]:
        raise ValueError(f"Reuse needs a nonempty {track} manifest")
    directory = args.root / scene
    manifest_hash = sha256(directory / "manifest.json")
    model, weights = load(args.model, args.root / "baselines", args.device)
    example = torch.rand(5, 3, 20, 24, generator=torch.Generator().manual_seed(61)).to(args.device)
    example[1:3] = example[0]
    out = args.out / scene
    out.mkdir(parents=True, exist_ok=True)
    paper = paper_protocol(args.scene)
    for tau in dict.fromkeys(args.thresholds):
        name = f"{args.model}-reuse-tau{tau:g}-r{args.refresh}"
        wrapper = Reuse(model, tau, args.refresh, HALOS[args.model]).eval()
        check_causal(wrapper, example, prefix=3)
        clips = []
        for row in manifest["clips"]:
            lr, hr = (np.load(directory / row["id"] / f"{key}.npy", mmap_mode="r") for key in ("lr", "hr"))
            result = measure_reuse(wrapper, lr, hr, args.device, args.repeats, paper=paper)
            clips.append(dict(result, clip=row["id"], cluster=row["cluster"],
                              hr_sha256=row["hr_sha256"], lr_sha256=row["lr_sha256"]))
            print(name, scene, row["id"], result["y_psnr"], result["rgb_psnr"], result["event_macs"], flush=True)
        payload = dict(
            model=name, scene=scene, track=track, crf=args.crf, weights=weights,
            setting=dict(tau=tau, refresh=args.refresh, tile=4, halo=wrapper.halo,
                         detector="mean absolute RGB change in LR code values against last refresh"),
            precision="fp32", device=args.device, gpu=gpu, repeats=args.repeats,
            manifest_sha256=manifest_hash, clips=clips,
            cost_units="event_macs includes one scalar-op equivalent per counted detection, refresh, and state operation",
        )
        if paper:
            payload.update(paper_protocol=paper, **paper_summary(clips))
        path = out / f"{name}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(clean_json(payload), allow_nan=False) + "\n")
        temporary.replace(path)


if __name__ == "__main__":
    main()
