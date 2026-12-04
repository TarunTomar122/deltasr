"""Run one model x scene type on frozen pairs, in causal streaming mode."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from .baselines import NAMES, advance, check_causal, codec_to, count_clip, load, stream, synthetic_codec
from .manifest import CRFS, LEGACY, TYPES, compressed_scene, read_manifest, sha256
from .score import ClipScore, paper_protocol, paper_summary
from .v4 import CHECKPOINT, TAUS, V4, check_forced, count_v4, load_v4, settings


def host_clip(frames):
    return torch.from_numpy(np.array(frames)).permute(0, 3, 1, 2).contiguous()


def codec_frames(directory, *, flow_only=False, decoder=None):
    if flow_only:
        mv, is_i = (np.load(directory / f"{name}.npy") for name in ("mv", "is_i"))
        items = (is_i.astype(bool).tolist(), host_clip(mv))
        if decoder is not None:
            from .compressed import decode

            residual = np.load(directory / "residual.npy")
            _, decoded_mv, decoded_residual, decoded_i, _, valid = decode(
                decoder, directory / "input.mp4", (*mv.shape[:3], 3), validity=True)
            if not (np.array_equal(mv, decoded_mv) and np.array_equal(residual, decoded_residual)
                    and np.array_equal(is_i, decoded_i)):
                raise ValueError(f"{directory}: decoder priors differ from the frozen stream")
            items += (torch.from_numpy(np.stack((residual, valid), axis=1)),)
        return list(zip(*items, strict=True))
    mv, residual, is_i = (np.load(directory / f"{name}.npy") for name in ("mv", "residual", "is_i"))
    maps = torch.cat((host_clip(mv).float() / 4, torch.from_numpy(residual[:, None]).float() / 255), dim=1)
    return list(zip(is_i.astype(bool).tolist(), maps, strict=True))


def stats(samples, warm_reset, *, median=False):
    result = dict(first=float(np.mean(warm_reset)), mean=float(np.mean(samples)),
                p95=float(np.percentile(samples, 95)), worst=float(np.max(samples)))
    if median:
        result["p50"] = float(np.median(samples))
    return result


def refresh_metrics(transitions, ledger):
    result = {event + "_frames": [row for row in transitions if ledger[row["frame"]][event]]
              for event in ("refresh", "motion_resumed")}
    return dict(result, refresh_count=len(result["refresh_frames"]),
                refresh_event_macs=sum(row["refresh_event_macs"] for row in ledger))


@torch.no_grad()
def time_clip(model, host, resident, repeats, transfer=False, codec=None):
    device = resident.device
    cuda = device.type == "cuda"
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    frames = host if transfer else resident
    times = []
    if cuda and not transfer:
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats + 1):
        state = None
        durations = []
        for i, frame in enumerate(frames):
            sync()
            wall = perf_counter()
            if cuda and not transfer:
                start.record()
            x = frame[None]
            if transfer:
                x = x.to(device).float().div_(255)
            sr, state = advance(model, x, state, codec[i] if codec is not None else None)
            sr = (sr.clamp(0, 1) * 255).round().to(torch.uint8)
            if transfer:
                sr = sr.cpu()
            if cuda and not transfer:
                stop.record()
            sync()
            durations.append(start.elapsed_time(stop) if cuda and not transfer else (perf_counter() - wall) * 1000)
        times.append(durations)
    return stats(np.ravel(times[1:]), [v[0] for v in times[1:]], median=getattr(model, "codec_timing", False))


@torch.inference_mode()
def measure(model, lr, gt, args, diagnostic, compare_dense=False, repeats=None, codec=None):
    host = host_clip(lr)
    resident = host.to(args.device).float().div_(255)
    resident_codec = codec_to(codec, args.device)
    repeats = args.repeats if repeats is None else repeats
    refresh = isinstance(model, V4) and model.setting.refresh_enabled
    transitions = refresh or (isinstance(model, V4) and model.setting.sends and model.setting.reuse and
                              (getattr(args, "refresh", 0) or getattr(args, "refresh_period", 0)))
    scorer = ClipScore(diagnostic is not None, transitions=transitions,
                       paper=paper_protocol(getattr(args, "scene", None)))
    predictions = hashlib.sha256()
    for output, target in zip(stream(model, resident, resident_codec), gt, strict=True):
        if compare_dense:
            predictions.update(output.contiguous().cpu().numpy())
        sr = (output[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        scorer.add(sr, target)
    if diagnostic is not None and scorer.example is not None:
        diagnostic.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(diagnostic, **scorer.example)
    ledger = count_v4(model, resident, resident_codec) if isinstance(model, V4) else count_clip(model, resident, resident_codec)
    counts = {key: float(np.mean([step[key] for step in ledger]))
              for key in ("dense_macs", "event_macs", "dense_conv_macs", "event_conv_macs", "interpolation_macs")}
    timing = {}
    if repeats:
        timing = {
            "resident_ms": time_clip(model, host, resident, repeats, codec=resident_codec),
            "transfer_ms": time_clip(model, host, resident, repeats, transfer=True, codec=codec),
        }
    if transitions:
        counts["transitions_by_frame"] = scorer.transitions
    if isinstance(model, V4) and model.requires_codec:
        counts["codec_i_resets"] = sum(row["codec_i_reset"] for row in ledger)
    if refresh:
        counts.update(refresh_metrics(scorer.transitions, ledger))
    return dict(scorer.result(), **counts, macs_by_frame=ledger, quality_by_frame=scorer.quality,
                fp32_prediction_sha256=predictions.hexdigest() if compare_dense else None, **timing)


def gpu_info(device):
    if torch.device(device).type != "cuda":
        return {}
    return dict(name=torch.cuda.get_device_name(device), torch=torch.__version__, cuda=torch.version.cuda,
                clocks=subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,name,clocks.current.graphics,clocks.current.memory", "--format=csv"],
                    text=True).strip(), requested_locked_graphics_mhz=os.getenv("BENCH_LOCK_MHZ"))


def v4_smoke_codec(model, frames):
    codec = [(is_i, (4 * maps[:2]).round().to(torch.int16)) for is_i, maps in synthetic_codec(frames)]
    if model.conditioned:
        codec = [(is_i, mv, torch.zeros_like(mv[:2], dtype=torch.uint8)) for is_i, mv in codec]
    return codec


def synthetic_smoke(models, device, student=None, spy=None, **codec_options):
    generator = torch.Generator().manual_seed(59)
    frames = torch.rand(4, 3, 16, 16, generator=generator).to(device)
    frames[1] = frames[0]
    if student is not None:
        model = models[0][1]
        check_forced(student, spy, frames, v4_smoke_codec(model, frames) if model.requires_codec else None, **codec_options)
    for name, model in models:
        codec = None
        if getattr(model, "requires_codec", False):
            codec = v4_smoke_codec(model, frames) if isinstance(model, V4) else synthetic_codec(frames)
        check_causal(model, frames, codec=codec)
        counts = count_v4(model, frames, codec) if isinstance(model, V4) else count_clip(model, frames, codec)
        print(name, "prefix/reset OK", counts[0]["dense_conv_macs"], counts[-1]["dense_conv_macs"], flush=True)


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return "Infinity" if value > 0 else None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=NAMES + ("v4",))
    parser.add_argument("scene", nargs="?", choices=TYPES + LEGACY)
    parser.add_argument("--flow", choices=("spynet", "codec"), default="spynet",
                        help="v4 compressed: replace SPyNet with the decoder motion vectors")
    parser.add_argument("--codec_i", choices=("cold", "warm"), default="cold",
                        help="v4 with codec flow: carry recurrent state across I-frames in warm mode")
    parser.add_argument("--codec_i_cold_every", type=int, default=0,
                        help="With --codec_i warm, cold-start every Nth I-frame counting from the first (0 disables)")
    parser.add_argument("--crf", type=int, choices=CRFS, help="Use frozen compressed inputs for this scene")
    parser.add_argument("--root", type=Path, default=Path("assets/bench_scenes"))
    parser.add_argument("--out", type=Path, default=Path("runs/bench_scenes"))
    parser.add_argument("--decoder", type=Path, help="Patched decoder for a codec-adapter checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path(CHECKPOINT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, choices=(0, 5), default=5)
    parser.add_argument("--tau", type=float, default=1)
    parser.add_argument("--refresh", "--still_refresh", type=int, default=0,
                        help="Add a v4 spiking row that cold-starts after N quiet transitions (0 disables it)")
    parser.add_argument("--refresh_period", type=int, default=0,
                        help="Add a v4 spiking row that cold-starts every N frames")
    parser.add_argument("--refresh_frac", type=float, default=0.95,
                        help="Minimum inactive-tile fraction for whole-frame --still_refresh")
    parser.add_argument("--refresh_mode", choices=("frame", "tile"), default="frame",
                        help="Apply --still_refresh to the whole frame or independently to each tile")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--only_refresh", action="store_true",
                        help="v4: measure only the refresh-enabled settings (skip the dense / forced / charge / tile references)")
    parser.add_argument("--dense-cold", action="store_true",
                        help="v4: charge full dense work on resets, also the default with --flow codec")
    parser.add_argument("--deployed", action="store_true", help="Also measure the repo's fused_graphs FP16 row")
    parser.add_argument("--smoke", action="store_true", help="Synthetic causality and 180x320 operator ledger only")
    args = parser.parse_args()
    if not (args.scene or args.smoke):
        parser.error("A scene type is required unless --smoke is set")
    if args.flow == "codec" and (args.model != "v4" or args.crf is None):
        parser.error("--flow codec requires v4 on a frozen --crf input")
    if args.codec_i == "warm" and args.flow != "codec":
        parser.error("--codec_i warm requires --flow codec")
    if args.codec_i_cold_every < 0 or (args.codec_i_cold_every and args.codec_i != "warm"):
        parser.error("--codec_i_cold_every must be nonnegative and requires --codec_i warm when positive")
    if args.crf is not None and (args.smoke or args.sweep):
        parser.error("--crf uses frozen inputs with a selected operating point")
    if args.model == "cda-vsr" and args.crf is None and not args.smoke:
        parser.error("CDA-VSR requires a frozen --crf input with H.264 priors")
    if not np.isfinite(args.tau) or args.tau < 0:
        parser.error("--tau must be finite and nonnegative")
    if min(args.refresh, args.refresh_period) < 0 or (
        (args.refresh or args.refresh_period) and args.model != "v4"
    ):
        parser.error("Refresh counts must be nonnegative and require v4")
    if args.refresh and args.refresh_period:
        parser.error("Choose --still_refresh or --refresh_period")
    if not 0 <= args.refresh_frac <= 1:
        parser.error("--refresh_frac must be in [0, 1]")
    if args.refresh_mode == "tile" and not args.refresh:
        parser.error("--refresh_mode tile requires a positive --still_refresh count")
    if args.refresh_frac != 0.95 and (not args.refresh or args.refresh_mode != "frame"):
        parser.error("--refresh_frac applies to whole-frame --still_refresh")
    if args.sweep and (args.model != "v4" or args.scene not in ("calls", "calls-legacy", "reds-dev", "reds-dev-official")):
        parser.error("Tune v4 on the calls or REDS development sets")
    if args.dense_cold and args.model != "v4":
        parser.error("--dense-cold requires v4")
    if args.deployed and (args.model != "v4" or not args.device.startswith("cuda") or args.smoke):
        parser.error("--deployed needs a v4 scene run on CUDA")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = gpu_info(args.device)
    if gpu and "2080 Ti" not in gpu["name"]:
        parser.error(f"Required GPU is RTX 2080 Ti, got {gpu['name']}")
    codec_options = dict(codec_i=args.codec_i, codec_i_cold_every=args.codec_i_cold_every)
    codec_suffix = "-codec"
    if args.codec_i == "warm":
        codec_suffix += "-warm"
        if args.codec_i_cold_every:
            codec_suffix += f"-cold-every{args.codec_i_cold_every}"
    if args.model == "v4":
        student, spy, metadata = load_v4(args.checkpoint, args.device, flow=args.flow)
        decoder = None
        if args.flow == "codec" and student.codec_adapter:
            decoder = (args.decoder or args.root / "codec" / "cda-decode").resolve(strict=True)
        taus = tuple(dict.fromkeys((args.tau, *TAUS))) if args.sweep else (args.tau,)
        configs = settings(taus, args.refresh, refresh_period=args.refresh_period,
                           refresh_frac=args.refresh_frac, refresh_mode=args.refresh_mode)
        if args.only_refresh:
            configs = [cfg for cfg in configs if cfg.refresh_enabled]
            if not configs:
                parser.error("--only_refresh needs a refresh option")
        models = [(cfg.name, V4(student, spy, cfg, flow=args.flow, dense_cold=args.dense_cold, **codec_options).eval())
                  for cfg in configs]
        for _, model in models:
            model.codec_timing = args.flow == "codec" or args.dense_cold
        synthetic_smoke(models, args.device, student, spy, **codec_options)
    else:
        model, metadata = load(args.model, args.root / "baselines", args.device)
        models = [(args.model, model)]
        synthetic_smoke(models, args.device)
    if args.smoke:
        frames = torch.rand(2, 3, 180, 320, generator=torch.Generator().manual_seed(59)).to(args.device)
        for name, model in models:
            codec = synthetic_codec(frames) if getattr(model, "requires_codec", False) else None
            ledger = count_v4(model, frames) if isinstance(model, V4) else count_clip(model, frames, codec)
            for step in ledger:
                step.pop("student_layers", None)
            print(name, json.dumps(ledger), flush=True)
        return
    scene = args.scene if args.crf is None else compressed_scene(args.scene, args.crf)
    manifest = read_manifest(args.root, scene, verify=True)
    track = "clean" if args.crf is None else "compressed"
    if manifest.get("track", "clean") != track or manifest.get("crf") != args.crf:
        raise ValueError(f"{scene}: unexpected track or CRF in the manifest")
    directory = args.root / scene
    manifest_hash = sha256(directory / "manifest.json")
    out = args.out / scene
    out.mkdir(parents=True, exist_ok=True)
    def write(name, clips, setting, weights, repeats, precision="fp32"):
        payload = dict(model=name, scene=scene, track=track, crf=args.crf,
                       weights=weights, setting=setting, precision=precision,
                       manifest_sha256=manifest_hash, device=args.device, gpu=gpu, repeats=repeats, clips=clips)
        if paper := paper_protocol(args.scene):
            payload.update(paper_protocol=paper, **paper_summary(clips))
        path = out / (name + ".json")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(clean_json(payload), allow_nan=False) + "\n")
        temporary.replace(path)

    def pairs(name):
        for row in manifest["clips"]:
            clip = row["id"]
            lr, hr = [np.load(directory / clip / f"{key}.npy", mmap_mode="r") for key in ("lr", "hr")]
            diagnostic = out / "diagnostics" / name / f"{clip}.npz" if scene == "calls-legacy" else None
            info = dict(clip=clip, cluster=row["cluster"], hr_sha256=row["hr_sha256"], lr_sha256=row["lr_sha256"])
            if args.model == "cda-vsr" or (args.crf is not None and (args.flow == "codec" or args.dense_cold)):
                info["codec_extraction"] = dict(row["extraction"], host=manifest["extraction_host"])
            yield info, lr, hr, diagnostic

    dense_hashes = {}
    for name, model in models:
        clips = []
        setting = vars(model.setting).copy() if isinstance(model, V4) else None
        if setting is not None and not model.setting.refresh_enabled:
            for key in ("still_refresh", "refresh_period", "refresh_frac", "refresh_mode"):
                del setting[key]
        repeats = args.repeats if not args.sweep or model.setting.tau == args.tau or not model.setting.reuse else 0
        if args.flow == "codec":
            setting["flow"] = args.flow
            if args.codec_i == "warm":
                setting.update(codec_options)
        if isinstance(model, V4) and model.dense_cold:
            setting["dense_cold"] = True
        suffix = codec_suffix if args.flow == "codec" else "-densecold" if args.dense_cold else ""
        filename = name + suffix
        for info, lr, hr, diagnostic in pairs(filename):
            clip = info["clip"]
            codec = None
            if isinstance(model, V4) and model.requires_codec:
                codec = codec_frames(directory / clip, flow_only=True, decoder=decoder)
            elif getattr(model, "requires_codec", False):
                codec = codec_frames(directory / clip)
            result = measure(model, lr, hr, args, diagnostic, name in ("v4-dense", "v4-forced"), repeats, codec)
            if name == "v4-dense":
                dense_hashes[clip] = result["fp32_prediction_sha256"]
            if name == "v4-forced" and result["fp32_prediction_sha256"] != dense_hashes[clip]:
                raise ValueError(f"{args.scene}/{clip}: forced-all-on output diverged from the same EMA in dense mode")
            clips.append(dict(result, **info))
            print(name, scene, clip, result["y_psnr"], result["rgb_psnr"],
                  *([result["paper_quality"]] if "paper_quality" in result else []), flush=True)
        write(filename, clips, setting, metadata, repeats)
    if args.deployed:
        from .deployed import measure_deployed
        primary = [cfg for cfg in configs if cfg.tau == args.tau and cfg.refresh_enabled]
        for policy in (primary if args.only_refresh and (args.dense_cold or args.flow == "codec") else [None, *primary]):
            name = f"v4-deployed-fp16-tau{args.tau:g}" + (policy.refresh_suffix if policy else "")
            setting = {"tau": args.tau, "reuse": True, "sends": True}
            if policy:
                setting.update(still_refresh=policy.still_refresh, refresh_period=policy.refresh_period,
                               refresh_frac=policy.refresh_frac, refresh_mode=policy.refresh_mode)
            codec = None
            if args.dense_cold or args.flow == "codec":
                setting["dense_cold"] = True
            if args.flow == "codec":
                setting["flow"] = args.flow
                if args.codec_i == "warm":
                    setting.update(codec_options)
                name += codec_suffix
            elif args.dense_cold:
                name += "-densecold"
            selected = list(pairs(name))
            if args.flow == "codec":
                codec = [codec_frames(directory / info["clip"], flow_only=True, decoder=decoder) for info, *_ in selected]
            clips = measure_deployed(student, spy, args, selected, policy, codec)
            write(name, clips, setting, dict(metadata, execution="repo fused_graphs Triton / dense conv kernels"),
                  args.repeats, "fp16")


if __name__ == "__main__":
    main()
