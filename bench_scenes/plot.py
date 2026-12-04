"""Build type and pooled Pareto plots and paired, source-clustered intervals."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .bootstrap import interval
from .manifest import CRFS, LEGACY, TYPES, compressed_scene
from .run import clean_json

POOLED = ("calls", "webcams", "doorbells", "gameplay")
QUALITY = ("y_psnr", "rgb_psnr", "y_ssim", "rgb_ssim", "static_coverage", "static_flicker",
           "moving_temporal_mae", "moving_luma_mae")
COST = ("event_macs", "dense_macs", "ms")


def metrics(row, is_gpu):
    return {**{k: row[k] for k in QUALITY + COST[:2]},
            "ms": row.get("resident_ms", {}).get("mean") if is_gpu else None}


def read_results(directory):
    data = defaultdict(dict)
    base = TYPES + LEGACY
    track = {compressed_scene(scene, crf): crf for crf in CRFS for scene in base}
    for scene in (*base, *track):
        metadata = set()
        for path in sorted((directory / scene).glob("*.json")):
            report = json.loads(path.read_text())
            expected = "compressed" if scene in track else "clean"
            if (report["scene"] != scene or report["precision"] not in ("fp32", "fp16")
                    or report.get("track", "clean") != expected or report.get("crf") != track.get(scene)):
                raise ValueError(f"Incompatible result {path}")
            metadata.add((report["manifest_sha256"], tuple(sorted(
                (row["clip"], row["cluster"], row["hr_sha256"], row["lr_sha256"]) for row in report["clips"]
            ))))
            data[scene][report["model"]] = report
        if len(metadata) > 1:
            raise ValueError(f"{scene}: models disagree on frozen input")
    if not data:
        raise ValueError(f"No benchmark results in {directory}")
    return data


def group_rows(report):
    is_gpu = "2080 Ti" in report["gpu"].get("name", "")
    return {row["clip"]: (row["cluster"], metrics(row, is_gpu)) for row in report["clips"]}


def delta(a, b):
    if a is None or b is None:
        return None
    if not np.isfinite(float(a)) and not np.isfinite(float(b)):
        return None
    return float(a)-float(b)


def summarise(data, scenes, models, keys):
    for model in models:
        identity = {(row["precision"], json.dumps(row["weights"], sort_keys=True))
                    for row in (data[scene][model] for scene in scenes)}
        if len(identity) != 1:
            raise ValueError(f"{model}: model weights or precision changed between types")
    grouped = {model: {scene: group_rows(data[scene][model]) for scene in scenes} for model in models}
    points = {}
    for model, groups in grouped.items():
        points[model] = {
            k: interval([[(cluster, values[k]) for cluster, values in group.values()] for group in groups.values()])
            for k in keys
        }
    paired = {}
    for left, right in combinations(models, 2):
        clips = {}
        for scene in scenes:
            a, b = grouped[left][scene], grouped[right][scene]
            clips[scene] = {name: (cluster, {k: delta(values[k], b[name][1][k]) for k in keys})
                            for name, (cluster, values) in a.items()}
        bounds = {k: interval([[(cluster, values[k]) for cluster, values in group.values()] for group in clips.values()])
                  for k in keys}
        differences = {scene: {name: values for name, (_, values) in group.items()} for scene, group in clips.items()}
        paired[f"{left} minus {right}"] = dict(bounds=bounds, clips=differences)
    return grouped, points, paired


def frontier(points):
    return [p for p in points if not any(other[0] <= p[0] and other[1] >= p[1] and
                                         (other[0] < p[0] or other[1] > p[1]) for other in points)]


def plot(path, label, quality, groups, points, latency_label, training):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    palette = plt.get_cmap("tab20")
    for ax, key, xlabel, scale in zip(axes, COST, ("Event GMAC/frame", "Dense GMAC/frame", latency_label), (1e9, 1e9, 1)):
        plotted = []
        for idx, (model, point) in enumerate(points.items()):
            x, y = point[key]["mean"], point[quality]["mean"]
            if x is None or y is None or not np.isfinite(x+y):
                continue
            color = palette(idx % 20)
            for group in groups[model].values():
                for _, row in group.values():
                    if row[key] is not None and np.isfinite(float(row[quality])):
                        ax.scatter(row[key]/scale, float(row[quality]), s=9, color=color, alpha=0.25)
            bounds = point[quality]["ci95"]
            if bounds:
                ax.vlines(x/scale, *bounds, color=color, alpha=0.7)
            name = f"{model} ({training[model]})" if model in training else model
            ax.scatter(x/scale, y, color=color, label=name, zorder=3)
            plotted.append((x/scale, y, model))
        hull = sorted(frontier(plotted))
        if hull:
            ax.plot([p[0] for p in hull], [p[1] for p in hull], "--", color="0.45", lw=1)
        if plotted:
            ax.legend(fontsize=6, ncols=2)
        ax.set(xlabel=xlabel, ylabel=f"{quality.split('_')[0].upper()}-PSNR (dB)")
        ax.grid(alpha=0.2)
    fig.suptitle(label)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def verdict(data, tau, tolerance):
    name = f"v4-spk-tau{tau:g}"
    independent = data.get("webcams", {})
    if name not in independent or "v4-dense" not in independent:
        return {"status": "missing independent comparison"}
    if independent[name]["weights"] != independent["v4-dense"]["weights"]:
        raise ValueError("Independent v4 comparison uses different weights")
    if tolerance is None:
        return {"status": "moving-region tolerance unspecified"}
    _, _, paired = summarise(data, ("webcams",), (name, "v4-dense"), QUALITY)
    comparison = next(iter(paired.values()))["bounds"]
    quality, motion = comparison["y_psnr"]["ci95"], comparison["moving_temporal_mae"]["ci95"]
    if quality is None or motion is None:
        return {"status": "insufficient source clusters"}
    return dict(status="pass" if quality[0] > 0 and motion[1] <= tolerance else "fail",
                y_psnr_delta_ci95=quality, moving_temporal_mae_delta_ci95=motion,
                moving_temporal_mae_tolerance=tolerance, tau=tau)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("runs/bench_scenes"))
    parser.add_argument("--out", type=Path, default=Path("runs/bench_scenes/report"))
    parser.add_argument("--tau", type=float, default=1, help="Frozen operating point for the VCD decision")
    parser.add_argument("--moving-delta-max", type=float, help="Preregistered allowable increase, luma codes")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = read_results(args.results)
    panels = {scene: ((scene,), sorted(reports)) for scene, reports in data.items()}
    for crf in (None, *CRFS):
        label = "pooled" if crf is None else f"pooled-crf{crf}"
        pool = POOLED if crf is None else tuple(compressed_scene(scene, crf) for scene in POOLED)
        if all(data.get(scene) for scene in pool):
            common = set.intersection(*(set(data[scene]) for scene in pool))
            if common:
                panels[label] = (pool, sorted(common))
    summary = {"webcams_decision": verdict(data, args.tau, args.moving_delta_max)}
    for label, (scenes, models) in panels.items():
        quality = "rgb_psnr" if label.startswith("reds") else "y_psnr"
        groups, points, pairs = summarise(data, scenes, models, QUALITY + COST)
        locks = {data[scene][model]["gpu"].get("requested_locked_graphics_mhz")
                 for scene in scenes for model in models if data[scene][model]["repeats"]
                 and "2080 Ti" in data[scene][model]["gpu"].get("name", "")}
        fixed_clock = next(iter(locks)) if len(locks) == 1 and None not in locks else None
        latency_label = "2080 Ti mean ms/frame"
        if locks:
            latency_label += f" ({fixed_clock} MHz)" if fixed_clock else " (exploratory clocks)"
        training = {model: data[scenes[0]][model]["weights"]["training_degradation"]
                    for model in models if "training_degradation" in data[scenes[0]][model]["weights"]}
        entry = data[scenes[0]][models[0]]
        title = label if entry.get("crf") is None else f"{label.rsplit('-crf', 1)[0]} · H.264 CRF {entry['crf']}"
        plot(args.out / f"{label}.png", title, quality, groups, points, latency_label, training)
        summary[label] = dict(types=scenes, quality=quality, points=points, paired=pairs,
                              track=entry.get("track", "clean"), crf=entry.get("crf"), training_degradation=training,
                              fixed_graphics_clock_mhz=fixed_clock)
    (args.out / "summary.json").write_text(json.dumps(clean_json(summary), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
