"""Render the paper figures from measured benchmark and one-pager artifacts."""
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIGS = ROOT / "docs/paper/figs"
SCENES = {
    "calls": "Calls", "webcams": "Webcams", "doorbells": "Doorbells",
    "reds-dev": "REDS dev", "cctv-meva": "MEVA CCTV", "webcams-vcd2": "VCD2 webcams",
}
BASE = "#0072B2"
CODEC = "#D55E00"
REUSE = "#007E60"
INK = "#222830"
RIVALS = {
    "bicubic": ("Bicubic", "x"), "mobile-rrn": ("Mobile RRN", "s"),
    "frvsr": ("FRVSR", "^"), "tecogan": ("TecoGAN", "v"),
    "cda-vsr": ("CDA-VSR", "D"), "edsr": ("EDSR", "P"),
}

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#A6ADB5", "axes.linewidth": 0.55,
    "grid.color": "#E0E4E8", "grid.linewidth": 0.45, "pdf.fonttype": 42,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 6.5,
})


def read(path):
    return json.loads((ROOT / path).read_text())


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGS / f"{name}.png", dpi=300)
    plt.close(fig)


def tau(row):
    return int(re.search(r"tau(\d+)", row["setting"])[1])


def codec_points(rows, track):
    """Keep the latest clean anchor and use preferred checkpoints per measured compressed tau."""
    if track == "clean":
        return next(([row] for model in ("v4-codec@140000", "v4-codec@135000")
                     for row in rows if row["model"] == model), [])
    points = {}
    for step in (140000, 132500, 135000):
        for row in rows:
            if row["model"] == f"v4-codec@{step}" and row["setting"].startswith("tau"):
                points.setdefault(tau(row), row)
    return list(points.values())


def series(ax, points, **style):
    points = sorted(points, key=tau)
    ax.plot([row["g"] for row in points], [row["y"] for row in points],
            markersize=3, linewidth=1, zorder=3, **style)


def direct_labels(ax, points, rows, fontsize=5.1, color=None):
    # Pick compact offsets in display space so the same layout works across all six ranges.
    renderer = ax.figure.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    occupied = [Bbox.from_bounds(x - 3, y - 3, 6, 6)
                for x, y in ax.transData.transform([(row["g"], row["y"]) for row in rows])]
    for g, y, label in sorted(points, key=lambda p: -p[1]):
        offsets = ((0, 6), (0, -7), (4, 5), (-4, 5), (4, -6), (-4, -6),
                   (4, 11), (-4, 11), (4, -12), (-4, -12), (4, 18), (-4, 18), (4, -19), (-4, -19),
                   (4, 24), (-4, 24), (4, -25), (-4, -25))
        for dx, dy in offsets:
            align = {-4: "right", 0: "center", 4: "left"}[dx]
            style = dict(xytext=(dx, dy), textcoords="offset points", ha=align, va="center", fontsize=fontsize,
                         color=color or INK)
            note = ax.annotate(label, (g, y), **style)
            box = note.get_window_extent(renderer).expanded(1.04, 1.18)
            if (frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)
                    and not any(box.overlaps(prior) for prior in occupied)):
                occupied.append(box.expanded(1.08, 1.0))
                if abs(dy) >= 11:
                    note.remove()
                    ax.annotate(label, (g, y), **style, arrowprops=dict(
                        arrowstyle="-", color="#6D7780", linewidth=0.4, shrinkA=1, shrinkB=2))
                break
            note.remove()
        else:
            note = ax.annotate(label, (g, y), xytext=(0, 4), textcoords="offset points",
                               ha="center", va="bottom", fontsize=fontsize, color=color or INK)
            occupied.append(note.get_window_extent(renderer))


def ours_points(rows, track):
    """Our deployed model per track: DeltaSR tau sweep (clean); DeltaSR-C final 140k + 132.5k tau sweep (H.264)."""
    if track == "clean":
        return sorted([r for r in rows if r["model"] == "v4 (base)"], key=lambda r: r["g"]), None
    head = next((r for step in (140000, 135000, 132500) for r in rows
                 if r["model"] == f"v4-codec@{step}" and r["setting"].startswith("tau2")), None)
    sweep = sorted([r for r in rows if r["model"] == "v4-codec@132500" and r["setting"].startswith("tau")
                    and tau(r) > 2], key=lambda r: r["g"])
    return sweep, head


def frontier(results, track, name):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.3))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.17, top=0.93, wspace=0.28, hspace=0.62)
    grey, light = "#59626B", "#B4BBC2"
    for ax, (scene, title) in zip(axes.flat, SCENES.items(), strict=True):
        rows = [r for r in results if r["track"] == track and r["scene"] == scene]
        sweep, head = ours_points(rows, track)
        rivals = [r for r in rows if r["model"] in RIVALS and r["model"] != "bicubic"]
        reuse = sorted([r for r in rows if r["model"] == "mobile-rrn+reuse"], key=lambda r: r["g"])
        bic = next(r for r in rows if r["model"] == "bicubic")
        # Mobile RRN + frame reuse: a light dotted rival curve.
        ax.plot([r["g"] for r in reuse], [r["y"] for r in reuse], color=light, linestyle=":",
                marker="s", markersize=2.6, markerfacecolor="white", linewidth=1, zorder=2)
        labels = [(reuse[0]["g"], reuse[0]["y"], "RRN + reuse")] if reuse else []
        for r in rivals:
            ax.plot(r["g"], r["y"], "o", color=grey, markersize=4, zorder=4)
            labels.append((r["g"], r["y"], RIVALS[r["model"]][0]))
        if track == "clean":
            pts = sweep
            ax.plot([r["g"] for r in pts], [r["y"] for r in pts], "-o", color=BASE, markersize=3.6,
                    linewidth=1.8, zorder=5)
            star = next(r for r in pts if tau(r) == 2)
            ours_label = "DeltaSR"
            anchor = next((r for m in ("v4-codec@140000", "v4-codec@135000") for r in rows if r["model"] == m), None)
            if anchor:
                ax.plot(anchor["g"], anchor["y"], "D", color=CODEC, markersize=4.6, markeredgecolor="white",
                        markeredgewidth=0.7, zorder=6)
        else:
            if sweep:
                ax.plot([r["g"] for r in sweep] + [head["g"]], [r["y"] for r in sweep] + [head["y"]],
                        "-o", color=CODEC, markersize=3, linewidth=1.2, markerfacecolor="white", zorder=5, alpha=0.9)
            star = head
            ours_label = "DeltaSR-C"
        color = BASE if track == "clean" else CODEC
        ax.plot(star["g"], star["y"], "o", color=color, markersize=7, markeredgecolor="white",
                markeredgewidth=1.0, zorder=6)
        ax.annotate(ours_label, (star["g"], star["y"]), xytext=(-6, 4), textcoords="offset points",
                    ha="right", va="bottom", fontsize=6.8, fontweight="bold", color=color)
        cda = [r for r in rivals if r["model"] == "cda-vsr"]
        best = cda[0] if cda else max(rivals + reuse, key=lambda r: r["y"])
        if cda:
            ax.plot(best["g"], best["y"], "o", color=INK, markersize=5, zorder=5)
        best_name = "Mobile RRN + reuse" if best["model"] == "mobile-rrn+reuse" else RIVALS[best["model"]][0]
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5, pad=13)
        mine = max([star] + ([anchor] if track == "clean" and anchor else []), key=lambda r: r["y"])
        mine_psnr = Decimal(str(mine["y"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        rival_psnr = Decimal(str(best["y"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        ax.text(0, 1.03, f"us {mine_psnr} dB @ {mine['g']:.0f} G · {best_name} "
                f"{rival_psnr} @ {best['g']:.0f} G", transform=ax.transAxes, fontsize=5.6, color=grey, va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(2.5, 160)
        ax.set_xticks([3, 10, 30, 100])
        ax.set_xticklabels(["3", "10", "30", "100"])
        ax.minorticks_off()
        ys = [r["y"] for r in rivals + reuse + sweep + [star] + ([anchor] if track == "clean" and anchor else [])]
        span = max(ys) - min(ys)
        ax.set_ylim(min(ys) - 0.18 * span - 0.05, max(ys) + 0.22 * span + 0.05)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        fig.canvas.draw()
        shown = rivals + reuse + sweep + [star] + ([anchor] if track == "clean" and anchor else [])
        direct_labels(ax, labels, shown, fontsize=5.8, color=grey)
        pass
    fig.supylabel("Y-PSNR (dB), higher is better", x=0.008, fontsize=7.5)
    fig.supxlabel("Compute: billions of multiply-adds per frame (log scale), left is cheaper.  Bicubic scores below every panel", y=0.085, fontsize=7.5)
    ours = (BASE, "DeltaSR (alertness τ sweep; big dot = τ2)") if track == "clean" else \
        (CODEC, "DeltaSR-C (big dot = final τ2; small = τ3–6)")
    extra = [Line2D([0], [0], color=CODEC, marker="D", linestyle="none", markersize=4,
                    label="DeltaSR-C on clean video (τ2)")] if track == "clean" else []
    fig.legend(handles=extra + [Line2D([0], [0], color=ours[0], marker="o", linewidth=1.8, markersize=4, label=ours[1]),
                        Line2D([0], [0], color=grey, marker="o", linestyle="none", markersize=4, label="other live models"),
                        Line2D([0], [0], color=light, marker="s", linestyle=":", markerfacecolor="white",
                               markersize=3, label="Mobile RRN + frame reuse")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncols=4, frameon=False, fontsize=6.6)
    save(fig, name)


def bigsets():
    from scripts.paired_bootstrap import compare

    with (ROOT / "results/per_clip.csv").open(newline="") as source:
        per_clip = list(csv.DictReader(source))
    datasets = read("release/MANIFEST.json")["datasets"]
    fig, axes = plt.subplots(2, 1, figsize=(3.47, 2.8), sharex=True)
    fig.subplots_adjust(left=0.19, right=0.978, bottom=0.17, top=0.9, hspace=0.62)
    captions = []
    for ax, scene in zip(axes, ("cctv-meva", "webcams-vcd2"), strict=True):
        reports = []
        for model, step in (("DeltaSR-C", "135k"), ("CDA-VSR", "")):
            rows = [dict(clip=row["clip"], cluster=row["camera"], hr_sha256=row["hr_sha256"],
                         lr_sha256=row["lr_sha256"], y_psnr=float(row["y_psnr_db"]))
                    for row in per_clip if row["scene"] == scene and row["track"] == "h264-crf23"
                    and row["model"] == model and row["checkpoint"] == step]
            (digest,) = datasets[f"{scene}-crf23"]["manifest_sha256"]
            reports.append(dict(scene=scene, track="h264-crf23", crf=23, manifest_sha256=digest,
                                model=model, clips=rows))
        report = compare(*reports, "y_psnr", 20_000)
        deltas = sorted(row["delta_db"] for row in report["clips"].values())
        mean = report["mean"]
        lo, hi = report["ci95"]
        ax.axvline(0, color="#66717A", linewidth=0.8)
        ax.scatter(deltas, range(1, len(deltas) + 1), s=5, color=BASE, alpha=0.85, linewidths=0)
        ax.errorbar(mean, -6, xerr=[[mean - lo], [hi - mean]], fmt="D", color=CODEC,
                    markersize=3.8, linewidth=1.2, capsize=2.5)
        wins = sum(d > 0 for d in deltas)
        ax.set_title(f"{SCENES[scene]}: we win {wins} of {len(deltas)} clips", loc="left", fontweight="bold")
        ax.annotate(f"mean {mean:+.2f} dB [{lo:+.2f}, {hi:+.2f}]", (hi, -6), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=6, color=CODEC)
        ax.set_ylim(-13, len(deltas) + 3)
        ax.set_yticks([1, len(deltas)])
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        captions.append(f"{SCENES[scene]}: {mean:+.2f} [{lo:+.2f}, {hi:+.2f}] dB "
                        f"({report['n_clusters']} clusters)")
    fig.supylabel("Clips, sorted (one dot each)", x=0.018, fontsize=7)
    fig.supxlabel("DeltaSR-C minus CDA-VSR (dB); right of the line = we win", x=0.57, y=0.045, fontsize=7)
    save(fig, "bigsets")
    return "; ".join(captions)


def tau_trace():
    data = read("docs/onepager/data.json")
    fig, axes = plt.subplots(2, 1, figsize=(3.47, 3.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.16, right=0.959, bottom=0.24, top=0.92, hspace=0.46)
    for ax, scene, clip in zip(axes, ("doorbells", "calls"), ("bear", "FourPeople"), strict=True):
        for threshold, color in enumerate((BASE, CODEC, REUSE, "#885599"), start=1):
            values = data["traces"][scene][clip][str(threshold)]["g"]
            ax.plot(range(len(values)), values, color=color, lw=0.85, label=f"τ = {threshold}")
        for families, label, width in ((("mobile-rrn",), "Mobile RRN", 0.8),
                                       (("frvsr", "tecogan"), "FRVSR / TecoGAN", 0.8)):
            costs = {data[scene]["rivals"][m][1] for m in families}
            assert len(costs) == 1
            level = costs.pop()
            ax.axhline(level, color="#535C65", lw=width, ls="--")
            ax.text(98, level + 2, label, ha="right", va="bottom", fontsize=6,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.7))
        ax.set_title(f"{SCENES[scene]} / {clip}", loc="left", fontweight="bold")
        ax.set(xlim=(0, 100), ylim=(0, 88), yticks=(0, 20, 40, 60, 80))
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    fig.supylabel("Event GMAC per frame", x=0.018, fontsize=7)
    fig.supxlabel("Frame index", x=0.57, y=0.13, fontsize=7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=4, frameon=False,
               bbox_to_anchor=(0.54, 0.015), columnspacing=1)
    save(fig, "tau_trace")


def bear_compute():
    data = read("docs/onepager/demo/bear.json")
    frames = data["frames"]
    time = np.arange(len(frames)) / data["fps"]
    work = np.array([frame["event_gmacs"] for frame in frames])
    restarts = np.array([i == 0 or frame["refresh"] for i, frame in enumerate(frames)])
    fig, ax = plt.subplots(figsize=(3.47, 1.85), layout="constrained")
    ax.plot(time, np.where(restarts, np.nan, work), color=BASE, linewidth=1, label="Ordinary frame")
    ax.scatter(time[restarts], work[restarts], color=CODEC, s=7, label="Start or refresh")
    ax.set(xlabel="Time (s)", ylabel="Event G/frame", ylim=(0, 90))
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper center", ncols=2, fontsize=6)
    fig.savefig(FIGS / "bear_compute.pdf", metadata={"CreationDate": None})


def architecture():
    fig, ax = plt.subplots(figsize=(7.04, 2.58))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98)
    ax.set(xlim=(0, 14), ylim=(0, 5.05))
    ax.axis("off")

    def box(x, y, w, h, title, detail="", tint="#EDF5FA", edge=BASE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.13",
                                    facecolor=tint, edgecolor=edge, linewidth=0.75, zorder=2))
        ax.text(x+w/2, y+h/2+(0.16 if detail else 0), title,
                ha="center", va="center", fontsize=8.1, fontweight="bold")
        if detail:
            ax.text(x+w/2, y+h/2-0.22, detail, ha="center", va="center", fontsize=7)

    def arrow(*points, color="#556570", dashed=False):
        style = "--" if dashed else "-"
        if len(points) > 2:
            ax.plot(*zip(*points[:-1]), color=color, linewidth=0.75, linestyle=style, zorder=1)
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops=dict(arrowstyle="-|>", lw=0.75, color=color, linestyle=style,
                                    shrinkA=0, shrinkB=0, mutation_scale=7), zorder=1)

    box(0.22, 2.18, 1.32, 0.97, "LR frame", "320 × 180")
    box(2.08, 2.18, 1.58, 0.97, "Encoder", "48 channels")
    box(4.32, 2.18, 2.25, 0.97, "Memory reads", "t−1, t−2, t−4")
    box(7.11, 2.18, 2.31, 0.97, "12 residual blocks", "80 ch · charge neurons")
    box(9.76, 2.18, 1.6, 0.97, "Upsampler", "2× then 2×")
    box(12.08, 2.18, 1.66, 0.97, "SR frame", "1280 × 720")
    for x1, x2 in ((1.62, 2), (3.74, 4.24), (6.65, 7.03), (9.50, 9.68), (11.44, 12.00)):
        arrow((x1, 2.665), (x2, 2.665))

    box(1.99, 3.84, 2.30, 0.8, "Flow to t−1", "SPyNet or decoder MVs")
    arrow((0.88, 3.23), (0.88, 4.24), (1.91, 4.24))
    arrow((4.37, 4.24), (4.7, 4.24), (4.7, 3.23))
    box(5.45, 3.84, 3.52, 0.8, "H.264 conditioning", "Residual · validity · I flag",
        tint="#FBEEE7", edge=CODEC)
    arrow((5.96, 3.76), (5.96, 3.23), color=CODEC, dashed=True)
    arrow((7.90, 3.76), (7.90, 3.23), color=CODEC, dashed=True)
    ax.text(9.74, 4.11, "I-frames reset\nrecurrent state", va="center", fontsize=7, color=CODEC)
    arrow((9.05, 4.24), (9.61, 4.24), color=CODEC, dashed=True)

    box(2.05, 0.43, 2.52, 0.9, "4×4 tile gate", "τ + one-tile halo", tint="#EAF5EF", edge=REUSE)
    box(5.26, 0.43, 2.74, 0.9, "Still refresh", "16 quiet frames", tint="#EAF5EF", edge=REUSE)
    box(8.70, 0.43, 2.50, 0.9, "Recurrent state", "Features · previous SR")
    arrow((0.88, 2.10), (0.88, 0.88), (1.97, 0.88), color=REUSE)
    arrow((3.98, 1.41), (3.98, 1.96), (8.30, 1.96), (8.30, 2.10), color=REUSE, dashed=True)
    arrow((8.08, 0.88), (8.62, 0.88), color=REUSE, dashed=True)
    arrow((9.50, 0.35), (9.50, 0.15), (4.88, 0.15), (4.88, 1.73), (5.42, 1.73), (5.42, 2.10))
    arrow((8.95, 2.10), (8.95, 1.41))
    arrow((12.97, 2.10), (12.97, 0.88), (11.28, 0.88))
    ax.plot([1.32, 1.32, 11.73], [3.23, 4.89, 4.89], color="#556570", lw=0.75)
    arrow((11.73, 4.89), (11.73, 2.74))
    ax.text(11.84, 3.67, "+ bicubic ×4", fontsize=7, va="center")
    save(fig, "architecture")


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    results = read("release/results.json")
    frontier(results, "clean", "frontier_clean")
    frontier(results, "h264-crf23", "frontier_h264")
    paired = bigsets()
    tau_trace()
    bear_compute()
    architecture()
    (FIGS / "captions.md").write_text(f"""# Figure captions

- **Clean frontier.** Full-frame Y-PSNR against event GMAC per output frame. DeltaSR uses still refresh with the measured alertness τ settings in each scene. The codec-trained clean anchor uses τ2 with still refresh at 140k on calls, webcams, doorbells and REDS dev and at 135k on MEVA and VCD2. The orange diamond is DeltaSR-C, the same weights used on compressed video. Other live models are grey; the line under each title compares our best point with the strongest rival. Mobile RRN reuse markers are measured thresholds with 30-frame refresh. Compute is on a log scale; bicubic lies below every panel.
- **H.264 CRF 23 frontier.** Calls, webcams and doorbells use DeltaSR-C at 140k for alertness τ2 and at 132.5k for τ3/4/6, with decoder flow and still refresh off. REDS dev uses the available 132.5k τ2 row with still refresh. MEVA and VCD2 use the available 135k τ2 row with still refresh off. The line joins the alertness settings; the big dot is the final τ2 point. CDA-VSR is the dark dot, other live models are grey, and the line under each title compares our final point with CDA-VSR. Compute is on a log scale; bicubic lies below every panel.
- **Larger sets.** Per-clip Δ Y-PSNR on CRF 23, sorted within each set. DeltaSR-C 135k (alertness τ2, spiking with tile gating, no still refresh) minus CDA-VSR, on identical frozen data. Diamonds and whiskers show clip-weighted means and 95% percentile intervals from 20,000 paired bootstrap draws, by camera on MEVA and by clip on VCD2. {paired}.
- **Per-frame compute.** Clean bear (doorbells) and FourPeople (calls) traces for DeltaSR at alertness τ1–4, with still refresh. Horizontal lines show fixed per-frame work for Mobile RRN and the overlapping FRVSR and TecoGAN counts.
- **Bear compute.** Per-frame event compute over the full doorbell demonstration at alertness 2. Markers distinguish the cold start and still refreshes.
- **Architecture.** Encoder features and aligned recurrent reads feed the 12-block reconstruction trunk. Two pixel-shuffle stages and a bicubic skip produce the 4× frame. The tile gate reuses state and output on inactive tiles, while still refresh rebuilds recurrent state. Codec MVs substitute for SPyNet, and decoder maps condition alignment and reconstruction. I-frames reset codec-mode recurrence.
""")


if __name__ == "__main__":
    main()
