"""Plot the released REDS validation measurements."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    with (root / "results/training/validation.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))

    protocols = [
        ("30", "raw", False, "30 frames per clip · raw weights", "o", "#2166ac"),
        ("100", "ema", False, "100 frames per clip · EMA weights", "s", "#bb651f"),
        ("100", "ema", True, "100 frames per clip · EMA · strict FP32", "D", "#268271"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for frames, weights, strict, label, marker, color in protocols:
        points = [row for row in rows if row["frames_per_clip"] == frames and row["weights"] == weights
                    and ("strict FP32" in row["metric"]) == strict]
        ax.scatter([int(row["step"]) / 1000 for row in points], [float(row["db"]) for row in points],
                   label=label, marker=marker, color=color, s=53, zorder=3)
    ax.axvline(100, color="#748093", linestyle="--", linewidth=1)
    ax.text(101.5, 29.40, "Charge neurons\nenabled at 100k", color="#465567", fontsize=9)
    ax.set(xlim=(0, 140), ylim=(29.33, 30.25), xlabel="Completed training updates (thousands)",
           ylabel="REDS validation PSNR (dB)")
    ax.set_title("DeltaSR validation during training", loc="left", fontsize=16, fontweight="bold")
    ax.grid(axis="y", color="#e4e8ee")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(root / "docs/figs/curves.png", dpi=180)


if __name__ == "__main__":
    main()
