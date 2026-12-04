"""Compare paired clip PSNR on identical frozen inputs, resampling whole source clusters."""
import argparse
import json
import math
from pathlib import Path

from bench_scenes.bootstrap import interval


def compare(left, right, metric, draws):
    for key in ("scene", "manifest_sha256", "track", "crf"):
        if left.get(key) != right.get(key):
            raise ValueError(f"Result pair differs in {key}")
    if not left.get("scene") or not left.get("manifest_sha256"):
        raise ValueError("Result pair must identify the frozen scene and manifest")

    def clips(report):
        rows = {row["clip"]: row for row in report["clips"]}
        if not rows or len(rows) != len(report["clips"]):
            raise ValueError("Expected distinct clip IDs in each result")
        return rows

    a, b = clips(left), clips(right)
    if a.keys() != b.keys():
        raise ValueError("Results cover different clips")
    pairs = {}
    for name in sorted(a):
        for key in ("cluster", "hr_sha256", "lr_sha256"):
            if not a[name].get(key) or a[name][key] != b[name].get(key):
                raise ValueError(f"{name}: paired values differ in {key}")
        scores = [row.get(metric) for row in (a[name], b[name])]
        if not all(type(value) in (int, float) and math.isfinite(value) for value in scores):
            raise ValueError(f"{name}: need finite paired {metric} values")
        pairs[name] = dict(cluster=a[name]["cluster"], delta_db=scores[0] - scores[1])

    group = [(row["cluster"], row["delta_db"]) for row in pairs.values()]
    return dict(scene=left["scene"], track=left.get("track", "clean"), crf=left.get("crf"),
                manifest_sha256=left["manifest_sha256"], model_a=left["model"], model_b=right["model"],
                metric=metric, n_clips=len(pairs), n_clusters=len({cluster for cluster, _ in group}),
                **interval([group], draws=draws), clips=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True,
                        metavar=("MODEL_A_JSON", "MODEL_B_JSON"))
    parser.add_argument("--metric", choices=("y_psnr", "rgb_psnr"), default="y_psnr")
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    try:
        results = [compare(*(json.loads(path.read_text()) for path in pair), args.metric, args.draws)
                   for pair in args.pair]
        if len({row["scene"] for row in results}) != len(results):
            raise ValueError("Supply one pair per frozen scene")
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(draws=args.draws, seed=59, difference="model A minus model B", scenes=results),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
