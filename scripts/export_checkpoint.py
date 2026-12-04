"""Export inference-only EMA weights and model arguments from a local checkpoint."""
import argparse
from pathlib import Path

import torch

from lv.model import V4_KEYS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    config = checkpoint["args"]
    if config["arch"] != "v4":
        parser.error("Expected a DeltaSR (v4) training checkpoint")
    inference_keys = {
        *V4_KEYS, "arch", "quant", "codec_adapter", "rec_width", "far_ages", "far_q4",
        "train_reuse", "rep_tiles_on",
    }
    config = {key: value for key, value in config.items() if key in inference_keys}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        torch.save(dict(ema=checkpoint["ema"], args=config, done=checkpoint["done"]), output)


if __name__ == "__main__":
    main()
