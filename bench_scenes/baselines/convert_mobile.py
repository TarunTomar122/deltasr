"""Convert the pinned MAI22 TF checkpoint once on CPU."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import MobileRRN


def convert(prefix, output):
    import tensorflow as tf

    reader = tf.train.load_checkpoint(str(prefix))
    model = MobileRRN()
    layers = {"conv_first": "conv_first", "conv_last": "conv_last", "conv_hidden": "conv_hidden"}
    for block in range(5):
        for tf_index, torch_index in ((1, 0), (2, 2)):
            layers[f"blocks.{block}.{torch_index}"] = f"recon_trunk/layer_with_weights-{block}/conv{tf_index}"

    weights = {}
    for name, source in layers.items():
        prefix = f"model/{source}/"
        kernel = reader.get_tensor(prefix + "kernel/.ATTRIBUTES/VARIABLE_VALUE")
        bias = reader.get_tensor(prefix + "bias/.ATTRIBUTES/VARIABLE_VALUE")
        weights[name + ".weight"] = torch.from_numpy(np.ascontiguousarray(kernel.transpose(3, 2, 0, 1)))
        weights[name + ".bias"] = torch.from_numpy(bias)
    model.load_state_dict(weights, strict=True)
    temporary = output.with_suffix(".tmp")
    torch.save(weights, temporary)
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.prefix, args.output)
