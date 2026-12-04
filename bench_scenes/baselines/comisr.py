"""PyTorch inference port of Google Research COMISR (Apache-2.0)."""
from math import exp
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


REVISION = "5b09c22d73a9d35eb6c5d2a99b95677a45053466"
TF_SHA256 = {
    "model.ckpt.index": "567f76157978f67dae369f2cfaaa2f00c8a934a0d4b1de1b7bc3e1549fb02880",
    "model.ckpt.data-00000-of-00001": "3b18da0915590fe759c3400ec24c61c33fff318577fe16e5073973802ba19a88",
}


class SameTranspose(nn.ConvTranspose2d):
    def __init__(self, channels):
        super().__init__(channels, 64, 3, stride=2)

    def forward(self, x):
        # TensorFlow SAME removes the last row and column for k=3, stride=2.
        return super().forward(x)[..., :-1, :-1]


class COMISR(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.ModuleDict()
        self.tf_scopes = {}

        def add(name, scope, channels, outputs, transpose=False):
            self.net[name] = SameTranspose(channels) if transpose else nn.Conv2d(channels, outputs, 3, padding=1)
            self.tf_scopes[name] = scope + ("/Conv2d_transpose" if transpose else "/Conv")

        fnet = "fnet/autoencode_unit/"
        for direction, dimensions in (
            ("encoder", ((6, 32), (32, 64), (64, 128))),
            ("decoder", ((128, 256), (256, 128), (128, 64))),
        ):
            for i, (channels, outputs) in enumerate(dimensions, 1):
                block = f"{direction}_{i}"
                add(block + "_1", fnet + block + "/conv_1", channels, outputs)
                add(block + "_2", fnet + block + "/conv_2", outputs, outputs)
        add("flow_1", fnet + "output_stage/conv1", 64, 32)
        add("flow_2", fnet + "output_stage/conv2", 32, 2)
        add("flow_up_1", "fnet/deconv_flow_tran1", 2, 64, transpose=True)
        add("flow_up_2", "fnet/deconv_flow_tran2", 64, 64, transpose=True)
        add("flow_out", "fnet/deconv_flow_conv", 64, 2)
        gen = "generator/generator_unit/"
        add("input", gen + "input_stage/conv", 51, 64)
        for i in range(1, 11):
            add(f"res{i}_1", gen + f"resblock_{i}/conv_1", 64, 64)
            add(f"res{i}_2", gen + f"resblock_{i}/conv_2", 64, 64)
        add("up_1", gen + "conv_tran2highres/conv_tran1", 64, 64, transpose=True)
        add("up_2", gen + "conv_tran2highres/conv_tran2", 64, 64, transpose=True)
        add("output", gen + "output_stage/conv", 64, 3)
        gaussian = torch.tensor([exp(-0.5 / 1.5**2), 1, exp(-0.5 / 1.5**2)])
        gaussian /= gaussian.sum()
        self.blur = nn.Conv2d(3, 3, 3, groups=3, bias=False)
        self.blur.weight = nn.Parameter(torch.outer(gaussian, gaussian).expand(3, 1, 3, 3).clone(),
                                        requires_grad=False)

    @staticmethod
    def sample(x, coordinates, mode="bilinear"):
        h, w = x.shape[-2:]
        grid = coordinates * x.new_tensor((2 / max(w - 1, 1), 2 / max(h - 1, 1))) - 1
        return F.grid_sample(x, grid.expand(x.shape[0], -1, -1, -1), mode=mode,
                             padding_mode="border", align_corners=True)

    def flow(self, x, previous, grid):
        net = self.net
        h, w = x.shape[-2:]
        feature = torch.cat((previous, x), dim=1)
        for direction in ("encoder", "decoder"):
            for i in range(1, 4):
                prefix = f"{direction}_{i}"
                feature = F.leaky_relu(net[prefix + "_1"](feature), 0.2)
                feature = F.leaky_relu(net[prefix + "_2"](feature), 0.2)
                feature = (F.max_pool2d(feature, 2) if direction == "encoder"
                           else F.interpolate(feature, scale_factor=2, mode="bilinear", align_corners=False))
        flow = net["flow_2"](F.leaky_relu(net["flow_1"](feature), 0.2)).tanh() * 24
        # TF SYMMETRIC includes the edge sample before reflecting.
        iy = torch.arange(h, device=x.device)
        ix = torch.arange(w, device=x.device)
        flow = flow.index_select(-2, torch.minimum(iy, 2 * flow.shape[-2] - iy - 1))
        flow = flow.index_select(-1, torch.minimum(ix, 2 * flow.shape[-1] - ix - 1))
        detail = net["flow_out"](net["flow_up_2"](net["flow_up_1"](flow).relu()).relu())
        return detail + self.sample(flow * 4, grid / 4)

    def step(self, x, state=None):
        n, _, h, w = x.shape
        y, col = torch.meshgrid(torch.arange(4 * h, device=x.device, dtype=x.dtype),
                                torch.arange(4 * w, device=x.device, dtype=x.dtype), indexing="ij")
        grid = torch.stack((col, y), dim=-1)[None]
        if state is None:
            space = x.new_zeros((n, 48, h, w))
        else:
            previous, sr = state
            flow = self.flow(x, previous, grid)
            # TFA dense_image_warp subtracts a (dy, dx) flow from the output grid.
            warp = self.sample(sr, grid - flow.flip(1).permute(0, 2, 3, 1))
            warp = warp + (warp - self.blur(F.pad(warp, (1, 1, 1, 1), mode="reflect")))
            space = F.pixel_unshuffle(warp, 4).unflatten(1, (3, 16)).transpose(1, 2).flatten(1, 2)
        net = self.net
        features = net["input"](torch.cat((x, space), dim=1)).relu()
        for i in range(1, 11):
            features = features + net[f"res{i}_2"](net[f"res{i}_1"](features).relu())
        sr = net["output"](net["up_2"](net["up_1"](features).relu()).relu())
        sr = sr + self.sample(x, grid / 4, "bicubic")
        return sr, (x, sr)


def convert(prefix, output):
    import tensorflow as tf

    from bench_scenes.manifest import sha256

    for filename, expected in TF_SHA256.items():
        if sha256(Path(prefix).parent / filename) != expected:
            raise ValueError(f"Unexpected COMISR TensorFlow checkpoint part: {filename}")
    reader = tf.train.load_checkpoint(prefix)
    model = COMISR()
    weights = {}
    for layer, scope in model.tf_scopes.items():
        for tf_key, torch_key in (("weights", "weight"), ("biases", "bias")):
            value = torch.from_numpy(reader.get_tensor(f"{scope}/{tf_key}/ExponentialMovingAverage"))
            # TF stores both convolution kinds with spatial dimensions first.
            if tf_key == "weights":
                value = value.permute(3, 2, 0, 1).contiguous()
            weights[f"{layer}.{torch_key}"] = value
    model.net.load_state_dict(weights, strict=True)
    temporary = Path(output).with_suffix(".part")
    torch.save(weights, temporary)
    temporary.replace(output)


if __name__ == "__main__":
    convert(*sys.argv[1:])
