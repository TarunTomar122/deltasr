"""Streaming contract: call step(NCHW RGB float32 in [0,1], state=None) -> (NCHW SR, next_state)."""
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from lv.macs import MacCounter
from bench_scenes.manifest import sha256

NAMES = ("bicubic", "edsr", "mobile-rrn", "frvsr", "tecogan", "tmp", "cda-vsr", "comisr", "egvsr")
TRAINING_DEGRADATION = {"cda-vsr": "4× + H.264", "comisr": "BD + H.264", "egvsr": "BD"}
CHECKPOINT_SHA256 = {
    "cda-vsr": "afc8745b890289ae421c500279d9ccf2a27c92cf3e71133b20840c7816e86d3e",
    "egvsr": "de41bd530e8d9e54f019667ec3e29d6a50dc92db419843c5712666a41179cfc2",
    "edsr": "6b446fab734f4de74448d2fd1f3f990f5bae726e49dc7eff2ae9cefe444a1723",
    "frvsr": "44106deb56f816031189a28cb3cbfdcb39e04abed6055bff6ab3046ac26556c1",
    "tecogan": "205ef38c585a90b62da882d41d16ec9ce60e529cb87566b0d5adc58e1d73a220",
}
PINS = {
    "CDA-VSR": "5630821e5df4e110878d0caae39bcc53f658e9a9",
    "EGVSR": "e8fe1aa2e43bfb46e50baa6b9078e13a166e4f33",
    "EDSR-PyTorch": "8dba5581a7502b92de9641eb431130d6c8ca5d7f",
    "TMP": "e9420c5e3bd911a31f3348a52259466bf13f73ab",
    "TecoGAN-PyTorch": "903b070bd7dda27fb29111e39af837d589506f95",
    "mai22-real-time-video-sr": "f49d6f56f7eb8f86fcbacdb22487f5638766ab87",
}


class Bicubic(nn.Module):
    def step(self, x, state=None):
        return F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False), None


class EDSR(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def step(self, x, state=None):
        return self.net(x * 255) / 255, None


class FRVSR(nn.Module):
    """FRNet's released infer_sequence startup, with no temporal reflection."""
    def __init__(self, net, bd=False):
        super().__init__()
        self.net = net
        self.bd = bd

    def step(self, x, state=None):
        if state is None:
            state = (torch.zeros_like(x), x.new_zeros((x.shape[0], 3, x.shape[2]*4, x.shape[3]*4)))
        sr = getattr(self.net, "step", self.net)(x, *state)
        return sr, (x, sr)


class TMP(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def step(self, x, state=None):
        sr, state = self.net(x[:, None], hidden_states=state, return_hs=True)
        return sr[:, 0], state


class MobileRRN(nn.Module):
    """NHWC TF checkpoint converted to Conv2d storage, retaining TF depth_to_space order."""
    def __init__(self):
        super().__init__()
        self.conv_first = nn.Conv2d(70, 64, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
                                                  nn.Conv2d(64, 64, 3, padding=1)) for _ in range(5))
        self.conv_hidden = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_last = nn.Conv2d(64, 48, 3, padding=1)

    def step(self, x, state=None):
        if state is None:
            state = (x, x.new_zeros((x.shape[0], 64, *x.shape[-2:])))
        prev, hidden = state
        feat = self.conv_first(torch.cat((prev * 255, x * 255, hidden), 1)).relu()
        for block in self.blocks:
            feat = feat + block(feat)
        hidden = self.conv_hidden(feat).relu()
        residual = self.conv_last(feat).unflatten(1, (16, 3)).transpose(1, 2).flatten(1, 2)
        sr = F.pixel_shuffle(residual, 4) + F.interpolate(x * 255, scale_factor=4, mode="bilinear", align_corners=False)
        return sr.clamp(0, 255) / 255, (x, hidden)


def _namespace(name, path):
    """Import pinned inference files without triggering upstream training/eval package initializers."""
    existing = sys.modules.get(name)
    if existing is not None:
        if list(getattr(existing, "__path__", ())) != [str(path)]:
            raise ImportError(f"Cannot load {path}; module {name} is already imported from elsewhere")
        return existing
    package = ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules[name] = package
    return package


@contextmanager
def _imports(*names):
    """Temporarily isolate top-level names shared by vendored upstreams."""
    def owned(key):
        return key.partition(".")[0] in names

    saved = {key: value for key, value in sys.modules.copy().items() if owned(key)}
    for key in saved:
        del sys.modules[key]
    try:
        yield
    finally:
        for key in list(sys.modules):
            if owned(key):
                del sys.modules[key]
        sys.modules.update(saved)


def architecture(name, root):
    if name == "bicubic":
        return Bicubic()
    if name == "mobile-rrn":
        return MobileRRN()
    if name == "edsr":
        _namespace("model", root / "EDSR-PyTorch/src/model")
        module = import_module("model.edsr")
        args = SimpleNamespace(n_resblocks=16, n_feats=64, scale=[4], rgb_range=255, n_colors=3, res_scale=1)
        return EDSR(module.EDSR(args))
    if name in ("frvsr", "tecogan", "egvsr"):
        egvsr = name == "egvsr"
        codes = root / ("EGVSR" if egvsr else "TecoGAN-PyTorch") / "codes"
        with (_imports("models", "utils", "metrics") if egvsr else nullcontext()):
            for package in ("models", "utils", "metrics"):
                _namespace(package, codes / package)
            net = import_module(f"models.networks.{'egvsr' if egvsr else 'tecogan'}_nets")
            return FRVSR(net.FRNet(3, 3, 64, 10, "BD" if egvsr else "BI", 4), bd=egvsr)
    if name == "comisr":
        from .comisr import COMISR
        return COMISR()
    if name == "cda-vsr":
        from .cda import architecture as cda_architecture
        with _imports("basicsr", "mmcv"):
            return cda_architecture(root, _namespace)
    if name == "tmp":
        code = root / "TMP/basicsr"
        _namespace("basicsr", code)
        utils = _namespace("basicsr.utils", code / "utils")
        utils.get_root_logger = import_module("basicsr.utils.logger").get_root_logger
        _namespace("basicsr.ops", code / "ops")
        _namespace("basicsr.archs", code / "archs")
        module = import_module("basicsr.archs.tmp_arch")
        return TMP(module.TMP(num_extract_block=3))
    raise ValueError(name)


def load(name, root, device):
    root = root.resolve()
    if name == "tmp" and torch.device(device).type != "cuda":
        raise ValueError("TMP measurement requires CUDA; upstream CPU matcher is a stub")
    repos = {
        "edsr": "EDSR-PyTorch", "frvsr": "TecoGAN-PyTorch", "tecogan": "TecoGAN-PyTorch",
        "mobile-rrn": "mai22-real-time-video-sr", "tmp": "TMP",
        "cda-vsr": "CDA-VSR", "egvsr": "EGVSR",
    }
    metadata = {"architecture": name}
    if name in TRAINING_DEGRADATION:
        metadata["training_degradation"] = TRAINING_DEGRADATION[name]
    if name == "comisr":
        from .comisr import REVISION, TF_SHA256
        metadata.update(revision=REVISION, tf_checkpoint_sha256=TF_SHA256, execution="PyTorch port of TensorFlow EMA")
    if name in repos:
        repo = repos[name]
        revision = subprocess.check_output(["git", "-C", str(root / repo), "rev-parse", "HEAD"], text=True).strip()
        if revision != PINS[repo]:
            raise ValueError(f"{repo}: expected {PINS[repo]}, got {revision}")
        if subprocess.check_output(["git", "-C", str(root / repo), "status", "--porcelain", "--untracked-files=no"]):
            raise ValueError(f"{repo}: upstream checkout has tracked modifications")
        metadata["revision"] = revision
    model = architecture(name, root)
    if name != "bicubic":
        path = root / f"{name}.pth"
        digest = sha256(path)
        if name in CHECKPOINT_SHA256 and digest != CHECKPOINT_SHA256[name]:
            raise ValueError(f"{name}: unexpected checkpoint digest {digest}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = model if name == "mobile-rrn" else model.net
        if name in ("tmp", "cda-vsr"):
            state = state["params"]
        if name == "cda-vsr":
            metadata["deformable_convolution"] = "torchvision.ops.deform_conv2d"
        # EDSR's loader silently skips missing keys and mismatched tail layers.
        if name == "edsr":
            missing_means = {"sub_mean.weight", "sub_mean.bias", "add_mean.weight", "add_mean.bias"}
            state = {**{k: v for k, v in net.state_dict().items() if k in missing_means}, **state}
        nn.Module.load_state_dict(net, state, strict=True)
        metadata["checkpoint_sha256"] = digest
        if name == "mobile-rrn":
            source = root / repo / "snapshot/mobile_rrn_64"
            metadata["tf_checkpoint_sha256"] = {p.name: sha256(p) for p in sorted(source.glob("ckpt-150.*"))}
    return model.eval().to(device), metadata


class Resampling(TorchDispatchMode):
    """Equivalent sample MACs, separate from learned operators; nearest reroutes only."""
    def __init__(self):
        self.counts = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        op = func._schema.name.split("::")[1]
        if op == "upsample_bicubic2d":
            taps = 20  # four 4-tap horizontal sums and one 4-tap vertical sum
        elif op in ("upsample_bilinear2d", "_upsample_bilinear2d_aa"):
            taps = 4 if op == "upsample_bilinear2d" else 16  # v4 uses 2x-out decimation AA
        elif op in ("grid_sampler", "grid_sampler_2d"):
            taps = {0: 4, 2: 20}.get(args[2], 0)
        elif op == "deform_conv2d":
            # One bilinear sample per input channel and kernel tap, at each output site.
            weight = args[1]
            self.counts[op] = self.counts.get(op, 0) + 4 * args[0].shape[1] * weight.shape[-2:].numel() * (
                out.shape[0] * out.shape[-2] * out.shape[-1])
            return out
        else:
            return out
        self.counts[op] = self.counts.get(op, 0) + taps * out.numel()
        return out


class ConvMACs(MacCounter):
    def __init__(self, model):
        super().__init__(model)
        for name, layer in model.named_modules():
            if isinstance(layer, nn.ConvTranspose2d):
                self.hooks.append(layer.register_forward_hook(self._transpose(name)))

    def _transpose(self, name):
        def count(layer, args, output):
            self.add(name, args[0].numel() * layer.weight[0].numel())
        return count


def codec_to(codec, device):
    return None if codec is None else [(is_i, *(maps.to(device) for maps in parts))
                                       for is_i, *parts in codec]


def advance(model, frame, state, codec):
    if codec is None:
        return model.step(frame, state)
    is_i, *parts = codec
    return model.step(frame, state, codec=(is_i, *(maps[None].to(frame.device) for maps in parts)))


def stream(model, frames, codec=None):
    state = None
    for i, frame in enumerate(frames):
        output, state = advance(model, frame[None], state, codec[i] if codec is not None else None)
        yield output


def synthetic_codec(frames):
    return [(i % 2 == 0, torch.stack((frame[0] - 0.5, frame[1] - 0.5, frame[2])))
            for i, frame in enumerate(frames)]


@torch.no_grad()
def check_causal(model, frames, prefix=2, codec=None):
    if not 0 < prefix < len(frames):
        raise ValueError("Need both a scored prefix and a modified suffix")
    altered = frames.clone()
    altered[prefix:] = (altered[prefix:] + 0.5) % 1.0
    altered_codec = None if codec is None else list(codec[:prefix]) + [
        (is_i, maps + 0.25, *extra) for is_i, maps, *extra in codec[prefix:]
    ]
    expected = list(output.clone() for output in stream(model, frames, codec))
    actual = list(output.clone() for output in stream(model, altered, altered_codec))
    short = stream(model, frames[:prefix], codec[:prefix] if codec is not None else None)
    for t, truncated in enumerate(short):
        for output in (actual[t], truncated):
            torch.testing.assert_close(output, expected[t], atol=0, rtol=0,
                                       msg=f"Causality/reset failure, frame {t}")


@torch.inference_mode()
def count_clip(model, frames, codec=None):
    conv = ConvMACs(model)
    try:
        return count_frames(model, frames, conv, codec)
    finally:
        conv.remove()


def count_frames(model, frames, conv, codec=None):
    state = None
    ledger = []
    for i, frame in enumerate(frames):
        conv.reset()
        prior = codec[i] if codec is not None else None
        with Resampling() as resampling:
            _, state = advance(model, frame[None], state, prior)
        if isinstance(model, FRVSR) and model.bd:
            # EGVSR upscales two flow channels with separable 4-tap filters.
            h, w = frame.shape[-2:]
            resampling.counts["bd_bicubic_flow"] = 4 * 2 * (4 * h * (w + 3) + 16 * h * w)
        learned = conv.total
        sample = sum(resampling.counts.values())
        row = dict(dense_macs=learned + sample, event_macs=learned + sample,
                   dense_conv_macs=learned, event_conv_macs=learned,
                   interpolation_macs=sample, interpolation_ops=resampling.counts)
        if prior is not None:
            row["frame_type"] = "I" if prior[0] else "P"
        if isinstance(model, TMP):
            h, w = frame.shape[-2:]
            row["matching"] = dict(algorithm="TMP CUDA PatchMatch + jump flooding",
                                   key_channels=16, pixels=h*w, spatial_passes=1, temporal_trials=8)
        ledger.append(row)
    return ledger
