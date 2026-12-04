"""Per-frame v4 inference using the same transitions as LiveVSR4.forward_spiking."""
from dataclasses import dataclass, replace
from math import ceil

import torch
from torch import nn
from torch.nn import functional as F

from lv import charge
from lv.ckpt import load_eval_model
from lv.flow import flow_half, get_spynet, spynet_path
from lv.gate import model_tile_tau, tile_mask, up_mask, clear_tile_history
from lv.model import LiveVSR4, QIn
from lv.motion import block_motion, warp_int

from .baselines import ConvMACs, Resampling, advance
from .manifest import sha256

CHECKPOINT = "release/deltasr-130k.pt"
TAUS = (0.5, 1, 1.5, 2, 3, 4, 6, 8)


@dataclass(frozen=True)
class Setting:
    name: str
    tau: float = 1
    reuse: bool = False
    sends: bool = False
    always_on: bool = False
    still_refresh: int = 0
    refresh_period: int = 0
    refresh_frac: float = 0.95
    refresh_mode: str = "frame"

    @property
    def refresh_enabled(self):
        return bool(self.still_refresh or self.refresh_period)

    @property
    def refresh_suffix(self):
        if self.refresh_period:
            return f"-period{self.refresh_period}"
        if not self.still_refresh:
            return ""
        if self.refresh_mode == "tile":
            return f"-tile-refresh{self.still_refresh}"
        frac = "" if self.refresh_frac == 0.95 else f"-frac{self.refresh_frac:g}"
        return f"-refresh{self.still_refresh}{frac}"


def settings(taus, refresh=0, *, refresh_period=0, refresh_frac=0.95, refresh_mode="frame"):
    spiking = tuple(Setting(f"v4-spk-tau{tau:g}", tau, reuse=True, sends=True) for tau in taus)
    refreshed = []
    for cfg in spiking:
        if refresh or refresh_period:
            policy = replace(cfg, still_refresh=refresh, refresh_period=refresh_period,
                             refresh_frac=refresh_frac, refresh_mode=refresh_mode)
            refreshed.append(replace(policy, name=cfg.name + policy.refresh_suffix))
    return (
        Setting("v4-dense"),
        Setting("v4-forced", always_on=True),
        Setting("v4-charge-only", sends=True),
        *(Setting(f"v4-tile-only-tau{tau:g}", tau, reuse=True) for tau in taus),
        *spiking,
        *refreshed,
    )


def codec_flow(mv):
    """List-0 (dx,dy) from current to previous in quarter LR pixels."""
    return mv.float() / 4


def codec_condition(is_i, maps):
    residual, valid = maps.float().split(1, dim=1)
    return torch.cat((residual / 255, valid, torch.full_like(valid, is_i)), dim=1)


class CodecPolicy:
    """Carry the I-frame ordinal with the clip state in warm mode."""

    def __init__(self, conditioned, mode, cold_every):
        self.conditioned = conditioned
        self.warm = mode == "warm"
        self.cold_every = cold_every

    def step(self, step, x, state, codec):
        self.is_i, mv, *maps = codec
        priors = codec_condition(self.is_i, maps[0]) if self.conditioned else None
        count = 0
        if self.warm and state is not None:
            state, count = state
        count += self.is_i
        self.reset = self.is_i and (
            not self.warm or state is None or (self.cold_every > 0 and count % self.cold_every == 0))
        if self.reset:
            state = None
        elif self.is_i:
            mv = torch.zeros_like(mv)
        output, state = step(x, state, mv=mv, priors=priors)
        return output, (state, count) if self.warm else state

    def ledger(self, row, shape):
        row["reset"] |= self.reset
        row["codec_i_reset"] = self.reset
        if self.warm:
            row["codec_i"] = self.is_i
        h, w = shape
        row["codec_input_bytes"] = 1 + (6 if self.conditioned else 4) * h * w


class Refresh:
    """Shared causal trigger for the eager and deployed streaming paths."""
    def __init__(self, setting):
        self.setting = setting

    def step(self, x, prev, state):
        self.cold = self.refreshed = self.motion_resumed = False
        self.quiet_tiles = self.tile_counts = self.tiles = None
        cfg = self.setting
        if prev is None:
            return 0, False
        quiet_run, had_refresh = state
        if cfg.refresh_period:
            quiet_run = (quiet_run + 1) % cfg.refresh_period
            self.cold = self.refreshed = quiet_run == 0
            return quiet_run, False
        active = tile_mask(x, prev, 1, tile=4, border=0)
        inactive = active.numel() - int(active.sum())
        self.quiet_tiles = [inactive, active.numel()]
        if cfg.refresh_mode == "tile":
            ages = torch.where(active, 0, quiet_run + 1)
            due = ages == cfg.still_refresh
            core_count = int(due.sum())
            if core_count:
                self.tiles = F.max_pool2d(due.float(), 3, stride=1, padding=1).bool()
                self.tile_counts = [core_count, int(self.tiles.sum())]
                self.refreshed = True
                ages = ages.masked_fill(self.tiles, 0)
            return ages, False
        if inactive / active.numel() >= cfg.refresh_frac:
            quiet_run += 1
        else:
            self.motion_resumed = had_refresh
            quiet_run, had_refresh = 0, False
        if quiet_run == cfg.still_refresh:
            self.cold = self.refreshed = True
            quiet_run, had_refresh = 0, True
        return quiet_run, had_refresh

    def ledger(self, row):
        if self.cold:
            row["reset"] = True
            if self.setting.refresh_period:
                row["refresh_dense_overhead_macs"] = row["dense_conv_macs"] - row["event_conv_macs"]
                row["event_conv_macs"] = row["dense_conv_macs"]
                row["event_macs"] = row["dense_macs"]
        row.update(refresh=self.refreshed, motion_resumed=self.motion_resumed,
                   refresh_event_macs=row["event_macs"] if self.refreshed else 0,
                   quiet_tiles=self.quiet_tiles)
        if self.setting.refresh_mode == "tile":
            row["refresh_tiles"] = self.tile_counts or [0, 0]


class V4(nn.Module):
    def __init__(self, student, spy, setting, *, flow="spynet", dense_cold=False,
                 codec_i="cold", codec_i_cold_every=0):
        super().__init__()
        if not isinstance(student, LiveVSR4) or student.far:
            raise TypeError("Expected the v4 architecture with no far reads")
        if setting.refresh_enabled and setting.refresh_mode == "tile" and (not setting.reuse or setting.always_on):
            raise ValueError("Tile refresh requires tile reuse")
        self.student = student
        self.spy = spy
        self.setting = setting
        self.requires_codec = flow == "codec"
        self.dense_cold = dense_cold or self.requires_codec
        self.conditioned = self.requires_codec and getattr(student, "codec_adapter", False)
        self.codec_policy = CodecPolicy(self.conditioned, codec_i, codec_i_cold_every) if self.requires_codec else None
        self.reset_codec_history = codec_i == "cold"
        self.refresh = Refresh(setting) if setting.refresh_enabled else None
        student.number_neurons()
        self.match_sads = 0
        self.route_values = 0

    def step(self, x, state=None, codec=None):
        if self.codec_policy is not None:
            return self.codec_policy.step(self._step_with_refresh, x, state, codec)
        return self._step_with_refresh(x, state)

    def _step_with_refresh(self, x, state, *, mv=None, priors=None):
        if self.refresh is None:
            return self._step(x, state, mv=mv, priors=priors)
        prev = None if state is None else state[0]["prev"]
        refresh_state = self.refresh.step(x, prev, None if state is None else state[3:])
        recurrent = None if state is None or self.refresh.cold else state[:3]
        sr, state = self._step(x, recurrent, self.refresh.tiles, mv, priors)
        return sr, (*state, *refresh_state)

    def _step(self, x, state, refresh_tiles=None, mv=None, priors=None):
        cfg = self.setting
        sending = cfg.sends and not cfg.always_on
        reusing = cfg.reuse and not cfg.always_on
        h, w = x.shape[-2:]
        self.match_sads = self.route_values = 0
        self.tile_activity = None
        old_on = charge.CX.on
        charge.CX.on = sending
        try:
            if state is None:
                charge.reset_frame(None, None, (h, w))
                sr, st, _ = self.student.step(x, self.student.init_state(x), codec=priors)
                return sr, (st, x, charge.CX.states_out if sending else None)

            st, ref, neurons = state
            prev, out = st["prev"], st["out"]
            flow = flow_half(self.spy, x, prev) if mv is None else codec_flow(mv)
            if not (reusing or sending or cfg.always_on):
                sr, st, _ = self.student.step(x, st, flow=flow, codec=priors,
                                              reset_codec_history=self.reset_codec_history)
                return sr, (st, x, None)

            mask = None
            if reusing or sending:
                motion, self.match_sads = block_motion(x, prev)
                if reusing:
                    ref_w = warp_int(ref, motion)
                    mask = tile_mask(x, ref_w, model_tile_tau(self.student, cfg.tau))
                    self.route_values += ref.numel()
                if sending:
                    self.route_values += sum(n.numel() for n in neurons if n is not None)
                    neurons = charge.slide_states(neurons, motion, (h, w))
            history = st
            if refresh_tiles is not None:
                mask = refresh_tiles if mask is None else mask | refresh_tiles
                prev, features, output, bank, fls = clear_tile_history(x, prev, st["rfeat"], out,
                                                                      st["bank"], st["fls"], refresh_tiles)
                history = dict(st, rfeat=features, out=output, bank=bank, fls=fls)
                if sending:
                    neurons = [None if n is None else n.masked_fill(
                        F.interpolate(refresh_tiles.float(), size=n.shape[-2:], mode="nearest").bool(), 0)
                        for n in neurons]
            self.tile_activity = mask
            charge.reset_frame(neurons, mask, (h, w))
            sr, features, masked_flow = self.student._step_t(
                x, prev, history["rfeat"], history["out"], flow, st["hist"], *history["bank"], *history["fls"],
                codec=priors, reset_codec_history=self.reset_codec_history
            )
            if mask is not None:
                lo = up_mask(mask, 4, h, w)
                sr = torch.where(up_mask(mask, 16, 4*h, 4*w), sr, warp_int(out, motion, scale=4))
                features = torch.where(lo, features, warp_int(st["rfeat"], motion))
                ref = torch.where(lo, x, ref_w)
                self.route_values += out.numel() + features.numel()
            else:
                ref = x
            st = self.student._advance(history, features, masked_flow, x, sr.clamp(0, 1))
            return sr, (st, ref, charge.CX.states_out if sending else None)
        finally:
            charge.CX.on = old_on
            # The explicit returned state owns the history between calls.
            charge.CX.states_in = charge.CX.states_out = charge.CX.mask = None
            charge.CX.cost_soft = charge.CX.cost_hard = None


def price_cold(row):
    if row["reset"]:
        row["cold_dense_overhead_macs"] = row["dense_conv_macs"] - row["event_conv_macs"]
        row["event_conv_macs"] = row["dense_conv_macs"]
        row["event_macs"] = row["dense_macs"]
        if row.get("refresh"):
            row["refresh_event_macs"] = row["event_macs"]


def comparison_ledger(row, shape, reusing):
    h, w = shape
    tests = (not row["reset"]) * (1 + reusing) + (row.get("quiet_tiles") is not None)
    row["tile_threshold_comparisons"] = tests * ceil(h / 4) * ceil(w / 4)
    codec_bytes = max(0, row.get("codec_input_bytes", 0) - 1)  # The I flag stays on the host.
    row["input_transfer_bytes"] = 3 * h * w + codec_bytes
    row["output_transfer_bytes"] = 48 * h * w


def load_v4(path, device, *, flow="spynet"):
    student, _, weights, step = load_eval_model(path, device, "ema")
    spy = get_spynet(device) if flow == "spynet" else None
    metadata = dict(checkpoint_sha256=sha256(path), flow_sha256=sha256(spynet_path()) if spy else None, weights=weights, step=step,
                    execution="dense PyTorch kernels over simulated charge/reuse state")
    return student, spy, metadata


def count_v4(model, frames, codec=None):
    """Return the benchmark event ledger for a clip."""
    inputs = zip(frames, codec, strict=True) if codec is not None else ((frame, None) for frame in frames)
    return [row for _, row in stream_v4_ledger(model, inputs)]


@torch.inference_mode()
def stream_v4_ledger(model, inputs):
    """Yield each output and its event ledger using the exact hard send counts."""
    conv = ConvMACs(model)
    q_layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, QIn)}
    sends = {}
    slots = {}
    core = charge._CORE["fn"]
    hooks = []

    def observe(name):
        def record(layer, inputs):
            q = inputs[0]
            weight = layer.conv.weight
            fanout = weight.shape[0] * weight.shape[2] * weight.shape[3]
            mask = charge.mask_at(q)
            active = q.numel() if mask is None else mask.sum(dtype=torch.int64) * q.shape[1]
            slots[name] = (active, fanout)
        return record

    def core_with_count(*args):
        result = core(*args)
        sends[next(reversed(slots))] = result[3]
        return result

    try:
        for name, layer in q_layers.items():
            hooks.append(layer.register_forward_pre_hook(observe(name)))
        if model.setting.sends and not model.setting.always_on:
            charge._CORE["fn"] = core_with_count
        state = None
        for t, (frame, codec) in enumerate(inputs):
            conv.reset()
            slots.clear()
            sends.clear()
            with Resampling() as samples:
                output, state = advance(model, frame[None], state, codec)
            sample_macs = sum(samples.counts.values())
            layer_rows = {}
            values = [torch.as_tensor(sends.get(name, active), device=frame.device, dtype=torch.int64)
                      for name, (active, _) in slots.items()]
            fixed = conv.total
            for (name, (_, fanout)), count in zip(slots.items(), torch.stack(values).tolist()):
                dense = conv.by_module[name + ".conv"]
                fixed -= dense
                if count * fanout > dense:
                    raise ValueError(f"{name}: event work exceeds dense convolution")
                layer_rows[name] = dict(sends=count, fanout=fanout, event_macs=count * fanout, dense_macs=dense)
            event_conv = fixed + sum(row["event_macs"] for row in layer_rows.values())
            flow = sum(n for key, n in conv.by_module.items() if key.startswith("spy."))
            row = dict(reset=t == 0, dense_macs=conv.total + sample_macs,
                       event_macs=event_conv + sample_macs, dense_conv_macs=conv.total,
                       event_conv_macs=event_conv, flow_conv_macs=flow, fixed_conv_macs=fixed,
                       student_conv_macs=conv.total-flow, interpolation_macs=sample_macs,
                       interpolation_ops=samples.counts, block_match_absdiffs=model.match_sads,
                       integer_routed_values=model.route_values, student_layers=layer_rows)
            if model.refresh is not None:
                model.refresh.ledger(row)
            if model.requires_codec:
                model.codec_policy.ledger(row, frame.shape[-2:])
                if model.conditioned:
                    row["adapter_conv_macs"] = sum(
                        macs for name, macs in conv.by_module.items() if name.startswith("student.codec_"))
            if model.dense_cold:
                comparison_ledger(row, frame.shape[-2:], model.setting.reuse and not model.setting.always_on)
                price_cold(row)
            yield output, row
    finally:
        charge._CORE["fn"] = core
        conv.remove()
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def check_forced(student, spy, frames, codec=None, **codec_options):
    from .baselines import stream

    flow = "codec" if codec is not None else "spynet"
    dense = list(stream(V4(student, spy, Setting("dense"), flow=flow, **codec_options), frames, codec))
    forced = stream(V4(student, spy, Setting("always-on", always_on=True), flow=flow, **codec_options), frames, codec)
    for index, (a, b) in enumerate(zip(dense, forced)):
        torch.testing.assert_close(a, b, atol=0, rtol=0, msg=f"Forced all-on mismatch at frame {index}")
