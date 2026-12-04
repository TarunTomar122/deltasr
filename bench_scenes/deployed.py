"""The repo's fused_graphs v4 engine, timed and scored on the same FP16 path."""
from contextlib import contextmanager
import hashlib

import numpy as np
import torch

from scripts import bench_spk_packed as packed
from lv import charge
from lv.flow import flow_half
from lv.motion import block_motion

from .baselines import check_causal, codec_to, stream
from .score import ClipScore, paper_protocol
from .v4 import CodecPolicy, Refresh, V4, Setting, codec_flow, comparison_ledger, count_v4, price_cold


def display(output):
    return (output[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


class Deployed:
    def __init__(self, student, spy, tau, device, setting=None, *, flow="spynet", dense_cold=False,
                 codec_i="cold", codec_i_cold_every=0):
        self.student = student
        self.spy = spy
        self.tau = tau
        self.device = device
        self.requires_codec = self.codec_timing = flow == "codec"
        self.conditioned = self.requires_codec and student.codec_adapter
        self.dense_cold = dense_cold or self.requires_codec
        self.codec_policy = CodecPolicy(self.conditioned, codec_i, codec_i_cold_every) if self.requires_codec else None
        self.reset_codec_history = codec_i == "cold"
        self.refresh = Refresh(setting) if setting is not None and setting.refresh_enabled else None
        self.layout = None
        self.runner = None

    @torch.no_grad()
    def prepare(self, frames):
        one, two = frames[0:1], frames[1:2]
        sample_codec = None
        if self.requires_codec:
            mv = torch.zeros_like(one[0, :2], dtype=torch.int16)
            flow = codec_flow(mv[None])
            sample_codec = [(True, mv), (False, mv)]
            if self.conditioned:
                maps = torch.zeros_like(mv, dtype=torch.uint8)
                sample_codec = [(is_i, mv, maps) for is_i, mv in sample_codec]
        else:
            flow = flow_half(self.spy, two, one)
        _, conv = packed.layer_table(self.student, one, two, flow)
        self.layout, self.total = packed.make_layout(self.student, conv, *one.shape[-2:])
        self.layer_names = {layer.nid: f"student.{name}" for name, layer in self.student.named_modules()
                            if hasattr(layer, "nid")}
        self.structure = count_v4(V4(self.student, self.spy, Setting("deploy-ledger"),
                                     flow="codec" if self.requires_codec else "spynet"), frames[:2], sample_codec)
        if not self.requires_codec:
            self.flow = torch.compile(flow_half, dynamic=False)
        self.motion = torch.compile(block_motion, dynamic=False)

    @contextmanager
    def mode(self, *, count):
        torch._dynamo.reset()
        try:
            with packed.buffered(self.student, self.layout, impl="op", count=count, half=True, use_triton=True):
                self.runner = packed.BufRunner(self.student, self.tau, self.layout, self.total,
                                                compile_=True, graphs=True,
                                                reset_codec_history=self.reset_codec_history)
                with torch.autocast("cuda", dtype=torch.float16):
                    yield self
        finally:
            self.runner = None
            charge.CX.on = False
            charge.CX.states_in = charge.CX.states_out = charge.CX.mask = None

    def step(self, x, state=None, codec=None):
        if self.codec_policy is not None:
            return self.codec_policy.step(self._step_with_refresh, x, state, codec)
        return self._step_with_refresh(x, state)

    def _step_with_refresh(self, x, state, *, mv=None, priors=None):
        if self.refresh is None:
            return self._step(x, state, mv=mv, priors=priors)
        prev = None if state is None else state[0]
        refresh_state = self.refresh.step(x, prev, None if state is None else state[2])
        recurrent = None if state is None or self.refresh.cold else state[:2]
        sr, state = self._step(x, recurrent, self.refresh.tiles, mv, priors)
        return sr, (*state, refresh_state)

    def _step(self, x, state, refresh_tiles=None, mv=None, priors=None):
        if state is None:
            prev = recurrent = motion = flow = None
        else:
            prev, recurrent = state
            motion = self.motion(x, prev)[0]
            flow = self.flow(self.spy, x, prev) if mv is None else codec_flow(mv)
        sr, recurrent, _ = self.runner.spk(x, prev, motion, flow, recurrent, refresh_tiles=refresh_tiles, codec=priors)
        return sr, (x, recurrent)

    def counts(self, t):
        cold = (t == 0 or (self.codec_policy is not None and self.codec_policy.reset)
                or (self.refresh is not None and self.refresh.cold))
        row = self.structure[int(not cold)].copy()
        observed = self.runner.cnt.tolist()
        actual = {}
        for nid, value in enumerate(observed):
            name = self.layer_names[nid]
            layer = row["student_layers"].get(name)
            if layer is not None:
                actual[name] = dict(layer, sends=value, event_macs=value * layer["fanout"])
        row["student_layers"] = actual
        row["event_conv_macs"] = row["fixed_conv_macs"] + sum(n["event_macs"] for n in actual.values())
        row["event_macs"] = row["event_conv_macs"] + row["interpolation_macs"]
        h, w = self.layout[0]["Hf"], self.layout[0]["Wf"]
        if not cold:
            row["block_match_absdiffs"] = 289 * h * w
            row["integer_routed_values"] = self.total + (3 + 3*16 + self.student.c_r) * h * w
        if self.refresh is not None:
            self.refresh.ledger(row)
        if self.requires_codec:
            self.codec_policy.ledger(row, (h, w))
        if self.dense_cold:
            comparison_ledger(row, (h, w), True)
            price_cold(row)
        return row


@torch.no_grad()
def measure_deployed(student, spy, args, pairs, setting=None, codec=None):
    """Warm both graph directions, then require uint8 parity with the exact counting replay."""
    from .run import host_clip, refresh_metrics, time_clip

    def load(data):
        return host_clip(data).to(args.device).float().div_(255)

    if not packed.HAVE_TRITON or not packed.triton_selftest(args.device)["bit_identical"]:
        raise RuntimeError("Deployed comparison requires the repo's Triton kernel to pass its parity self-test")
    bench = Deployed(student, spy, args.tau, args.device, setting,
                     flow="codec" if codec is not None else "spynet", dense_cold=getattr(args, "dense_cold", False),
                     codec_i=getattr(args, "codec_i", "cold"), codec_i_cold_every=getattr(args, "codec_i_cold_every", 0))
    bench.codec_timing = bench.dense_cold
    codec = codec if codec is not None else [None] * len(pairs)

    bench.prepare(load(pairs[0][1][:2]))
    scores = []
    transitions = bench.refresh is not None or bool(getattr(args, "refresh", 0) or getattr(args, "refresh_period", 0))
    with bench.mode(count=False):
        check_causal(bench, load(pairs[0][1][:5]), codec=codec_to(codec[0][:5], args.device) if codec[0] is not None else None)
        for (info, lr, hr, diagnostic), priors in zip(pairs, codec, strict=True):
            host = host_clip(lr)
            resident = host.to(args.device).float().div_(255)
            gpu_priors = codec_to(priors, args.device)
            scorer = ClipScore(diagnostic is not None, transitions=transitions,
                               paper=paper_protocol(getattr(args, "scene", None)))
            digest = hashlib.sha256()
            for output, target in zip(stream(bench, resident, gpu_priors), hr, strict=True):
                sr = display(output)
                digest.update(np.ascontiguousarray(sr))
                scorer.add(sr, target)
            if diagnostic is not None and scorer.example is not None:
                diagnostic.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(diagnostic, **scorer.example)
            result = dict(info, **scorer.result(), quality_by_frame=scorer.quality,
                          prediction_sha256=digest.hexdigest())
            if scorer.transitions is not None:
                result["transitions_by_frame"] = scorer.transitions
            if args.repeats:
                result["resident_ms"] = time_clip(bench, host, resident, args.repeats, codec=gpu_priors)
                result["transfer_ms"] = time_clip(bench, host, resident, args.repeats, transfer=True, codec=priors)
            scores.append(result)
    with bench.mode(count=True):
        for (_, lr, _, _), result, priors in zip(pairs, scores, codec, strict=True):
            resident = load(lr)
            gpu_priors = codec_to(priors, args.device)
            # The two buffer directions and graph recordings are warmed before replay.
            for _ in range(2):
                for output in stream(bench, resident[:5], gpu_priors[:5] if gpu_priors is not None else None):
                    pass
            digest = hashlib.sha256()
            ledger = []
            for t, output in enumerate(stream(bench, resident, gpu_priors)):
                digest.update(np.ascontiguousarray(display(output)))
                ledger.append(bench.counts(t))
            if digest.hexdigest() != result["prediction_sha256"]:
                raise ValueError(f'{result["clip"]}: deployed output differs when event counting is enabled')
            result["macs_by_frame"] = ledger
            if bench.requires_codec:
                result["codec_i_resets"] = sum(row["codec_i_reset"] for row in ledger)
            if bench.refresh is not None:
                result.update(refresh_metrics(result["transitions_by_frame"], ledger))
            for key in ("dense_macs", "event_macs", "dense_conv_macs", "event_conv_macs", "interpolation_macs"):
                result[key] = float(np.mean([step[key] for step in ledger]))
    return scores
