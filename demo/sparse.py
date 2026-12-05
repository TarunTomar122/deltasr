"""Tile-sparse DeltaSR: the spiking inference step (bench_scenes.v4.V4 with charge neurons, tile reuse and still
refresh) rebuilt on Metal kernels that touch only the active 4x4 tiles.

Why this is the model's own computation: every convolution reads the codes its charge neurons hold. A neuron on a
skipped tile sends nothing, so its receivers keep the old code, and the outputs of a skipped tile are discarded (the
frame takes the slid previous output and features there). So each layer only has to update its neurons and compute its
convolution on the active pixels; the 1-pixel convolution border reads held codes from the full state. The dense
reference computes every pixel and masks afterwards; the results agree up to float summation order (the convolutions
here sum integer codes x integer weights exactly in fp32, then scale once).

The light glue (flow warps, learned-offset reads, bank reads, bicubic base) still runs as dense torch ops."""

import torch
import torch.nn.functional as F

from bench_scenes.v4 import Refresh
from lv.flow import flow_warp
from lv.gate import model_tile_tau, tile_mask, up_mask
from lv.model import _inb, group_warp
from lv.motion import warp_int
from lv.quant import AMAX

import kernels
from kernels import Conv, Motion, Neuron, Slide, Warp, pad8

H, W = 180, 320
TH, TW = H // 4, W // 4
BH, BW = -(-H // 8), W // 8


def eff_step(aq, numel):
    """ActQ.forward's effective step for an input of `numel` elements per sample (same fp32 ops as lv.quant._lsq)."""
    s = aq.step.detach().abs() + 1e-6
    g = 1.0 / (numel * AMAX) ** 0.5
    return s * g + (s - s * g)


class Layer:
    """A charge-neuron layer (lv.model.QIn): its neuron state, its thresholds and quantiser steps, and convolution
    kernels linked to the neurons that consume its output."""

    def __init__(self, qin, scale, sources=(), device="mps"):
        self.qin, self.device = qin, device
        conv = qin.conv
        self.cin = conv.in_channels
        self.cp = pad8(self.cin)
        h, w = H * scale, W * scale
        self.h, self.w, self.scale = h, w, scale
        self.state = torch.zeros(h, w, self.cp, device=device, dtype=torch.float16)
        theta = torch.full((self.cp,), 1e9, device=device)
        theta[:self.cin] = qin.theta.detach().clamp(1, 32)
        self.theta = theta.contiguous()
        assert qin.aq.g_ch is None
        self.s = qin.aq.step.detach().abs() + 1e-6
        self.s_eff = eff_step(qin.aq, self.cin * h * w)
        zero = torch.zeros((), device=device)
        self.params = torch.stack([zero, self.s_eff.reshape(()), self.s.reshape(())]).float().contiguous()
        self.count = torch.zeros(1, device=device, dtype=torch.int32)
        self.sources = []
        for nc, sc0, dc0, pre in sources:   # standalone inputs; pre: None or (ActQ, numel) applied first
            s_pre = eff_step(*pre) if pre is not None else zero
            params = torch.stack([s_pre.reshape(()), self.s_eff.reshape(()), self.s.reshape(())]).float().contiguous()
            self.sources.append((Neuron(nc, self.cp, sc0, dc0, h, w, scale), params))
        self.convs = {}
        self.slide = Slide(self.cp, h, w, scale, BW)
        self.fanout = conv.out_channels * conv.kernel_size[0] * conv.kernel_size[1]

    def target(self, dc0=0):
        return (self.state, self.theta, self.params, self.count, self.cp, dc0)

    def link(self, key="main", act=False, res=False, shuf=1, outf=True, nxt=()):
        c = Conv(self.qin.conv, self.h, self.w, self.scale, act=act, res=res, shuf=shuf, outf=outf,
                 nxt=[layer.target(dc0) for layer, dc0 in nxt], device=self.device)
        c.set_step(self.s)
        self.convs[key] = c
        return self

    def reset(self):
        self.state.zero_()

    def update(self, srcs, tiles, n):
        for (kernel, params), src in zip(self.sources, srcs):
            if src is not None:
                kernel(src, self.state, self.theta, tiles, n, self.count, params)

    def conv(self, tiles, n, out=None, res=None, key="main"):
        self.convs[key](self.state, out, tiles, n, res)


class SparseV4:
    """Stateful tile-sparse stream with the same transitions as V4(student, spy, Setting(reuse, sends,
    still_refresh=16, refresh_frac=0.5))."""

    def __init__(self, student, spy, setting, device="mps"):
        self.student, self.setting, self.device = student, setting, device
        self._spy = spy
        s = student
        assert s.K == 4 and s.ages == (2, 4) and not s.far and s.c_w == s.c_r == 80
        z = lambda c, sc=1: torch.zeros(1, c, H * sc, W * sc, device=device)
        self.buf = dict(f0=z(48), f1=z(48), o12=z(12), b2=z(32), b4=z(32), ra=z(80), rb=z(80), g0=z(80), g_r=z(80),
                        g_o=z(48), ss=z(160))
        self.sparse_glue = True   # bilinear reads at the active pixels only (False: dense torch reads, for A/B)
        self.motion = Motion(H, W, device)
        self.warp_g0 = Warp(0, 80)
        self.warp_gr = Warp(1, 80)
        self.warp_go = Warp(2, 48)
        self.warp_bank = [Warp(0, 80, oc0=80 * i, vmask=True) for i in range(2)]
        n_lr = H * W
        up1q = (s.up1.aq, 80 * n_lr)
        outq = (s.out_q, 48 * n_lr)
        L = lambda *a, **k: Layer(*a, device=device, **k)
        self.stem = L(s.stem, 1, [(3, 0, 0, None)])
        self.feat = [(L(blk.c1, 1), L(blk.c2, 1)) for blk in s.feat]
        self.oh1 = L(s.oh1, 1, [(80, 0, 48, up1q)])
        self.oh2 = L(s.oh2, 1)
        self.old = [L(m, 1, [(80, 80 * i, 0, None)]) for i, m in enumerate(s.old)]
        self.rec_in = L(s.rec_in, 1, [(80, 0, 48, up1q), (48, 0, 128, outq), (32, 0, 176, None), (32, 0, 208, None)])
        self.rec = [(L(blk.c1, 1), L(blk.c2, 1)) for blk in s.rec]
        self.up1 = L(s.up1, 1)
        self.up2 = L(s.up2, 2)
        self.last = L(s.last, 4)
        # wiring: each convolution's epilogue feeds the neurons of the layers that read its output
        self.stem.link(act=True, nxt=[(self.feat[0][0], 0)])
        for i, (c1, c2) in enumerate(self.feat):
            c1.link(act=True, outf=False, nxt=[(c2, 0)])
            if i + 1 < len(self.feat):
                c2.link(res=True, nxt=[(self.feat[i + 1][0], 0)])
            else:   # f feeds oh1 and rec_in on warm frames, rec_in only on cold frames (oh1 does not run)
                c2.link("warm", res=True, nxt=[(self.oh1, 0), (self.rec_in, 0)])
                c2.link("cold", res=True, nxt=[(self.rec_in, 0)])
        self.oh1.link(act=True, outf=False, nxt=[(self.oh2, 0)])
        self.oh2.link()
        for m in self.old:
            m.link()
        self.rec_in.link(nxt=[(self.rec[0][0], 0)])
        for i, (c1, c2) in enumerate(self.rec):
            c1.link(act=True, outf=False, nxt=[(c2, 0)])
            c2.link(res=True, nxt=[(self.rec[i + 1][0] if i + 1 < len(self.rec) else self.up1, 0)])
        self.up1.link(act=True, shuf=2, outf=False, nxt=[(self.up2, 0)])
        self.up2.link(act=True, shuf=2, outf=False, nxt=[(self.last, 0)])
        self.last.link(res=True)
        # order of the charge layers, as the ledger counts them
        self.layers = [self.stem, *[l for pair in self.feat for l in pair], self.oh1, self.oh2, *self.old, self.rec_in,
                       *[l for pair in self.rec for l in pair], self.up1, self.up2, self.last]
        self.fanouts = [l.fanout for l in self.layers]
        self.all_tiles = torch.arange(TH * TW, device=device, dtype=torch.int32)
        self.slide_tmp = torch.empty(BH * BW * 32 * 32 * 16, device=device, dtype=torch.float16)
        self.refresh = Refresh(setting)
        self.tile_activity = None
        self.marks = None   # dict to collect per-segment times (synced), or None
        kernels.build()
        self.reset()

    # ----- state -----
    def reset(self):
        self.st = None
        for layer in self.layers:
            layer.reset()

    @property
    def tau(self):
        return self.setting.tau

    # ----- one frame -----
    @torch.inference_mode()
    def step(self, x, flow=None, motion=None):
        """x: [1,3,H,W] in [0,1] on the device. flow / motion: optional precomputed SPyNet flow (current -> previous)
        and block motion (vec, sads) against the previous frame. Returns (sr [1,3,4H,4W] clamped, info)."""
        st = self.st
        refresh_state = None
        if st is not None:
            refresh_state = self.refresh.step(x, st["prev"], (st["quiet"], st["had_refresh"]))
            cold = self.refresh.cold
        else:
            self.refresh.step(x, None, None)
            cold = True
        for layer in self.layers:
            layer.count.zero_()
        if cold:
            out, info = self._cold(x)
        else:
            out, info = self._warm(x, flow, motion)
        quiet, had = refresh_state if refresh_state is not None else (0, False)
        self.st.update(quiet=quiet, had_refresh=had)
        info.update(cold=cold, refreshed=bool(self.refresh.refreshed))
        return out, info

    def _trunk_blocks(self, tiles, n, rfeat_out):
        """rec_in convolution, 12 residual blocks and the upsampler on the active tiles (rec_in's neurons already
        updated). rfeat_out receives r on the active pixels (pre-filled with the reused features elsewhere)."""
        b = self.buf
        self.rec_in.conv(tiles, n, out=b["ra"])
        cur, other = b["ra"], b["rb"]
        for i, (c1, c2) in enumerate(self.rec):
            c1.conv(tiles, n)
            dst = rfeat_out if i == len(self.rec) - 1 else other
            c2.conv(tiles, n, out=dst, res=cur)
            cur, other = dst, cur
        self.up1.conv(tiles, n)
        self.up2.conv(tiles, n)

    def _features(self, x, tiles, n, key):
        b = self.buf
        self.stem.update([x], tiles, n)
        self.stem.conv(tiles, n, out=b["f0"])
        cur, other = b["f0"], b["f1"]
        for i, (c1, c2) in enumerate(self.feat):
            c1.conv(tiles, n)
            c2.conv(tiles, n, out=other, res=cur, key="main" if i + 1 < len(self.feat) else key)
            cur, other = other, cur
        return cur

    def _cold(self, x):
        """Clip start or still refresh: every tile active, neurons and history cleared (V4's state-None path)."""
        s = self.student
        for layer in self.layers:
            layer.reset()
        tiles, n = self.all_tiles, TH * TW
        self._features(x, tiles, n, "cold")   # rec_in's other inputs are zero on a cold frame: nothing to send
        rfeat = torch.zeros(1, 80, H, W, device=self.device)
        self._trunk_blocks(tiles, n, rfeat)
        out = F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False).contiguous()
        self.last.conv(tiles, n, out=out, res=out)
        out.clamp_(0, 1)
        zeros = lambda c: torch.zeros(1, c, H, W, device=self.device)
        self.st = dict(prev=x, ref=x, out=out, rfeat=rfeat, bank=[zeros(80) for _ in range(3)],
                       fls=[zeros(2) for _ in range(3)], hist=torch.ones(1, device=self.device))
        self.tile_activity = None
        return out, dict(tiles=n, mask=None)

    def _warm(self, x, flow, motion):
        self._mark("start")
        s, st, b = self.student, self.st, self.buf
        prev, ref = st["prev"], st["ref"]
        if flow is None:
            from lv.flow import flow_half
            flow = flow_half(self._spy, x, prev)
        if motion is None:
            motion = self.motion(x.contiguous(), prev.contiguous())
        vec = motion[0]
        moved = None
        vec_cpu = vec.cpu() if vec.device.type != "cpu" else vec
        nz = torch.nonzero(vec_cpu[0].abs().sum(0).flatten()).flatten()
        if len(nz):
            v = vec_cpu[0].flatten(1)[:, nz].t()
            moved = torch.cat([nz[:, None], v], 1).int().to(self.device).contiguous()
        vec = vec.to(self.device)
        ref_w = warp_int(ref, vec) if moved is not None else ref
        mask = tile_mask(x, ref_w, model_tile_tau(s, self.setting.tau))
        tiles = torch.nonzero(mask.flatten()).flatten().int().contiguous()
        n = int(tiles.numel())
        self.tile_activity = mask
        self._mark("mask+tiles")
        if moved is not None:   # held neuron codes slide with the picture (charge.slide_states)
            for layer in self.layers:
                layer.slide(layer.state, self.slide_tmp, moved, len(nz))
        self._mark("slide")
        # --- glue (dense torch), as LiveVSR4.step ---
        prev_r, prev_out = st["rfeat"], st["out"]
        chg = up_mask(tile_mask(x, prev, 0.0, 4, 0), 4, H, W).to(flow.dtype)
        flm = flow * chg
        flm = flm.contiguous()
        if self.sparse_glue:
            g0 = b["g0"]
            self.warp_g0(prev_r, flm, flm, g0, tiles, n)
        else:
            g0 = flow_warp(prev_r, flm).contiguous()
        self._mark("glue: chg, g0")
        self._features(x, tiles, n, "warm")
        self._mark("features")
        self.oh1.update([g0], tiles, n)
        self.oh1.conv(tiles, n)
        self.oh2.conv(tiles, n, out=b["o12"])
        self._mark("offset head")
        o = b["o12"]
        n2 = 2 * s.G_OFF
        off = s.max_off * torch.tanh(o[:, :n2] / s.max_off) * chg
        conf = 1 + (2 * torch.sigmoid(o[:, n2:]) - 1) * chg
        if self.sparse_glue:
            self.warp_gr(prev_r, flm, torch.cat([off, conf], 1).contiguous(), b["g_r"], tiles, n)
            self.warp_go(prev_out, flm, flm, b["g_o"], tiles, n)
        else:
            b["g_r"].copy_(group_warp(prev_r, flm, off, conf, s.G_OFF))
            fl4 = F.interpolate(flm, scale_factor=4, mode="nearest") * 4
            b["g_o"].copy_(F.pixel_unshuffle(flow_warp(prev_out, fl4), 4))
        bank, fls, hist = st["bank"], st["fls"], st["hist"]
        gk, ok = flm, _inb(flm)
        comp = {}
        for k in range(2, s.K + 1):
            gk = gk + flow_warp(fls[k - 2], gk)
            ok = ok * _inb(gk)
            if k in s.ages:
                comp[k] = (gk, ok * (hist >= k).to(ok.dtype).view(1, 1, 1, 1))
        gs = torch.cat([comp[k][0] for k in s.ages])
        vs = torch.cat([comp[k][1] for k in s.ages]).to(prev_r.dtype)
        if self.sparse_glue:
            ss = b["ss"]
            for i, k in enumerate(s.ages):
                self.warp_bank[i](bank[k - 2], gs[i:i + 1].contiguous(), vs[i:i + 1].contiguous(), ss, tiles, n)
        else:
            ss = (flow_warp(torch.cat([bank[k - 2] for k in s.ages]), gs) * vs).reshape(1, 160, H, W).contiguous()
        for i, (layer, key) in enumerate(zip(self.old, ("b2", "b4"))):
            layer.update([ss], tiles, n)
            layer.conv(tiles, n, out=b[key])
            b[key].mul_(vs[i:i + 1])
        self._mark("glue: reads, bank, old")
        # --- trunk and output ---
        new_r = bank[2]   # the oldest bank entry is dropped this frame; reuse its buffer for r_t
        new_r.copy_(warp_int(prev_r, vec) if moved is not None else prev_r)
        self.rec_in.update([b["g_r"], b["g_o"], b["b2"], b["b4"]], tiles, n)
        self._mark("rec_in neurons, r copy")
        self._trunk_blocks(tiles, n, new_r)
        self._mark("trunk + upsampler")
        out = st["out"]
        if moved is not None:
            out = warp_int(out, vec, scale=4).contiguous()
        base = F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False)
        self.last.conv(tiles, n, out=out, res=base.contiguous())
        out.clamp_(0, 1)
        lo = up_mask(mask, 4, H, W)
        self.st = dict(prev=x, ref=torch.where(lo, x, ref_w), out=out, rfeat=new_r, bank=[prev_r, bank[0], bank[1]],
                       fls=[flm, fls[0], fls[1]], hist=(hist + 1).clamp(max=float(s.K)))
        self._mark("head + output")
        return out, dict(tiles=n, mask=mask)

    def _mark(self, label):
        if self.marks is None:
            return
        import time
        torch.mps.synchronize()
        now = time.perf_counter()
        if "_t" in self.marks:
            self.marks[label] = self.marks.get(label, 0.0) + now - self.marks["_t"]
        self.marks["_t"] = now

    def event_macs(self, calib, info):
        if info["cold"]:
            return calib["cold"]
        counts = torch.cat([layer.count for layer in self.layers]).tolist()
        return calib["fixed"] + sum(c * f for c, f in zip(counts, self.fanouts))
