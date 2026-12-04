"""LiveVSR v1: a forward-only (live) 4x upscaler with a settling integer memory.

Per frame t:
  f      = features(lr_t)                                  conv stem + residual blocks
  mw     = memory warped by whole-pixel block motion (t vs t-1)
  target = memnet([f, mw])                                 what the memory should become
  mem    = mw + step * round((target - mw) / step / 2)     halfway, in integer codes -> exact lock on still input
  rec    = recnet([mem, f])
  sr_t   = upsampler(rec) + bicubic(lr_t)
Every conv input is a signed 10-bit code (ActQ) and every weight int8 (QConv2d) from the first step.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .quant import QConv2d, ActQ, round_ste, AMAX
from .motion import warp_int
from . import charge as ch
from .gate import model_tile_tau, tile_mask, up_mask
from .reads import Reader, N_PLANES
from .flow import flow_warp


_MATCH = {'fn': None}   # screen_carry.match_refine, resolved when a far-read model is built (not inside a traced step)


def _screen_carry():
    """scripts/screen_carry.py (the screened aligner match_refine of far reads), imported once as 'screen_carry'."""
    import sys, os, importlib.util
    if 'screen_carry' not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'screen_carry.py')
        spec = importlib.util.spec_from_file_location('screen_carry', path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules['screen_carry'] = mod
        spec.loader.exec_module(mod)
    return sys.modules['screen_carry']


def conv(i, o, k=3):
    return QConv2d(i, o, k, padding=k // 2)


def detach_state(st):
    """A recurrent state dict with every tensor (also inside lists: v4 bank / stored flows) detached."""
    d = lambda v: v.detach() if torch.is_tensor(v) else ([d(u) for u in v] if isinstance(v, (list, tuple)) else v)
    return {k: d(v) for k, v in st.items()}


class QIn(nn.Module):
    """Quantised conv input (the neuron layer feeding a conv)."""

    def __init__(self, c):
        super().__init__()
        self.aq = ActQ()
        self.conv = c
        self.theta = nn.Parameter(torch.full((c.in_channels,), 2.0))   # charge threshold per input channel (codes)

    def forward(self, x):
        q = self.aq(x)
        if ch.CX.on:
            w = self.conv.weight
            # step detached : the quantiser step learns only through q (LSQ, gradient-scaled); a live step
            # here let the work penalty coarsen activations instead of training theta (ActQ.step x12.6 in 2.3k updates)
            q = ch.neuron(q, (self.aq.step.abs() + 1e-6).detach(), self.theta, w.shape[0] * w.shape[2] * w.shape[3], self.nid)
        # one memory layout for every conv input: otherwise dense (strided views) and spiking (fresh state tensors)
        # pick different conv algorithms, whose float rounding differs (~4e-7) and flips codes downstream
        return self.conv(q.contiguous())


def charge_input_steps(model):
    """Parameter names of the quantiser steps that feed a charge neuron: the aq.step of every QIn . Other ActQs (v4 out_q, v1-v3 mem_q) are re-quantised by a QIn and not included."""
    return [n + '.aq.step' for n, m in model.named_modules() if isinstance(m, QIn)]


class RB(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = QIn(conv(c, c))
        self.c2 = QIn(conv(c, c))

    def forward(self, x):
        return x + self.c2(F.leaky_relu(self.c1(x), 0.1))


def _force_setup(model, force):
    """forward_spiking(force=[B] bool), r24 --rep_tiles_on: per-sample forced-on tile mask and work weights."""
    model.rep_work = model.rep_active = None
    if force is None:
        return None
    f = force.bool().view(-1, 1, 1, 1)
    return dict(f=f, w=(~f).float(), share=float(f.float().mean()), hard_x=0.0, act=[])


def _force_frame(fz, m):
    fz['hard_x'] = fz['hard_x'] + ch.CX.cost_hard_x
    if fz['share'] > 0:
        fz['act'].append(float(m[fz['f'].view(-1)].float().mean()))


def _force_done(model, fz, dense):
    if fz is not None and fz['share'] > 0:   # the forced samples' own hard work fraction and active share (frames >= 1)
        model.rep_work = float(fz['hard_x']) / max(dense * fz['share'], 1.0)
        model.rep_active = sum(fz['act']) / max(len(fz['act']), 1)


class LiveVSR(nn.Module):
    def __init__(self, c=64, n_feat=2, n_mem=8, n_rec=5, up=(32, 16)):
        super().__init__()
        self.c = c
        self.stem = QIn(conv(3, c))
        self.feat = nn.Sequential(*[RB(c) for _ in range(n_feat)])
        self.mem_in = QIn(conv(2 * c, c))
        self.mem = nn.Sequential(*[RB(c) for _ in range(n_mem)])
        self.mem_q = ActQ(0.05)                 # the memory's own integer grid
        self.rec_in = QIn(conv(2 * c, c))
        self.rec = nn.Sequential(*[RB(c) for _ in range(n_rec)])
        self.up1 = QIn(conv(c, 4 * up[0]))
        self.up2 = QIn(conv(up[0], 4 * up[1]))
        self.last = QIn(conv(up[1], 3))

    def number_neurons(self):
        qs = [m for m in self.modules() if isinstance(m, QIn)]
        for i, m in enumerate(qs):
            m.nid = i
        ch.N_LAYERS['n'] = len(qs)

    def set_quant(self, on):
        for m in self.modules():
            if isinstance(m, (QConv2d, ActQ)):
                m.q = on

    def init_state(self, lr0):
        B, _, H, W = lr0.shape
        return dict(mem=None, t=0)

    def step(self, lr, state, mv=None, aux=None, flow=None):
        """lr: [B,3,H,W] in [0,1]; mv: [B,2,hb,wb] block motion vs previous frame (None = zero).
        Returns sr [B,3,4H,4W], new state, info dict."""
        f = F.leaky_relu(self.stem(lr), 0.1)
        f = self.feat(f)
        if state['mem'] is None:
            mw = torch.zeros_like(f)
        else:
            mw = state['mem'] if mv is None else warp_int(state['mem'], mv)
        target = self.mem(self.mem_in(torch.cat([f, mw], 1)))
        target = self.mem_q(target)
        if state['mem'] is None:
            mem = target
        else:
            s = self.mem_q.step.abs() + 1e-6
            d = (target - mw) / s                           # integer number of codes (both on the grid)
            mem = (mw + round_ste(d / 2) * s)
            mem = torch.clamp(mem, -AMAX * s, AMAX * s)
        r = self.rec(self.rec_in(torch.cat([mem, f], 1)))
        x = F.leaky_relu(F.pixel_shuffle(self.up1(r), 2), 0.1)
        x = F.leaky_relu(F.pixel_shuffle(self.up2(x), 2), 0.1)
        sr = self.last(x) + F.interpolate(lr, scale_factor=4, mode='bicubic', align_corners=False)
        info = dict(mem=mem, mem_prev=mw if state['mem'] is not None else None)
        return sr, dict(mem=mem, t=state['t'] + 1, prev=lr), info

    ckpt = True   # recompute each frame in the backward pass (memory ~ one frame instead of T)
    recompute = True   # r41 (train.py --ckpt 0 sets False): the per-frame training call that ckpt routes through
    #   gradient checkpointing runs directly instead (the same function, compiled or not, same inputs: identical outputs
    #   and gradients; activations of every frame are kept, no backward recompute). ckpt False stays the eager path.

    def _ck(self, fn, *args, **kw):
        """The checkpointed per-frame call of the training forwards (recompute False: called directly)."""
        if self.recompute:
            return checkpoint(fn, *args, use_reentrant=False, **kw)
        return fn(*args, **kw)

    def compile_step(self):
        """Fuse the per-frame step (convs + integer rounding) with torch.compile for training."""
        self._step_c = torch.compile(self._step_t, dynamic=False)
        ch.use_compiled(True)   # spiking phase: fused elementwise neuron maths (bookkeeping stays eager)

    def _step_t(self, lr, mem, mv, prev=None, aux=None, rfeat=None, flow=None, out=None):
        sr, st, info = self.step(lr, dict(mem=mem, t=1, prev=prev, rfeat=rfeat, out=out), mv, aux, flow)
        return sr, info['mem'], info['mem_prev'], st.get('rfeat')

    def _step_spk(self, lr, mem, mv, mask, prev, aux, flow, rfeat, out, *states, cost_w=None):
        on = ch.CX.on
        ch.CX.on = True              # also during the backward-pass recompute
        try:
            ch.reset_frame(list(states) if states else None, mask, lr.shape[-2:], cost_w)
            sr, st, info = self.step(lr, dict(mem=mem, t=1, prev=prev, rfeat=rfeat, out=out), mv, aux, flow)
            cs = ch.CX.cost_soft if ch.CX.cost_soft is not None else lr.sum() * 0
            return (sr, info['mem'], info['mem_prev'], cs, st.get('rfeat'), *ch.CX.states_out)
        finally:
            ch.CX.on = on

    def forward_spiking(self, lrs, mvs, tau=2.0, flows=None, force=None):
        """Training/eval with tile skipping + charge neurons. flows: [B,T,2,H,W] current-to-previous (wide/flowfuse
        models need them). Carried across frames: memory, neuron states, the reconstruction features and the displayed
        (composited, clamped) output: new values on active tiles, the previous ones slid by the block motion on skipped
        tiles. Returns srs, dm, soft work fraction (frames >= 1, with gradient to thresholds), hard work fraction
        (frames >= 1), active-tile share (frames >= 1).
        force: None (default, unchanged) or [B] bool (r24 --rep_tiles_on, training only): those samples run with every
        tile active on every frame, and their sends are left out of the returned work fractions (both still divide by
        the whole batch's dense work) and of the active share (gate mask before forcing); self.rep_work = their own
        hard work fraction (frames >= 1), self.rep_active = their active share (1.0)."""
        B, T = lrs.shape[:2]
        H, W = lrs.shape[-2:]
        ch.CX.on = True
        self.number_neurons()
        outs, dm, soft, hard, dense, act = [], [], [], 0.0, 0.0, []
        fz = _force_setup(self, force)
        try:
            ch.reset_frame(None, None, (H, W))
            reader = Reader() if getattr(self, 'reads', False) else None
            aux0 = reader.step(lrs[:, 0]) if reader is not None else None
            sr, st, info = self.step(lrs[:, 0], self.init_state(lrs[:, 0]), None, aux0)
            states = ch.CX.states_out
            ref, out, mem, rf = lrs[:, 0], sr.clamp(0, 1), info['mem'], st.get('rfeat')
            outs.append(sr)
            for t in range(1, T):
                v = mvs[:, t]
                fl = None if flows is None else flows[:, t]
                with torch.no_grad():
                    ref_w = warp_int(ref, v)
                    m = tile_mask(lrs[:, t], ref_w, tau)
                    m_gate = m
                    if fz is not None:
                        m = m | fz['f']
                states = ch.slide_states(states, v, (H, W))
                aux = reader.step(lrs[:, t], lrs[:, t - 1]) if reader is not None else None
                args = (lrs[:, t], mem, v, m, lrs[:, t - 1], aux, fl, rf, out, *states)
                kw = {} if fz is None else dict(cost_w=fz['w'])
                if self.training and self.ckpt and torch.is_grad_enabled():
                    res = self._ck(self._step_spk, *args, **kw)
                else:
                    res = self._step_spk(*args, **kw)
                sr_d, mem_new, mw, cs, rf_new = res[:5]
                states = list(res[5:])
                hard = hard + ch.CX.cost_hard; dense += ch.CX.dense
                if fz is not None:
                    _force_frame(fz, m)
                out_w = warp_int(out, v, scale=4)
                sr = torch.where(up_mask(m, 16, 4 * H, 4 * W), sr_d, out_w)
                mlo = up_mask(m, 4, H, W)
                mem = torch.where(mlo, mem_new, mw)
                if rf_new is not None:
                    rf = torch.where(mlo, rf_new, warp_int(rf, v)) if rf is not None else rf_new
                ref = torch.where(mlo, lrs[:, t], ref_w)
                out = sr.clamp(0, 1)
                outs.append(sr)
                s_ = self.mem_q.step.abs() + 1e-6
                dm.append(((mem - mw).abs() / s_).flatten(1).mean(1))
                soft.append(cs / max(ch.CX.dense, 1.0))
                act.append(float(m_gate.float().mean()))
        finally:
            ch.CX.on = False
        _force_done(self, fz, dense)
        return torch.stack(outs, 1), dm, torch.stack(soft).mean(), float(hard) / max(dense, 1.0), sum(act) / max(len(act), 1)

    def forward(self, lrs, mvs=None, flows=None, state=None, return_state=False):
        """lrs: [B,T,3,H,W]; mvs: [B,T,2,hb,wb] (mvs[:,0] unused). Returns srs [B,T,3,4H,4W] and per-frame mean |memory
        change| in codes (list, frame 1..T-1, each [B]).
        state (carried-state training, train.py --burn_in): a detached state from burn(); frame 0 then continues it
        like any later frame (mvs[:,0] / flows[:,0] = motion vs the state's last frame, prev = state['prev']) and dm
        gets T entries. state=None is the original path, unchanged. return_state=True also returns the final state."""
        carry = state is not None
        if carry:
            assert not getattr(self, 'reads', False), 'carried state does not cover the LR-read path (reads=1)'
        st = dict(state) if carry else self.init_state(lrs[:, 0])
        outs, dm = [], []
        reader = Reader() if getattr(self, 'reads', False) else None
        for t in range(lrs.shape[1]):
            first = t == 0 and not carry          # (original: t == 0)
            prev_t = lrs[:, t - 1] if t > 0 else st.get('prev')
            mv = None if (mvs is None or first) else mvs[:, t]
            aux = reader.step(lrs[:, t], lrs[:, t - 1] if t > 0 else None) if reader is not None else None
            fl = None if (flows is None or first) else flows[:, t]
            if not first and self.training and self.ckpt and torch.is_grad_enabled():
                fn = self._step_c if getattr(self, '_step_c', None) is not None else self._step_t
                sr, mem, mw, rf = self._ck(fn, lrs[:, t], st['mem'], mv, prev_t, aux, st.get('rfeat'), fl,
                                           st.get('out'))
                st, info = dict(mem=mem, t=t + 1, rfeat=rf, out=sr.clamp(0, 1)), dict(mem=mem, mem_prev=mw)
            else:
                if not first:
                    st = dict(st, prev=prev_t)
                sr, st, info = self.step(lrs[:, t], st, mv, aux, fl)
            outs.append(sr)
            if info['mem_prev'] is not None:
                s = self.mem_q.step.abs() + 1e-6
                dm.append(((info['mem'] - info['mem_prev']).abs() / s).flatten(1).mean(1))
        if return_state:
            return torch.stack(outs, 1), dm, dict(st, prev=lrs[:, -1])
        return torch.stack(outs, 1), dm

    @torch.no_grad()
    def burn(self, lrs, mvs=None, flows=None):
        """Carried-state training (train.py --burn_in): run the burn-in frames without gradients, in the current
        (training) mode, through the same per-frame function the training forward checkpoints (the compiled one when
        compiled; a no-grad graph of it), and return the full recurrent state, detached, for forward(state=...).
        Frame 0 starts from init_state exactly as forward() does. Quantisers: ActQ has no running statistics (its
        step is a parameter, only initialised once from the first training batch), so this pass changes nothing."""
        assert not getattr(self, 'reads', False), 'carried state does not cover the LR-read path (reads=1)'
        fn = self._step_c if getattr(self, '_step_c', None) is not None else self._step_t
        st = self.init_state(lrs[:, 0])
        _, st, _ = self.step(lrs[:, 0], st, None, None, None)
        for t in range(1, lrs.shape[1]):
            mv = None if mvs is None else mvs[:, t]
            fl = None if flows is None else flows[:, t]
            sr, mem, mw, rf = fn(lrs[:, t], st['mem'], mv, lrs[:, t - 1], None, st.get('rfeat'), fl, st.get('out'))
            st = dict(mem=mem, t=t + 1, rfeat=rf, out=sr.clamp(0, 1))
        return detach_state(dict(st, prev=lrs[:, -1]))


class LiveVSR2(LiveVSR):
    """v2: the memory trunk runs at HALF resolution (pixel-unshuffle), so it can hold ~4x more weights for the same
    multiply-adds. The memory state itself stays at full low-res resolution (c_s channels) so whole-pixel warps stay
    exact; the halfway settling update is unchanged."""

    def __init__(self, c_f=48, n_feat=2, c_s=16, c_m=112, n_mem=8, c_r=64, n_rec=6, up=(32, 16), subpel=0, sub_tau=1.0,
                 resid=0, reads=0, flowfuse=0, wide=0, fullwrite=0, float_mem=0):
        nn.Module.__init__(self)
        self.wide = bool(wide)            # v3: previous recon features + previous output, flow-aligned, into a full rec_in
        self.fullwrite = bool(fullwrite)  # moving tiles may write more than halfway toward the memory target
        self.fw = 0.5                     # write fraction on changed tiles (ramped by the trainer); 0.5 = original rule
        self.float_mem = bool(float_mem)  # float twin: continuous halfway update, no rounding
        self.flowfuse = bool(flowfuse)   # previous frame's reconstruction features, aligned by per-pixel flow
        self.reads = bool(reads)   # direct reads of earlier LR frames along trajectories, into reconstruction
        self.resid = bool(resid)   # residual memory: the trunk proposes a CHANGE to the slid memory (identity path)
        self.subpel, self.sub_tau = bool(subpel), sub_tau
        if self.subpel:   # sub-pixel correction (+-1 px) of the memory slide, predicted at half resolution
            self.al1 = QIn(conv(24, 16)); self.al2 = QIn(conv(16, 16)); self.al3 = QIn(conv(16, 8))
            nn.init.zeros_(self.al3.conv.weight); nn.init.zeros_(self.al3.conv.bias)
        self.c = c_s
        self.stem = QIn(conv(3, c_f))
        self.feat = nn.Sequential(*[RB(c_f) for _ in range(n_feat)])
        self.mem_in = QIn(conv(4 * (c_f + c_s), c_m))
        self.mem = nn.Sequential(*[RB(c_m) for _ in range(n_mem)])
        self.mem_out = QIn(conv(c_m, 4 * c_s))
        self.mem_q = ActQ(0.05)
        if self.resid:
            nn.init.zeros_(self.mem_out.conv.weight); nn.init.zeros_(self.mem_out.conv.bias)
        self.rec_in = QIn(conv(c_s + c_f + ((c_r + 48) if self.wide else 0), c_r))
        if self.wide:
            self.out_q = ActQ(); self.out_q.step.data.fill_(1.0 / 255); self.out_q.ready.fill_(True)
        if self.reads:   # zero-initialised 1x1 projection: inserting it leaves the model's output unchanged
            self.read_proj = QIn(conv(N_PLANES, c_r, 1))
            nn.init.zeros_(self.read_proj.conv.weight); nn.init.zeros_(self.read_proj.conv.bias)
            with torch.no_grad():   # inputs are pixels/phases/confidences in [0,1]: one code per 8-bit level
                self.read_proj.aq.step.fill_(1.0 / 255); self.read_proj.aq.ready.fill_(True)
        if self.flowfuse:   # 1x1 c_r->16, 3x3 16->c_r, last layer zero-initialised (bit-identical at insertion)
            self.ff1 = QIn(conv(c_r, 16, 1))
            self.ff2 = QIn(conv(16, c_r, 3))
            nn.init.zeros_(self.ff2.conv.weight); nn.init.zeros_(self.ff2.conv.bias)
        self.rec = nn.Sequential(*[RB(c_r) for _ in range(n_rec)])
        self.up1 = QIn(conv(c_r, 4 * up[0]))
        self.up2 = QIn(conv(up[0], 4 * up[1]))
        self.last = QIn(conv(up[1], 3))
        self.c_s = c_s

    def step(self, lr, state, mv=None, aux=None, flow=None):
        f = F.leaky_relu(self.stem(lr), 0.1)
        f = self.feat(f)
        if state['mem'] is None:
            mw = torch.zeros(f.shape[0], self.c_s, *f.shape[2:], device=f.device, dtype=f.dtype)
        else:
            mw = state['mem'] if mv is None else warp_int(state['mem'], mv)
            prev = state.get('prev')
            if self.subpel and prev is not None:
                mw = self._subpel(mw, lr, prev if mv is None else warp_int(prev, mv))
        h = self.mem_in(torch.cat([F.pixel_unshuffle(f, 2), F.pixel_unshuffle(mw, 2)], 1))
        target = F.pixel_shuffle(self.mem_out(self.mem(h)), 2)
        target = self.mem_q(mw + target if self.resid else target)
        if state['mem'] is None and not self.resid:
            mem = target
        elif state['mem'] is None:
            mem = target   # frame 0: mw = 0, so the target is the trunk's proposal
        else:
            s = self.mem_q.step.abs() + 1e-6
            d = (target - mw) / s
            if self.float_mem:
                mem = mw + (target - mw) / 2
            elif self.fullwrite and self.fw != 0.5:
                prev_lr = state.get('prev')
                pw_ = prev_lr if (prev_lr is None or mv is None) else warp_int(prev_lr, mv)
                with torch.no_grad():
                    chg = up_mask(tile_mask(lr, pw_, 0.0, 4, 0), 4, *lr.shape[-2:]).to(d.dtype) if pw_ is not None \
                        else torch.ones_like(d[:, :1])
                w = 0.5 + (self.fw - 0.5) * chg            # halfway on unchanged tiles (exact settling kept)
                mem = torch.clamp(mw + round_ste(d * w) * s, -AMAX * s, AMAX * s)
            else:
                mem = torch.clamp(mw + round_ste(d / 2) * s, -AMAX * s, AMAX * s)
        extra = []
        if self.wide:
            prev_r, prev_out, prev_lr = state.get('rfeat'), state.get('out'), state.get('prev')
            H, W = lr.shape[-2:]
            if prev_r is None or flow is None or prev_lr is None:
                extra = [torch.zeros(lr.shape[0], self.rec_in.conv.in_channels - mem.shape[1] - f.shape[1], H, W,
                                     device=lr.device, dtype=f.dtype)]
            else:
                with torch.no_grad():   # unchanged tiles read the previous frame unmoved: still content stays locked
                    chg = up_mask(tile_mask(lr, prev_lr, 0.0, 4, 0), 4, H, W).to(flow.dtype)
                fl = flow * chg
                g_r = self.up1.aq(flow_warp(prev_r, fl))
                fl4 = F.interpolate(fl, scale_factor=4, mode='nearest') * 4
                g_o = self.out_q(F.pixel_unshuffle(flow_warp(prev_out, fl4), 4))   # quarter-pixel gather of last output
                extra = [g_r, g_o]
        r0 = self.rec_in(torch.cat([mem, f] + extra, 1))
        if self.reads and aux is not None:
            r0 = r0 + self.read_proj(aux)
        prev_r, prev_lr = state.get('rfeat'), state.get('prev')
        if self.flowfuse and prev_r is not None and flow is not None and prev_lr is not None:
            g = self.up1.aq(flow_warp(prev_r, flow))                       # aligned, back on the 10-bit grid
            add = self.ff2(F.leaky_relu(self.ff1(g), 0.1))
            with torch.no_grad():   # exactly zero on tiles whose input did not change: still content stays locked
                chg = up_mask(tile_mask(lr, prev_lr, 0.0, 4, 0), 4, *lr.shape[-2:]).to(add.dtype)
            r0 = r0 + add * chg
        r = self.rec(r0)
        x = F.leaky_relu(F.pixel_shuffle(self.up1(r), 2), 0.1)
        x = F.leaky_relu(F.pixel_shuffle(self.up2(x), 2), 0.1)
        sr = self.last(x) + F.interpolate(lr, scale_factor=4, mode='bicubic', align_corners=False)
        info = dict(mem=mem, mem_prev=mw if state['mem'] is not None else None)
        keep = self.flowfuse or self.wide
        return sr, dict(mem=mem, t=state['t'] + 1, prev=lr, rfeat=r if keep else None,
                        out=sr.clamp(0, 1) if self.wide else None), info

    def _subpel(self, mw, lr, pw):
        """Bilinear +-1 px correction of the slid memory, zero on tiles whose input did not change (so still content
        stays exactly locked); the result is re-rounded to the memory's integer grid."""
        x = F.pixel_unshuffle(torch.cat([lr, pw], 1), 2)
        o = F.leaky_relu(self.al1(x), 0.1)
        o = F.leaky_relu(self.al2(o), 0.1)
        o = torch.tanh(F.pixel_shuffle(self.al3(o), 2))                    # [B,2,H,W] (dy, dx) in pixels
        with torch.no_grad():
            chg = up_mask(tile_mask(lr, pw, self.sub_tau, 4, 0), 4, *lr.shape[-2:]).to(o.dtype)
        o = o * chg
        B, _, H, W = mw.shape
        yy, xx = torch.meshgrid(torch.arange(H, device=mw.device, dtype=o.dtype),
                                torch.arange(W, device=mw.device, dtype=o.dtype), indexing='ij')
        gx = (xx[None] + o[:, 1]) / max(W - 1, 1) * 2 - 1
        gy = (yy[None] + o[:, 0]) / max(H - 1, 1) * 2 - 1
        g = torch.stack([gx, gy], -1)
        out = F.grid_sample(mw, g.to(mw.dtype), mode='bilinear', padding_mode='border', align_corners=True)
        # untouched where the correction is exactly 0 (so a zero-initialised head changes nothing), but the head still
        # gets a gradient there: (out - out.detach()) is 0 in the forward pass
        moved = (o != 0).any(1, keepdim=True)
        return torch.where(moved, self.mem_q(out), mw + (out - out.detach()))


def _inb(fl):
    """1 where p + fl(p) lies inside the frame (bilinear read needs no border clamp), else 0. fl: [B,2,H,W] (dx, dy)."""
    _, _, h, w = fl.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=fl.device, dtype=fl.dtype),
                            torch.arange(w, device=fl.device, dtype=fl.dtype), indexing='ij')
    x, y = gx[None] + fl[:, 0], gy[None] + fl[:, 1]
    return ((x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1))[:, None].to(fl.dtype)


def group_warp(x, fl, off, conf, g):
    """x: [B,C,H,W] split into g channel groups; group i is bilinearly sampled at p + fl(p) + off_i(p) and scaled by
    conf_i(p). off: [B,2g,H,W] ((dx, dy) per group); conf: [B,g,H,W]. With off = 0 and conf = 1 this is exactly
    flow_warp(x, fl)."""
    B, C, H, W = x.shape
    fg = (fl[:, None] + off.view(B, g, 2, H, W)).reshape(B * g, 2, H, W)
    y = flow_warp(x.reshape(B * g, C // g, H, W), fg).view(B, C, H, W)
    return y * conf.repeat_interleave(C // g, 1)


class LiveVSR4(LiveVSR):
    """v4 : v3-wide without the memory trunk, plus a feature bank.

    Per frame t (flows are current->previous at LR resolution, zeroed on tiles whose input did not change):
      f      = feat(stem(lr_t))                                                    48 planes
      g0     = r_{t-1} warped by flow f_t                                          (v3's aligned previous features)
      o      = head([f, g0])          3x3 128->32, 3x3 32->12 (last layer zero-initialised)
      g_r    = r_{t-1} read in 4 groups of 20 planes at f_t + off_i, scaled by conf_i (off = 0, conf = 1 at init)
      g_o    = previous displayed output, quarter-pixel gather along 4 f_t, pixel-unshuffled (48 planes)
      G_k    = composed flow to t-k: G_1 = f_t, G_k = G_{k-1} + f_{t-k+1}(p + G_{k-1})
      b_k    = proj_k(r_{t-k} sampled once at p + G_k) for k in ages (2, 4): 1x1 80->32, zero-initialised, masked
               where frame t-k does not exist or any position on the composed path is outside the frame
      r      = rec(rec_in([f, g_r, g_o, b_2, b_4]))                                12 blocks of 80 planes
      sr_t   = up(r) + bicubic(lr_t)
    The bank keeps r (un-warped, as computed/composited) of frames t-1..t-K and the masked flows f_{t-1}..f_{t-K+1};
    every bank entry is sampled once from where it was computed, never re-warped frame after frame. init_state
    clears it (clip start / reset). Integer like v3: every conv input is a QIn (10-bit codes, int8 weights)."""

    G_OFF = 4   # residual-offset groups at t-1

    def __init__(self, c_f=48, n_feat=2, c_r=80, n_rec=12, up=(32, 16), c_o=32, ages=(2, 4), max_off=4.0, c_h=32,
                 rec_width=None, far_ages=(), far_q4=0, train_reuse=False, codec_adapter=False):
        nn.Module.__init__(self)
        assert c_r % self.G_OFF == 0 and all(k >= 2 for k in ages)
        self.wide = True                  # flow consumer: evaluation / gate / bench code keys live flow on this flag
        self.reads = self.flowfuse = False
        # far_ages (far reads; () = v4 unchanged): extra matched reads of the stored reconstruction features
        # at these ages, see _far_reads. The bank, stored flows and LR history then reach max(ages + far_ages) frames.
        self.far, self.far_q4, self.blank_far = tuple(int(k) for k in far_ages), bool(far_q4), False
        assert all(k >= 2 for k in self.far)
        self.ages, self.K, self.max_off = tuple(ages), max(tuple(ages) + self.far), float(max_off)
        if train_reuse:
            self.tile_log_scale = nn.Parameter(torch.zeros(()))
        self.c_r, self.c_o = c_r, c_o
        self.blank_old = False            # diagnostics: blank the older reads / zero the t-1 offsets and confidences
        self.zero_off = False
        self.stem = QIn(conv(3, c_f))
        self.feat = nn.Sequential(*[RB(c_f) for _ in range(n_feat)])
        self.oh1 = QIn(conv(c_f + c_r, c_h))
        self.oh2 = QIn(conv(c_h, 3 * self.G_OFF))
        nn.init.zeros_(self.oh2.conv.weight); nn.init.zeros_(self.oh2.conv.bias)
        self.old = nn.ModuleList([QIn(conv(c_r, c_o, 1)) for _ in self.ages])
        for m in self.old:
            nn.init.zeros_(m.conv.weight); nn.init.zeros_(m.conv.bias)
        # rec_width : the n_rec reconstruction blocks run c_w >= c_r channels. rec_in keeps its c_r
        # outputs, zero-padded to c_w (the extra channels start at 0 on every frame); only the first c_r block outputs go
        # on (up1, the t-1 state and the bank), so everything outside the blocks keeps v4's shapes. The block quantisers
        # keep the LSQ g of a c_r-wide tensor (ActQ.g_ch): a widened parent is then reproduced bit for bit
        # (lv/widen.py). None / c_r = v4 unchanged.
        self.c_w = int(rec_width) if rec_width else c_r
        assert self.c_w >= c_r
        self.rec_in = QIn(conv(c_f + c_r + 48 + c_o * len(self.ages), c_r))
        self.out_q = ActQ(); self.out_q.step.data.fill_(1.0 / 255); self.out_q.ready.fill_(True)
        self.rec = nn.Sequential(*[RB(self.c_w) for _ in range(n_rec)])
        if self.c_w != c_r:
            for b in self.rec:
                b.c1.aq.g_ch = b.c2.aq.g_ch = c_r
        self.up1 = QIn(conv(c_r, 4 * up[0]))
        self.up2 = QIn(conv(up[0], 4 * up[1]))
        self.last = QIn(conv(up[1], 3))
        if self.far:   # one zero-initialised 1x1 c_r -> c_o projection per far age, added into the last bank-read slot
            self.far_proj = nn.ModuleList([QIn(conv(c_r, c_o, 1)) for _ in self.far])
            for m in self.far_proj:
                nn.init.zeros_(m.conv.weight); nn.init.zeros_(m.conv.bias)
            self.new_param_prefixes = ('far_proj.',)
            _MATCH['fn'] = _screen_carry().match_refine

        self.codec_adapter = bool(codec_adapter)
        if self.codec_adapter:
            self.codec_align = nn.Conv2d(3, self.oh1.conv.in_channels, 1, bias=False)
            self.codec_rec = nn.Conv2d(3, self.rec_in.conv.in_channels, 1, bias=False)
            nn.init.zeros_(self.codec_align.weight)
            nn.init.zeros_(self.codec_rec.weight)
            self.new_param_prefixes = (*getattr(self, 'new_param_prefixes', ()), 'codec_align.', 'codec_rec.')

    def init_state(self, lr0):
        return dict(mem=None, t=0)

    def _far_reads(self, lr, lrh, bank, comp, prev_r):
        """Far reads : for each far age a, the composed flow G_a refined by scripts/screen_carry.match_refine
        (LR RGB of frame t vs the stored LR frame t-a, 5x5 SAD, +-2 px, parabola sub-pixel; far_q4: the sub-pixel part
        rounded to 1/4 LR px), the stored reconstruction feature r_{t-a} sampled once there, masked where frame t-a does
        not exist (hist), the composed path or the refined position leaves the frame; through a zero-init 1x1
        projection. Returns the sum over ages (added into the last bank-read slot: rec_in untouched)."""
        match_refine = _MATCH['fn']
        nf = len(self.far)
        with torch.no_grad():
            gs, vs = [], []
            for a_ in self.far:
                G, ok = comp[a_]
                gi, g_ = match_refine(lr, lrh[a_ - 1], G, 2, 5)
                if self.far_q4:
                    g_ = gi + torch.round((g_ - gi) * 4) / 4
                gs.append(g_)
                vs.append(ok * _inb(g_))
            gs, vs = torch.cat(gs), torch.cat(vs).to(prev_r.dtype)
            if self.blank_far:
                vs = vs * 0
        ss = flow_warp(torch.cat([bank[a_ - 2] for a_ in self.far]), gs) * vs
        out = 0
        for i, (s_, v_) in enumerate(zip(ss.chunk(nf), vs.chunk(nf))):
            out = out + self.far_proj[i](s_) * v_
        return out

    def _advance(self, st, r, flm, lr, out, codec=None):
        """State after this frame: r becomes the t-1 entry, the bank and the stored flows shift by one."""
        n = self.K - 1
        if st.get('rfeat') is None:      # first frame after a reset: empty bank
            B, _, H, W = r.shape
            bank = [torch.zeros_like(r) for _ in range(n)]
            fls = [torch.zeros(B, 2, H, W, device=r.device, dtype=torch.float32) for _ in range(n)]
            hist = torch.ones(B, device=r.device)
        else:
            bank = [st['rfeat']] + list(st['bank'])[:n - 1]
            fls = [flm] + list(st['fls'])[:n - 1]
            hist = (st['hist'] + 1).clamp(max=float(self.K))
            if codec is not None:
                # The per-sample history age excludes every bank entry from before its most recent I-frame.
                hist = torch.where(codec[:, 2, 0, 0].bool(), 1, hist)
        if self.far:   # LR frames t-1..t-K for the matched far reads (zeros = no frame; masked by hist)
            lrh = [lr] + ([torch.zeros_like(lr) for _ in range(self.K - 1)] if st.get('rfeat') is None
                          else list(st['lrh'])[:self.K - 1])
            return dict(mem=None, t=st.get('t', 0) + 1, prev=lr, rfeat=r, out=out, bank=bank, fls=fls, hist=hist,
                        lrh=lrh)
        return dict(mem=None, t=st.get('t', 0) + 1, prev=lr, rfeat=r, out=out, bank=bank, fls=fls, hist=hist)

    def _prime(self, f, r):
        """Initialise the quantisers of the paths that first see data at frame >= 1 (offset head, older-read
        projections) from frame-0 statistics, so no quantiser initialises inside a checkpointed / compiled step."""
        qs = [self.oh1.aq, self.oh2.aq] + [m.aq for m in self.old] + [m.aq for m in getattr(self, 'far_proj', ())]
        if all(getattr(q, '_ready', False) or bool(q.ready) for q in qs):
            return
        with torch.no_grad():
            g = self.up1.aq(r)
            h = self.oh1.conv(self.oh1.aq(torch.cat([f, g], 1)).contiguous())
            self.oh2.aq(F.leaky_relu(h, 0.1))
            for m in self.old:
                m.aq(r)
            for m in getattr(self, 'far_proj', ()):
                m.aq(r)

    def step(self, lr, state, mv=None, aux=None, flow=None, *, codec=None, reset_codec_history=True):
        f = F.leaky_relu(self.stem(lr), 0.1)
        f = self.feat(f)
        prev_r, prev_out, prev_lr = state.get('rfeat'), state.get('out'), state.get('prev')
        B, _, H, W = lr.shape
        # Warm inference still supplies the I flag to both adapters.
        reset_prior = codec if reset_codec_history else None
        reset = reset_prior[:, 2:3, :1, :1].bool() if reset_prior is not None else None
        if prev_r is None or flow is None or prev_lr is None or prev_out is None:
            extra = [torch.zeros(B, self.rec_in.conv.in_channels - f.shape[1], H, W, device=lr.device, dtype=f.dtype)]
            flm = torch.zeros(B, 2, H, W, device=lr.device, dtype=torch.float32)
        else:
            with torch.no_grad():   # unchanged tiles read the previous frame unmoved: still content stays locked
                chg = up_mask(tile_mask(lr, prev_lr, 0.0, 4, 0), 4, H, W).to(flow.dtype)
            if reset is not None:
                chg = chg.masked_fill(reset, 0)
            flm = flow * chg
            g0 = self.up1.aq(flow_warp(prev_r, flm))
            align_input = torch.cat([f, g0], 1)
            if codec is not None:
                align_input = align_input + self.codec_align(codec).to(align_input.dtype)
            o = self.oh2(F.leaky_relu(self.oh1(align_input), 0.1))
            n2 = 2 * self.G_OFF
            off = self.max_off * torch.tanh(o[:, :n2] / self.max_off) * chg
            conf = 1 + (2 * torch.sigmoid(o[:, n2:]) - 1) * chg
            if self.zero_off:
                off, conf = off * 0, conf * 0 + 1
            g_r = self.up1.aq(group_warp(prev_r, flm, off, conf, self.G_OFF))
            fl4 = F.interpolate(flm, scale_factor=4, mode='nearest') * 4
            g_o = self.out_q(F.pixel_unshuffle(flow_warp(prev_out, fl4), 4))   # quarter-pixel gather of last output
            extra = [g_r, g_o]
            bank, fls, hist = state['bank'], state['fls'], state['hist']
            if reset is not None:
                hist = hist.masked_fill(reset.flatten(), 0)
            with torch.no_grad():   # composed flows along the stored per-frame flows, and where each read is valid
                gk, ok = flm, _inb(flm)
                comp = {}
                for k in range(2, self.K + 1):
                    gk = gk + flow_warp(fls[k - 2], gk)
                    ok = ok * _inb(gk)
                    if k in self.ages or k in self.far:
                        comp[k] = (gk, ok * (hist >= k).to(ok.dtype).view(B, 1, 1, 1))
            na = len(self.ages)   # all older reads in one bilinear sample: entries stacked along the batch axis
            gs = torch.cat([comp[k][0] for k in self.ages])
            vs = torch.cat([comp[k][1] for k in self.ages]).to(prev_r.dtype)
            if self.blank_old:
                vs = vs * 0
            ss = flow_warp(torch.cat([bank[k - 2] for k in self.ages]), gs) * vs
            for i, (s, vk) in enumerate(zip(ss.chunk(na), vs.chunk(na))):
                extra.append(self.old[i](s) * vk)
            if self.far:   # far reads: matched far reads summed into the last bank-read slot (zero at init)
                extra[-1] = extra[-1] + self._far_reads(lr, state['lrh'], bank, comp, prev_r)
            if reset is not None:
                extra = [value.masked_fill(reset, 0) for value in extra]
        rec_input = torch.cat([f] + extra, 1)
        if codec is not None:
            rec_input = rec_input + self.codec_rec(codec).to(rec_input.dtype)
        if self.c_w == self.c_r:
            r = self.rec(self.rec_in(rec_input))
        else:   # Large (rec_width): zero-padded trunk input; the first c_r block outputs go on, the rest end here
            r = self.rec(F.pad(self.rec_in(rec_input), (0, 0, 0, 0, 0, self.c_w - self.c_r)))
            r = r[:, :self.c_r].contiguous()
        x = F.leaky_relu(F.pixel_shuffle(self.up1(r), 2), 0.1)
        x = F.leaky_relu(F.pixel_shuffle(self.up2(x), 2), 0.1)
        sr = self.last(x) + F.interpolate(lr, scale_factor=4, mode='bicubic', align_corners=False)
        if prev_r is None and self.training:
            self._prime(f, r)
        return sr, self._advance(state, r, flm, lr, sr.clamp(0, 1), reset_prior), dict(mem=None, mem_prev=None)

    def _unpack(self, hb):
        n = self.K - 1
        return list(hb[:n]), list(hb[n:2 * n])

    def _step_t(self, lr, prev, rfeat, out, flow, hist, *hb, codec=None, reset_codec_history=True):
        bank, fls = self._unpack(hb)
        st = dict(mem=None, t=1, prev=prev, rfeat=rfeat, out=out, bank=bank, fls=fls, hist=hist)
        if self.far:   # far reads: the LR history follows bank and flows in the flat argument list
            st['lrh'] = list(hb[2 * (self.K - 1):])
        sr, s2, _ = self.step(lr, st, None, None, flow, codec=codec, reset_codec_history=reset_codec_history)
        return sr, s2['rfeat'], s2['fls'][0]

    def forward(self, lrs, mvs=None, flows=None, state=None, return_state=False, *, codec=None):
        """lrs: [B,T,3,H,W]; flows: [B,T,2,H,W] current->previous (flows[:,0] unused). mvs unused (no memory).
        Returns srs [B,T,3,4H,4W] and [] (no memory-change terms).
        state: a detached state from burn() (carried-state training); frame 0 then continues it with flows[:,0] as the
        boundary flow. state=None is the original path, unchanged. return_state=True also returns the final state.
        codec: optional [B,T,3,H,W] residual / 255, inter validity, and I-frame flag. Clean rows use zero priors."""
        carry = state is not None
        st = dict(state) if carry else self.init_state(lrs[:, 0])
        outs = []
        for t in range(lrs.shape[1]):
            first = t == 0 and not carry          # (original: t == 0)
            fl = None if (flows is None or first) else flows[:, t]
            priors = None if codec is None else codec[:, t]
            cond = {'codec': priors} if priors is not None else {}
            if not first and self.training and self.ckpt and torch.is_grad_enabled():
                fn = self._step_c if getattr(self, '_step_c', None) is not None else self._step_t
                sr, r, flm = self._ck(fn, lrs[:, t], st['prev'], st['rfeat'], st['out'], fl, st['hist'],
                                      *st['bank'], *st['fls'], *st.get('lrh', ()),
                                      **cond)
                st = self._advance(st, r, flm, lrs[:, t], sr.clamp(0, 1), priors)
            else:
                sr, st, _ = self.step(lrs[:, t], st, None, None, fl, **cond)
            outs.append(sr)
        if return_state:
            return torch.stack(outs, 1), [], st
        return torch.stack(outs, 1), []

    @torch.no_grad()
    def burn(self, lrs, mvs=None, flows=None):
        """Carried-state training: burn-in frames without gradients through the (compiled) per-frame function; returns
        the full detached state (t-1 features, displayed output, prev LR, bank, stored flows, history count)."""
        fn = self._step_c if getattr(self, '_step_c', None) is not None else self._step_t
        _, st, _ = self.step(lrs[:, 0], self.init_state(lrs[:, 0]), None, None, None)
        for t in range(1, lrs.shape[1]):
            fl = None if flows is None else flows[:, t]
            sr, r, flm = fn(lrs[:, t], st['prev'], st['rfeat'], st['out'], fl, st['hist'], *st['bank'], *st['fls'],
                            *st.get('lrh', ()))
            st = self._advance(st, r, flm, lrs[:, t], sr.clamp(0, 1))
        return detach_state(st)

    def _step_spk(self, lr, prev, rfeat, out, flow, hist, mask, *rest, cost_w=None):
        on = ch.CX.on
        ch.CX.on = True              # also during the backward-pass recompute
        try:
            n = 2 * (self.K - 1)
            states = rest[n:]
            ch.reset_frame(list(states) if states else None, mask, lr.shape[-2:], cost_w)
            sr, r, flm = self._step_t(lr, prev, rfeat, out, flow, hist, *rest[:n])
            cs = ch.CX.cost_soft if ch.CX.cost_soft is not None else lr.sum() * 0
            return (sr, r, flm, cs, *ch.CX.states_out)
        finally:
            ch.CX.on = on

    def forward_spiking(self, lrs, mvs, tau=2.0, flows=None, force=None):
        """Tile skipping + charge neurons (see LiveVSR.forward_spiking, also for force). Carried across frames: neuron
        states, the reconstruction features (new on active tiles, the previous ones slid by the block motion on skipped
        tiles), the displayed (composited, clamped) output, and the bank, which stores those composited features
        unwarped. Returns srs, [] (no memory), soft work fraction, hard work fraction, active-tile share (frames >= 1)."""
        assert not self.far, 'far reads (far reads): dense only so far'
        B, T = lrs.shape[:2]
        H, W = lrs.shape[-2:]
        tau = model_tile_tau(self, tau)
        learn_gate = torch.is_tensor(tau) and tau.requires_grad and self.training
        assert not (learn_gate and force is not None), 'learned gate is incompatible with forced tiles'
        ch.CX.on = True
        self.number_neurons()
        outs, soft, hard, dense, act = [], [], 0.0, 0.0, []
        fz = _force_setup(self, force)
        try:
            ch.reset_frame(None, None, (H, W))
            sr, st, _ = self.step(lrs[:, 0], self.init_state(lrs[:, 0]), None, None)
            states = ch.CX.states_out
            ref, out = lrs[:, 0], sr.clamp(0, 1)
            outs.append(sr)
            for t in range(1, T):
                v = mvs[:, t]
                fl = None if flows is None else flows[:, t]
                with torch.no_grad():
                    ref_w = warp_int(ref, v)
                    if not learn_gate:
                        m = tile_mask(lrs[:, t], ref_w, tau)
                        m_gate = m
                        if fz is not None:
                            m = m | fz['f']
                if learn_gate:
                    m, m_st = tile_mask(lrs[:, t], ref_w, tau, straight_through=True)
                    m_gate = m
                states = ch.slide_states(states, v, (H, W))
                args = (lrs[:, t], lrs[:, t - 1], st['rfeat'], out, fl, st['hist'], m_st if learn_gate else m, *st['bank'], *st['fls'],
                        *states)
                kw = {} if fz is None else dict(cost_w=fz['w'])
                if self.training and self.ckpt and torch.is_grad_enabled():
                    res = self._ck(self._step_spk, *args, **kw)
                else:
                    res = self._step_spk(*args, **kw)
                sr_d, r_new, flm, cs = res[:4]
                states = list(res[4:])
                hard = hard + ch.CX.cost_hard; dense += ch.CX.dense
                if fz is not None:
                    _force_frame(fz, m)
                out_w = warp_int(out, v, scale=4)
                sr = torch.where(up_mask(m, 16, 4 * H, 4 * W), sr_d, out_w)
                mlo = up_mask(m, 4, H, W)
                rf_w = warp_int(st['rfeat'], v)
                rf = torch.where(mlo, r_new, rf_w)
                if learn_gate:
                    # Values and branch gradients come from the hard compositor, with a surrogate for the choice.
                    dm = m_st - m_st.detach()
                    sr = sr + up_mask(dm, 16, 4 * H, 4 * W) * (sr_d - out_w).detach()
                    rf = rf + up_mask(dm, 4, H, W).to(rf.dtype) * (r_new - rf_w).detach()
                ref = torch.where(mlo, lrs[:, t], ref_w)
                out = sr.clamp(0, 1)
                st = self._advance(st, rf, flm, lrs[:, t], out)
                outs.append(sr)
                soft.append(cs / max(ch.CX.dense, 1.0))
                act.append(float(m_gate.float().mean()))
        finally:
            ch.CX.on = False
        _force_done(self, fz, dense)
        return torch.stack(outs, 1), [], torch.stack(soft).mean(), float(hard) / max(dense, 1.0), sum(act) / max(len(act), 1)

    def gated_merge(self, st, st_d, mlo, v, x, out):
        """lv.gate.run_clip_gated: skipped tiles keep the slid previous reconstruction features; the bank already
        holds the previous composited features (st_d was built from st)."""
        rf = torch.where(mlo, st_d['rfeat'], warp_int(st['rfeat'], v))
        return dict(st_d, rfeat=rf, out=out, prev=x)

    def warp_madds(self, H, W):
        """Bilinear sampling arithmetic per recurrent frame (4 multiply-adds per output value), by path."""
        hw = H * W
        w = {'t1_plain_warp': 4 * self.c_r * hw, 't1_offset_gather': 4 * self.c_r * hw + self.c_r * hw,
             'prev_output_gather': 4 * 3 * 16 * hw, 'older_reads': 4 * self.c_r * hw * len(self.ages),
             'flow_compose': 4 * 2 * hw * (self.K - 1)}
        if self.far:   # far reads: one feature sample per age + the match's 25 bilinear RGB candidate samples per age
            w.update(far_reads=4 * self.c_r * hw * len(self.far), far_match_samples=4 * 3 * 25 * hw * len(self.far))
        return w


V2_KEYS = ('c_f', 'n_feat', 'c_s', 'c_m', 'n_mem', 'c_r', 'n_rec', 'subpel', 'sub_tau', 'resid', 'reads', 'flowfuse', 'wide', 'fullwrite', 'float_mem')
V4_KEYS = ('c_f', 'n_feat', 'c_r', 'n_rec', 'c_o', 'ages', 'max_off')


def build(args):
    """Build a model from a training-args dict (v1 if no 'arch' key)."""
    if args.get('arch', 'v1') == 'v4':
        kw = {k: args[k] for k in V4_KEYS if k in args}
        if isinstance(kw.get('ages'), str):
            kw['ages'] = tuple(int(z) for z in kw['ages'].split(','))
        if args.get('rec_width'):   # Large ; absent / 0 = v4 unchanged
            kw['rec_width'] = int(args['rec_width'])
        if args.get('far_ages'):    # far reads ; absent / '' = v4 unchanged
            fa = args['far_ages']
            kw['far_ages'] = tuple(int(z) for z in fa.split(',')) if isinstance(fa, str) else tuple(fa)
            kw['far_q4'] = int(args.get('far_q4', 0))
        if args.get('train_reuse'):
            kw['train_reuse'] = True
        if args.get('codec_adapter'):
            kw['codec_adapter'] = True
        return LiveVSR4(**kw)
    if args.get('arch', 'v1') == 'v2':
        return LiveVSR2(**{k: args[k] for k in V2_KEYS if k in args})
    return LiveVSR(c=args.get('c', 64), n_mem=args.get('n_mem', 8), n_rec=args.get('n_rec', 5))


def carry_forward(model, lr, mv, fl, nb, amp, control=False):
    """Training forward of scripts/train.py (dense). amp() returns a fresh autocast context (disabled = fp32).
    nb = 0: model(lr, mv, fl) in one autocast scope (unchanged).
    nb > 0, carried: lr/mv/fl are [B, nb + T] windows; burn() runs the first nb frames without gradients and the detached
      state continues into the T scored frames. The two run in SEPARATE autocast scopes: a shared scope keeps the
      bf16 weight casts made under no_grad in the autocast cache and the scored forward reuses them, so the weights
      cast there get no gradient (audit 1805: 45/45 conv biases of a v3-wide model on a CPU bf16 probe). Leaving the
      outermost autocast scope clears the cache. dm drops the boundary update (same frames as the control).
    nb > 0, control: lr/mv/fl are already the T scored frames (sliced on the host); fresh state at the first one."""
    if nb and not control:
        with amp():
            st0 = model.burn(lr[:, :nb], mv[:, :nb], None if fl is None else fl[:, :nb])
        with amp():
            sr, dm = model(lr[:, nb:], mv[:, nb:], None if fl is None else fl[:, nb:], state=st0)
        return sr, (dm[1:] if dm else dm)
    with amp():
        if nb:
            return model(lr, mv, fl, state=None)
        return model(lr, mv, fl)
