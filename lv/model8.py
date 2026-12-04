"""R48 causal 4x VSR with a four-observation, half-LR feature bank."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import charge as ch
from .flow import flow_half, flow_warp, get_spynet
from .gate import tile_mask, up_mask
from .model import LiveVSR, QIn, RB, conv, detach_state, _force_done, _force_frame, _force_setup, _inb
from .model6 import LiveVSR6, QDense
from .motion import warp_int
from .quant import ActQ


class LiveVSR8(LiveVSR):
    wide = True
    reads = flowfuse = False
    G_OFF, max_off, c_r = 4, 4.0, 80
    K, c_bank = 4, 64
    _t1 = LiveVSR6._t1
    _slide_half = staticmethod(LiveVSR6._slide_half)
    zero_off = False
    blank_old = False  # paired ablation: retain age 1

    def __init__(self):
        nn.Module.__init__(self)
        self._init_lr_trunk()
        self.write = QDense(conv(192, 64, 1))
        self.align = QDense(conv(320, 12, 1))
        nn.init.zeros_(self.align.conv.weight)
        with torch.no_grad():
            self.align.conv.bias.zero_()
            self.align.conv.bias[2::3].fill_(0.5)
        self.fuse_in = QIn(conv(320, 144, 1))
        self.fuse = nn.Sequential(*(RB(144) for _ in range(7)))
        self.fuse_out = QIn(conv(144, 320, 1))
        self._init_lr_head()

    def _init_lr_trunk(self, post_rb80=3):
        self.stem = QIn(conv(3, 48))
        self.feat = nn.Sequential(RB(48), RB(48))
        self.oh1, self.oh2 = QIn(conv(128, 32)), QIn(conv(32, 12))
        nn.init.zeros_(self.oh2.conv.weight)
        nn.init.zeros_(self.oh2.conv.bias)
        self.rec_in = QIn(conv(176, 80))
        self.rec = nn.ModuleList(RB(80) for _ in range(3 + post_rb80))

    def _init_lr_head(self):
        self.up1, self.up2, self.last = QIn(conv(80, 128)), QIn(conv(32, 64)), QIn(conv(16, 3))
        self.out_q = ActQ(1 / 255)
        self.out_q.ready.fill_(True)
        self.out_q._ready = True

    @torch.no_grad()
    def _prime(self, f, r, obs):
        # The recurrent-only inputs need LSQ scales before any checkpointed call.
        qs = (self.oh1.aq, self.oh2.aq, self.align.aq)
        if all(getattr(q, '_ready', False) for q in qs):
            return
        self._prime_t1(f, r)
        self.align.aq(torch.cat((obs, torch.zeros_like(obs).repeat(1, 4, 1, 1)), 1))

    @torch.no_grad()
    def _prime_t1(self, f, r):
        z = self.up1.aq(r)
        h = F.leaky_relu(self.oh1.conv(self.oh1.aq(torch.cat((f, z), 1)).contiguous()), 0.1)
        self.oh2.aq(h)
        return h

    def _align(self, obs, bank, fl, fls, hist):
        b, _, h, w = obs.shape
        with torch.no_grad():
            g, valid = fl, _inb(fl).bool()
            coords, masks = [g], [valid]
            for old in fls:
                g = g + flow_warp(old, g)
                valid = valid & _inb(g).bool()
                coords.append(g)
                masks.append(valid)
            if self.blank_old:
                masks = [masks[0], *(torch.zeros_like(m) for m in masks[1:])]
            valid = torch.cat([mask & (hist >= age).view(b, 1, 1, 1)
                               for age, mask in enumerate(masks, 1)])
            coords = torch.cat(coords)
        values = torch.cat(bank)  # age-major along the batch axis

        def channels(v):
            return v.reshape(self.K, b, self.c_bank, h, w).transpose(0, 1).reshape(b, -1, h, w)

        coarse = flow_warp(values, coords)
        head = self.align(torch.cat((obs, channels(torch.where(valid, coarse, 0))), 1))
        head = head.reshape(b, self.K, 3, h, w).transpose(0, 1).reshape(-1, 3, h, w)
        corrected = coords + head[:, :2].clamp(-1, 1)
        gates = head[:, 2:3].clamp(0, 1)
        valid = valid & _inb(corrected).bool()
        reads = flow_warp(values, corrected)
        return torch.cat((obs, channels(torch.where(valid, reads * gates, 0))), 1)

    def _step_t(self, lr, state, flow):
        f = self.feat(F.leaky_relu(self.stem(lr), 0.1))
        obs = self.write(F.pixel_unshuffle(f, 2))
        b, _, h, w = lr.shape
        if 'rfeat' not in state:
            full = lr.new_zeros(b, 128, h, w, dtype=f.dtype)
            fused = torch.cat((obs, obs.new_zeros(b, 256, h // 2, w // 2)), 1)
            fl = lr.new_zeros(b, 2, h // 2, w // 2, dtype=torch.float32)
        else:
            flm, chg, fl = self._masked_flow(lr, state['prev'], flow)
            g_r, g_o = self._t1(f, state['rfeat'], state['out'], flm, chg)
            full = torch.cat((g_r, g_o), 1)
            fused = self._align(obs, state['bank'], fl, state['fls'], state['hist'])
        r = self._rec_start(f, full)
        r = r + F.pixel_shuffle(self.fuse_out(self.fuse(self.fuse_in(fused))), 2)
        sr, r = self._rec_finish(lr, r)
        if 'rfeat' not in state and self.training:
            self._prime(f, r, obs)
        return sr, r, obs, fl

    @staticmethod
    @torch.no_grad()
    def _masked_flow(lr, prev, flow):
        h, w = lr.shape[-2:]
        chg = up_mask(tile_mask(lr, prev, 0.0, 4, 0), 4, h, w).to(flow.dtype)
        flm = flow.float() * chg
        return flm, chg, F.avg_pool2d(flm, 2) * 0.5

    def _rec_start(self, f, full):
        r = self.rec_in(torch.cat((f, full), 1))
        for i in range(3):
            r = self.rec[i](r)
        return r

    def _rec_finish(self, lr, r):
        for i in range(3, len(self.rec)):
            r = self.rec[i](r)
        x = F.leaky_relu(F.pixel_shuffle(self.up1(r), 2), 0.1)
        x = F.leaky_relu(F.pixel_shuffle(self.up2(x), 2), 0.1)
        sr = self.last(x) + F.interpolate(lr, scale_factor=4, mode='bicubic', align_corners=False)
        return sr, r

    def _advance(self, st, lr, out, r, obs, fl):
        if 'rfeat' in st:
            bank = (obs, *st['bank'][:3])
            fls = (fl, *st['fls'][:2])
            hist = (st['hist'] + 1).clamp(max=4)
        else:
            bank = (obs, *(torch.zeros_like(obs) for _ in range(3)))
            fls = (fl, torch.zeros_like(fl), torch.zeros_like(fl))
            hist = lr.new_ones(lr.shape[0])
        return dict(mem=None, t=st['t'] + 1, prev=lr, rfeat=r, out=out, bank=bank, fls=fls, hist=hist)

    @staticmethod
    def _flow(lr, st, flow):
        if 'rfeat' in st and flow is None:
            with torch.autocast(lr.device.type, enabled=False):
                return flow_half(get_spynet(lr.device), lr.float(), st['prev'].float())
        return flow

    def step(self, lr, state, mv=None, aux=None, flow=None):
        sr, r, obs, fl = self._step_t(lr, state, self._flow(lr, state, flow))
        st = self._advance(state, lr, sr.clamp(0, 1), r, obs, fl)
        return sr, st, dict(mem=None, mem_prev=None)

    @staticmethod
    def _inputs(st, grad):
        # Keep the compiled signature stable as the detached burn-in bank fills with differentiable values.
        keys = ('prev', 'rfeat', 'out', 'bank', 'fls', 'hist')
        state = {k: st[k] for k in keys}
        if grad:
            for k in ('rfeat', 'out'):
                x = state[k]
                state[k] = x if x.requires_grad else x.detach().requires_grad_()
            state['bank'] = tuple(x if x.requires_grad else x.detach().requires_grad_() for x in state['bank'])
        return state

    def _sequence(self, lrs, flows, state, collect):
        st = self.init_state(lrs[:, 0]) if state is None else state
        outs = []
        for t, lr in enumerate(lrs.unbind(1)):
            if 'rfeat' not in st:
                sr, st, _ = self.step(lr, st)
            else:
                fl = self._flow(lr, st, None if flows is None else flows[:, t])
                fn = getattr(self, '_step_c', self._step_t)
                grad = self.training and self.ckpt and torch.is_grad_enabled()
                inputs = self._inputs(st, grad)
                sr, r, obs, fl = self._ck(fn, lr, inputs, fl) if grad else fn(lr, inputs, fl)
                st = self._advance(st, lr, sr.clamp(0, 1), r, obs, fl)
            if collect:
                outs.append(sr)
        return outs, st

    def forward(self, lrs, mvs=None, flows=None, state=None, return_state=False):
        outs, st = self._sequence(lrs, flows, state, collect=True)
        result = (torch.stack(outs, 1), [])
        return (*result, st) if return_state else result

    @torch.no_grad()
    def burn(self, lrs, mvs=None, flows=None):
        return detach_state(self._sequence(lrs, flows, None, collect=False)[1])

    def _step_spk(self, lr, st, flow, mask, states, cost_w):
        on = ch.CX.on
        ch.CX.on = True
        try:
            ch.reset_frame(states, mask, lr.shape[-2:], cost_w)
            res = self._step_t(lr, st, flow)
            return (*res, ch.CX.cost_soft, ch.CX.states_out)
        finally:
            ch.CX.on = on

    def _merge(self, st, sr, r, obs, mlo, v):
        sr, r = self._merge_lr(st, sr, r, mlo, v)
        obs = torch.where(mlo[:, :, ::2, ::2], obs, self._slide_half(st['bank'][0], v))
        return sr, r, obs

    @staticmethod
    def _merge_lr(st, sr, r, mlo, v):
        h, w = r.shape[-2:]
        sr = torch.where(up_mask(mlo, 4, 4 * h, 4 * w), sr, warp_int(st['out'], v, scale=4))
        r = torch.where(mlo, r, warp_int(st['rfeat'], v))
        return sr, r

    def gated_merge(self, st, st_d, mlo, v, x, out):
        r = torch.where(mlo, st_d['rfeat'], warp_int(st['rfeat'], v))
        obs = torch.where(mlo[:, :, ::2, ::2], st_d['bank'][0], self._slide_half(st['bank'][0], v))
        return dict(st_d, rfeat=r, bank=(obs, *st_d['bank'][1:]), out=out)

    def forward_spiking(self, lrs, mvs, tau=2.0, flows=None, force=None):
        h, w = lrs.shape[-2:]
        self.number_neurons()
        fz = _force_setup(self, force)
        soft, hard, dense, act = [], 0.0, 0.0, []
        ch.CX.on = True
        try:
            ref = lrs[:, 0]
            ch.reset_frame(None, None, (h, w))
            sr, st, _ = self.step(ref, self.init_state(ref))
            outs, states = [sr], ch.CX.states_out
            for t in range(1, lrs.shape[1]):
                lr, v = lrs[:, t], mvs[:, t]
                fl = self._flow(lr, st, None if flows is None else flows[:, t])
                ref_w = warp_int(ref, v)
                m = tile_mask(lr, ref_w, tau)
                act.append(m.float().mean())
                if fz is not None:
                    m = m | fz['f']
                states = ch.slide_states(states, v, (h, w))
                grad = self.training and self.ckpt and torch.is_grad_enabled()
                fn = self._ck if grad else lambda fn, *args: fn(*args)
                sr, r, obs, fh, cs, states = fn(self._step_spk, lr, self._inputs(st, grad), fl, m, states,
                                                 None if fz is None else fz['w'])
                hard += ch.CX.cost_hard
                dense += ch.CX.dense
                soft.append(cs / max(ch.CX.dense, 1.0))
                if fz is not None:
                    _force_frame(fz, m)
                mlo = up_mask(m, 4, h, w)
                sr, r, obs = self._merge(st, sr, r, obs, mlo, v)
                st = self._advance(st, lr, sr.clamp(0, 1), r, obs, fh)
                ref = torch.where(mlo, lr, ref_w)
                outs.append(sr)
        finally:
            ch.CX.on = False
        _force_done(self, fz, dense)
        return (torch.stack(outs, 1), [], torch.stack(soft).mean() if soft else sr.sum() * 0,
                float(hard) / max(dense, 1.0), float(torch.stack(act).mean()) if act else 0.0)

    def bank_ops(self, h, w):
        lr, half = h * w, (h // 2) * (w // 2)
        return dict(t1_plain=320 * lr, t1_offset=400 * lr, prev_output=192 * lr, inject=80 * lr,
                    pool_and_compose=(10 + 3 * 10) * half, align=4 * (512 + 64 + 32) * half)


def build_v8(_args=None):
    """R48 fixes the architecture; trainer arguments govern the training recipe."""
    return LiveVSR8()
