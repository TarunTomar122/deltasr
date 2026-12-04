"""R51 causal 4x VSR with one motion-aligned half-LR state."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import set_checkpoint_early_stop

from .flow import flow_warp
from .model import QIn, RB, conv, _inb
from .model6 import QDense
from .model8 import LiveVSR8
from .motion import warp_int


V9_BLOCK_DEFAULTS = dict(v9_fuse_blocks=8, v9_post_rb80=3)
NBR_TAPS = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


def add_v9_args(parser):
    parser.add_argument('--v9_fuse_blocks', type=int, default=V9_BLOCK_DEFAULTS['v9_fuse_blocks'],
                        help='number of v9 half-LR RB144 blocks')
    parser.add_argument('--v9_post_rb80', type=int, default=V9_BLOCK_DEFAULTS['v9_post_rb80'],
                        help='number of v9 RB80 blocks after injection')
    parser.add_argument('--v9_nbr', type=int, choices=(0, 1), default=0,
                        help='enable the v10 age-one neighbourhood head in v9')


def v9_block_counts(args):
    return tuple(args.get(key, default) for key, default in V9_BLOCK_DEFAULTS.items())


class LiveVSR9(LiveVSR8):
    c_hidden = 144
    zero_nbr = False  # replay ablation: keep the original centre, confidence and recurrent state

    def __init__(self, fuse_blocks=8, post_rb80=3, nbr=False):
        nn.Module.__init__(self)
        if fuse_blocks < 0 or post_rb80 < 0:
            raise ValueError('v9 block counts must be non-negative')
        self._init_lr_trunk(post_rb80)
        self.rec.extend(nn.Identity() for _ in range(3 - post_rb80))
        self.fuse_in = QIn(conv(464, 144, 1))
        self.fuse = nn.Sequential(*(RB(144) for _ in range(fuse_blocks)))
        self.gate = QDense(conv(464, 16, 1))
        nn.init.zeros_(self.gate.conv.weight)
        nn.init.constant_(self.gate.conv.bias, 0.75)
        self.fuse_out = QIn(conv(144, 320, 1))
        self._init_lr_head()
        self.nbr = QDense(conv(32, self.G_OFF * len(NBR_TAPS), 1)) if nbr else None
        if self.nbr is not None:
            nn.init.zeros_(self.nbr.conv.weight)
            nn.init.zeros_(self.nbr.conv.bias)

    def _t1(self, f, prev_r, prev_out, flm, chg):
        correction = self._nbr_read if self.nbr is not None and not self.zero_nbr else None
        return super()._t1(f, prev_r, prev_out, flm, chg, correction)

    def _nbr_read(self, prev_r, flm, off, conf, activation, chg):
        b, c, h, w = prev_r.shape
        g = self.G_OFF
        flow = (flm[:, None] + off.view(b, g, 2, h, w)).reshape(b * g, 2, h, w)
        values = prev_r.reshape(b * g, c // g, h, w)
        center = flow_warp(values, flow)
        weights = torch.tanh(self.nbr(activation).float()).reshape(b * g, len(NBR_TAPS), h, w) / len(NBR_TAPS)
        changed = chg[:, None].expand(b, g, 1, h, w).reshape(b * g, 1, h, w).bool()
        # Keep the samples and sum in the frame graph so Inductor can fuse the gather without a tap stack.
        delta = 0
        for i, (dx, dy) in enumerate(NBR_TAPS):
            tap = torch.stack((flow[:, 0] + dx, flow[:, 1] + dy), dim=1)
            weight = torch.where(changed & _inb(tap).bool(), weights[:, i:i + 1], 0)
            delta = delta + weight * (flow_warp(values, tap) - center)
        return (center + delta).reshape(b, c, h, w) * conf.repeat_interleave(c // g, 1)

    def _update_hidden(self, obs, previous, flow):
        valid = None
        if previous is None:
            b, _, h, w = obs.shape
            warped = obs.new_zeros(b, self.c_hidden, h, w)
        else:
            valid = _inb(flow).bool()
            warped = torch.where(valid, flow_warp(previous.float(), flow, padding_mode='zeros'), 0)
        inputs = torch.cat((obs, warped), 1)
        c = self.fuse(self.fuse_in(inputs))
        if valid is None:
            return c
        gate = torch.where(valid, self.gate(inputs).clamp(0, 1), 0)
        h = c + (gate.unsqueeze(2) * (warped - c).unflatten(1, (16, 9))).flatten(1, 2)
        return h.to(c.dtype)

    def _step_t(self, lr, state, flow):
        f = self.feat(F.leaky_relu(self.stem(lr), 0.1))
        reset = 'rfeat' not in state
        if reset:
            b, _, h, w = lr.shape
            full = f.new_zeros(b, 128, h, w)
            half_flow = None
        else:
            flm, chg, half_flow = self._masked_flow(lr, state['prev'], flow)
            full = torch.cat(self._t1(f, state['rfeat'], state['out'], flm, chg), 1)
        r = self._rec_start(f, full)
        obs = F.pixel_unshuffle(r, 2)
        hidden = self._update_hidden(obs, state.get('hidden'), half_flow)
        sr, r = self._rec_finish(lr, r + F.pixel_shuffle(self.fuse_out(hidden), 2))
        if reset and self.training:
            self._prime(f, r, obs, hidden)
        return sr, r, hidden, None

    @torch.no_grad()
    def _prime(self, f, r, obs, hidden):
        # Prime recurrent-only scales before entering a checkpointed frame.
        prime_nbr = self.nbr is not None and not getattr(self.nbr.aq, '_ready', False)
        if prime_nbr or not all(getattr(q, '_ready', False) for q in (self.oh1.aq, self.oh2.aq)):
            h = self._prime_t1(f, r)
            if prime_nbr:
                self.nbr.aq(h)
        if not getattr(self.gate.aq, '_ready', False):
            self.gate.aq(torch.cat((obs, hidden), 1))

    def _advance(self, st, lr, out, r, hidden, _):
        return dict(mem=None, t=st['t'] + 1, prev=lr, rfeat=r, out=out, hidden=hidden)

    @staticmethod
    def _inputs(st, grad):
        state = {k: st[k] for k in ('prev', 'rfeat', 'out', 'hidden')}
        if grad:
            for k in ('rfeat', 'out', 'hidden'):
                x = state[k]
                state[k] = x if x.requires_grad else x.detach().requires_grad_()
        return state

    def _ck(self, fn, *args, **kw):
        if self.recompute and fn is getattr(self, '_step_c', None):
            # Let the compiled call return so early-stop exceptions cannot retain its recomputed tensors.
            with set_checkpoint_early_stop(False):
                return super()._ck(fn, *args, **kw)
        return super()._ck(fn, *args, **kw)

    def _merge_hidden(self, st, hidden, mlo, v):
        return torch.where(mlo[:, :, ::2, ::2], hidden, self._slide_half(st['hidden'], v))

    def _merge(self, st, sr, r, hidden, mlo, v):
        sr, r = self._merge_lr(st, sr, r, mlo, v)
        return sr, r, self._merge_hidden(st, hidden, mlo, v)

    def gated_merge(self, st, st_d, mlo, v, x, out):
        r = torch.where(mlo, st_d['rfeat'], warp_int(st['rfeat'], v))
        hidden = self._merge_hidden(st, st_d['hidden'], mlo, v)
        return dict(st_d, rfeat=r, hidden=hidden, out=out)

    def fixed_ops(self, h, w):
        lr, half = h * w, (h // 2) * (w // 2)
        ops = dict(t1_plain=320 * lr, t1_offset=400 * lr, prev_output=192 * lr, inject=80 * lr,
                   pool=10 * half, sample=4 * 144 * half, valid=32 * half,
                   blend=3 * 144 * half, gate=4 * 16 * half)
        if self.nbr is not None:
            ops['t1_nbr'] = 8192 * lr
        return ops


def build_v9(args=None):
    args = args or {}
    return LiveVSR9(*v9_block_counts(args), nbr=bool(args.get('v9_nbr', 0)))
