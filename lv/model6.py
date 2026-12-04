"""LiveVSR6 is a track-and-pick streaming 4× upscaler.

Per frame t (LR 180x320; flows are current->previous at LR, zeroed on tiles whose input did not change, as v4):
  f      = feat(stem(lr_t))                                     v4's encoder: stem 3->48 + 2 RB(48)
  g_r    = r_{t-1} read in 4 groups at flm_t + off_i, scaled by conf_i (v4's offset head oh1/oh2, zero-initialised)
  g_o    = previous displayed output, quarter-pixel gather along 4 flm_t, pixel-unshuffled (48 planes; v4's out_q)
  ring   = values v (32 ch, 8-bit codes), LR RGB and masked flow of frames t-1..t-12, stored where computed, never
           re-warped (cleared by init_state: clip start / reset)
  track  = for each candidate age a in {2,3,4,6,8,12}: the composed flow G_a (v4's composition along the stored
           flows) refined by scripts/screen_carry.match_refine (5x5 RGB SAD of LR_t vs the stored LR_{t-a}, +-2 px,
           +-3 px for a >= 8, parabola sub-pixel; an exact integer match keeps its integer position); valid where
           frame t-a exists, the composed path stays in frame and the integer-refined position is in frame (the
           sub-pixel position is clamped into the frame). LR inputs only, no gradient, fp32.
  pick   = per pixel the 3 valid candidates with the lowest SAD residual (default; optional rank='learned': a learned
           key score, see __init__ / aux_rank_loss). Hysteresis: last frame's picks get a bonus of
           `hyst` (residual units) before ranking, so a pick changes only if another wins by that margin. Frozen: on
           tiles whose input did not change (the same tile mask as the flow masking) and whose previous 3 picks are all
           still valid, the picks are kept as they were. Ordered best-first by the current residual.
  reads  = v_{t-a} sampled once (bilinear) at p + refined G_a; per pick: 32 values + residual / sub-pixel phase
           (dx, dy) / age planes (108 planes) -> dense 1x1 108->48 (pick_red)
  r      = body(rec_in([f 48, g_r 72, g_o 48, picks 48]))      body A: 12 RB(72) at LR + context branch:
           after LR block 4 a 3x3 stride-2 72->96, 4 RB(96) at half resolution, 1x1 96->288 + pixel shuffle, added back
           before LR block 9 (stateless)
  sr_t   = up(r) + bicubic(lr_t)                                v4's up-head: 72->128, 32->64, 16->3
  v_t    = vq(write([f, r]))                                    dense 1x1 120->32, signed 8-bit codes (ActQ8)
Every conv input of encoder / offset head / rec_in / blocks / context / up is a QIn (10-bit codes, int8 weights,
learned-threshold charge neuron in forward_spiking); the two 1x1 heads (write, pick_red) are QDense: quantised input,
no neuron, priced dense (with rank='learned' also key_q / key_k). Flow, tracking, ranking and gathers are dense
(scripts/cost_v6.py prices them in full)."""
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .quant import QConv2d, ActQ, round_ste
from .model import LiveVSR, QIn, RB, conv, _inb, group_warp, _screen_carry, detach_state
from .motion import warp_int
from .gate import tile_mask, up_mask
from .flow import flow_warp
from .metrics_data import quantize_u8
from . import charge as ch

AMAX8 = 127
EXACT = 0.01          # match cost below this = exact integer match (SAD 0 + the match's tie term)
BIG = 1000.0          # ranking key of an invalid candidate (residuals are 0..~255 per pixel-channel)
_M6 = {'fn': None, 'multi': None}   # screen_carry.match_refine / match_refine_multi, resolved at build (never traced)
_PROF = {'on': False}  # bench_v6 --profile: torch.profiler ranges per stage (off: a null context, nothing traced)


def _rf(name):
    return torch.profiler.record_function(name) if _PROF['on'] else contextlib.nullcontext()


def _clamp_in(fl):
    """fl [B,2,H,W] (dx, dy) with p + fl(p) clamped into the frame [0, W-1] x [0, H-1]."""
    _, _, h, w = fl.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=fl.device, dtype=fl.dtype),
                            torch.arange(w, device=fl.device, dtype=fl.dtype), indexing='ij')
    return torch.stack([(gx[None] + fl[:, 0]).clamp(0, w - 1) - gx[None],
                        (gy[None] + fl[:, 1]).clamp(0, h - 1) - gy[None]], 1)


def _lsq8(x, s, g):
    s = s * g + (s - s * g).detach()
    return round_ste(x / s).clamp(-AMAX8, AMAX8) * s


class ActQ8(ActQ):
    """ActQ with signed 8-bit codes (the stored ring values). Same LSQ rule and first-batch initialisation."""

    def forward(self, x):
        if not self.q:
            return x
        x = x.float()
        if not getattr(self, '_ready', False):
            if bool(self.ready):
                self._ready = True
            elif self.training:
                if float(x.detach().abs().max()) == 0.0:
                    return x * 0
                with torch.no_grad():
                    self.step.fill_(float(2 * x.abs().mean() / AMAX8 ** 0.5) + 1e-6)
                    self.ready.fill_(True)
                self._ready = True
        s = self.step.abs() + 1e-6
        g = 1.0 / (x.numel() / x.shape[0] * AMAX8) ** 0.5
        return _lsq8(x, s, g)

    def codes(self, x):
        s = self.step.detach().abs() + 1e-6
        return (x.detach() / s).round().clamp(-AMAX8, AMAX8)


class QDense(nn.Module):
    """Quantised conv input WITHOUT a charge neuron (dense 1x1 heads; not a QIn, so lv.charge / the benches skip it)."""

    def __init__(self, c):
        super().__init__()
        self.aq = ActQ()
        self.conv = c

    def forward(self, x):
        return self.conv(self.aq(x).contiguous())


class QInD(nn.Module):
    """A QIn whose conv input carries NO charge neuron : quantised exactly as
    QIn with neurons off, priced dense. Same attributes and parameters as the QIn it replaces (aq, conv, theta: theta
    unused), so checkpoints load unchanged and the dense forward is bit-identical. Not a QIn: lv.charge, the benches
    and the cost ledgers skip it as a neuron and price its conv in full."""

    def forward(self, x):
        return self.conv(self.aq(x).contiguous())


NEURON_PLACES = ('all', 'r2', 'r2r3')


def _flat_keys(K):
    return K, K, K - 1   # vals, rgbs, fls


class _WriteLossStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, lr, state, trk, hr, margin_db):
        return self.model.step(lr, state, trk=trk, wloss=(hr, margin_db))


class LiveVSR6(LiveVSR):
    G_OFF = 4
    WRITE_LOSS_PREFIXES = ('write.', 'write_hr.', 'vq.', 'pick_red.')

    def __init__(self, c_f=48, n_feat=2, c_r=72, n_rec=12, up=(32, 16), c_h=32, max_off=4.0, c_v=32,
                 ages=(2, 3, 4, 6, 8, 12), n_pick=3, c_p=48, c_x=96, n_ctx=4, ctx_at=4, ctx_back=8, hyst=0.5,
                 radius_far=8, patch=5, rank='sad', c_k=16, hyst_l=0.5, match_impl='batched', neurons='all',
                 key_init='', state='', c_s=128, write_hr=0, slots='', near_max=4):
        nn.Module.__init__(self)
        assert c_r % self.G_OFF == 0 and all(a_ >= 2 for a_ in ages) and len(ages) >= n_pick
        assert 0 < ctx_at < ctx_back <= n_rec or n_ctx == 0
        self.wide = True                  # flow consumer: evaluation / gate / bench code keys live flow on this flag
        self.reads = self.flowfuse = False
        self.ages, self.K = tuple(int(a_) for a_ in ages), max(ages)
        self.radii = tuple(3 if a_ >= radius_far else 2 for a_ in self.ages)
        self.n_pick, self.hyst, self.patch = int(n_pick), float(hyst), int(patch)
        self.c_r, self.c_v, self.max_off = c_r, c_v, float(max_off)
        # ranking: 'sad'  or 'learned' (optional, 10k twin): a 16-ch key of the
        # current frame's encoder features against each candidate's stored key (8-bit, kept in the same ring entry as
        # its values: channels c_v..c_v+c_k), + an age bias - softplus(beta) x residual; trained only by the aux
        # cross-entropy toward the HR-oracle best candidate (aux_rank_loss; train.py --v6_aux_w)
        assert rank in ('sad', 'learned')
        self.rank, self.c_k, self.hyst_l = rank, (int(c_k) if rank == 'learned' else 0), float(hyst_l)
        sl_ = str(slots or '').strip().lower()
        key_init = key_init or ('sad' if sl_ == 'corrective' and rank == 'learned' else 'rand')
        # key_init : 'rand' = the first build (random key_q, softplus(beta) = ln 2,
        # hysteresis hyst_l in score units, scores clipped to +-100); 'sad' = ranking starts as SAD: key_q zero-init
        # (dot = 0), beta = 32 (softplus(32) == 32 exactly in fp32, torch's threshold 20), so score = age_bias (0) -
        # residual exactly and the selection key is SAD's key; hysteresis = hyst (residual units, as SAD) and the score
        # clip widened to +-BIG/2 (residuals reach 255; SAD's key is not clipped). Initialisation only: a checkpoint
        # loads its own key_q / beta. Forking a SAD checkpoint into rank 'learned' with key_init 'sad' picks exactly as
        # the parent at the fork step (scripts/test_v6_opts.py).
        assert key_init in ('rand', 'sad') and (key_init == 'rand' or rank == 'learned'), key_init
        self.key_init, self.score_clip = key_init, (BIG / 2 if key_init == 'sad' else 100.0)
        if key_init == 'sad':
            self.hyst_l = float(hyst)
        # slots . Both need n_pick 2; near =
        # ages <= near_max (4), far = the others. 'banded' (rank 'sad'): slot 1 = best near by SAD (hysteresis hyst),
        # slot 2 = best far by SAD (hysteresis hyst) wherever any far candidate is valid, else the best remaining near.
        # 'corrective': slot 1 = best near by SAD (fixed, as banded); slot 2 = the best remaining candidate of ANY age
        # (slot 1's excluded) by the learned score (rank 'learned', hysteresis hyst_l; with key_init 'sad' the score is
        # -residual, so the step-0 slot 2 == SAD's best remaining candidate); the score reads the stored ring keys
        # detached by default and its default aux target is the HR-error gain over slot 1
        # (aux_slot2_loss; logits = score / slot_temp). rank 'sad' + 'corrective' = the same slots with slot 2 by SAD
        # (the SAD-equivalent reference of a key_init 'sad' corrective model). Frozen tiles keep their picks as select();
        # banded: idx = [slot 1, slot 2]; corrective: idx = the two picks best first by SAD residual (the parent's order).
        # Fork parity (key_init 'sad', SAD parent; scripts/test_r42_slots.py): given the same history, the ordered
        # picks equal the parent's wherever slot 1 is the parent's SAD winner after hysteresis. A shared frozen pair
        # is also preserved. A different pick can change later recurrent state and SR even where later picks agree.
        assert sl_ in ('', 'top', 'banded', 'corrective'), slots
        self.slots = '' if sl_ in ('', 'top') else sl_
        self.near_max, self.slot_temp = int(near_max), 32.0
        if self.slots:
            nb_ = sum(1 for a_ in self.ages if a_ <= self.near_max)
            assert self.n_pick == 2 and nb_ >= 1, f'--v6_slots {self.slots}: n_pick 2 and >= 1 near age (<= {near_max})'
            assert self.slots != 'banded' or (rank == 'sad' and nb_ < len(self.ages)), "'banded': rank 'sad', >= 1 far age"
        self.c_store = c_v + self.c_k
        self.aux_on, self.aux_out = False, []   # aux_on: _step_t / forward also return / collect the scores
        self.key_train = False
        # match_r2 execution: 'batched' = screen_carry.match_refine_multi (offsets folded into the batch axis, one call
        # per radius; bit-identical to 'loop' = match_refine per age, scripts/test_v6.py)
        assert match_impl in ('batched', 'loop')
        self.match_impl = match_impl
        self.n_flat = 3 * self.K + 3                  # rfeat, out, hist, pick, K values, K LR frames, K-1 flows
        self.n_trk = 8 if rank == 'sad' else 5         # pretrack outputs passed into _step_t
        self.inline_track = False   # diagnostics (scripts/prof_train_v6.py): True = tracking inside the checkpointed /
        #                             compiled training function, as first built (same values; slow compile)
        self.ctx_at, self.ctx_back, self.n_ctx = ctx_at, ctx_back, n_ctx
        # diagnostics (all off = the model): blank every pick read / treat candidates older than N frames as invalid
        self.blank_picks, self.mask_age_gt, self.zero_off = False, 0, False
        self.stem = QIn(conv(3, c_f))
        self.feat = nn.Sequential(*[RB(c_f) for _ in range(n_feat)])
        self.oh1 = QIn(conv(c_f + c_r, c_h))
        self.oh2 = QIn(conv(c_h, 3 * self.G_OFF))
        nn.init.zeros_(self.oh2.conv.weight); nn.init.zeros_(self.oh2.conv.bias)
        self.out_q = ActQ(); self.out_q.step.data.fill_(1.0 / 255); self.out_q.ready.fill_(True)
        self.pick_red = QDense(conv(n_pick * (c_v + 4), c_p, 1))
        self.rec_in = QIn(conv(c_f + c_r + 48 + c_p, c_r))
        self.rec = nn.Sequential(*[RB(c_r) for _ in range(n_rec)])
        if n_ctx:
            self.ctx_in = QIn(QConv2d(c_r, c_x, 3, stride=2, padding=1))
            self.ctx = nn.Sequential(*[RB(c_x) for _ in range(n_ctx)])
            self.ctx_out = QIn(conv(c_x, 4 * c_r, 1))
        self.up1 = QIn(conv(c_r, 4 * up[0]))
        self.up2 = QIn(conv(up[0], 4 * up[1]))
        self.last = QIn(conv(up[1], 3))
        self.write = QDense(conv(c_f + c_r, c_v, 1))
        self.vq = ActQ8()
        if self.rank == 'learned':
            self.key_q = QDense(conv(c_f, self.c_k, 1))
            self.key_k = QDense(conv(c_f, self.c_k, 1))
            self.kq = ActQ8()
            self.age_bias = nn.Parameter(torch.zeros(len(self.ages)))
            self.beta = nn.Parameter(torch.zeros(()))
            if key_init == 'sad':
                nn.init.zeros_(self.key_q.conv.weight); nn.init.zeros_(self.key_q.conv.bias)
                self.beta.data.fill_(32.0)
        # ---- R4 / R5 options (off by default; registered after every existing module, so a default build,
        # its parameter order, random init and neuron numbering are unchanged, and a fork's new parameters come last)
        # state (R4, "light recurrent half-res state"): '' / 0 = off; 'ctx' = the context branch carries it (needs
        # n_ctx > 0): after ctx_in, u = ctx_in(x) + tanh(s_gate([u, S])) * S, S = the previous frame's stored state
        # warped to the current frame by the age-1 flow (flm at half resolution); the state stored for the next frame
        # is the context blocks' output, 8-bit (sq); N > 0 = an independent half-res branch (works with n_ctx 0): s_in
        # 3x3 stride-2 c_r->c_s after LR block ctx_at, the same gated warped state input, N RB(c_s), s_out 1x1
        # c_s->4 c_r + pixel shuffle added before LR block ctx_back. s_gate (and s_out) are zero-initialised: with the
        # gate at zero the state contributes nothing (exactly), so the branch starts stateless; with s_out at zero a
        # fork of a model without the branch gives its parent's output exactly at the fork step. Cleared by
        # init_state (reset / clip start); the state's input quantiser is primed from frame-0 statistics.
        st_ = str(state).strip().lower()
        self.s_mode = None if st_ in ('', '0', 'none') else ('ctx' if st_ == 'ctx' else 'branch')
        self.n_sst = 1 if self.s_mode else 0
        prefixes = []
        if self.s_mode == 'ctx':
            assert n_ctx > 0, "state 'ctx' needs the context branch (n_ctx > 0)"
            self.c_s = c_x
        elif self.s_mode == 'branch':
            n_s = int(st_)
            assert n_s > 0 and 0 < ctx_at < ctx_back < n_rec, (state, ctx_at, ctx_back, n_rec)
            self.c_s = int(c_s)
            self.s_in = QIn(QConv2d(c_r, self.c_s, 3, stride=2, padding=1))
            self.s_blk = nn.Sequential(*[RB(self.c_s) for _ in range(n_s)])
            self.s_out = QIn(conv(self.c_s, 4 * c_r, 1))
            nn.init.zeros_(self.s_out.conv.weight); nn.init.zeros_(self.s_out.conv.bias)
            prefixes += ['s_in.', 's_blk.', 's_out.']
        if self.s_mode:
            self.s_gate = QIn(conv(2 * self.c_s, self.c_s, 1))
            nn.init.zeros_(self.s_gate.conv.weight); nn.init.zeros_(self.s_gate.conv.bias)
            self.sq = ActQ8()
            prefixes += ['s_gate.', 'sq.']
        # write_hr (R5, "HR detail in the write head"): the stored values also read pixel_unshuffle(4) of the up head's
        # 4x features (after up2 + shuffle + leaky ReLU: up[1] x 16 planes at LR) through a dense 1x1 (write_hr),
        # added to write([f, r]) before vq. Zero-initialised: step 0 == the model without it.
        self.write_hr_on = bool(int(write_hr))
        if self.write_hr_on:
            self.write_hr = QDense(conv(16 * up[1], c_v, 1))
            nn.init.zeros_(self.write_hr.conv.weight); nn.init.zeros_(self.write_hr.conv.bias)
            prefixes += ['write_hr.']
        self.n_flat += self.n_sst                     # (+ the stored half-res state, last)
        self.n_out = 5 + self.n_sst                   # _step_t outputs before the optional aux scores
        if self.slots == 'corrective' and self.rank == 'learned':   # r42: the key heads are the parts new at a fork
            prefixes += ['key_q.', 'key_k.', 'kq.', 'age_bias', 'beta']   # of a SAD checkpoint (two-group LR, preflight)
        self.new_param_prefixes = tuple(prefixes)
        self.neurons = 'all'
        self.set_neuron_place(neurons)
        _M6['fn'] = _screen_carry().match_refine
        _M6['multi'] = _screen_carry().match_refine_multi

    def set_neuron_place(self, place):
        """Charge-neuron placement : 'all' = a neuron on every QIn conv input ;
        'r2' = none on the two HR-resolution inputs (up2 at 2x, last at 4x); 'r2r3' = r2 + one neuron per residual block
        of the LR trunk and the context branch (at the block input, c1); c2 of those blocks has none. Inputs without a
        neuron are QInD (quantised, priced dense). The dense forward is the same for every placement. Reversible."""
        assert place in NEURON_PLACES, place
        drop = set()
        if place in ('r2', 'r2r3'):
            drop |= {self.up2, self.last}
        if place == 'r2r3':
            drop |= {b.c2 for b in self.rec} | ({b.c2 for b in self.ctx} if self.n_ctx else set())
            drop |= {b.c2 for b in self.s_blk} if self.s_mode == 'branch' else set()
        for q in [m for m in self.modules() if isinstance(m, (QIn, QInD))]:
            if q in drop and isinstance(q, QIn):
                q.__class__ = QInD
            elif q not in drop and isinstance(q, QInD):
                q.__class__ = QIn
        self.neurons = place
        self.number_neurons()

    # ------------------------------------------------------------------------------------------------ state
    def init_state(self, lr0):
        return dict(mem=None, t=0)

    def _advance(self, st, r, v, flm, lr, out, pick, sst=None):
        """State after this frame: r / out become the t-1 entries; the ring (values, LR RGB, flows) shifts by one;
        (R4) sst = the stored half-res state."""
        K = self.K
        if st.get('rfeat') is None:      # first frame after a reset: empty ring
            B, _, H, W = r.shape
            vals = [v] + [torch.zeros_like(v) for _ in range(K - 1)]
            rgbs = [lr] + [torch.zeros_like(lr) for _ in range(K - 1)]
            fls = [torch.zeros(B, 2, H, W, device=r.device, dtype=torch.float32) for _ in range(K - 1)]
            hist = torch.ones(B, device=r.device)
        else:
            vals = [v] + list(st['vals'])[:K - 1]
            rgbs = [lr] + list(st['rgbs'])[:K - 1]
            fls = [flm] + list(st['fls'])[:K - 2]
            hist = (st['hist'] + 1).clamp(max=float(K))
        d = dict(mem=None, t=st.get('t', 0) + 1, prev=lr, rfeat=r, out=out, hist=hist, pick=pick, vals=vals,
                 rgbs=rgbs, fls=fls)
        if self.n_sst:
            d['sst'] = sst
        return d

    def _flat(self, st):
        return (st['rfeat'], st['out'], st['hist'], st['pick'], *st['vals'], *st['rgbs'], *st['fls']) + \
            ((st['sst'],) if self.n_sst else ())

    def _unflat(self, args):
        K = self.K
        rfeat, out, hist, pick = args[:4]
        ring = args[4:]
        vals, rgbs, fls = list(ring[:K]), list(ring[K:2 * K]), list(ring[2 * K:3 * K - 1])
        d = dict(mem=None, t=1, prev=rgbs[0], rfeat=rfeat, out=out, hist=hist, pick=pick, vals=vals, rgbs=rgbs,
                 fls=fls)
        if self.n_sst:
            d['sst'] = ring[3 * K - 1]
        return d

    # ------------------------------------------------------------------------------------------------ parts
    def _t1(self, f, prev_r, prev_out, flm, chg, correction=None):
        """v4's age-1 read: offset-group gather of r_{t-1} and the quarter-pixel previous-output gather."""
        g0 = self.up1.aq(flow_warp(prev_r, flm))
        h = F.leaky_relu(self.oh1(torch.cat([f, g0], 1)), 0.1)
        o = self.oh2(h)
        n2 = 2 * self.G_OFF
        off = self.max_off * torch.tanh(o[:, :n2] / self.max_off) * chg
        conf = 1 + (2 * torch.sigmoid(o[:, n2:]) - 1) * chg
        if self.zero_off:
            off, conf = off * 0, conf * 0 + 1
        read = (group_warp(prev_r, flm, off, conf, self.G_OFF) if correction is None
                else correction(prev_r, flm, off, conf, h, chg))
        g_r = self.up1.aq(read)
        fl4 = F.interpolate(flm, scale_factor=4, mode='nearest') * 4
        g_o = self.out_q(F.pixel_unshuffle(flow_warp(prev_out, fl4), 4))
        return g_r, g_o

    @torch.no_grad()
    def track(self, lr, flm, chg, hist, rgbs, fls, prev_pick):
        """Tracking + SAD ranking from LR inputs only (no gradient, fp32). Returns dict: g [nc] refined flows, valid
        [B,nc,H,W], res [B,nc,H,W] (mean |RGB diff| per pixel-channel, 0-255), pick [B,nc,H,W] 0/1 (3 per pixel),
        idx [B,n_pick,H,W] (picked candidates, best first), frozen [B,1,H,W]."""
        tr = self.candidates(lr, flm, hist, rgbs, fls)
        with torch.autocast(lr.device.type, enabled=False), _rf('rank'):
            valid, res = tr['valid'], tr['res']
            nc = len(self.ages)
            tb = torch.arange(nc, device=lr.device, dtype=res.dtype).view(1, nc, 1, 1)
            key = torch.where(valid > 0, res + 1e-3 * tb, BIG + tb)
            if self.slots:   # r42 banded / corrective (rank 'sad': slot 2 by SAD as well)
                sel = self.select_slots(key, key, valid, chg, prev_pick, self.hyst, self.hyst)
            else:
                sel = self.select(key, valid, chg, prev_pick, self.hyst)
            tr['pick'], tr['idx'], tr['frozen'] = sel['pick'], sel['idx'], sel['frozen']
        return tr

    @torch.no_grad()
    def select(self, key, valid, chg, prev_pick, hyst):
        """Top-n_pick by key (lower = better; invalid >= BIG) after a hysteresis bonus `hyst` for last frame's picks;
        frozen where the tile is unchanged and the previous picks are all still valid; idx ordered best first."""
        nc = key.shape[1]
        tb = torch.arange(nc, device=key.device, dtype=key.dtype).view(1, nc, 1, 1)
        new = torch.zeros_like(key).scatter_(1, torch.topk(key - hyst * prev_pick, self.n_pick, 1,
                                                           largest=False).indices, 1.0)
        keep = (chg == 0) & ((prev_pick * valid).sum(1, keepdim=True) == self.n_pick)
        pick = torch.where(keep, prev_pick, new)
        idx = torch.topk(torch.where(pick > 0, key, 2 * BIG + tb), self.n_pick, 1, largest=False).indices
        return dict(pick=pick, idx=idx, frozen=keep)

    @torch.no_grad()
    def select_slots(self, key1, key2, valid, chg, prev_pick, h1, h2):
        """r42 slots (n_pick 2; keys lower = better, invalid >= BIG). Slot 1 = argmin over near ages of key1 - h1 x
        prev_pick. Slot 2: 'banded' = argmin of key1 - h1 x prev_pick over the far ages where any far candidate is valid,
        else over the remaining near ones; 'corrective' = argmin of key2 - h2 x prev_pick over every candidate but slot
        1. Frozen (unchanged tile, both previous picks valid): picks kept as select(); slot1 is the kept near candidate
        with the lowest key1. idx is [slot 1, slot 2] for 'banded' and ordered by key1 as in select() for 'corrective'."""
        nc = key1.shape[1]
        tb = torch.arange(nc, device=key1.device).view(1, nc, 1, 1)
        tbf = tb.to(key1.dtype)
        near = torch.tensor([a_ <= self.near_max for a_ in self.ages], device=key1.device).view(1, nc, 1, 1)
        out_ = 4 * BIG + tbf                                         # excluded: above every candidate (invalid ~BIG)
        k1 = key1 - h1 * prev_pick
        s1 = torch.where(near, k1, out_).argmin(1, keepdim=True)
        if self.slots == 'banded':
            far_ok = ((valid > 0) & ~near).any(1, keepdim=True)
            s2 = torch.where(torch.where(far_ok, ~near, near) & (tb != s1), k1, out_).argmin(1, keepdim=True)
        else:
            # Match select() on exact ties at SAD init, including ties for the last place in its top two.
            best, second = torch.topk(key2 - h2 * prev_pick, 2, 1, largest=False).indices.split(1, dim=1)
            s2 = torch.where(best == s1, second, best)
        new = torch.zeros_like(key1).scatter_(1, s1, 1.0).scatter_(1, s2, 1.0)
        keep = (chg == 0) & ((prev_pick * valid).sum(1, keepdim=True) == self.n_pick)
        pick = torch.where(keep, prev_pick, new)
        on = pick > 0
        i1 = torch.where(on, key1 + torch.where(near, 0.0, 2 * BIG), 8 * BIG + tbf).argmin(1, keepdim=True)
        slot1 = torch.where(keep, i1, s1)
        if self.slots == 'corrective':   # the two picks best first by key1 (SAD residual), exactly as select() orders
            # them: a fork of a SAD parent then feeds pick_red the parent's order wherever the pick sets agree
            idx = torch.topk(torch.where(on, key1, 2 * BIG + tbf), 2, 1, largest=False).indices
        else:
            i2 = torch.where(on & (tb != i1), tbf, 8 * BIG + tbf).argmin(1, keepdim=True)
            idx = torch.where(keep, torch.cat([i1, i2], 1), torch.cat([s1, s2], 1))
        return dict(pick=pick, idx=idx, frozen=keep, slot1=slot1)

    @torch.no_grad()
    def candidates(self, lr, flm, hist, rgbs, fls):
        """The candidate reads: composed flow per age refined by match_r2; validity; SAD residual (LR only, fp32)."""
        match = _M6['fn']
        B, _, H, W = lr.shape
        with torch.autocast(lr.device.type, enabled=False):
            lr, flm = lr.float(), flm.float()
            with _rf('flow_compose'):
                gk, ok = flm, _inb(flm)
                comp = {}
                if 1 in self.ages:   # eval-only age-set swap (scripts/mech_v6.py --age_sets; the constructor needs
                    #                  ages >= 2): age 1 = the masked current->previous flow, frame t-1 = ring entry 0
                    comp[1] = (gk, ok * (hist >= 1).to(ok.dtype).view(B, 1, 1, 1))
                for k in range(2, self.K + 1):
                    gk = gk + flow_warp(fls[k - 2].float(), gk)
                    ok = ok * _inb(gk)
                    if k in self.ages:
                        comp[k] = (gk, ok * (hist >= k).to(ok.dtype).view(B, 1, 1, 1))
            with _rf('match'):
                if self.match_impl == 'batched':
                    mres = _M6['multi'](lr, [rgbs[a_ - 1].float() for a_ in self.ages], [comp[a_][0] for a_ in self.ages],
                                        list(self.radii), self.patch)
                else:
                    mres = [match(lr, rgbs[a_ - 1].float(), comp[a_][0], R, self.patch, return_cost=True)
                            for a_, R in zip(self.ages, self.radii)]
            gs, vs, rs = [], [], []
            P2 = 3.0 * self.patch * self.patch
            for (a_, R), (gi, g_, c0) in zip(zip(self.ages, self.radii), mres):
                okk = comp[a_][1]
                # an exact integer match (SAD 0; c0 holds only the tie term <= 6e-3) keeps the integer position: the
                # parabola of an asymmetric V-shaped cost would move still content off its pixel
                g_ = torch.where(c0 < EXACT, gi, g_)
                # valid where the INTEGER match lies in frame; the sub-pixel step (<= 0.5 px) is clamped into the frame
                # instead of invalidating the border pixels it pushes out (G0 screen: ~2.8% of border pixels)
                v_ = okk * _inb(gi)
                g_ = _clamp_in(g_)
                if self.mask_age_gt and a_ > self.mask_age_gt:
                    v_ = v_ * 0
                gs.append(g_); vs.append(v_); rs.append(c0 / P2)
        return dict(g=gs, valid=torch.cat(vs, 1), res=torch.cat(rs, 1))

    def _sample(self, tr, vals):
        """Every candidate's stored ring entry (values [+ key]) sampled once at its refined position: [B,nc,C,H,W]."""
        nc, B = len(self.ages), vals[0].shape[0]
        H, W = vals[0].shape[-2:]
        g = torch.cat(tr['g'])                                                  # [nc*B, 2, H, W]
        return flow_warp(torch.cat([vals[a_ - 1] for a_ in self.ages]).float(), g).view(nc, B, -1, H, W).transpose(0, 1)

    def _score(self, f, sk, res):
        """Learned ranking score [B,nc,H,W] (higher = better): <key_q(f), stored key> / sqrt(c_k) + age bias -
        softplus(beta) x residual / 32."""
        q = self.key_q(f).float()
        dot = (q[:, None] * sk).sum(2) / self.c_k ** 0.5
        return dot + self.age_bias.view(1, -1, 1, 1) - F.softplus(self.beta) * (res / 32)

    def _pick_input(self, tr, vals, sall=None, far_grad=None):
        """The 108 pick planes: per pick (best first) 32 values sampled once at the refined position, then residual /
        sub-pixel phase (dx, dy) / age planes. Invalid picks: values 0, residual 1, phase 0, age 0."""
        nc, B = len(self.ages), vals[0].shape[0]
        H, W = vals[0].shape[-2:]
        valid = tr['valid']
        if self.blank_picks:
            valid = valid * 0
        g = torch.cat(tr['g'])                                                  # [nc*B, 2, H, W]
        if sall is None:
            sv = flow_warp(torch.cat([vals[a_ - 1] for a_ in self.ages]).float(), g).view(nc, B, self.c_v, H, W)
            sv = sv.transpose(0, 1) * valid[:, :, None]                        # [B, nc, C, H, W]
        else:   # learned ranking: the values part of the entries already sampled for the scores
            sv = sall[:, :, :self.c_v] * valid[:, :, None]
        with torch.no_grad():
            ph = (g - torch.round(g)).view(nc, B, 2, H, W).transpose(0, 1)    # sub-pixel phase in [-0.5, 0.5]
            age = torch.tensor([a_ / float(self.K) for a_ in self.ages], device=g.device).view(1, nc, 1, 1)
            vb = valid > 0
            planes = torch.stack([torch.where(vb, (tr['res'] / 32).clamp(0, 1), torch.ones_like(valid)),
                                  torch.where(vb, ph[:, :, 0], torch.zeros_like(valid)),
                                  torch.where(vb, ph[:, :, 1], torch.zeros_like(valid)),
                                  torch.where(vb, age.expand_as(valid), torch.zeros_like(valid))], 2)
        idx = tr['idx'][:, :, None]
        pv = torch.gather(sv, 1, idx.expand(B, self.n_pick, self.c_v, H, W))
        if far_grad is not None:
            far = pv[:, 1:2]
            pv = torch.cat((pv[:, :1].detach(), torch.where(far_grad[:, :, None], far, far.detach()),
                            pv[:, 2:].detach()), 1)
        pp = torch.gather(planes, 1, idx.expand(B, self.n_pick, 4, H, W)).reshape(B, -1, H, W)
        return torch.cat([pv.reshape(B, -1, H, W), pp], 1)

    def _gated(self, u, hs):
        """R4: u + tanh(s_gate([u, hs])) * hs (hs None: first frame after a reset, no state: u; with the gate at zero
        the sum is u exactly). On the first training frame the gate's input quantiser is primed from [u, the stored
        state of that frame] (it first sees data at frame 1, inside the checkpointed / compiled step)."""
        if hs is None:
            return u
        return u + torch.tanh(self.s_gate(torch.cat([u, hs.to(u.dtype)], 1))) * hs.to(u.dtype)

    def _prime_gate(self, u, sst):
        q = self.s_gate.aq
        if self.training and not (getattr(q, '_ready', False) or bool(q.ready)):
            with torch.no_grad():
                q(torch.cat([u, sst.to(u.dtype)], 1))

    def _body(self, x, hs=None):
        """LR trunk + context branch (+ R4 state branch). hs: the previous stored state warped to this frame (None =
        none: first frame or state off). Returns (x, the state to store or None)."""
        c = s = sst = None
        for i, b in enumerate(self.rec):
            if self.n_ctx and i == self.ctx_at:
                with _rf('context'):
                    if self.s_mode == 'ctx':
                        u = self.ctx_in(x)
                        h = self.ctx(self._gated(u, hs))
                        sst = self.sq(h)
                        if hs is None:
                            self._prime_gate(u, sst)
                        c = F.pixel_shuffle(self.ctx_out(h), 2)
                    else:
                        c = F.pixel_shuffle(self.ctx_out(self.ctx(self.ctx_in(x))), 2)
            if self.s_mode == 'branch' and i == self.ctx_at:
                with _rf('state'):
                    u = self.s_in(x)
                    h = self.s_blk(self._gated(u, hs))
                    sst = self.sq(h)
                    if hs is None:
                        self._prime_gate(u, sst)
                    s = F.pixel_shuffle(self.s_out(h), 2)
            if self.n_ctx and i == self.ctx_back:
                x = x + c
            if self.s_mode == 'branch' and i == self.ctx_back:
                x = x + s
            with _rf('lr_blocks'):
                x = b(x)
        return x, sst

    def _state_read(self, state, flm):
        """R4: the stored half-res state warped to the current frame by the age-1 flow at half resolution."""
        flh = F.avg_pool2d(flm.float(), 2) * 0.5
        return flow_warp(state['sst'].float(), flh)

    def _prime(self, f, r, v):
        """Initialise the quantisers whose paths first see data at frame >= 1 (offset head, pick reduction) from
        frame-0 statistics, so no quantiser initialises inside a checkpointed / compiled step."""
        for q in self.modules():   # quantisers initialised at build (out_q) or earlier: python flag now, not inside a
            if isinstance(q, ActQ) and bool(q.ready):   # compiled step (a tensor -> bool there breaks the graph)
                q._ready = True
        qs = [self.oh1.aq, self.oh2.aq, self.pick_red.aq] + ([self.key_q.aq] if self.rank == 'learned' else [])
        if all(getattr(q, '_ready', False) or bool(q.ready) for q in qs):
            return
        with torch.no_grad():
            g = self.up1.aq(r)
            h = self.oh1.conv(self.oh1.aq(torch.cat([f, g], 1)).contiguous())
            self.oh2.aq(F.leaky_relu(h, 0.1))
            B, _, H, W = v.shape
            pl = torch.cat([torch.full((B, 1, H, W), 0.25, device=v.device), torch.zeros(B, 2, H, W, device=v.device),
                            torch.full((B, 1, H, W), 0.5, device=v.device)], 1)
            self.pick_red.aq(torch.cat([v[:, :self.c_v].float()] * self.n_pick + [pl] * self.n_pick, 1))
            if self.rank == 'learned':
                self.key_q.aq(f)

    # ------------------------------------------------------------------------------------------------ step
    @torch.no_grad()
    def pretrack(self, lr, flow, state):
        """The LR-only, weight-free part of a recurrent frame (no gradient): changed-tile mask, masked flow, tracking
        (+ the SAD selection). Computed OUTSIDE the checkpointed / compiled per-frame training function (forward, burn,
        forward_spiking) and passed in, so neither compiles nor recomputes it. Tuple of n_trk tensors: chg, flm, refined
        flows [B,nc,2,H,W], valid, res (+ pick, idx, frozen for rank 'sad')."""
        B, _, H, W = lr.shape
        if flow is None:
            flow = torch.zeros(B, 2, H, W, device=lr.device, dtype=torch.float32)
        with _rf('t1_mask'):
            chg = up_mask(tile_mask(lr, state['rgbs'][0], 0.0, 4, 0), 4, H, W).to(flow.dtype)
            flm = flow * chg
        if self.rank == 'sad':
            tr = self.track(lr, flm, chg, state['hist'], state['rgbs'], state['fls'], state['pick'])
            return (chg, flm, torch.stack(tr['g'], 1), tr['valid'], tr['res'], tr['pick'], tr['idx'], tr['frozen'])
        tr = self.candidates(lr, flm, state['hist'], state['rgbs'], state['fls'])
        return (chg, flm, torch.stack(tr['g'], 1), tr['valid'], tr['res'])

    @torch.no_grad()
    def _write_loss_picks(self, tr, key, hr, margin_db):
        """HR oracle replay picks and the LR loss mask. HR contains only the supervised frames."""
        idx, valid = tr['idx'], tr['valid'] > 0
        t = hr.shape[1] - 1
        ages = torch.tensor(self.ages, device=hr.device).view(1, -1, 1, 1)
        valid = valid & (ages <= t)  # a replay's far write must be inside the gradient window
        near = valid & (ages <= self.near_max)
        far = valid & (ages > self.near_max)
        picked_near = near.gather(1, idx)
        first_near = idx.gather(1, picked_near.int().argmax(1, keepdim=True))
        if 'slot1' in tr:
            first_near = torch.where(near.gather(1, tr['slot1']), tr['slot1'], first_near)
        best_near = key.masked_fill(~near, float('inf')).argmin(1, keepdim=True)
        has_near = near.any(1, keepdim=True)
        s1 = torch.where(picked_near.any(1, keepdim=True), first_near,
                         torch.where(has_near, best_near, idx[:, :1]))
        gt = hr[:, t].double()
        scores = []
        with torch.autocast(hr.device.type, enabled=False):
            for age, flow in zip(self.ages, tr['g']):
                if age > t:
                    scores.append(torch.full_like(gt[:, :1, ::4, ::4], -float('inf')))
                    continue
                warped = flow_warp(hr[:, t - age].float(), up_hr(flow.float()))
                mse = F.avg_pool2d(((quantize_u8(warped).double() - gt) ** 2).mean(1, keepdim=True), 4)
                scores.append(10 * torch.log10(1.0 / mse.clamp_min((1.0 / 255) ** 2 / 96)))
        psnr = torch.cat(scores, 1)
        # Resolve identical HR scores by age, like the diagnostic's youngest-first candidate order.
        best_far = psnr.masked_fill(~far, -float('inf')).amax(1, keepdim=True)
        s2 = ages.expand_as(valid).masked_fill(~far | (psnr != best_far), self.K + 1).argmin(1, keepdim=True)
        has_far = far.any(1, keepdim=True)
        other = torch.where(idx[:, :1] == s1, idx[:, 1:2], idx[:, :1])
        s2 = torch.where(has_far, s2, other)
        best_near_psnr = psnr.masked_fill(~near, -float('inf')).amax(1, keepdim=True)
        mask = has_near & has_far & (best_far - best_near_psnr >= margin_db)
        if self.n_pick > 2:
            order = torch.arange(self.n_pick, device=idx.device).view(1, -1, 1, 1)
            order = order + self.n_pick * ((idx == s1) | (idx == s2))
            idx = idx.gather(1, order.argsort(1)[:, :self.n_pick - 2])
        else:
            idx = idx[:, :0]
        return torch.cat((s1, s2, idx), 1), has_far, mask

    def _write_values(self, f, r, x=None):
        values = self.write(torch.cat([f, r], 1))
        if self.write_hr_on:
            values = values + self.write_hr(F.pixel_unshuffle(x, 4))
        return self.vq(values)

    def write_loss_replay(self, lr, incoming, trk, hr, margin_db, write_inputs=None):
        state = detach_state(incoming)
        if write_inputs is None:
            state['vals'] = incoming['vals']
            sr, _, info = self.step(lr, state, trk=trk, wloss=(hr, margin_db))
        else:
            # Rebuild just the live far writes on detached features, cutting the path into their earlier trunks.
            for age, features in write_inputs.items():
                values = self._write_values(*features)
                stored = state['vals'][age - 1]
                # Use the original ring values even when the training write used compiled kernels.
                values = stored[:, :self.c_v] + (values - values.detach())
                if self.rank == 'learned':
                    values = torch.cat([values, stored[:, self.c_v:]], 1)
                state['vals'][age - 1] = values
            replay = _WriteLossStep(self)
            detached = {f'model.{name}': param.detach() for name, param in self.named_parameters()
                        if not name.startswith('pick_red.')}
            sr, _, info = torch.func.functional_call(replay, detached, (lr, state, trk, hr, margin_db))
        return sr, info['wloss_mask']

    def step(self, lr, state, mv=None, aux=None, flow=None, trk=None, *, wloss=None, capture_write=False):
        with _rf('encoder'):
            f = F.leaky_relu(self.stem(lr), 0.1)
            f = self.feat(f)
        B, _, H, W = lr.shape
        assert H % 2 == 0 and W % 2 == 0, 'LiveVSR6: even LR size (half-resolution context branch)'
        first = state.get('rfeat') is None
        nc = len(self.ages)
        tr = None
        if first:
            extra = [torch.zeros(B, self.rec_in.conv.in_channels - f.shape[1], H, W, device=lr.device, dtype=f.dtype)]
            flm = torch.zeros(B, 2, H, W, device=lr.device, dtype=torch.float32)
            pick = torch.zeros(B, nc, H, W, device=lr.device, dtype=torch.float32)
        else:
            if trk is None:   # (the bench / eval step: tracking inline)
                trk = self.pretrack(lr, flow, state)
            chg, flm = trk[0], trk[1]   # unchanged tiles read the previous frame unmoved: still content stays locked
            tr = dict(g=list(trk[2].unbind(1)), valid=trk[3], res=trk[4])
            if self.rank == 'sad':
                tr['pick'], tr['idx'], tr['frozen'] = trk[5], trk[6], trk[7]   # (no dict.update: graph break)
            with _rf('t1_read'):
                g_r, g_o = self._t1(f, state['rfeat'], state['out'], flm, chg)
            if self.rank == 'sad':
                sall = None
            else:
                with _rf('reads'):
                    sall = self._sample(tr, state['vals'])
                with _rf('rank'):
                    sk_ = sall[:, :, self.c_v:]
                    if self.slots == 'corrective' and not self.key_train:
                        sk_ = sk_.detach()
                    score = self._score(f, sk_, tr['res'])
                    with torch.no_grad():
                        nc_ = len(self.ages)
                        tb = torch.arange(nc_, device=lr.device, dtype=torch.float32).view(1, nc_, 1, 1)
                        key = torch.where(tr['valid'] > 0, (-score.detach().float()).clamp(-self.score_clip, self.score_clip)
                                          + 1e-3 * tb, BIG + tb)
                        if self.slots == 'corrective':   # slot 1 by SAD (fixed), slot 2 by the learned key
                            ksad = torch.where(tr['valid'] > 0, tr['res'].float() + 1e-3 * tb, BIG + tb)
                            sel = self.select_slots(ksad, key, tr['valid'], chg, state['pick'], self.hyst, self.hyst_l)
                            tr['slot1'] = sel['slot1']
                            key = ksad
                        else:
                            sel = self.select(key, tr['valid'], chg, state['pick'], self.hyst_l)
                        tr['pick'], tr['idx'], tr['frozen'] = sel['pick'], sel['idx'], sel['frozen']
                tr['score'] = score
            pick = tr['pick']
            far_grad = None
            if wloss is not None:
                if self.rank == 'sad':
                    tb = torch.arange(nc, device=lr.device).view(1, nc, 1, 1)
                    key = tr['res'] + 1e-3 * tb
                    if self.slots:
                        sad = torch.where(tr['valid'] > 0, key, BIG + tb)
                        tr['slot1'] = self.select_slots(sad, sad, tr['valid'], chg, state['pick'],
                                                        self.hyst, self.hyst)['slot1']
                tr['idx'], far_grad, loss_mask = self._write_loss_picks(tr, key, *wloss)
            with _rf('reads'):
                pin = (self._pick_input(tr, state['vals'], sall) if far_grad is None else
                       self._pick_input(tr, state['vals'], sall, far_grad))
            with _rf('pick_reduce'):
                pr = self.pick_red(pin)
            extra = [g_r, g_o, pr]
        with _rf('rec_in'):
            r0 = self.rec_in(torch.cat([f] + extra, 1))
        hs = None
        if self.n_sst and not first:
            with _rf('state_read'):
                hs = self._state_read(state, flm)
        r, sst = self._body(r0, hs)
        with _rf('up_head'):
            x = F.leaky_relu(F.pixel_shuffle(self.up1(r), 2), 0.1)
            x = F.leaky_relu(F.pixel_shuffle(self.up2(x), 2), 0.1)
            sr = self.last(x) + F.interpolate(lr, scale_factor=4, mode='bicubic', align_corners=False)
        if wloss is not None:
            return sr, state, dict(wloss_mask=loss_mask)
        with _rf('write'):
            v = self._write_values(f, r, x)
            if self.rank == 'learned':   # the stored entry: values + this frame's key (encoder features only)
                v = torch.cat([v, self.kq(self.key_k(f))], 1)
        if first and self.training:
            self._prime(f, r, v)
        info = dict(mem=None, mem_prev=None, track=tr)
        if capture_write:
            info['write_inputs'] = (f.detach(), r.detach()) + ((x.detach(),) if self.write_hr_on else ())
        if self.aux_on and tr is not None and 'score' in tr:
            info['aux'] = (tr['score'], torch.stack(tr['g'], 1).detach(), tr['valid'])
            if self.slots == 'corrective':
                s1 = tr['slot1']
                i1, i2 = tr['idx'].split(1, dim=1)
                s2 = torch.where(i1 == s1, i2, i1)
                info['aux'] = info['aux'] + (s1.float(), s2.float())
        return sr, self._advance(state, r, v, flm, lr, sr.clamp(0, 1), pick, sst), info

    def _step_t(self, lr, flow, *args, capture_write=False):
        """Per-frame function of training (checkpointed / compiled): args = the flat state (n_flat tensors) [+ the
        pretrack tuple; absent = tracking inline]."""
        n = self.n_flat
        sr, s2, info = self.step(lr, self._unflat(args[:n]), None, None, flow, args[n:] if len(args) > n else None,
                                 **({'capture_write': True} if capture_write else {}))
        out = (sr, s2['rfeat'], s2['vals'][0], s2['fls'][0], s2['pick']) + ((s2['sst'],) if self.n_sst else ())
        return out + info.get('aux', ()) + info.get('write_inputs', ())

    @staticmethod
    def _grad_inputs(xs):
        """Every floating-point state tensor entering the checkpointed / compiled training step requires grad (a leaf
        copy where it does not). Values unchanged; dynamo specialization checks on requires_grad, and a carried (detached) burn-in
        state is replaced entry by entry with tensors that carry gradients as the 12-frame ring refills, which otherwise
        recompiles the step on almost every frame of the window."""
        return tuple(x if (x.requires_grad or not torch.is_floating_point(x)) else x.detach().requires_grad_()
                     for x in xs)

    def _cont(self, st, res, lr):
        sr, r, v, flm, pick = res[:5]
        return self._advance(st, r, v, flm, lr, sr.clamp(0, 1), pick, res[5] if self.n_sst else None)

    @staticmethod
    def _drop_state(st, tiles, tile):
        h, w = st['rfeat'].shape[-2:]
        mask = up_mask(tiles, tile, h, w)
        st = dict(st, rfeat=st['rfeat'].masked_fill(mask, 0),
                  out=st['out'].masked_fill(up_mask(mask, 4, 4 * h, 4 * w), 0))
        if 'sst' in st:
            st['sst'] = st['sst'].masked_fill(mask[:, :, ::2, ::2], 0)
        return st

    def forward(self, lrs, mvs=None, flows=None, state=None, return_state=False, *, sdrop=None,
                return_last_input=False, write_only=False):
        """lrs: [B,T,3,H,W]; flows: [B,T,2,H,W] current->previous (flows[:,0] unused unless a state is carried).
        Returns srs [B,T,3,4H,4W] and [] (no memory-change terms). state: a detached state from burn() (carried-state
        training, train.py --burn_in): frame 0 then continues it with flows[:,0] as the boundary flow.
        sdrop maps scored frame indices to (boolean tile mask, LR tile size) for training.
        return_last_input returns the final frame's incoming state and tracking for write_loss_replay,
        plus detached write inputs at live far ages if write_only is set."""
        carry = state is not None
        st = dict(state) if carry else self.init_state(lrs[:, 0])
        outs = []
        write_inputs = {} if write_only else None
        self.aux_out = []   # aux_on: (frame index, score, refined flows, valid) of every frame with candidates
        for t in range(lrs.shape[1]):
            first = t == 0 and not carry
            fl = None if (flows is None or first) else flows[:, t]
            if sdrop and self.training and not first and t in sdrop:
                st = self._drop_state(st, *sdrop[t])
            age = lrs.shape[1] - 1 - t
            capture = write_only and self.near_max < age and age in self.ages
            step_kw = {'capture_write': True} if capture else {}
            last_input = return_last_input and t == lrs.shape[1] - 1
            if last_input:
                assert not first, 'write loss replay requires a recurrent frame'
                last_trk = self.pretrack(lrs[:, t], fl, st)
                replay_input = (st, last_trk) + ((write_inputs,) if write_only else ())
            if not first and self.training and self.ckpt and torch.is_grad_enabled():
                fn = self._step_c if getattr(self, '_step_c', None) is not None else self._step_t
                trk = last_trk if last_input else (() if self.inline_track else self.pretrack(lrs[:, t], fl, st))
                res = self._ck(fn, lrs[:, t], fl, *self._grad_inputs(self._flat(st)), *trk, **step_kw)
                if capture:
                    n = 3 if self.write_hr_on else 2
                    res, write_inputs[age] = res[:-n], res[-n:]
                st = self._cont(st, res, lrs[:, t])
                sr = res[0]
                if len(res) > self.n_out:
                    self.aux_out.append((t,) + tuple(res[self.n_out:]))
            else:
                if last_input:
                    sr, st, info = self.step(lrs[:, t], st, None, None, fl, last_trk)
                else:
                    sr, st, info = self.step(lrs[:, t], st, None, None, fl, **step_kw)
                if capture:
                    write_inputs[age] = info['write_inputs']
                if 'aux' in info:
                    self.aux_out.append((t,) + info['aux'])
            outs.append(sr)
        if return_state:
            return torch.stack(outs, 1), [], st
        if return_last_input:
            return torch.stack(outs, 1), [], replay_input
        return torch.stack(outs, 1), []

    @torch.no_grad()
    def burn(self, lrs, mvs=None, flows=None):
        """Carried-state training: burn-in frames without gradients through the (compiled) per-frame function; returns
        the full detached state (t-1 features, displayed output, ring of values / LR RGB / flows, picks, history)."""
        fn = self._step_c if getattr(self, '_step_c', None) is not None else self._step_t
        _, st, _ = self.step(lrs[:, 0], self.init_state(lrs[:, 0]), None, None, None)
        for t in range(1, lrs.shape[1]):
            fl = None if flows is None else flows[:, t]
            trk = () if self.inline_track else self.pretrack(lrs[:, t], fl, st)
            st = self._cont(st, fn(lrs[:, t], fl, *self._flat(st), *trk), lrs[:, t])
        return detach_state(st)

    # ------------------------------------------------------------------------------------------------ spiking
    def _step_spk(self, lr, fl, mask, *rest, cost_w=None):
        on = ch.CX.on
        ch.CX.on = True              # also during the backward-pass recompute
        try:
            n = self.n_flat + self.n_trk                 # flat state + pretrack, then the neuron states
            states = rest[n:]
            ch.reset_frame(list(states) if states else None, mask, lr.shape[-2:], cost_w)
            res = self._step_t(lr, fl, *rest[:n])[:self.n_out]
            cs = ch.CX.cost_soft if ch.CX.cost_soft is not None else lr.sum() * 0
            return (*res, cs, *ch.CX.states_out)
        finally:
            ch.CX.on = on

    def spk_merge(self, st, res, m, mv, lr):
        """Compositing of one spiking frame (forward_spiking / benches): skipped tiles keep the slid previous output,
        t-1 features and value (R4: and the stored half-res state, slid as the half-res neuron states); returns (sr, new
        state)."""
        sr_d, r_new, v_new, flm, pick = res[:5]
        H, W = lr.shape[-2:]
        sr = torch.where(up_mask(m, 16, 4 * H, 4 * W), sr_d, warp_int(st['out'], mv, scale=4))
        mlo = up_mask(m, 4, H, W)
        rf = torch.where(mlo, r_new, warp_int(st['rfeat'], mv))
        vv = torch.where(mlo, v_new, warp_int(st['vals'][0], mv))
        ss = None
        if self.n_sst:
            ss = torch.where(up_mask(m, 2, H // 2, W // 2), res[5], self._slide_half(st['sst'], mv))
        return sr, self._advance(st, rf, vv, flm, lr, sr.clamp(0, 1), pick, ss)

    @staticmethod
    def _slide_half(x, mv):
        """Half-resolution slide by the block motion (lv.charge.slide_states: floor(v / 2) on 4-px blocks)."""
        return warp_int(x, torch.div(mv, 2, rounding_mode='floor'), block=4, scale=1)

    def forward_spiking(self, lrs, mvs, tau=2.0, flows=None, force=None, *, sdrop=None):
        """Tile skipping + charge neurons with learned thresholds (v4's forward_spiking; rep_tiles off: force must be
        None). Carried across frames: neuron states (slid by the block motion), the t-1 features and stored value
        (new on active tiles, the previous ones slid on skipped tiles), the displayed (composited, clamped) output,
        the ring (values as composited; LR RGB as observed). Picks come from the LR tracking and are not gated.
        Returns srs, [], soft work fraction, hard work fraction, active-tile share (frames >= 1)."""
        assert force is None, 'LiveVSR6.forward_spiking: rep_tiles off (force=None)'
        self.rep_work = self.rep_active = None
        B, T = lrs.shape[:2]
        H, W = lrs.shape[-2:]
        ch.CX.on = True
        self.number_neurons()
        outs, soft, hard, dense, act = [], [], 0.0, 0.0, []
        try:
            ch.reset_frame(None, None, (H, W))
            sr, st, _ = self.step(lrs[:, 0], self.init_state(lrs[:, 0]), None, None)
            states = ch.CX.states_out
            ref = lrs[:, 0]
            outs.append(sr)
            for t in range(1, T):
                v = mvs[:, t]
                fl = None if flows is None else flows[:, t]
                with torch.no_grad():
                    ref_w = warp_int(ref, v)
                    m = tile_mask(lrs[:, t], ref_w, tau)
                states = ch.slide_states(states, v, (H, W))
                if sdrop and self.training and t in sdrop:
                    st = self._drop_state(st, *sdrop[t])
                flat = self._flat(st)
                if self.training and self.ckpt and torch.is_grad_enabled():
                    flat = self._grad_inputs(flat)
                args = (lrs[:, t], fl, m, *flat, *self.pretrack(lrs[:, t], fl, st), *states)
                if self.training and self.ckpt and torch.is_grad_enabled():
                    res = self._ck(self._step_spk, *args)
                else:
                    res = self._step_spk(*args)
                no = self.n_out
                cs = res[no]
                states = list(res[no + 1:])
                hard = hard + ch.CX.cost_hard; dense += ch.CX.dense
                sr, st = self.spk_merge(st, res[:no], m, v, lrs[:, t])
                ref = torch.where(up_mask(m, 4, H, W), lrs[:, t], ref_w)
                outs.append(sr)
                soft.append(cs / max(ch.CX.dense, 1.0))
                act.append(float(m.float().mean()))
        finally:
            ch.CX.on = False
        return torch.stack(outs, 1), [], torch.stack(soft).mean(), float(hard) / max(dense, 1.0), sum(act) / max(len(act), 1)

    def gated_merge(self, st, st_d, mlo, v, x, out):
        """lv.gate.run_clip_gated: skipped tiles keep the slid previous t-1 features and value."""
        rf = torch.where(mlo, st_d['rfeat'], warp_int(st['rfeat'], v))
        v0 = torch.where(mlo, st_d['vals'][0], warp_int(st['vals'][0], v))
        if self.n_sst:   # R4: the stored half-res state of skipped tiles slid as well
            ss = torch.where(mlo[:, :, ::2, ::2], st_d['sst'], self._slide_half(st['sst'], v))
            return dict(st_d, rfeat=rf, vals=[v0] + list(st_d['vals'][1:]), out=out, prev=x, sst=ss)
        return dict(st_d, rfeat=rf, vals=[v0] + list(st_d['vals'][1:]), out=out, prev=x)

    # ------------------------------------------------------------------------------------------------ accounting
    def bank_ops(self, H, W):
        """Arithmetic outside Conv2d modules per recurrent frame, by path (multiply-adds / adds / compares, each 1 op;
        bilinear sample = 4 per output value). All dense (priced in full)."""
        hw, nc, c_r = H * W, len(self.ages), self.c_r
        P2 = self.patch * self.patch
        n_off = sum((2 * R + 1) ** 2 for R in self.radii)
        return {'t1_plain_warp': 4 * c_r * hw, 't1_offset_gather': 4 * c_r * hw + c_r * hw,
                'prev_output_gather': 4 * 3 * 16 * hw, 'flow_compose': 4 * 2 * hw * (self.K - 1),
                'match_rgb_samples': 4 * 3 * hw * n_off, 'match_sad': 3 * hw * n_off, 'match_box': P2 * hw * n_off,
                'match_argmin_parabola': (n_off + 12 * nc) * hw,
                'rank_topk_gather': (2 * nc * self.n_pick + nc * 4) * hw,
                'value_reads': 4 * self.c_store * hw * nc,
                **({'learned_score': (2 * self.c_k + 3) * hw * nc} if self.rank == 'learned' else {}),
                # r42 corrective (learned): slot 1's SAD key + its near-band argmin besides the learned key's
                **({'slot1_sad_key': 2 * nc * hw} if self.slots == 'corrective' and self.rank == 'learned' else {}),
                # R4: state warp (bilinear, c_s planes at half res) + tanh-gate multiply-add; half-res flow average
                **({'state_warp_gate': (4 * self.c_s + 2 * self.c_s) * hw // 4 + 2 * hw} if self.n_sst else {})}


V6_DEFAULTS = dict(c_f=48, n_feat=2, c_r=72, n_rec=12, c_v=32, ages='2,3,4,6,8,12', n_pick=3, c_p=48, c_x=96, n_ctx=4,
                   hyst=0.5, rank='sad', neurons='all', key_init='', state='', c_s=128, write_hr=0, slots='')
V6_ARG_KEYS = {'c_f': 'c_f', 'n_feat': 'n_feat', 'c_r': 'c_r', 'n_rec': 'n_rec', 'v6_cv': 'c_v', 'v6_ages': 'ages',
               'v6_pick': 'n_pick', 'v6_cp': 'c_p', 'v6_cx': 'c_x', 'v6_ctx': 'n_ctx', 'v6_hyst': 'hyst',
               'v6_rank': 'rank', 'v6_match': 'match_impl', 'v6_neurons': 'neurons', 'v6_key_init': 'key_init',
               'v6_state': 'state', 'v6_cs': 'c_s', 'v6_write_hr': 'write_hr', 'v6_slots': 'slots'}


def build_v6(args):
    """LiveVSR6 from a training-args dict (train.py --arch v6: --c_f --n_feat --c_r --n_rec and the --v6_* flags)."""
    kw = dict(V6_DEFAULTS)
    for k_, n_ in V6_ARG_KEYS.items():
        if k_ in args and args[k_] not in (None, ''):
            kw[n_] = args[k_]
    if isinstance(kw['ages'], str):
        kw['ages'] = tuple(int(z) for z in kw['ages'].split(','))
    return LiveVSR6(c_f=int(kw['c_f']), n_feat=int(kw['n_feat']), c_r=int(kw['c_r']), n_rec=int(kw['n_rec']),
                    c_v=int(kw['c_v']), ages=tuple(kw['ages']), n_pick=int(kw['n_pick']), c_p=int(kw['c_p']),
                    c_x=int(kw['c_x']), n_ctx=int(kw['n_ctx']), hyst=float(kw['hyst']), rank=str(kw['rank']),
                    match_impl=str(kw.get('match_impl', 'batched')), neurons=str(kw.get('neurons', 'all')),
                    key_init=str(kw.get('key_init', 'rand')), state=str(kw['state']), c_s=int(kw['c_s']),
                    write_hr=int(kw['write_hr']), slots=str(kw.get('slots', '')))


def up_hr(f):
    """LR flow -> HR flow (nearest x4 upsample x 4; LiveVSR4.step's fl4, screen_carry.up_hr)."""
    return F.interpolate(f, scale_factor=4, mode='nearest') * 4


def _aux_log_values(**stats):
    values = torch.stack(tuple(stats.values())).tolist()
    return dict(zip(stats, values))


def aux_rank_loss(model, hr_all, nb, *, collect_stats=True):
    """Aux ranking loss of a learned-ranking LiveVSR6 : per LR pixel the
    HR-oracle best candidate = the valid candidate whose HR frame t-a, warped by up_hr(refined flow), has the lowest
    mean |RGB error| to HR_t over the pixel's 4x4 HR block; cross-entropy of the scores toward it on pixels with >= 1
    valid candidate. model.aux_out: (window frame t of the scored part, score, flows [B,nc,2,h,w], valid) from the
    last forward; hr_all: [B, nb + T, 3, 4h, 4w] HR of the WHOLE window (burn-in frames too). Returns (loss, stats)."""
    tot, n, hit = 0.0, 0.0, 0.0
    for entry in model.aux_out:
        t, score, g, valid = entry[:4]
        j = nb + t
        with torch.no_grad():
            errs = []
            for i, a_ in enumerate(model.ages):
                if j - a_ < 0:
                    errs.append(torch.full_like(valid[:, :1], float('inf'))); continue
                w = flow_warp(hr_all[:, j - a_].float(), up_hr(g[:, i].float()))
                errs.append(F.avg_pool2d((w - hr_all[:, j].float()).abs().mean(1, keepdim=True), 4))
            E = torch.where(valid > 0, torch.cat(errs, 1), torch.full_like(valid, float('inf')))
            best = E.argmin(1)
            has = (valid.sum(1) > 0).float()
        logits = torch.where(valid > 0, score.float(), torch.full_like(score.float(), -1e4))
        ce = F.cross_entropy(logits, best, reduction='none')
        tot = tot + (ce * has).sum()
        n = n + has.sum()
        if collect_stats:
            hit = hit + ((logits.detach().argmax(1) == best).float() * has).sum()
    if not model.aux_out:
        return hr_all.new_zeros(()), dict(l_rank=None, rank_acc=None) if collect_stats else {}
    loss = tot / n.clamp_min(1.0)
    return loss, _aux_log_values(l_rank=loss.detach(), rank_acc=hit / n.double().clamp_min(1.0)) if collect_stats else {}


def aux_slot2_loss(model, hr_all, nb, margin_db=0.5, *, far_only=False, collect_stats=True):
    """Corrective slot-2 cross-entropy on pixels where a valid candidate wins by margin_db in 4x4 block PSNR.
    hr_gain compares the best other candidate against the deployed slot 1. hr_gain_far compares the best valid
    far candidate against the HR-best valid near candidate and requires both bands. The logits include the
    valid alternatives to slot 1. aux_out appends the deployed slot indices to each frame's ranking outputs.
    rank_acc and slot2_agree measure raw-logit and deployed agreement on the eligible pixels, respectively."""
    tot, n, hit, agree, npx, gain, ngain, far = (0.0,) * 8
    nc = len(model.ages)
    farm = torch.tensor([a_ > model.near_max for a_ in model.ages], device=hr_all.device, dtype=torch.bool)
    candidates = torch.arange(nc, device=hr_all.device).view(1, nc, 1, 1)
    for t, score, g, valid, s1, s2 in model.aux_out:
        j = nb + t
        with torch.no_grad():
            errs = []
            for i, a_ in enumerate(model.ages):
                if j - a_ < 0:
                    errs.append(torch.full_like(valid[:, :1], float('inf'))); continue
                w = flow_warp(hr_all[:, j - a_].float(), up_hr(g[:, i].float()))
                errs.append(F.avg_pool2d(((w - hr_all[:, j].float()) ** 2).mean(1, keepdim=True), 4))
            inf = torch.full_like(valid, float('inf'))
            E = torch.where(valid > 0, torch.cat(errs, 1), inf)
            other = torch.isfinite(E) & (candidates != s1)
            if far_only:
                far_band = farm.view(1, nc, 1, 1)
                e1 = torch.where(far_band, inf, E).amin(1)
                eb, best = torch.where(far_band, E, inf).min(1)
                eligible = torch.isfinite(eb) & torch.isfinite(e1)
                # A frozen pair can carry two far picks, with the target temporarily occupying slot 1.
                other = other | (eligible[:, None] & (candidates == best[:, None]))
            else:
                e1 = E.gather(1, s1.long())[:, 0]
                eb, best = torch.where(other, E, inf).min(1)
                eligible = torch.isfinite(eb)
            gdb = 10 * torch.log10((e1 + 1e-10) / (eb + 1e-10))
            m = (eligible & (gdb >= margin_db)).float()
        logits = torch.where(other, score.float() / model.slot_temp, torch.full_like(score.float(), -1e4))
        ce = F.cross_entropy(logits, best, reduction='none')
        tot = tot + (ce * m).sum()
        n = n + m.sum()
        if collect_stats:
            npx += m.numel()
            hit += ((logits.detach().argmax(1) == best) * m).sum()
            agree += ((s2[:, 0] == best) * m).sum()
            fin = torch.isfinite(gdb) & m.bool()
            gain += torch.where(fin, gdb, 0.0).sum().double()
            ngain += fin.sum()
            far += (farm[best] * m).sum()
    stats = {}
    if not model.aux_out:
        if collect_stats:
            stats = dict(l_rank=None, rank_acc=None, slot2_agree=None, aux_mask=None, aux_gain_db=None, aux_far=None)
        return hr_all.new_zeros(()), stats
    denom = n.clamp_min(1.0)
    loss = tot / denom
    if collect_stats:
        count = denom.double()
        stats = _aux_log_values(l_rank=loss.detach(), rank_acc=hit / count, slot2_agree=agree / count,
                                aux_mask=n.double() / npx, aux_gain_db=gain / ngain.clamp_min(1), aux_far=far / count)
    return loss, stats
