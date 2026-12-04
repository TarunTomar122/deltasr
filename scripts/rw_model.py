"""Routed width : v4 (LiveVSR4) whose 12
reconstruction blocks run `cb` channels everywhere and `ce` extra channels only on k LR-ranked 30x32 cores (the 6x10
grid and router of lv/tiles.py). The extra channels are off (exactly zero) everywhere else. Screen only, no training.

Semantics (the masked full-frame reference, impl 'masked'; M = pixel mask of the selected cores):
  block input x = [x_b (cb), x_e (ce)] with x_e = 0 outside M.
  every conv (c1, c2) of every block, codes q = the parent QIn's quantiser (one learned step, LSQ g of the PARENT tensor):
     base out  = conv([q_b, q_e], W)[:cb]   on M         (all four quadrants: on a core it is the full c-channel conv)
               = conv(q_b, W_bb)            outside M    (base <- extra only on core pixels, so off-core pixels run the
                                                          plain cb-channel conv and nothing else)
     extra out = conv([q_b, q_e], W)[cb:]   on M, 0 outside M
  h = lrelu(c1(x), 0.1); y = x + c2(h). All convs are v4's 3x3 zero-padded convs, int8 weights / 10-bit codes.
  Exact halos: a core conv reads a 1-px ring around the core. The base ring is the always-on base map (computed
  everywhere, so nothing is recomputed); the extra ring is 0 unless the neighbouring core is also selected, in which
  case it is that core's extra value (packed: extras are scattered into a zero plane, the ring is gathered from it).

Packed path (impl 'packed', the deployed one), per conv: one full-frame cb->cb conv (base <- base), then on the k cores
gathered with the 1-px ring: extra <- [base, extra] (ce x c) and base <- extra (cb x ce), the latter added onto the
base map at the core pixels (cores are disjoint). Executed multiply-adds per conv = 9 (cb^2 H W + (c^2 - cb^2) k 960):
exactly "c channels on the cores, cb elsewhere", no halo multiply-adds (halos are input reads only).
With integer accumulation (int_acc: exact sums of int8 weight x 10-bit code, then one rescale) packed == masked bit for
bit, including adjacent cores, image borders and partial tiles; in float they agree to rounding.

Two ways to get the routed-width model from v4 (main snap_100000), mode:
  'split' (the agreed design, cb = ce = 40): v4's own 80-channel blocks, channels 0..39 = base (always on), channels
      40..79 = extra (routed). No new weights: every rec.* tensor keeps v4's key and shape, so a v4 checkpoint loads
      unchanged. rec_in still writes all 80 channels; its channels 40..79 are kept on the cores only (zeroed elsewhere
      at the first block's input), and the 80-channel r (extras 0 off the cores) goes to up1 / the next frame exactly
      where v4's r went. The contiguous split keeps v4's t-1 group warp intact (groups of 20 planes: 0-19, 20-39
      always on, 40-59, 60-79 routed). NOT function-preserving for k < 60: v4 uses all 80 channels at every pixel, and
      zeroing 40 of them off the cores changes the output; no re-parameterisation of a trained 80-channel residual
      stream into 40 always-on channels exists (it would need the stream to have rank <= 40 off the cores). What holds
      exactly: with every core selected (k = 60) the split model IS v4 (masked float: bit-equal; integer accumulation:
      bit-equal to v4's blocks in integer arithmetic). So the honest step-0 for training is a distillation start, or a
      quota anneal 60 -> 20 that begins bit-equal to the parent.
  'widen' (the function-preserving variant, cb = 80): v4's 80 channels stay everywhere, ce NEW channels run on the
      cores (c = 80 + ce there). New blocks RB(80 + ce): W[:80, :80] = v4's weights, W[:80, 80:] = 0 (base <- extra
      zero-initialised), extra rows default-initialised (so the extras compute, and the zero block gets a gradient),
      biases / thresholds / quantiser steps of the base copied. With base <- extra = 0 the 80 base channels are v4's
      to the bit on the packed float path (same conv, same shapes, + exact zeros) and in integer arithmetic; up1 and the
      recurrent state read the 80 base channels only (extras live inside the trunk of one frame). This is the
      zero-initialized widening with bit-identical initial output, but it ADDS work: at A3's work fraction
      the 89 G cap leaves ~1.6 G, i.e. about one 40-channel core (see price()).

  'hybrid' : channels 0..cb-1 of v4 always on (H60: 0-59 = v4's first three 20-plane
      t-1 warp groups; H40: 0-39); v4's channels cb..79 plus c_new NEW channels 80..80+c_new-1 (40 in both presets, so
      c = 120 on the cores) are computed on the k cores only. Blocks RB(120): W[:80, :80] = v4's weights (incl. the
      inherited routed rows), W[:80, 80:] = 0 (new -> inherited zero-initialised), new rows default-initialised. The
      new channels are trunk-only and in-frame only: rec_in writes 0..79 (cb..79 kept on the cores), the trunk output
      handed to up1 and to the recurrent state is channels 0..79 (cb..79 zero off the cores), the new channels start
      at 0 on every frame. With every core selected (quota 60) the masked reference is v4 to the bit, output AND carried
      state (its float path computes the inherited rows as v4's own 80-channel conv + the zero new->inherited conv).
      Untrained, the new channels cannot reach the output, so an untrained hybrid = the split at the same cb.
  quota: RWRec.set_quota(k) / LiveVSR4RW.set_quota(k) at run time (training anneal 60 -> k: quota_at()); under
      torch.compile every distinct quota value is one more graph.

  perm : which of v4's four 20-channel groups (the group_warp groups) are routed.
      gperm lists v4's groups in trunk order, most important first; the routed channels are the tail (H60: the last
      group, H40: the last two). Implemented INSIDE the trunk: the trunk input is index-selected into gperm order, the
      block weights / biases / thresholds are stored permuted (rows and columns), and the output is index-selected back,
      so rec_in, up1, the offset / confidence head, the t-1 group warp, the older reads and the recurrent state keep
      v4's own layout. This is the same function as physically permuting the whole model (permute_v4: rec_in rows and
      its g_r columns, the block convs, oh1 / old / up1 input columns, oh2's per-group offset and confidence rows), but
      a physical permutation reorders conv input channels, i.e. float summation order, so it cannot be bit-exact; the
      in-trunk form can: the masked reference computes the full conv in v4's channel order (weights and codes
      index-selected back, output rows index-selected: exact copies), so at quota 60 the output and carried state are
      v4's to the bit, for any gperm. The packed path works in gperm order (bit-equal to masked in integer arithmetic).
      Importance: group_importance() (mean activation energy, Taylor |act x grad|); order_by_importance().

Not supported: charge-neuron (spiking) mode on the routed trunk (as lv/tiles.py); the spiking G is an estimate (price()).
"""
import copy, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv import quant, charge as ch
from lv.quant import AMAX
from lv.model import RB, LiveVSR4, V4_KEYS
from lv import tiles as T5
from lv.tiles import TILE, grid_of, quota, route, advance_router, sel_to_idx, uniform_ids, _scatter_bool

RW_KEYS = ('rw_mode', 'rw_cb', 'rw_ce', 't_k', 't_hold', 't_rot', 'rw_sel', 'rw_impl', 'rw_perm')   # rw_sel / rw_impl: trainer
N_GROUPS = 4   # v4's t-1 group warp: 4 groups of 20 trunk channels (LiveVSR4.G_OFF)

# ----------------------------------------------------------------------------------------- A3 pricing conventions
# Event counter conventions for v4: reset frame dense, recurrent frame = SPyNet + student x work.
V4_G = dict(g_student=107.002368, g_reset=104.385, g_flow=4.9120344, frames=100)
# A3 60k EMA learned theta (hourly 05:48): 83.44 G mean over clips, 87.37 G worst clip. The work fractions those imply
# under the price90 conventions (per-clip fractions are cluster-only; the worst clip's is applied to every clip).
A3_G = dict(mean_clip=83.44, worst_clip=87.37)


def work_from_clip_g(g_clip, g=V4_G):
    T = g['frames']
    return ((g_clip * T - g['g_reset']) / (T - 1) - g['g_flow']) / g['g_student']


W_MEAN, W_WORST = work_from_clip_g(A3_G['mean_clip']), work_from_clip_g(A3_G['worst_clip'])   # 0.7319, 0.7690


def spk_clip_g(g_reset, g_student, w, g_flow=V4_G['g_flow'], T=100):
    """price90 clip average: frame 0 (reset) dense, frames 1..T-1 = SPyNet + student x work."""
    return (g_reset + (T - 1) * (g_flow + w * g_student)) / T


def rec_macs(cb, ce, n_blocks, H, W, core_px):
    """Executed multiply-adds of the routed trunk: per conv 9 (cb^2 HW + (c^2 - cb^2) core_px), 2 convs per block."""
    c = cb + ce
    return n_blocks * 2 * 9 * (cb * cb * H * W + (c * c - cb * cb) * core_px)


def price(cb, ce, k, parent_rec_c=80, n_blocks=12, H=180, W=320, g=V4_G, w=W_WORST, tile=TILE):
    """Analytic dense and A3-style spiking G of a routed-width v4 at quota k (cores fully inside the frame)."""
    rec0 = rec_macs(parent_rec_c, 0, n_blocks, H, W, 0) / 1e9               # v4's own trunk (79.63 G)
    rw = rec_macs(cb, ce, n_blocks, H, W, k * tile[0] * tile[1]) / 1e9
    g_st, g_rs = g['g_student'] - rec0 + rw, g['g_reset'] - rec0 + rw
    return dict(k=k, rec_g=rw, student_g=g_st, reset_g=g_rs, dense_frame_max_g=max(g_rs, g_st + g['g_flow']),
                spk_clip_g=spk_clip_g(g_rs, g_st, w, g['g_flow'], g['frames']),
                spk_frame_max_g=max(g_rs, g['g_flow'] + w * g_st))


def core_g(cb, ce, k, n_blocks=12, tile=TILE):
    """The routed-core part of the trunk (G): what the cores add over the always-on cb channels."""
    c = cb + ce
    return n_blocks * 2 * 9 * (c * c - cb * cb) * k * tile[0] * tile[1] / 1e9


def spk_clip_g_split(g_reset, g_student, g_core, w_base, w_core, g_flow=V4_G['g_flow'], T=100):
    """price90 clip average with separate work fractions: routed-core work g_core at w_core, the rest at w_base."""
    return (g_reset + (T - 1) * (g_flow + w_base * (g_student - g_core) + w_core * g_core)) / T


PRESETS = {'H60': dict(cb=60, ce=60), 'H40': dict(cb=40, ce=80)}   # hybrid: c = 120 on the cores, 40 new channels


def quota_at(step, steps, k_from=60, k_to=15):
    """Linear quota anneal: k_from at step 0 -> k_to at step >= steps (rounded to whole cores)."""
    if steps <= 0 or step >= steps:
        return int(k_to)
    return int(round(k_from + (k_to - k_from) * step / steps))


def parse_gperm(gperm):
    """'0,1,3,2' / [0,1,3,2] / None -> list of ints or None (None and the identity both mean no permutation)."""
    if gperm is None or gperm == '':
        return None
    g = [int(z) for z in (gperm.split(',') if isinstance(gperm, str) else gperm)]
    assert sorted(g) == list(range(len(g))), f'not a permutation: {g}'
    return None if g == sorted(g) else g


def group_channels(gperm, c_par=80, n_groups=N_GROUPS):
    """Group order -> channel index [c_par]: trunk position j holds v4 channel idx[j] (whole groups, in-group order kept)."""
    gs = c_par // n_groups
    return torch.cat([torch.arange(g * gs, (g + 1) * gs) for g in gperm])


def order_by_importance(scores):
    """Group order, most important first (ties by group index): the routed groups are the tail."""
    return sorted(range(len(scores)), key=lambda g: (-float(scores[g]), g))


def perm_routing(routed, n_groups=N_GROUPS):
    """The order whose tail is exactly `routed` (the other groups keep v4's order) -- for exhaustive screens."""
    return [g for g in range(n_groups) if g not in routed] + list(routed)


def routed_groups(gperm, cb, c_par=80, n_groups=N_GROUPS):
    """v4 groups that a cb-channel always-on trunk routes under gperm (None = identity)."""
    g = list(gperm) if gperm is not None else list(range(n_groups))
    nb = cb // (c_par // n_groups)
    return sorted(g[nb:])


# ------------------------------------------------------------- training-only crop-local routing
UNIFORM_ORDER4 = (0, 3, 1, 2)   # 2x2 crop grid, evenly spaced: top-left, bottom-right, top-right, bottom-left


def train_px(k, H, W, ref=60):
    """Routed pixels of an H x W training crop at quota k (of 60): round(H W k / 60)."""
    return int(round(H * W * k / ref))


@torch.no_grad()
def train_mask(lr, spec, tile, uniform):
    """Training-only routing mask on a crop-local grid of tile x tile cores .
    lr [B,3,H,W]; spec [B,2] long = (routed-pixel target, uniform offset). Tile order: ranked = LR gradient energy,
    best first (ties by index, as lv/tiles.route); uniform = UNIFORM_ORDER4 rotated by the sample's offset. Whole tiles
    in that order first, then the next tile's first pixels in row-major order: exactly target pixels per sample, in
    both arms. Returns bool [B,1,H,W]. Tensor ops only (the target and offset are data, not graph constants)."""
    B, _, H, W = lr.shape
    th, tw = tile
    R, C = H // th, W // tw
    assert R * th == H and C * tw == W, 'training grid: the crop must be whole tiles'
    n, area, dev = R * C, th * tw, lr.device
    if uniform:
        assert n == 4, 'uniform training order defined for the 2x2 grid'
        order = torch.tensor(UNIFORM_ORDER4, device=dev)[(torch.arange(n, device=dev)[None] + spec[:, 1:2]) % n]
    else:
        order = torch.sort(-T5.tile_scores(lr, tile), dim=1, stable=True).indices
    rank = torch.argsort(order, dim=1)                                        # rank of each tile, 0 = first
    cov = (spec[:, :1] - rank * area).clamp(0, area)                          # [B, n] pixels covered in each tile
    ii = torch.arange(area, device=dev).view(th, tw).repeat(R, C)             # row-major index inside its tile
    tid = (torch.arange(R, device=dev)[:, None] * C + torch.arange(C, device=dev)[None]) \
        .repeat_interleave(th, 0).repeat_interleave(tw, 1)                    # tile id of each pixel
    return (ii[None] < cov[:, tid])[:, None]


def max_quota(cb, ce, cap=89.0, k_hi=60, **kw):
    """Largest k <= k_hi whose spiking worst-clip estimate is <= cap (cores cut one at a time); -1 if even 0 misses."""
    for k in range(k_hi, -1, -1):
        if price(cb, ce, k, **kw)['spk_clip_g'] <= cap:
            return k
    return -1


# ------------------------------------------------------------------------------------------------ arithmetic
def qw_int(conv):
    """QConv2d.qweight() as (int8-valued weights, per-output scale): wi * s == qweight()."""
    w = conv.weight
    s = w.detach().abs().flatten(1).amax(1).clamp_min(1e-8)[:, None, None, None] / 127
    return (w / s).round().clamp(-127, 127), s.flatten()


def int_sums(codes, wi):
    """Valid conv sums sum(code x w) of integer codes (|code| <= 511) and int8 weights, exact in any order: codes split
    into two 5-bit halves so every fp32 partial sum stays < 2^24 (|half| <= 16, |w| <= 127, <= 1080 terms), explicit
    im2col + GEMM (never a Winograd / FFT conv). Returns float64 integer sums [N, Co, h-k+1, w-k+1]."""
    N, _, h, wd = codes.shape
    Co, k = wi.shape[0], wi.shape[-1]
    hi = torch.round(codes / 32)
    cols = F.unfold(torch.cat([hi, codes - 32 * hi]).float(), k)                 # [2N, Ci k k, L]
    o = torch.matmul(wi.float().reshape(Co, -1), cols).view(2 * N, Co, h - k + 1, wd - k + 1)
    return torch.round(o[:N]).double() * 32 + torch.round(o[N:]).double()


def rescale(S, s_used, sw, bias):
    return (S * (s_used.double() * sw.double())[None, :, None, None]).float() + bias[None, :, None, None]


# ---------------------------------------------------------------------------------------------- core geometry
class Geo:
    """Coordinates of the k selected cores of every sample (idx [B,k] on the R x C grid of th x tw cores): core pixels
    and the core + 1-px ring, in image coordinates; validity (inside the image) masks."""

    def __init__(self, idx, H, W, tile, dev):
        th, tw = tile
        R, C = grid_of(H, W, tile)
        B, k = idx.shape
        self.H, self.W, self.Hg, self.Wg, self.th, self.tw, self.N = H, W, R * th, C * tw, th, tw, B * k
        rows, cols = (idx // C).flatten(), (idx % C).flatten()
        self.bi = torch.arange(B, device=dev).repeat_interleave(k)[:, None, None]          # [N,1,1]
        Yh = (rows * th)[:, None, None] + torch.arange(-1, th + 1, device=dev)[None, :, None]   # [N,th+2,1]
        Xh = (cols * tw)[:, None, None] + torch.arange(-1, tw + 1, device=dev)[None, None, :]   # [N,1,tw+2]
        self.vh = ((Yh >= 0) & (Yh < H) & (Xh >= 0) & (Xh < W))[:, None]                  # [N,1,th+2,tw+2]
        self.vc = self.vh[:, :, 1:-1, 1:-1]
        self.Yh_i, self.Xh_i = Yh.clamp(0, H - 1), Xh.clamp(0, W - 1)                       # image reads
        self.Yh_g, self.Xh_g = Yh.clamp(0, self.Hg - 1), Xh.clamp(0, self.Wg - 1)           # grid-plane reads
        self.Yc, self.Xc = Yh[:, 1:-1], Xh[:, :, 1:-1]                                       # cores (inside the grid)

    def _take(self, t, Y, X, v):
        x = t.permute(0, 2, 3, 1)[self.bi, Y, X].permute(0, 3, 1, 2)
        return torch.where(v, x, torch.zeros((), dtype=x.dtype, device=x.device))

    def halo(self, t):
        """[B,C,H,W] full-frame map -> [N,C,th+2,tw+2] core + ring (0 outside the image)."""
        return self._take(t, self.Yh_i, self.Xh_i, self.vh)

    def core(self, t):
        """[B,C,H,W] -> [N,C,th,tw] core pixels (0 outside the image)."""
        return self._take(t, self.Yh_i[:, 1:-1], self.Xh_i[:, :, 1:-1], self.vc)

    def plane(self, v, B):
        """Core values [N,C,th,tw] scattered into a zero grid plane [B,C,Hg,Wg]."""
        z = torch.zeros(B, self.Hg, self.Wg, v.shape[1], dtype=v.dtype, device=v.device)
        return z.index_put((self.bi, self.Yc, self.Xc), v.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def halo_cores(self, v, B):
        """Core values [N,C,th,tw] (0 off the selected union) -> core + ring [N,C,th+2,tw+2]: the ring holds the
        neighbouring selected cores' values, 0 elsewhere and outside the image."""
        return self._take(self.plane(v, B), self.Yh_g, self.Xh_g, self.vh)

    def to_image(self, v, B):
        return self.plane(v, B)[:, :, :self.H, :self.W]

    def add_cores(self, t, v):
        """t [B,C,H,W] + v [N,C,th,tw] at the (disjoint) core pixels inside the image."""
        B, C, H, W = t.shape
        tg = F.pad(t, (0, self.Wg - W, 0, self.Hg - H)) if (self.Hg, self.Wg) != (H, W) else t
        tp = tg.permute(0, 2, 3, 1)
        tp = tp.index_put((self.bi, self.Yc, self.Xc), tp[self.bi, self.Yc, self.Xc] + v.permute(0, 2, 3, 1).to(tp.dtype))
        return tp.permute(0, 3, 1, 2)[:, :, :H, :W]


# ---------------------------------------------------------------------------------------------- routed trunk
class RWRec(nn.Module):
    """Drop-in for v4's .rec (children '0'..'11' = the blocks, so state-dict keys rec.<i>.* are v4's)."""

    def __init__(self, blocks, cb, ce, widen, k=20, hold=0, rot=0.2, tile=TILE, c_par=None):
        super().__init__()
        for i, b in enumerate(blocks):
            self.add_module(str(i), b)
        self.n = len(blocks)
        self.cb, self.ce, self.c, self.widen = int(cb), int(ce), int(cb + ce), bool(widen)
        assert blocks[0].c1.conv.in_channels == self.c, 'block width must be cb + ce'
        # parent (v4) width: channels from rec_in and to up1 / the state. split: c; widen: cb; hybrid: 80 (< c, > cb)
        self.c_par = int(c_par) if c_par is not None else (self.cb if self.widen else self.c)
        self.c_in = self.c_out = self.c_par
        self.n_inh = self.c_par - self.cb       # inherited routed channels (split: ce; widen: 0; hybrid: 80 - cb)
        self.c_new = self.c - self.c_par        # new trunk-only channels (split: 0; widen / hybrid: c - 80)
        self.hybrid = self.n_inh > 0 and self.c_new > 0
        self.perm, self.gperm = None, None      # set_perm(): trunk-internal group permutation (None = v4's order)
        self.train_tile = None                  # r32: training-only crop-local grid (LiveVSR4RW.set_train_grid)
        self.train_spec = None                  # [B,2] long per batch (train_mask), set by scripts/train.py
        self.k, self.hold, self.rot, self.tile = int(k), int(hold), float(rot), tuple(tile)
        self.mode = 'route' if self.k > 0 else 'off'                     # 'route' | 'uniform' | 'off'
        self.impl = 'packed'                                             # 'packed' | 'masked' (reference)
        self.int_acc = False
        self.count = False                                               # eager MAC counting into last_macs
        self.last_macs = 0
        self._ctx = {}

    def set_quota(self, k):
        """Run-time quota (cores of 60; training anneals it, quota_at). 0 = no cores (always-on trunk only)."""
        self.k = int(k)
        if self.k <= 0:
            if self.mode == 'uniform':
                self.sel_off = 'uniform'   # remembered: a later quota > 0 returns to the uniform pattern
            self.mode = 'off'
        elif self.mode == 'off':
            self.mode = getattr(self, 'sel_off', 'route')

    def set_perm(self, gperm, permute_weights=True):
        """Route v4's groups in gperm's tail (see the module doc). permute_weights: reorder the blocks' current weights
        (a model built from a plain v4); False when the weights are loaded afterwards from a permuted checkpoint."""
        g = parse_gperm(gperm)
        assert self.perm is None, 'set_perm once, on an unpermuted trunk'
        if g is None:
            return
        assert self.c_par % N_GROUPS == 0 and self.cb % (self.c_par // N_GROUPS) == 0, 'whole groups only'
        dev = self.blocks()[0].c1.conv.weight.device
        p = group_channels(g, self.c_par).to(dev)
        pf = torch.cat([p, torch.arange(self.c_par, self.c, device=dev)])
        if permute_weights:
            with torch.no_grad():
                for b in self.blocks():
                    for qin in (b.c1, b.c2):
                        qin.conv.weight.copy_(qin.conv.weight[pf][:, pf])
                        qin.conv.bias.copy_(qin.conv.bias[pf])
                        qin.theta.copy_(qin.theta[pf])
        self.register_buffer('p_idx', p, persistent=False)
        self.register_buffer('p_inv', torch.argsort(p), persistent=False)
        self.register_buffer('pf_idx', pf, persistent=False)
        self.register_buffer('pf_inv', torch.argsort(pf), persistent=False)
        self.perm, self.gperm = True, g

    def blocks(self):
        return [self._modules[str(i)] for i in range(self.n)]

    # ---------------------------------------------------------------- router (lv/tiles.py TiledRec.select)
    @torch.no_grad()
    def select(self, lr, state):
        self._ctx['M'] = None
        if self.train_tile is not None and self.training and state.get('t_spec') is not None:   # r32 training grid
            self._ctx['M'] = train_mask(lr, state['t_spec'], self.train_tile, self.mode == 'uniform')
            return None, {}
        if self.mode == 'off' or self.k <= 0:
            return None, {}
        H, W = lr.shape[-2:]
        R, C = grid_of(H, W, self.tile)
        k = quota(self.k, R, C)
        force = state.get('t_force')
        if force is not None:
            idx = force
            sel = _scatter_bool(R * C, idx); new_rank = sel
        elif self.mode == 'uniform':
            idx = uniform_ids(R, C, k, lr.device).expand(lr.shape[0], k)
            sel = _scatter_bool(R * C, idx); new_rank = sel
        else:
            sel, new_rank, _ = route(T5.tile_scores(lr, self.tile), state, k, self.hold, self.rot)
            idx = sel_to_idx(sel, k)
        rst = advance_router(state, sel, new_rank)
        if force is not None:
            rst['t_force'] = force
        return idx, rst

    def pixel_mask(self, idx, B, H, W, dev):
        th, tw = self.tile
        R, C = grid_of(H, W, self.tile)
        sel = _scatter_bool(R * C, idx).view(-1, 1, R, C) if idx is not None else \
            torch.zeros(B, 1, R, C, dtype=torch.bool, device=dev)
        return sel.repeat_interleave(th, 2).repeat_interleave(tw, 3)[:, :, :H, :W]

    # ---------------------------------------------------------------- quantiser + weights
    def _q(self, qin, x, per):
        """The parent QIn's quantiser value, with the LSQ step-gradient scale g of the PARENT's full-frame tensor
        (per = c_in H W): ActQ's forward value s*g + (s - s*g) depends on g in float, so this is what keeps the base
        channels bit-equal to v4. Returns (q, s_used)."""
        aq = qin.aq
        if not aq.q:
            return x, None
        if not getattr(aq, '_ready', False) and not bool(aq.ready):
            aq(x)                                     # LSQ first-batch initialisation (training mode), as ActQ
        s = aq.step.abs() + 1e-6
        g = 1.0 / (per * AMAX) ** 0.5
        return quant._LSQ['fn'](x.float(), s, g), s * g + (s - s * g)

    @staticmethod
    def _w(qin):
        return qin.conv.qweight(), qin.conv.bias

    # ---------------------------------------------------------------- masked full-frame reference
    def _conv_m(self, qin, x, M, per):
        cb = self.cb
        q, s_u = self._q(qin, x, per)
        if self.int_acc:
            wi, sw = qw_int(qin.conv)
            b = qin.conv.bias
            codes = F.pad((q / s_u).round(), (1, 1, 1, 1))
            S_bb = int_sums(codes[:, :cb], wi[:cb, :cb])
            if M is None:
                return torch.cat([rescale(S_bb, s_u, sw[:cb], b[:cb]), torch.zeros_like(x[:, cb:])], 1)
            S = int_sums(codes, wi)
            ob = rescale(torch.where(M, S[:, :cb], S_bb), s_u, sw[:cb], b[:cb])
            oe = rescale(S[:, cb:], s_u, sw[cb:], b[cb:])
        else:
            w, b = self._w(qin)
            base = F.conv2d(q[:, :cb].contiguous(), w[:cb, :cb].contiguous(), b[:cb], 1, 1)
            if M is None:
                return torch.cat([base, torch.zeros_like(base[:, :1]).expand(-1, self.ce, -1, -1)], 1)
            if self.perm is not None:   # the full conv in v4's channel order (exact index copies; rows mapped back below)
                q, w, b = q.index_select(1, self.pf_inv), w[self.pf_inv][:, self.pf_inv], b[self.pf_inv]
            if self.hybrid:   # inherited rows = v4's own 80-channel conv + new -> inherited (zero at init): v4 at quota 60
                cp = self.c_par
                inh = F.conv2d(q[:, :cp].contiguous(), w[:cp, :cp].contiguous(), b[:cp], 1, 1) + \
                    F.conv2d(q[:, cp:].contiguous(), w[:cp, cp:].contiguous(), None, 1, 1)
                full = torch.cat([inh, F.conv2d(q.contiguous(), w[cp:].contiguous(), b[cp:], 1, 1)], 1)
            else:
                full = F.conv2d(q.contiguous(), w, b, 1, 1)
            if self.perm is not None:
                full = full.index_select(1, self.pf_idx)
            ob, oe = torch.where(M, full[:, :cb], base), full[:, cb:]
        return torch.cat([ob, torch.where(M, oe, torch.zeros((), dtype=oe.dtype, device=oe.device))], 1)

    def _masked(self, x, idx):
        B, _, H, W = x.shape
        per = float(self.c_in * H * W)
        M = self.pixel_mask(idx, B, H, W, x.device) if idx is not None else self._ctx.get('M')
        if self.hybrid:
            z = torch.zeros((), dtype=x.dtype, device=x.device)
            xi = x[:, self.cb:self.c_par]
            x = torch.cat([x[:, :self.cb], torch.where(M, xi, z) if M is not None else xi * 0,
                           torch.zeros(B, self.c_new, H, W, dtype=x.dtype, device=x.device)], 1)
        else:   # split / widen (unchanged)
            if self.widen:
                x = torch.cat([x, torch.zeros(B, self.ce, H, W, dtype=x.dtype, device=x.device)], 1)
            z = torch.zeros((), dtype=x.dtype, device=x.device)
            x = torch.cat([x[:, :self.cb], torch.where(M, x[:, self.cb:], z) if M is not None else x[:, self.cb:] * 0], 1)
        for blk in self.blocks():
            h = F.leaky_relu(self._conv_m(blk.c1, x, M, per), 0.1)
            x = x + self._conv_m(blk.c2, h, M, per)
        return x[:, :self.c_out]

    # ---------------------------------------------------------------- packed (deployed)
    def _conv_p(self, qin, xb, xe, geo, per):
        """xb [B,cb,H,W] base map, xe [N,ce,th,tw] extra core values (or None: no cores). Returns (base map, extra
        cores) of this conv."""
        cb = self.cb
        B, _, H, W = xb.shape
        qb, s_u = self._q(qin, xb, per)
        if xe is None:
            if self.int_acc:
                wi, sw = qw_int(qin.conv)
                Sb = int_sums(F.pad((qb / s_u).round(), (1, 1, 1, 1)), wi[:cb, :cb])
                ob = rescale(Sb, s_u, sw[:cb], qin.conv.bias[:cb])
            else:
                w, b = self._w(qin)
                ob = F.conv2d(qb.contiguous(), w[:cb, :cb].contiguous(), b[:cb], 1, 1)
            if self.count:
                self.last_macs += cb * cb * 9 * B * H * W
            return ob, None
        qe, _ = self._q(qin, xe, per)
        qb_h, qe_h = geo.halo(qb), geo.halo_cores(qe, B)
        if self.int_acc:
            wi, sw = qw_int(qin.conv)
            b = qin.conv.bias
            Sb = int_sums(F.pad((qb / s_u).round(), (1, 1, 1, 1)), wi[:cb, :cb])
            ce_codes = (qe_h / s_u).round()
            Sbe = int_sums(ce_codes, wi[:cb, cb:])
            Se = int_sums(torch.cat([(qb_h / s_u).round(), ce_codes], 1), wi[cb:])
            ob = rescale(geo.add_cores(Sb, Sbe), s_u, sw[:cb], b[:cb])
            oe = rescale(Se, s_u, sw[cb:], b[cb:])
        else:
            w, b = self._w(qin)
            ob = F.conv2d(qb.contiguous(), w[:cb, :cb].contiguous(), b[:cb], 1, 1)
            oe = F.conv2d(torch.cat([qb_h, qe_h], 1), w[cb:].contiguous(), b[cb:])
            ob = geo.add_cores(ob, F.conv2d(qe_h, w[:cb, cb:].contiguous()))
        if self.count:
            npx = geo.N * geo.th * geo.tw
            self.last_macs += 9 * (cb * cb * B * H * W + self.ce * self.c * npx + cb * self.ce * npx)
        oe = torch.where(geo.vc, oe, torch.zeros((), dtype=oe.dtype, device=oe.device))   # off-image core pixels
        return ob, oe

    def _packed(self, x, idx):
        B, _, H, W = x.shape
        per = float(self.c_in * H * W)
        geo = Geo(idx, H, W, self.tile, x.device) if idx is not None else None
        xb = x[:, :self.cb]
        xe = None
        if geo is not None and self.hybrid:
            xe = torch.cat([geo.core(x[:, self.cb:self.c_par]),
                            torch.zeros(geo.N, self.c_new, geo.th, geo.tw, dtype=x.dtype, device=x.device)], 1)
        elif geo is not None:
            xe = torch.zeros(geo.N, self.ce, geo.th, geo.tw, dtype=x.dtype, device=x.device) if self.widen else \
                geo.core(x[:, self.cb:])
        for blk in self.blocks():
            hb, he = self._conv_p(blk.c1, xb, xe, geo, per)
            hb = F.leaky_relu(hb, 0.1)
            he = F.leaky_relu(he, 0.1) if he is not None else None
            db, de = self._conv_p(blk.c2, hb, he, geo, per)
            xb = xb + db
            xe = xe + de if xe is not None else None
        if self.widen:
            return xb
        if self.hybrid:   # inherited routed channels go to up1 / the state; the new ones end here
            ext = geo.to_image(xe[:, :self.n_inh], B).to(xb.dtype) if geo is not None else \
                torch.zeros(B, self.n_inh, H, W, dtype=xb.dtype, device=xb.device)
            return torch.cat([xb, ext], 1)
        ext = geo.to_image(xe, B).to(xb.dtype) if geo is not None else \
            torch.zeros(B, self.ce, H, W, dtype=xb.dtype, device=xb.device)
        return torch.cat([xb, ext], 1)

    def forward(self, x):
        assert not ch.CX.on, 'charge-neuron mode is not supported on the routed-width trunk'
        idx = self._ctx.get('idx')
        if self.count:
            self.last_macs = 0
        T5.mark('rec')
        if self.perm is not None:
            x = x.index_select(1, self.p_idx)
        assert self.impl == 'masked' or self._ctx.get('M') is None, 'training grid: masked reference only'
        y = self._masked(x, idx) if self.impl == 'masked' else self._packed(x, idx)
        return y.index_select(1, self.p_inv) if self.perm is not None else y


# -------------------------------------------------------------------------------------------------- the model
class LiveVSR4RW(T5.LiveVSR5):
    """v4 with a routed-width trunk. Inherits lv/tiles.py's TileHost step (router before the step, router state carried)
    and LiveVSR5's checkpointed training forward / burn / compile_step (they only use step() and the router keys)."""

    def __init__(self, c_f=48, n_feat=2, c_r=80, n_rec=12, up=(32, 16), c_o=32, ages=(2, 4), max_off=4.0, c_h=32,
                 rw_mode='split', rw_cb=40, rw_ce=40, t_k=20, t_hold=0, t_rot=0.2, rw_sel='route', rw_impl='packed', rw_perm=None):
        LiveVSR4.__init__(self, c_f, n_feat, c_r, n_rec, up, c_o, ages, max_off, c_h)
        widen = rw_mode == 'widen'
        if widen:
            assert rw_cb == c_r, 'widen keeps all of v4 (cb = c_r)'
            blocks = [RB(c_r + rw_ce) for _ in range(n_rec)]
        elif rw_mode == 'hybrid':
            assert rw_cb < c_r < rw_cb + rw_ce, 'hybrid: cb < c_r < cb + ce'
            blocks = [RB(rw_cb + rw_ce) for _ in range(n_rec)]
        else:
            assert rw_mode == 'split' and rw_cb + rw_ce == c_r, 'split: cb + ce = c_r'
            blocks = list(self.rec)
        self.rec = RWRec(blocks, rw_cb, rw_ce, widen, t_k, t_hold, t_rot, c_par=c_r)
        # scripts/train.py --arch v4rw: rw_sel 'uniform' = the fixed evenly spaced pattern (uniform arm), rw_impl
        # 'masked' = the full-frame reference (bit-equal to v4 at quota 60 in float). Defaults = unchanged.
        assert rw_sel in ('route', 'uniform') and rw_impl in ('packed', 'masked')
        if rw_sel == 'uniform' and self.rec.mode != 'off':
            self.rec.mode = 'uniform'
        self.rec.impl = rw_impl
        # rw_perm: trunk group order (set_perm); the weights are loaded afterwards, already permuted (permute_state_dict)
        self.rec.set_perm(rw_perm, permute_weights=False)

    def set_int_acc(self, on):
        self.rec.int_acc = bool(on)

    def set_quota(self, k):
        self.rec.set_quota(k)

    # ------------------------------------------------ r32: training-only crop-local grid (scripts/train.py)
    def set_train_grid(self, tile):
        """tile (e.g. 32): in TRAINING mode with rec.train_spec set, the cores are the crop-local tile grid and the
        routed pixels per sample are spec[:, 0] (train_mask); eval / deployment keep the 30x32 grid and the quota."""
        assert self.rec.impl == 'masked', 'training grid: masked reference only'
        self.rec.train_tile = (int(tile), int(tile)) if tile else None

    def _step_tg(self, lr, prev, rfeat, out, flow, hist, spec, *hb):
        bank, fls = self._unpack(hb)
        st = dict(mem=None, t=1, prev=prev, rfeat=rfeat, out=out, bank=bank, fls=fls, hist=hist, t_spec=spec)
        sr, s2, _ = self.step(lr, st, None, None, flow)
        return sr, s2['rfeat'], s2['fls'][0]

    def compile_step(self):
        super().compile_step()
        self._step_cg = torch.compile(self._step_tg, dynamic=False)

    def forward(self, lrs, mvs=None, flows=None, state=None, return_state=False):
        spec = self.rec.train_spec
        if not (self.training and self.rec.train_tile is not None and spec is not None):
            return super().forward(lrs, mvs, flows, state, return_state)   # unchanged
        assert state is None, 'training grid: no carried state'
        st, outs = self.init_state(lrs[:, 0]), []
        for t in range(lrs.shape[1]):
            fl = None if (flows is None or t == 0) else flows[:, t]
            if t > 0 and self.ckpt and torch.is_grad_enabled():
                fn = getattr(self, '_step_cg', None) or self._step_tg
                sr, r, flm = checkpoint(fn, lrs[:, t], st['prev'], st['rfeat'], st['out'], fl, st['hist'], spec,
                                        *st['bank'], *st['fls'], use_reentrant=False)
                st = self._advance(st, r, flm, lrs[:, t], sr.clamp(0, 1))
            else:
                sr, st, _ = self.step(lrs[:, t], dict(st, t_spec=spec), None, None, fl)
            outs.append(sr)
        if return_state:
            return torch.stack(outs, 1), [], st
        return torch.stack(outs, 1), []


def rw_args(parent_args, mode='split', cb=40, ce=40, k=20, hold=0, rot=0.2, perm=None):
    a = {k_: parent_args[k_] for k_ in V4_KEYS if k_ in parent_args}
    d = dict(a, arch='v4rw', rw_mode=mode, rw_cb=cb, rw_ce=ce, t_k=k, t_hold=hold, t_rot=rot)
    if parse_gperm(perm) is not None:
        d['rw_perm'] = ','.join(str(g) for g in parse_gperm(perm))
    return d


def build_rw(args):
    """Model from an args dict (rw_args): the architecture only (load weights with load_state_dict)."""
    kw = {k_: args[k_] for k_ in V4_KEYS + RW_KEYS if k_ in args}
    if isinstance(kw.get('ages'), str):
        kw['ages'] = tuple(int(z) for z in kw['ages'].split(','))
    return LiveVSR4RW(**kw)


@torch.no_grad()
def _widen_block(rb, ce, seed):
    """RB(c + ce) whose base rows are rb's (base <- extra = 0), extra rows default-initialised (seeded)."""
    c = rb.c1.conv.in_channels
    dev = rb.c1.conv.weight.device
    torch.manual_seed(seed)
    nb = RB(c + ce).to(dev)
    for name in ('c1', 'c2'):
        s, d = getattr(rb, name), getattr(nb, name)
        d.conv.weight[:c, :c] = s.conv.weight
        d.conv.weight[:c, c:] = 0
        d.conv.bias[:c] = s.conv.bias
        d.theta[:c] = s.theta
        d.aq.step.copy_(s.aq.step); d.aq.ready.copy_(s.aq.ready)
        if getattr(s.aq, '_ready', False):
            d.aq._ready = True
        d.aq.q, d.conv.q = s.aq.q, s.conv.q
    return nb


def from_parent(parent, mode='split', cb=40, ce=40, k=20, hold=0, rot=0.2, seed=0, perm=None):
    """A routed-width model from a loaded v4 (deep copy: the parent is untouched). 'split': v4's blocks, channels
    0..cb-1 base, cb..79 extra. 'widen': cb = 80, ce new zero-init-to-base channels (step-0 bit-equal on the base).
    'hybrid': cb < 80 always on, v4's cb..79 + (cb + ce - 80) new zero-init-to-inherited channels on the cores
    (PRESETS H60 / H40; bit-equal to v4 at quota 60)."""
    assert isinstance(parent, LiveVSR4) and not isinstance(parent, T5.LiveVSR5), 'parent must be a plain v4'
    m = copy.deepcopy(parent)
    m.__class__ = LiveVSR4RW
    c_r = m.c_r
    if mode == 'widen':
        assert cb == c_r
        blocks = [_widen_block(b, ce, seed + i) for i, b in enumerate(m.rec)]
    elif mode == 'hybrid':
        assert cb < c_r < cb + ce
        blocks = [_widen_block(b, cb + ce - c_r, seed + i) for i, b in enumerate(m.rec)]
    else:
        assert mode == 'split' and cb + ce == c_r
        blocks = list(m.rec)
    m.rec = RWRec(blocks, cb, ce, mode == 'widen', k, hold, rot, c_par=c_r)
    m.rw_args = dict(rw_mode=mode, rw_cb=cb, rw_ce=ce, t_k=k, t_hold=hold, t_rot=rot)
    if parse_gperm(perm) is not None:
        m.rec.set_perm(perm)
        m.rw_args['rw_perm'] = ','.join(str(g) for g in m.rec.gperm)
    return mark_ready(m)


def mark_ready(m):
    """Set the python ready flag of every initialised quantiser (ActQ caches bool(ready) on its first call; under
    torch.compile that first bool() of a tensor would break the graph)."""
    for q in m.modules():
        if isinstance(q, quant.ActQ) and bool(q.ready):
            q._ready = True
    return m


def from_preset(parent, name, k, hold=0, rot=0.2, seed=0, perm=None):
    """Hybrid preset ('H60' / 'H40') at quota k from a loaded v4 (perm: trunk group order, see set_perm)."""
    p_ = PRESETS[name]
    return from_parent(parent, 'hybrid', p_['cb'], p_['ce'], k, hold, rot, seed, perm)


# ----------------------------------------------------------------------------------- group permutation (r29)
def _pf(gperm, n, c_par=80):
    p = group_channels(gperm, c_par)
    return torch.cat([p, torch.arange(c_par, n)])


def permute_state_dict(sd, gperm, c_par=80):
    """A v4 / v4rw state dict with the 12 trunk blocks' tensors reordered for set_perm(gperm) (rows and columns of
    rec.<i>.c{1,2}.conv.weight, their biases and thresholds; new channels >= c_par keep their place). For a trainer that
    builds v4rw from args with rw_perm and loads (widened) parent weights. Returns a new dict."""
    g = parse_gperm(gperm)
    out = dict(sd)
    if g is None:
        return out
    for k_, v in sd.items():
        parts = k_.split('.')
        if len(parts) >= 4 and parts[0] == 'rec' and parts[1].isdigit() and parts[2] in ('c1', 'c2') and \
                k_.endswith(('conv.weight', 'conv.bias', '.theta')):   # not the scalar quantiser step / ready flag
            pf = _pf(g, v.shape[0], c_par).to(v.device)
            if k_.endswith('conv.weight'):
                out[k_] = v[pf][:, pf].clone()
            elif k_.endswith('conv.bias') or k_.endswith('.theta'):
                out[k_] = v[pf].clone()
    return out


@torch.no_grad()
def permute_v4(parent, gperm):
    """PHYSICAL group permutation of a whole plain v4 (cross-check of the remap list; not bit-exact in float because
    conv input channels change summation order): trunk channel j of the copy = v4 channel idx[j]. Remaps rec_in output
    rows and its g_r input columns, the 12 blocks (rows, columns, biases, thresholds), oh1's g0 input columns, oh2's
    per-group offset (dx, dy) and confidence rows (group_warp group j reads v4 group gperm[j]), the older-read
    projections' input columns and up1's input columns. The recurrent state / bank then hold the permuted features."""
    g = parse_gperm(gperm)
    m = copy.deepcopy(parent)
    if g is None:
        return m
    c_r, c_f, G = m.c_r, m.stem.conv.out_channels, m.G_OFF
    assert G == N_GROUPS
    p = group_channels(g, c_r).to(m.rec_in.conv.weight.device)

    def cols(qin, lo):
        w = qin.conv.weight
        idx = torch.arange(w.shape[1], device=w.device)
        idx[lo:lo + c_r] = lo + p
        w.copy_(w[:, idx]); qin.theta.copy_(qin.theta[idx])

    def rows(conv, idx):
        conv.weight.copy_(conv.weight[idx]); conv.bias.copy_(conv.bias[idx])
    rows(m.rec_in.conv, p); cols(m.rec_in, c_f)                       # rec_in: output rows; g_r input columns
    for b in m.rec:
        for qin in (b.c1, b.c2):
            rows(qin.conv, p); cols(qin, 0)
    cols(m.oh1, c_f)                                                   # oh1 reads [f, g0]
    gi = torch.tensor(g, device=p.device)
    rows(m.oh2.conv, torch.cat([torch.stack([2 * gi, 2 * gi + 1], 1).flatten(), 2 * G + gi]))
    for q_ in m.old:
        cols(q_, 0)
    cols(m.up1, 0)
    return m


def group_importance(model, clips, frames=100, loss='mse'):
    """Per v4 group (and channel) importance of the trunk's residual stream, on a plain v4 (eval mode, its own state
    rolled from a reset at frame 0, cached flow): 'energy' = mean of a^2 and 'taylor' = mean of |a x dL/da|, over the 12
    block inputs and the trunk output, every pixel and frame; L = MSE of the frame's output vs its HR frame (gradient
    of that frame only; state detached). clips: iterable of (lr [T,3,H,W], hr [T,3,4H,4W], flow [T,2,H,W]); lr / flow
    on the model's device. Returns dict(energy=[4], taylor=[4], energy_ch=[80], taylor_ch=[80], frames=n)."""
    from lv.model import detach_state
    acts = []
    hooks = [b.register_forward_pre_hook(lambda mod, inp: acts.append(inp[0])) for b in model.rec]
    hooks.append(model.rec.register_forward_hook(lambda mod, inp, out: acts.append(out)))
    c_r = model.c_r
    dev = model.rec_in.conv.weight.device
    e = torch.zeros(c_r, dtype=torch.float64, device=dev); t_ = torch.zeros_like(e); n = 0
    req = [p_.requires_grad for p_ in model.parameters()]
    for p_ in model.parameters():
        p_.requires_grad_(False)                       # gradients w.r.t. the activations only
    try:
        for lr, hr, fl in clips:
            st = model.init_state(lr[:1])
            for t in range(min(frames, lr.shape[0])):
                acts.clear()
                x = lr[t:t + 1]
                with torch.enable_grad():
                    def keep(mod, inp):
                        inp[0].requires_grad_(True); return None
                    h0 = model.rec[0].register_forward_pre_hook(keep, prepend=True)
                    try:
                        sr, st2, _ = model.step(x, st, None, None, fl[t:t + 1] if t else None)
                    finally:
                        h0.remove()
                    for a_ in acts:
                        a_.retain_grad()
                    y = hr[t:t + 1].to(sr.device, sr.dtype)
                    L = ((sr - y) ** 2).mean() if loss == 'mse' else (sr - y).abs().mean()
                    L.backward()
                with torch.no_grad():
                    for a_ in acts:
                        a64 = a_.detach().double()
                        e += (a64 ** 2).mean((0, 2, 3))
                        gr = a_.grad.double() if a_.grad is not None else torch.zeros_like(a64)
                        t_ += (a64 * gr).abs().mean((0, 2, 3))
                n += 1
                st = detach_state(st2)
    finally:
        for h in hooks:
            h.remove()
        for p_, r_ in zip(model.parameters(), req):
            p_.requires_grad_(r_)
    gs = c_r // N_GROUPS
    e, t_ = (e / max(n, 1)).cpu(), (t_ / max(n, 1)).cpu()
    return dict(energy=[float(e[i * gs:(i + 1) * gs].sum()) for i in range(N_GROUPS)],
                taylor=[float(t_[i * gs:(i + 1) * gs].sum()) for i in range(N_GROUPS)],
                energy_ch=e.tolist(), taylor_ch=t_.tolist(), frames=n)
