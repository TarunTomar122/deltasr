"""Tile expert : a fixed number of LR tiles per frame get extra depth.

Per frame t (v5 = LiveVSR5, on the v4 front end):
  r0   = rec_in([f, g_r, g_o, b_2, b_4])                       v4 front end, unchanged
  r_b  = first n_base of v4's reconstruction blocks (r0)       6 of 12 (80 planes, full frame)
  r_a  = r_b + adapter(r_b)                                    zero-initialised 1x1 80->80 (QIn), full frame
  sel  = router(current LR frame, router state)                k of the 6 x 10 grid of 30 x 32 LR cores
  r    = r_a with the k selected cores replaced by expert(r_a) n_blocks expert blocks, packed (below)
  sr   = up(r) + bicubic(lr)                                   v4's upsampler, shared, once on the assembled map
  r (assembled) is what the next frame reads (t-1 gather, bank) and sr.clamp(0, 1) is the displayed output.

Expert block (valid): x -> crop1(x) + c2(lrelu(c1(x), 0.1)), c1 = valid 3x3 80->56, c2 = 1x1 56->80, both conv inputs
through QIn-style quantisers (signed 10-bit codes, int8 weights). c2 is zero-initialised, so inserting the expert
leaves the model's output unchanged. Each block consumes one LR pixel of halo per side.

Packed path (deployed): the k cores are gathered ONCE from r_a with an exact halo of n_blocks LR pixels (zeros outside
the image), batched as [B*k, 80, 30+2n, 32+2n], run through the blocks on shrinking valid tensors (off-image positions
re-zeroed after every block, exactly what the zero padding of a full-frame conv sees), and the k disjoint 30 x 32 cores
are scattered back. Masked reference (testing): the same blocks on the whole frame with zero padding, then the selected
cores are taken. The two agree to float tolerance; with integer accumulation (set_int_acc(True): the int8 weight x
10-bit code products summed exactly in float64) they agree bit for bit, including image edges and border tiles.

Router (no weights). Score = sum over the core of the current LR frame's BT.601 luma gradient energy
(gx^2 + gy^2, 0-255 scale; scripts/screen_s2.py lr_grad_energy / tile_sum, the pre-registered S2 rule). Ties are broken
by tile index (row-major), so an identical frame always gives the same mask. Selection modes (TiledRec.mode):
  'route'   t_hold = 0: pure top-k.
            t_hold > 0: k_rot = round(t_rot * k) rotation slots (1/5 of the quota), k - k_rot rank slots.
              rank slots: a tile that entered a rank slot stays there for at least t_hold frames (locked); the free
                rank slots go to the best-ranked tiles that are not locked (a selected tile past its hold that is still
                among the best keeps its slot);
              rotation slots: the tiles outside the rank slots that have gone longest without an expert pass, ties by
                gradient rank then tile index (no hold), so every tile is revisited (k=30: ~5 frames, k=20: ~10).
              After a reset everything is equally fresh, so the first frame is exactly the pure top-k.
  'uniform' fixed equal-budget pattern: (row + col) % (60 / k) == 0 (checkerboard at 30/60, diagonal at 20/60).
  'off'     no expert (slim base + adapter only).
  A state entry 't_force' ([B, k] tile indices) overrides the selection (timing of clustered/scattered masks, uniform
  random training cores). Router state in the step state dict: t_rank (bool, in a rank slot), t_sel (bool, selected),
  t_age (consecutive frames selected), t_stale (frames since the last expert pass); init_state() drops them (reset).
On a frame that is not 180 x 320 the grid is ceil(H/30) x ceil(W/32) (partial tiles zero-padded: their score counts only
real pixels and their off-image part is masked) and the quota scales to max(1, round(k * n_tiles / 60)).

The expert attaches to any model whose step() calls self.rec(r0) once on the reconstruction input (LiveVSR4 = v4 and
LiveVSR2-wide = v3): TileHost wraps step() and swaps .rec for a TiledRec that keeps the parent's first n_base blocks
(state-dict keys rec.0 .. rec.{n_base-1} unchanged, so a v4 / v3 checkpoint loads into it). Charge-neuron (spiking)
mode is not supported on the expert."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .quant import QConv2d, ActQ, round_ste, AMAX
from .model import QIn, LiveVSR2, LiveVSR4, V4_KEYS
from . import charge as ch
from torch.utils.checkpoint import checkpoint

TILE = (30, 32)        # LR core (rows, cols): the S2 grid, 6 x 10 at 180 x 320
REF_TILES = 60         # quota k is given for the 60-tile 180 x 320 frame
SIZES = {'lean': dict(n_base=6, t_blocks=7, t_k=30), 'deep': dict(n_base=6, t_blocks=14, t_k=20)}

# Stage marks (timing breakdown only, scripts/bench_v5.py): MARK['fn'] = callable(name) is called at the start of each
# stage of the step: router, front, base, gather, expert, scatter, upsample. None (the default) = no marks; under
# torch.compile a None mark costs nothing (one specialization check), a set mark is a graph break per stage (bench_v5 wraps it in
# torch._dynamo.disable).
MARK = {'fn': None}


def mark(name):
    fn = MARK['fn']
    if fn is not None:
        fn(name)


# ------------------------------------------------------------------------------------------------------------ router
def grad_energy(lr):
    """lr [B,3,H,W] in [0,1] -> [B,H,W] float32: (gx^2 + gy^2) of BT.601 luma on the 0-255 scale, forward differences
    zero-padded at the right / bottom edge (scripts/screen_s2.lr_grad_energy, same operations in the same order)."""
    x = lr.float() * 255.0
    y = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    gx = F.pad(y[:, :, 1:] - y[:, :, :-1], (0, 1))
    gy = F.pad(y[:, 1:] - y[:, :-1], (0, 0, 0, 1))
    return gx ** 2 + gy ** 2


def grid_of(H, W, tile=TILE):
    return -(-H // tile[0]), -(-W // tile[1])


def quota(k, R, C):
    n = R * C
    return k if n == REF_TILES else max(1, min(n, int(round(k * n / REF_TILES))))


def tile_scores(lr, tile=TILE):
    """[B, R*C] float64 per-core sums of grad_energy (row-major tile index; partial tiles sum real pixels only)."""
    e = grad_energy(lr).double()
    B, H, W = e.shape
    R, C = grid_of(H, W, tile)
    e = F.pad(e, (0, C * tile[1] - W, 0, R * tile[0] - H))
    return e.view(B, R, tile[0], C, tile[1]).sum((2, 4)).flatten(1)


def _scatter_bool(n, ids):
    return torch.zeros(ids.shape[0], n, dtype=torch.bool, device=ids.device).scatter(1, ids, True)


def uniform_ids(R, C, k, device):
    """Equal-budget fixed pattern: (row + col) % (n / k) == 0 when that gives exactly k tiles (checkerboard at 30/60,
    evenly spaced diagonals at 20/60), else k evenly spaced row-major indices."""
    n = R * C
    if n % k == 0:
        ids = [r * C + c for r in range(R) for c in range(C) if (r + c) % (n // k) == 0]
        if len(ids) == k:
            return torch.tensor(ids, device=device)
    return torch.tensor(sorted({int(i * n / k) for i in range(k)}), device=device)


def clustered_ids(R, C, k, device, corner=0):
    """k tiles packed into one compact block of whole rows (the clustered timing mask), anchored at a frame corner:
    0 top-left, 1 bottom-right (so both corners' off-image halos are exercised)."""
    ids = list(range(k)) if corner == 0 else list(range(R * C - k, R * C))
    return torch.tensor(ids, device=device)


@torch.no_grad()
def route(scores, state, k, hold=0, rot=0.2):
    """scores [B,N] (higher = more detail); state: the carried router state ({} after a reset). Returns (sel [B,N] bool
    with exactly k True, new_rank [B,N] bool = tiles in rank slots, grank [B,N] gradient rank, 0 = best).
    Deterministic: ties go to the lower tile index. advance_router() turns sel/new_rank into the next state."""
    B, N = scores.shape
    dev = scores.device
    order = torch.sort(-scores, dim=1, stable=True).indices          # best first, equal scores by tile index
    ar = torch.arange(N, device=dev).expand(B, N)
    grank = torch.empty_like(order).scatter_(1, order, ar)            # rank of each tile (0 = best)
    prev = state.get('t_rank')
    if hold <= 0:
        rank_ids = order[:, :k]
        sel = _scatter_bool(N, rank_ids)
        new_rank = sel
    else:
        k_rot = int(round(k * rot)); k_rank = k - k_rot
        # 4-frame minimum hold for every selected tile, without letting held rotation tiles take rank
        # slots: held rank tiles keep rank slots, held rotation tiles keep rotation slots (t_rank = rank-slot members,
        # t_sel = whole selection, t_age = consecutive selected frames)
        if prev is not None:
            held = state['t_sel'] & (state['t_age'] < hold)
            locked = held & prev                      # held in a rank slot
            locked_rot = held & ~prev                 # held in a rotation slot
            key = torch.where(locked, torch.full_like(grank, -1),
                              torch.where(locked_rot, torch.full_like(grank, 1 << 41), grank))
        else:
            locked = locked_rot = torch.zeros_like(grank, dtype=torch.bool)
            key = grank
        rank_ids = torch.sort(key, dim=1, stable=True).indices[:, :k_rank]
        new_rank = _scatter_bool(N, rank_ids)
        stale = state['t_stale'] if prev is not None else torch.zeros_like(grank)
        key2 = torch.where(new_rank, torch.full_like(grank, 1 << 40),     # held rotation tiles first, then stalest
                           torch.where(locked_rot, torch.full_like(grank, -(1 << 40)), grank - stale * N))
        rot_ids = torch.sort(key2, dim=1, stable=True).indices[:, :k_rot]
        sel = new_rank | _scatter_bool(N, rot_ids)
    return sel, new_rank, grank


def advance_router(state, sel, new_rank):
    """Router bookkeeping after a frame's selection (also for forced selections)."""
    prev = state.get('t_rank')
    zero = torch.zeros(sel.shape, dtype=torch.long, device=sel.device)
    # t_rank = rank-slot members, t_sel = whole selection, t_age = consecutive frames selected (any slot type)
    if prev is None:
        age = torch.where(sel, zero + 1, zero)
        stale = torch.where(sel, zero, zero + 1)
    else:
        age = torch.where(sel, torch.where(state['t_sel'], state['t_age'] + 1, zero + 1), zero)
        stale = torch.where(sel, zero, (state['t_stale'] + 1).clamp(max=1 << 20))
    return dict(t_rank=new_rank, t_sel=sel, t_age=age, t_stale=stale)


def sel_to_idx(sel, k):
    """bool [B,N] with exactly k True -> [B,k] ascending indices (static shape: no nonzero())."""
    N = sel.shape[1]
    key = torch.arange(N, device=sel.device).expand_as(sel) + (~sel).long() * N
    return torch.sort(key, dim=1).values[:, :k]


# ------------------------------------------------------------------------------------------------------------ expert
class XActQ(ActQ):
    """ActQ whose forward value uses exactly the learned step (s.detach() + 0, not s*g + (s - s*g)), so the quantised
    value of a pixel does not depend on the tensor's shape: packed patches and the full-frame reference give identical
    codes. Same LSQ gradient as ActQ (d s_used / d step = g, the step-gradient scale; audit 1805: this was 1 + g) and the
    same first-batch initialisation."""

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
                    self.step.fill_(float(2 * x.abs().mean() / AMAX ** 0.5) + 1e-6)
                    self.ready.fill_(True)
                self._ready = True
        s = self.step.abs() + 1e-6
        g = 1.0 / (x.numel() / x.shape[0] * AMAX) ** 0.5
        s = s.detach() + (s * g - (s * g).detach())   # value exactly s; gradient g (LSQ), as ActQ
        return round_ste(x / s).clamp(-AMAX, AMAX) * s


def _int_conv(conv, q, s):
    """conv of q = codes * s with integer accumulation: sum(code x int8 weight) exactly (float64 GEMM of integers,
    order independent), then one elementwise rescale + bias. Valid (no padding)."""
    w = conv.weight
    sw = w.detach().abs().flatten(1).amax(1).clamp_min(1e-8) / 127
    wi = (w / sw[:, None, None, None]).round().clamp(-127, 127).double()
    codes = (q / s).round().double()
    N, _, h, wd = codes.shape
    k = w.shape[-1]
    cols = F.unfold(codes, k)                                                   # [N, Ci*k*k, L]
    o = torch.matmul(wi.reshape(wi.shape[0], -1), cols)                         # [N, Co, L], exact integers
    o = o.view(N, wi.shape[0], h - k + 1, wd - k + 1)
    return (o * (s.double() * sw.double())[None, :, None, None]).float() + conv.bias[None, :, None, None]


class XIn(QIn):
    """QIn for the expert: XActQ input quantiser, valid conv, optional exact integer accumulation."""

    def __init__(self, c):
        super().__init__(c)
        self.aq = XActQ()
        self.int_acc = False

    def forward(self, x):
        assert not ch.CX.on, 'charge-neuron mode is not supported on the tile expert'
        q = self.aq(x)
        if self.int_acc and self.aq.q and self.conv.q:
            return _int_conv(self.conv, q, self.aq.step.abs() + 1e-6)
        return self.conv(q.contiguous())


class ExpertBlock(nn.Module):
    def __init__(self, c=80, h=56, zero=True):
        super().__init__()
        self.c1 = XIn(QConv2d(c, h, 3, padding=0))
        self.c2 = XIn(QConv2d(h, c, 1, padding=0))
        if zero:
            nn.init.zeros_(self.c2.conv.weight); nn.init.zeros_(self.c2.conv.bias)

    def forward(self, x):   # valid: [N,c,h,w] -> [N,c,h-2,w-2]
        return x[:, :, 1:-1, 1:-1] + self.c2(F.leaky_relu(self.c1(x), 0.1))


class TileExpert(nn.Module):
    def __init__(self, c=80, h=56, n_blocks=7, tile=TILE, zero=True):
        super().__init__()
        self.tile = tuple(tile)
        self.blocks = nn.ModuleList([ExpertBlock(c, h, zero) for _ in range(n_blocks)])

    def set_int_acc(self, on):
        for m in self.modules():
            if isinstance(m, XIn):
                m.int_acc = bool(on)

    def packed(self, r, idx):
        """r [B,C,H,W]; idx [B,k] tile indices. Gather k cores + n px halo once, run the blocks, scatter the cores."""
        B, C, H, W = r.shape
        th, tw = self.tile
        R, Cc = grid_of(H, W, self.tile)
        Hp, Wp = R * th, Cc * tw
        n = len(self.blocks)
        ph, pw = th + 2 * n, tw + 2 * n
        k = idx.shape[1]
        pad = (n, n + Wp - W, n, n + Hp - H)
        dev = r.device
        rows, cols = (idx // Cc).flatten(), (idx % Cc).flatten()                # [B*k]
        bi = torch.arange(B, device=dev).repeat_interleave(k)[:, None, None]
        # explicit pixel coordinates (no overlapping unfold views: their backward does not compile on every backend)
        Y = (rows * th)[:, None, None] + torch.arange(ph, device=dev)[None, :, None]   # [B*k,ph,1] in the padded map
        X = (cols * tw)[:, None, None] + torch.arange(pw, device=dev)[None, None, :]   # [B*k,1,pw]
        x = F.pad(r, pad).permute(0, 2, 3, 1)[bi, Y, X].permute(0, 3, 1, 2)      # [B*k,C,ph,pw] gather once
        vm = F.pad(torch.ones(H, W, device=dev, dtype=x.dtype), pad)[Y, X][:, None]   # 1 = inside the image
        mark('expert')
        for j, blk in enumerate(self.blocks):
            x = blk(x)
            x = x * vm[:, :, j + 1:ph - j - 1, j + 1:pw - j - 1]                # off-image = zero padding of the reference
        mark('scatter')
        Yc, Xc = Y[:, n:n + th] - n, X[:, :, n:n + tw] - n                       # the cores in the unpadded grid
        o = F.pad(r, (0, Wp - W, 0, Hp - H)).permute(0, 2, 3, 1)
        o = o.index_put((bi, Yc, Xc), x.permute(0, 2, 3, 1).to(o.dtype))        # scatter the disjoint cores
        return o.permute(0, 3, 1, 2)[:, :, :H, :W].contiguous()

    def masked(self, r, idx):
        """Reference: the blocks on the whole frame with zero padding, then the selected cores are taken."""
        B, C, H, W = r.shape
        x = r
        mark('expert')
        for blk in self.blocks:
            x = blk(F.pad(x, (1, 1, 1, 1)))
        return torch.where(self.pixel_mask(idx, H, W), x, r)

    def pixel_mask(self, idx, H, W, scale=1):
        th, tw = self.tile
        R, Cc = grid_of(H, W, self.tile)
        sel = _scatter_bool(R * Cc, idx).view(-1, 1, R, Cc)
        return sel.repeat_interleave(th * scale, 2).repeat_interleave(tw * scale, 3)[:, :, :H * scale, :W * scale]


class TiledRec(nn.Module):
    """Drop-in for a model's .rec: the parent's first n_base blocks (children '0'..), optional adapter, tile expert."""

    def __init__(self, blocks, c=80, t_blocks=7, t_hid=56, t_k=30, t_hold=4, t_rot=0.2, adapter=True, tile=TILE):
        super().__init__()
        self.n_base = len(blocks)
        for i, b in enumerate(blocks):
            self.add_module(str(i), b)
        self.adapter = None
        if adapter:
            self.adapter = QIn(QConv2d(c, c, 1, padding=0))
            nn.init.zeros_(self.adapter.conv.weight); nn.init.zeros_(self.adapter.conv.bias)
        self.expert = TileExpert(c, t_hid, t_blocks, tile) if t_blocks > 0 else None
        self.k, self.hold, self.rot, self.tile = int(t_k), int(t_hold), float(t_rot), tuple(tile)
        self.mode = 'route' if self.expert is not None else 'off'     # 'route' | 'uniform' | 'off'
        self.impl = 'packed'                                           # 'packed' | 'masked' (reference)
        self._ctx = {}                                                 # per-step: 'idx' (set by TileHost.step)

    def trunk(self, x):
        """The parent's first n_base blocks (before the adapter)."""
        for i in range(self.n_base):
            x = self._modules[str(i)](x)
        return x

    def adapt(self, x):
        return x + self.adapter(x) if self.adapter is not None else x

    def base(self, x):
        return self.adapt(self.trunk(x))

    def forward(self, x):
        x_in = x
        mark('base')
        x_pre = self.trunk(x)
        x = self.adapt(x_pre)
        if self._ctx.get('keep'):   # (input, pre-adapter trunk output, adapted features): pilot 5's feature loss
            self._ctx['feat'] = (x_in, x_pre, x)
        idx = self._ctx.get('idx')
        if self.expert is not None and idx is not None:
            mark('gather')
            x = self.expert.packed(x, idx) if self.impl == 'packed' else self.expert.masked(x, idx)
        mark('upsample')   # the rest of the step: v4 upsampler, bicubic add, state writes
        return x

    @torch.no_grad()
    def select(self, lr, state):
        """(idx [B,k] or None, router state to carry)."""
        if self.expert is None or self.mode == 'off':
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
            sel, new_rank, _ = route(tile_scores(lr, self.tile), state, k, self.hold, self.rot)
            idx = sel_to_idx(sel, k)
        rst = advance_router(state, sel, new_rank)
        if force is not None:
            rst['t_force'] = force
        return idx, rst


class TileHost:
    """Mixin: route before the parent's step, run it (its self.rec is a TiledRec), carry the router state."""

    def step(self, lr, state, mv=None, aux=None, flow=None):
        tr = self.rec
        mark('router')
        idx, rst = tr.select(lr, state)
        mark('front')
        tr._ctx['idx'] = idx
        sr, st, info = super().step(lr, state, mv, aux, flow)
        tr._ctx['idx'] = None
        st = dict(st)
        for k_, v_ in rst.items():
            st[k_] = v_
        info = dict(info)
        info['t_idx'] = idx
        return sr, st, info

    def forward_spiking(self, *a, **k):
        raise NotImplementedError('tile expert: charge-neuron (spiking) mode not supported')


ROUTER_KEYS = ('t_rank', 't_sel', 't_age', 't_stale')


class LiveVSR5(TileHost, LiveVSR4):
    """v5 = v4 front end + first n_base reconstruction blocks + zero-init 1x1 adapter + tile expert + v4 upsampler."""

    def __init__(self, c_f=48, n_feat=2, c_r=80, n_base=6, up=(32, 16), c_o=32, ages=(2, 4), max_off=4.0, c_h=32,
                 t_blocks=7, t_k=30, t_hold=4, t_rot=0.2, t_hid=56):
        LiveVSR4.__init__(self, c_f, n_feat, c_r, n_base, up, c_o, ages, max_off, c_h)
        self.rec = TiledRec(list(self.rec), c_r, t_blocks, t_hid, t_k, t_hold, t_rot)

    # training forward with checkpointing: the router state is carried through the checkpointed step
    def _step_t5(self, lr, prev, rfeat, out, flow, hist, t_rank, t_sel, t_age, t_stale, *hb):
        bank, fls = self._unpack(hb)
        st = dict(mem=None, t=1, prev=prev, rfeat=rfeat, out=out, bank=bank, fls=fls, hist=hist)
        if t_rank is not None:
            st.update(t_rank=t_rank, t_sel=t_sel, t_age=t_age, t_stale=t_stale)
        sr, s2, _ = self.step(lr, st, None, None, flow)
        return (sr, s2['rfeat'], s2['fls'][0]) + tuple(s2.get(k_) for k_ in ROUTER_KEYS)

    def compile_step(self):
        self._step_c = torch.compile(self._step_t5, dynamic=False)
        ch.use_compiled(True)

    def forward(self, lrs, mvs=None, flows=None, state=None, return_state=False):
        """As LiveVSR4.forward (incl. the carried-state options: state = a detached state from burn(), whose frame 0
        continues it with flows[:,0] as the boundary flow), with the router state carried through checkpointed steps."""
        carry = state is not None
        st = dict(state) if carry else self.init_state(lrs[:, 0])
        outs = []
        for t in range(lrs.shape[1]):
            first = t == 0 and not carry
            fl = None if (flows is None or first) else flows[:, t]
            if not first and self.training and self.ckpt and torch.is_grad_enabled():
                fn = self._step_c if getattr(self, '_step_c', None) is not None else self._step_t5
                res = self._ck(fn, lrs[:, t], st['prev'], st['rfeat'], st['out'], fl, st['hist'],
                               *[st.get(k_) for k_ in ROUTER_KEYS], *st['bank'], *st['fls'])
                st = self._after(st, res, lrs[:, t])
            else:
                sr, st, _ = self.step(lrs[:, t], st, None, None, fl)
                res = (sr,)
            outs.append(res[0])
        if return_state:
            return torch.stack(outs, 1), [], st
        return torch.stack(outs, 1), []

    def _after(self, st, res, lr):
        sr, r, flm = res[:3]
        st2 = self._advance(st, r, flm, lr, sr.clamp(0, 1))
        for k_, v in zip(ROUTER_KEYS, res[3:]):
            if v is not None:
                st2[k_] = v
        return st2

    @torch.no_grad()
    def burn(self, lrs, mvs=None, flows=None):
        """Burn-in frames without gradients; returns the detached state (incl. the router state)."""
        fn = self._step_c if getattr(self, '_step_c', None) is not None else self._step_t5
        _, st, _ = self.step(lrs[:, 0], self.init_state(lrs[:, 0]), None, None, None)
        for t in range(1, lrs.shape[1]):
            fl = None if flows is None else flows[:, t]
            res = fn(lrs[:, t], st['prev'], st['rfeat'], st['out'], fl, st['hist'],
                     *[st.get(k_) for k_ in ROUTER_KEYS], *st['bank'], *st['fls'])
            st = self._after(st, res, lrs[:, t])
        return {k_: (v.detach() if torch.is_tensor(v) else [x.detach() for x in v] if isinstance(v, list) else v)
                for k_, v in st.items()}


class LiveVSR3T(TileHost, LiveVSR2):
    """v3 (LiveVSR2, wide) with a TiledRec trunk (built by attach_tiles from a loaded parent; pilot 5)."""


V5_KEYS = tuple(k for k in V4_KEYS if k != 'n_rec') + ('n_base', 't_blocks', 't_k', 't_hold', 't_rot', 't_hid')


def build_v5(args):
    kw = {k: args[k] for k in V5_KEYS if k in args}
    if isinstance(kw.get('ages'), str):
        kw['ages'] = tuple(int(z) for z in kw['ages'].split(','))
    return LiveVSR5(**kw)


def attach_tiles(parent, n_base, t_blocks=7, t_k=30, t_hold=4, t_rot=0.2, t_hid=56, adapter=True):
    """A new model: the parent (LiveVSR2-wide or LiveVSR4) with its first n_base reconstruction blocks (shared module
    objects, so freeze / copy the parent as needed), an adapter and a tile expert. Parameters of the new layers live on
    the parent's device."""
    import copy
    m = copy.copy(parent)                      # shallow: shares every submodule with the parent
    m._modules = dict(parent._modules)
    m._parameters = dict(parent._parameters)
    m._buffers = dict(parent._buffers)
    m.__class__ = LiveVSR5 if isinstance(parent, LiveVSR4) else LiveVSR3T
    blocks = list(parent.rec)[:n_base] if not isinstance(parent.rec, TiledRec) else \
        [parent.rec._modules[str(i)] for i in range(min(n_base, parent.rec.n_base))]
    c = blocks[0].c1.conv.in_channels
    dev = next(parent.parameters()).device
    m.rec = TiledRec(blocks, c, t_blocks, t_hid, t_k, t_hold, t_rot, adapter).to(dev)
    return m


def new_modules(m):
    """The trainable new layers of a tiled model: adapter and expert."""
    return [x for x in (m.rec.adapter, m.rec.expert) if x is not None]


# ------------------------------------------------------------------------------------------------- deployed step
CUDAGRAPH_MODES = ('reduce-overhead', 'max-autotune')


def _clone(v):
    if torch.is_tensor(v):
        return v.clone()
    if isinstance(v, (list, tuple)):
        return type(v)(_clone(u) for u in v)
    if isinstance(v, dict):
        return {k: _clone(u) for k, u in v.items()}
    return v


def deploy_step(model, compile=True, mode='default', backend='inductor'):
    """The per-frame step as deployed / timed: step(lr, state, mv, aux, flow) -> (sr, state, info), same values as
    model.step. Works for any model with a v4-style step (LiveVSR4, LiveVSR5, LiveVSR3T).

    Compiled with static shapes (dynamic=False). The state's python frame counter 't' is kept OUTSIDE the compiled
    region: compiled with static shapes, a python int input is a constant specialization check, so passing state['t'] = 0, 1, 2, ...
    into torch.compile(model.step, dynamic=False) recompiles on every frame until the recompile limit, after which
    dynamo runs the whole step eagerly for good (the S5 run of 27 Nov: 16 ms compiled for frames 0-19, multi-second
    recompiles at 20-24, then ~46 ms eager for everything after). Here the compiled function always sees the constant
    't' = 0 (one specialization check value: 2 graphs per selection mode, first frame after a reset and recurrent frame; a v3 host's
    step reads state['t'], a v4 step tolerates its absence) and the real counter is advanced outside.
    Any other python number in the state is refused (it would recompile per value).

    mode 'reduce-overhead' / 'max-autotune' (CUDA graphs): every returned tensor is cloned out of the graph's static
    memory (the bank keeps r of frames t-1..t-3, which the next replay would overwrite)."""
    fn = model.step
    cg = False
    if compile:
        kw = dict(dynamic=False, backend=backend)
        if mode and mode != 'default' and backend == 'inductor':
            kw['mode'] = mode
        fn = torch.compile(model.step, **kw)
        cg = backend == 'inductor' and mode in CUDAGRAPH_MODES

    def step(lr, state, mv=None, aux=None, flow=None):
        t = state.get('t', 0)
        core = {'t': 0}   # constant internal counter (no frame-dependent specialization check); the real one is advanced below
        for k_, v_ in state.items():
            if k_ == 't':
                continue
            if isinstance(v_, (int, float)) and not isinstance(v_, bool):
                raise ValueError(f'state[{k_!r}] is a python number: it would recompile the static-shape step per value')
            core[k_] = v_
        if cg:
            torch.compiler.cudagraph_mark_step_begin()
        sr, st, info = fn(lr, core, mv, aux, flow)
        if cg:
            sr, st, info = _clone(sr), _clone(st), _clone(info)
        st = dict(st)
        st['t'] = t + 1
        return sr, st, info

    step.compiled = fn
    return step
