"""Packed execution of ONE 80-channel reconstruction block (RB: x + c2(lrelu(c1(x)))) on active 4x4 tiles only, checked
bit for bit against the reference, with executed multiply-adds and (--bench) wall time.

Two semantics, both exact against their reference:
  spiking  (= forward_spiking, the deployment path). Every conv input is a charge neuron whose receiver state r is the
           carried cache: on skipped tiles the conv input IS the slid r, so a conv needs a 1-pixel input halo read from
           the state buffer and never recomputes a neighbour. Order: neuron 1 on active cores -> scatter into r1 ->
           gather r1 cores + 1 px halo -> conv c1 (no padding) -> lrelu -> neuron 2 on cores -> scatter into r2 -> gather
           r2 + 1 px halo -> conv c2 -> + x. Halo work is input bytes only, no extra multiply-adds.
  gated    (= run_clip_gated / plain dense block, charge neurons off). No input cache: the active tile's two stacked convs
           need fresh x on a 2-pixel halo, and c1 is computed on the core + 1 px ring (extra multiply-adds).
Patches can be grouped into super-tiles of PxP tiles (--pack): fewer halo bytes/MACs per core pixel, but whole super-tiles
are computed (outputs on their inactive pixels are discarded, neurons there keep r because their mask is 0).

Every elementwise step calls the model's own maths (ActQ's LSQ with the FULL-frame step-gradient scale, charge._core,
QConv2d.qweight), so the only possible source of a difference is the conv reduction order for a different conv shape.

usage (repo root):
  check:  python scripts/packed_block.py [--blocks 0,5 --frames 3 --taus 1,2,3]
  bench:  python scripts/packed_block.py --bench --device cuda [--reps 50]"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
from lv.ckpt import load_eval_model
from lv.motion import block_motion, warp_int
from lv.gate import tile_mask, up_mask
from lv import charge as ch, quant

TILE = 4
SHARES = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)


# ----------------------------------------------------------------------------------------------------------- geometry
class Plan:
    """Patch geometry for one tile mask [1,1,h,w] (True = recompute) on an HxW frame, super-tiles of PxP tiles, tensors
    zero-padded by `pad` pixels. Flat indices into the padded [Hp*Wp] plane: core [N,T,T] and region(ring) [N,T+2g,T+2g]."""

    def __init__(self, mask, H, W, P=1, pad=1):
        dev = mask.device
        T = TILE * P
        hs, ws = -(-H // T), -(-W // T)
        mt = mask[0, 0].float()
        mt = F.pad(mt, (0, ws * P - mt.shape[1], 0, hs * P - mt.shape[0]))
        sup = mt.view(hs, P, ws, P).amax((1, 3)) > 0
        self.sy, self.sx = sup.nonzero(as_tuple=True)
        self.N, self.T, self.P, self.pad, self.H, self.W = int(self.sy.numel()), T, P, pad, H, W
        self.Hp, self.Wp = hs * T + 2 * pad, ws * T + 2 * pad
        self.core = self.region(0)

    def region(self, ring):
        s = self.T + 2 * ring
        a = torch.arange(s, device=self.sy.device)
        y = (self.sy * self.T + self.pad - ring)[:, None, None] + a[None, :, None]
        x = (self.sx * self.T + self.pad - ring)[:, None, None] + a[None, None, :]
        return (y * self.Wp + x).contiguous()

    def padt(self, t):
        return F.pad(t, (self.pad, self.Wp - self.W - self.pad, self.pad, self.Hp - self.H - self.pad)).contiguous()

    def unpad(self, t):
        return t[..., self.pad:self.pad + self.H, self.pad:self.pad + self.W]


def gather(t, idx):
    """t [1,C,Hp,Wp] contiguous, idx [N,s,s] flat -> [N,C,s,s] contiguous."""
    C = t.shape[1]
    N, s1, s2 = idx.shape
    return t.view(C, -1).index_select(1, idx.reshape(-1)).view(C, N, s1, s2).permute(1, 0, 2, 3).contiguous()


def scatter_(t, idx, v):
    C = t.shape[1]
    t.view(C, -1).index_copy_(1, idx.reshape(-1), v.permute(1, 0, 2, 3).reshape(C, -1))


# ------------------------------------------------------------------------------------------------------------- maths
def lsq(aq, x, per):
    """ActQ.forward on a packed tensor, with the step-gradient scale of the full-frame tensor (per = C*H*W): the forward
    value s*g + (s - s*g) depends on g in float, so it must be the reference's g."""
    return quant._LSQ['fn'](x, aq.step.abs() + 1e-6, 1.0 / (per * quant.AMAX) ** 0.5)


def lsq_codes(aq, x, per):
    """(integer codes, effective step) of lsq(): codes * step == lsq(aq, x, per) exactly."""
    s = aq.step.abs() + 1e-6
    g = 1.0 / (per * quant.AMAX) ** 0.5
    s = s * g + (s - s * g)
    return (x / s).round().clamp(-quant.AMAX, quant.AMAX), s


def qw_int(c):
    """QConv2d.qweight() as (int8-valued weights, per-output scale): wi * s == qweight()."""
    w = c.weight
    s = w.detach().abs().flatten(1).amax(1).clamp_min(1e-8)[:, None, None, None] / 127
    return (w / s).round().clamp(-127, 127), s.flatten()


def conv_codes(qin, codes, scale, mode='conv'):
    """qin's conv (no padding; the halo supplies the border) of the conv input codes * scale.
    'conv': F.conv2d in fp32 (the model's arithmetic; its float sum order depends on the conv shape).
    'gemm': explicit im2col + matmul in fp32.
    'int':  integer accumulation sum(code * w_int), exact in any order (codes split into two 5-bit halves so every
            fp32 partial sum stays < 2^21; rounded as a specialization check), then one fixed elementwise rescale + bias. Shape- and
            algorithm-independent: packed and dense give the same bits by construction."""
    c = qin.conv
    if mode == 'int':
        wi, sw = qw_int(c)
        hi = torch.round(codes / 32)
        N, _, h, wd = codes.shape
        k = wi.shape[-1]
        # explicit im2col + GEMM: a plain GEMM sums exact integer products exactly in any order and blocking, unlike
        # conv backends that may pick Winograd/FFT (NNPACK on CPU, cuDNN on GPU) and round inside the transform
        o = gemm(wi, torch.cat([hi, codes - 32 * hi]))
        S = torch.round(o[:N]).double() * 32 + torch.round(o[N:]).double()
        return (S * (scale.double() * sw.double())[None, :, None, None]).float() + c.bias[None, :, None, None]
    x = (codes * scale).contiguous()
    w = c.qweight()
    if mode == 'conv':
        return F.conv2d(x, w, c.bias)
    return gemm(w, x) + c.bias[None, :, None, None]


def gemm(w, x):
    """Valid conv as ONE GEMM over every output pixel of the packed batch: [Co, Ci*k*k] x [Ci*k*k, N*L]."""
    N, _, h, wd = x.shape
    k = w.shape[-1]
    cols = F.unfold(x, k)                                            # [N, Ci*k*k, L]
    o = torch.mm(w.reshape(w.shape[0], -1), cols.transpose(0, 1).reshape(cols.shape[1], -1))
    return o.view(w.shape[0], N, h - k + 1, wd - k + 1).transpose(0, 1)


@torch.no_grad()
def packed_spiking(blk, x, mask, r1, r2, P=1, mode='conv', plan=None):
    """Spiking semantics, active tiles only. x: [1,C,H,W] block input (read on active tiles only; zeroed elsewhere to
    prove it); mask [1,1,h,w]; r1, r2: slid receiver states (codes) of the c1 / c2 input neurons (None = never sent).
    Returns y (active pixels; zero elsewhere), new r1, new r2 (full frames), events sent, plan."""
    _, C, H, W = x.shape
    per = float(C * H * W)
    pl = plan if plan is not None else Plan(mask, H, W, P, 1)
    mpx = up_mask(mask, TILE, H, W).to(x.dtype)
    xp = pl.padt(torch.where(mpx > 0, x, torch.zeros_like(x)))
    mp = pl.padt(mpx)
    r1p = pl.padt(r1 if r1 is not None else torch.zeros_like(x))
    r2p = pl.padt(r2 if r2 is not None else torch.zeros_like(x))
    s1, s2 = blk.c1.aq.step.abs() + 1e-6, blk.c2.aq.step.abs() + 1e-6
    halo = pl.region(1)
    xc, mc = gather(xp, pl.core), gather(mp, pl.core)
    _, rn1, _, h1 = ch._core(lsq(blk.c1.aq, xc, per), s1, blk.c1.theta, gather(r1p, pl.core), mc, ch.CX.temp)
    scatter_(r1p, pl.core, rn1)                                        # neuron state buffer = the conv's halo source
    a = F.leaky_relu(conv_codes(blk.c1, gather(r1p, halo), s1, mode), 0.1)
    _, rn2, _, h2 = ch._core(lsq(blk.c2.aq, a, per), s2, blk.c2.theta, gather(r2p, pl.core), mc, ch.CX.temp)
    scatter_(r2p, pl.core, rn2)
    y = xc + conv_codes(blk.c2, gather(r2p, halo), s2, mode)
    yp = torch.zeros_like(xp)
    scatter_(yp, pl.core, y)
    return pl.unpad(yp), pl.unpad(r1p), pl.unpad(r2p), float(h1 + h2), pl


@torch.no_grad()
def dense_spiking(blk, x, mask, r1, r2, mode='int'):
    """The same spiking block computed on the whole frame (reference for mode 'int'; mode 'conv' reproduces the model)."""
    _, C, H, W = x.shape
    per = float(C * H * W)
    m = up_mask(mask, TILE, H, W).to(x.dtype)
    s1, s2 = blk.c1.aq.step.abs() + 1e-6, blk.c2.aq.step.abs() + 1e-6
    pad = lambda t: F.pad(t, (1, 1, 1, 1))
    _, rn1, _, _ = ch._core(lsq(blk.c1.aq, x, per), s1, blk.c1.theta, r1 if r1 is not None else torch.zeros_like(x),
                            m, ch.CX.temp)
    a = F.leaky_relu(conv_codes(blk.c1, pad(rn1), s1, mode), 0.1)
    _, rn2, _, _ = ch._core(lsq(blk.c2.aq, a, per), s2, blk.c2.theta, r2 if r2 is not None else torch.zeros_like(x),
                            m, ch.CX.temp)
    return x + conv_codes(blk.c2, pad(rn2), s2, mode), rn1, rn2


@torch.no_grad()
def packed_gated(blk, x, mask, P=1, mode='conv'):
    """Plain block (charge neurons off) on active cores: fresh x on a 2-px halo, c1 on core + 1 px ring."""
    _, C, H, W = x.shape
    per = float(C * H * W)
    pl = Plan(mask, H, W, P, 2)
    xp = pl.padt(x)
    vp = pl.padt(torch.ones_like(x[:, :1]))
    c1, s1 = lsq_codes(blk.c1.aq, gather(xp, pl.region(2)), per)
    a = F.leaky_relu(conv_codes(blk.c1, c1, s1, mode), 0.1)
    a = torch.where(gather(vp, pl.region(1)) > 0, a, torch.zeros_like(a))   # the reference zero-pads c2's input
    c2, s2 = lsq_codes(blk.c2.aq, a, per)
    y = gather(xp, pl.core) + conv_codes(blk.c2, c2, s2, mode)
    yp = torch.zeros_like(xp)
    scatter_(yp, pl.core, y)
    return pl.unpad(yp), pl


@torch.no_grad()
def dense_gated(blk, x, mode='int'):
    per = float(x[0].numel())
    pad = lambda t: F.pad(t, (1, 1, 1, 1))
    c1, s1 = lsq_codes(blk.c1.aq, x, per)
    a = F.leaky_relu(conv_codes(blk.c1, pad(c1), s1, mode), 0.1)
    c2, s2 = lsq_codes(blk.c2.aq, a, per)
    return x + conv_codes(blk.c2, pad(c2), s2, mode)


@torch.no_grad()
def ref_spiking(model, blk, x, mask, r1, r2):
    """The model's own spiking block (QIn + charge.neuron, dense fp32 convs) for any mask and input states."""
    st = [None] * ch.N_LAYERS['n']
    st[blk.c1.nid], st[blk.c2.nid] = r1, r2
    ch.CX.on = True
    try:
        ch.reset_frame(st, mask, x.shape[-2:])
        y = blk(x)
        return y, ch.CX.states_out[blk.c1.nid], ch.CX.states_out[blk.c2.nid], float(ch.CX.cost_hard)
    finally:
        ch.CX.on = False


# ----------------------------------------------------------------------------------------------------------- costing
def macs(pl, C, gated):
    """Executed multiply-adds of the two convs on the packed batch (halo/ring work included)."""
    k = C * C * 9
    if gated:
        return pl.N * ((pl.T + 2) ** 2 + pl.T ** 2) * k
    return pl.N * 2 * pl.T ** 2 * k


def bytes_moved(pl, C, gated):
    """fp32 bytes gathered + scattered per frame (activation/state traffic, weights excluded)."""
    n, c2 = pl.N, pl.T ** 2
    if gated:
        return 4 * C * n * ((pl.T + 4) ** 2 + c2 + c2)                     # x halo-2, x core, y
    return 4 * C * n * (c2 * 4 + 2 * (pl.T + 2) ** 2 + 2 * c2) + 4 * n * c2   # x,r1,r2,y cores; 2 halos; 2 scatters; mask


def synth_masks(h, w, seed=0):
    """Random-tile masks and contiguous masks (a moving object = centred box, a pan edge = right-hand stripe)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in SHARES:
        n = int(round(s * h * w))
        r = torch.zeros(h * w, dtype=torch.bool)
        r[torch.randperm(h * w, generator=g)[:n]] = True
        out.append(('random', s, r.view(1, 1, h, w)))
        bh = max(1, min(h, int(round(h * s ** 0.5))))
        bw = max(1, min(w, int(round(n / bh))))
        o = torch.zeros(1, 1, h, w, dtype=torch.bool)
        y0, x0 = (h - bh) // 3, (w - bw) // 2
        o[..., y0:y0 + bh, x0:x0 + bw] = True
        out.append(('object', s, o))
        e = torch.zeros(1, 1, h, w, dtype=torch.bool)
        e[..., w - max(1, int(round(s * w))):] = True
        out.append(('pan-edge', s, e))
    return out


# ----------------------------------------------------------------------------------------------------------- capture
def load_clip(frames, dev, start=0, root='assets/reds', clip=240):
    d = os.path.join(root, f'{clip:03d}')
    lr = np.load(os.path.join(d, 'lr.npy'), mmap_mode='r')[start:start + frames]
    fl = np.load(os.path.join(d, 'flow.npy'), mmap_mode='r')[start:start + frames]
    x = torch.from_numpy(np.ascontiguousarray(lr)).permute(0, 3, 1, 2).float().div(255).to(dev)
    f = torch.from_numpy(np.ascontiguousarray(fl)).float().to(dev)
    T, _, H, W = x.shape
    v = torch.zeros(T, 2, -(-H // 8), -(-W // 8), dtype=torch.long, device=dev)
    for t in range(1, T):
        v[t] = block_motion(x[t:t + 1], x[t - 1:t])[0][0]
    return x, f, v


@torch.no_grad()
def capture(model, x, f, v, tau, blocks):
    """Run forward_spiking and record, per rec block and frame: input x, tile mask, slid input states r1/r2 (what the
    block received), output y and new states."""
    rec = {b: [] for b in blocks}
    hooks = []
    for b in blocks:
        blk = model.rec[b]

        def pre(m, inp, b=b, blk=blk):
            S = ch.CX.states_in
            rec[b].append(dict(x=inp[0].clone(), mask=None if ch.CX.mask is None else ch.CX.mask.clone(),
                               r1=None if S[blk.c1.nid] is None else S[blk.c1.nid].clone(),
                               r2=None if S[blk.c2.nid] is None else S[blk.c2.nid].clone()))

        def post(m, inp, out, b=b, blk=blk):
            S = ch.CX.states_out
            rec[b][-1].update(y=out.clone(), r1n=S[blk.c1.nid].clone(), r2n=S[blk.c2.nid].clone())
        hooks += [blk.register_forward_pre_hook(pre), blk.register_forward_hook(post)]
    try:
        model.forward_spiking(x[None], v[None], tau=tau, flows=f[None])
    finally:
        for h in hooks:
            h.remove()
    return rec


def next_aq(model, b):
    return model.rec[b + 1].c1.aq if b + 1 < len(model.rec) else model.up1.aq


def compare(model, b, y_ref, y_pk, act, r1_ref=None, r1_pk=None, r2_ref=None, r2_pk=None):
    """Bit-exact check on active pixels (+ full carried states); max |diff| and flipped codes after the next quantiser
    (and inside the block: c2-input codes = r2)."""
    C, H, W = y_ref.shape[1:]
    a = act.expand_as(y_ref)
    res = dict(exact=torch.equal(y_ref[a], y_pk[a]),
               maxdiff=float((y_ref[a] - y_pk[a]).abs().max()) if a.any() else 0.0)
    if r1_ref is not None:
        res.update(r1_exact=torch.equal(r1_ref, r1_pk), r2_exact=torch.equal(r2_ref, r2_pk),
                   r2_flips=int((r2_ref != r2_pk).sum()))
    aq = next_aq(model, b)
    qa, qb = lsq(aq, y_ref, float(C * H * W)), lsq(aq, y_pk, float(C * H * W))
    res['next_flips'] = int((qa[a] != qb[a]).sum())
    res['n_active'] = int(a.sum())
    return res


def allx(r):
    return bool(r['exact'] and r.get('r1_exact', True) and r.get('r2_exact', True))


def fmt_flips(r):
    return f"maxdiff {r['maxdiff']:.1e}, flips next {r['next_flips']}/{r['n_active']}" + \
        (f" r2 {r['r2_flips']}" if 'r2_flips' in r else '')


# -------------------------------------------------------------------------------------------------------------- main
def check(a, model):
    dev = a.device
    x, f, v = load_clip(a.frames, dev, a.start, a.data, a.clip)
    T, _, H, W = x.shape
    blocks = [int(z) for z in a.blocks.split(',')]
    C = model.rec[0].c1.conv.in_channels
    dense = 2 * C * C * 9 * H * W
    out = dict(real=[], synth=[])
    keep = None
    for tau in [float(z) for z in a.taus.split(',')]:
        rec = capture(model, x, f, v, tau, blocks)
        for b in blocks:
            blk = model.rec[b]
            comp = {}
            for t, r in enumerate(rec[b]):
                mask = r['mask'] if r['mask'] is not None else torch.ones(1, 1, -(-H // TILE), -(-W // TILE),
                                                                          dtype=torch.bool, device=dev)
                act = up_mask(mask, TILE, H, W)
                row = dict(tau=tau, block=b, frame=t, active=float(mask.float().mean()))
                # (0) the re-implementation reproduces the model's own spiking block (dense fp32)
                yd, rn1, rn2 = dense_spiking(blk, r['x'], mask, r['r1'], r['r2'], 'conv')
                row['reimpl'] = allx(compare(model, b, r['y'], yd, torch.ones_like(act), r['r1n'], rn1, r['r2n'], rn2))
                # (1) fp32 packed vs the model (shape-dependent float sums)
                y, r1, r2, ev, pl = packed_spiking(blk, r['x'], mask, r['r1'], r['r2'], 1, 'conv')
                row['fp32'] = compare(model, b, r['y'], y, act, r['r1n'], r1, r['r2n'], r2)
                row['macs'], row['events'] = macs(pl, C, False) / dense, ev * C * 9 / dense
                # (2) integer accumulation: packed (P1, P2) vs the same arithmetic dense, and vs the fp32 model
                yi, ri1, ri2 = dense_spiking(blk, r['x'], mask, r['r1'], r['r2'], 'int')
                row['int_vs_model'] = compare(model, b, r['y'], yi, act, r['r1n'], ri1, r['r2n'], ri2)
                for P in (1, 2):
                    y, r1, r2, _, _ = packed_spiking(blk, r['x'], mask, r['r1'], r['r2'], P, 'int')
                    row[f'int_P{P}'] = allx(compare(model, b, yi, y, act, ri1, r1, ri2, r2))
                    if P == 1:   # composited block output: new on active tiles, previous composite slid elsewhere
                        for k, yy in (('ref', yi), ('pk', y)):
                            comp[k] = yy if t == 0 else torch.where(act, yy, warp_int(comp[k], v[t:t + 1]))
                        row['int_composite'] = torch.equal(comp['ref'], comp['pk'])
                # (3) gated semantics (charge neurons off): 2-px halo
                ch.CX.on = False
                yg, _ = packed_gated(blk, r['x'], mask, 1, 'conv')
                row['gated_fp32'] = compare(model, b, blk(r['x']), yg, act)
                ygi = dense_gated(blk, r['x'], 'int')
                row['gated_int_P1'] = allx(compare(model, b, ygi, packed_gated(blk, r['x'], mask, 1, 'int')[0], act))
                out['real'].append(row)
                print(f"tau {tau:g} rec[{b}] frame {t} active {row['active']:.3f} MACs {row['macs']:.3f} events "
                      f"{row['events']:.3f} | reimpl==model {row['reimpl']} | fp32 packed exact {allx(row['fp32'])} "
                      f"({fmt_flips(row['fp32'])}) | int packed exact P1 {row['int_P1']} P2 {row['int_P2']} composite "
                      f"{row['int_composite']} | int vs model ({fmt_flips(row['int_vs_model'])}) | gated: fp32 exact "
                      f"{allx(row['gated_fp32'])} ({fmt_flips(row['gated_fp32'])}), int exact {row['gated_int_P1']}",
                      flush=True)
            if tau == 2.0 and b == blocks[0] and len(rec[b]) > 1:
                keep = rec[b][1]
        del rec
    if keep is None:
        return out
    # synthetic masks on the real frame-1 input and states (tau 2): exactness for every packing + MAC table
    blk = model.rec[blocks[0]]
    ygi = dense_gated(blk, keep['x'], 'int')
    for kind, s, m in synth_masks(-(-H // TILE), -(-W // TILE)):
        m = m.to(dev)
        act = up_mask(m, TILE, H, W)
        yi, ri1, ri2 = dense_spiking(blk, keep['x'], m, keep['r1'], keep['r2'], 'int')
        y_ref, r1_ref, r2_ref, hard = ref_spiking(model, blk, keep['x'], m, keep['r1'], keep['r2'])
        row = dict(kind=kind, share=s, active=float(m.float().mean()), events=hard / dense, exact=True)
        y, r1, r2, _, _ = packed_spiking(blk, keep['x'], m, keep['r1'], keep['r2'], 1, 'conv')
        row['fp32_P1'] = compare(model, blocks[0], y_ref, y, act, r1_ref, r1, r2_ref, r2)
        for P in (1, 2, 4):
            y, r1, r2, _, pl = packed_spiking(blk, keep['x'], m, keep['r1'], keep['r2'], P, 'int')
            row[f'spk{P}'], row[f'spk{P}_MB'] = macs(pl, C, False) / dense, bytes_moved(pl, C, False) / 1e6
            row['exact'] &= allx(compare(model, blocks[0], yi, y, act, ri1, r1, ri2, r2))
            yg, plg = packed_gated(blk, keep['x'], m, P, 'int')
            row[f'gat{P}'] = macs(plg, C, True) / dense
            row['exact'] &= allx(compare(model, blocks[0], ygi, yg, act))
        out['synth'].append(row)
        print(f"{kind:8s} {s:4.0%} active {row['active']:.3f} events {row['events']:.3f} | spiking MACs P1 "
              f"{row['spk1']:.3f} P2 {row['spk2']:.3f} P4 {row['spk4']:.3f} | gated P1 {row['gat1']:.3f} P2 "
              f"{row['gat2']:.3f} P4 {row['gat4']:.3f} | int exact (all 6 packings) {row['exact']} | fp32 P1 "
              f"{fmt_flips(row['fp32_P1'])}", flush=True)
    return out


def bench(a, model):
    dev = a.device
    sync = (lambda: torch.cuda.synchronize()) if dev.startswith('cuda') else (lambda: None)
    x, f, v = load_clip(2, dev, a.start, a.data, a.clip)
    _, _, H, W = x.shape
    b = int(a.blocks.split(',')[0])
    blk = model.rec[b]
    r = capture(model, x, f, v, 2.0, [b])[b][1]
    C = blk.c1.conv.in_channels

    def timeit(fn):
        for _ in range(a.warmup):
            fn()
        sync(); ts = []
        for _ in range(a.reps):
            sync(); s = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - s) * 1e3)
        return float(np.median(ts))

    # exactness on this device for the real tau-2 mask
    act = up_mask(r['mask'], TILE, H, W)
    yi, ri1, ri2 = dense_spiking(blk, r['x'], r['mask'], r['r1'], r['r2'], 'int')
    ex = {}
    for P, mode in ((1, 'conv'), (1, 'gemm'), (1, 'int'), (2, 'int'), (4, 'int')):
        y, r1, r2, _, _ = packed_spiking(blk, r['x'], r['mask'], r['r1'], r['r2'], P, mode)
        res = compare(model, b, r['y'], y, act, r['r1n'], r1, r['r2n'], r2) if mode != 'int' else \
            compare(model, b, yi, y, act, ri1, r1, ri2, r2)
        ex[f'P{P}_{mode}'] = dict(res, all_exact=allx(res))
        print(f"[{dev}] real tau-2 mask (active {float(r['mask'].float().mean()):.3f}) P{P} {mode}: exact "
              f"{allx(res)} vs {'dense int' if mode == 'int' else 'model'} ({fmt_flips(res)})", flush=True)
    ch.CX.on = False
    t_dense = timeit(lambda: blk(r['x']))                         # two dense fp32 convs + elementwise (no neurons)
    t_dspk = timeit(lambda: ref_spiking(model, blk, r['x'], r['mask'], r['r1'], r['r2']))
    t_dint = timeit(lambda: dense_spiking(blk, r['x'], r['mask'], r['r1'], r['r2'], 'int'))
    print(f"[{dev}] rec[{b}] 1x{C}x{H}x{W}: dense block {t_dense:.2f} ms | dense spiking simulation {t_dspk:.2f} ms | "
          f"dense int spiking {t_dint:.2f} ms", flush=True)
    variants = [('P1 conv', 1, 'conv'), ('P1 gemm', 1, 'gemm'), ('P2 conv', 2, 'conv'), ('P4 conv', 4, 'conv'),
                ('P1 int', 1, 'int'), ('P2 int', 2, 'int')]
    rows = []
    for kind, s, m in synth_masks(-(-H // TILE), -(-W // TILE)):
        m = m.to(dev)
        row = dict(kind=kind, share=s)
        for name, P, mode in variants:
            row[name] = timeit(lambda: packed_spiking(blk, r['x'], m, r['r1'], r['r2'], P, mode))
        rows.append(row)
        print(f"[{dev}] {kind:8s} {s:4.0%}: " + ', '.join(f'{k} {row[k]:.2f}' for k, *_ in variants) + ' ms', flush=True)
    return dict(device=dev, name=torch.cuda.get_device_name() if dev.startswith('cuda') else 'cpu', exact=ex,
                dense_ms=t_dense, dense_spiking_sim_ms=t_dspk, dense_int_ms=t_dint, rows=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='runs/parity/snap_25000.pt')
    p.add_argument('--blocks', default='0,5'); p.add_argument('--frames', type=int, default=3)
    p.add_argument('--start', type=int, default=0); p.add_argument('--taus', default='1,2,3')
    p.add_argument('--data', default='assets/reds'); p.add_argument('--clip', type=int, default=240)
    p.add_argument('--bench', action='store_true'); p.add_argument('--device', default=None)
    p.add_argument('--reps', type=int, default=20); p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--out', default=None, help='json results path')
    a = p.parse_args()
    a.device = a.device or ('cuda' if (a.bench and torch.cuda.is_available()) else 'cpu')
    model, ck, wl, done = load_eval_model(a.ckpt, a.device, 'raw')
    model.ckpt = False
    model.number_neurons()
    print(f'ckpt {a.ckpt} weights {wl} done {done} device {a.device} torch {torch.__version__}', flush=True)
    res = bench(a, model) if a.bench else check(a, model)
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(res, fh, indent=1, default=float)


if __name__ == '__main__':
    main()
