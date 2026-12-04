"""real per-frame latency and executed work of the DEPLOYED spiking path of v4 (LiveVSR4 with charge
neurons + tile gating), batch 1, 180x320 LR uint8 in -> 720x1280 uint8 out, with the checkpoint's LEARNED thresholds
(theta is never filled or overwritten; its statistics are recorded).

What one timed frame runs (causally, CUDA-synchronised, fp16 autocast, torch.compile static shapes):
  upload of the uint8 LR frame; block motion (t-1, t); live half-res SPyNet flow (lv.flow.flow_half, compiled);
  the tile mask (lv.gate.tile_mask at --tau, default 1, vs the slid reference); every neuron state slid by the block
  motion (lv.charge.slide_states); model.step with charge neurons on every conv input (send iff |code - r| >= theta,
  on active tiles only; the receiver state r is the conv input everywhere), incl. the flow warps, offset gather, previous
  output gather, bank reads and flow composition; compositing (skipped tiles keep the slid output / features); the
  state advance (bank, stored flows); the uint8 output. Frame 0 of every clip is a reset (fresh state, all tiles on) and
  is timed like any other frame (--reset_at adds a mid-clip cut).
The step is model.step itself (lv/ untouched): only two things are swapped at run time, inside a context manager:
  - lv.charge.neuron -> lean_neuron: the hard send rule only (no surrogate / soft-cost maths), bit-identical values
    (tested), optionally storing states as fp16 (codes |r| <= 511 are exact in fp16, tested bit-identical);
  - each QIn conv's class -> PkConv, which executes the conv in one of these ways:
      conv  'full'  : the conv over the whole frame of the conv input (= the neuron state buffer r * step).
            'tiles' : packed active tiles: gather the conv input on active 4x4 tiles (super-tiles of --pack tiles)
                      + a 1-px halo read from the state buffer, a valid conv, scatter into the output (the halo is
                      bytes only, no extra multiply-adds). Values on skipped pixels are never used downstream: every
                      consumer of a conv output is a masked neuron or is discarded by the compositing.
            'auto'  : per frame, 'tiles' if the active share <= --tile_max_share else 'full' (one host sync).
      arith 'cached': the model's int8-valued weights computed once (== QConv2d.qweight(), bit-identical); timed path.
            'model' : QConv2d.forward's own arithmetic (qweight() per call).
            'int'   : integer accumulation sum(code x int8 weight) (codes = round(input / step), split into two 5-bit
                      halves so every fp32 GEMM partial sum is an exact integer), then one rescale + bias: the same
                      arithmetic as scripts/packed_block.py 'int'; shape- and packing-independent by construction.
What is NOT packed: the neuron maths, state slides, warps / gathers, compositing run full-frame (elementwise, fused by
the compiler); the delta trick (accumulated outputs updated by conv(sends)) is not built: sends are not block-structured
(at tau 1 a 4x4 tile, or a 16-channel pixel, almost always holds at least one send: see 'blocks' in the JSON), so any
dense-kernel delta conv executes ~ the same MACs as 'full' plus accumulator slides; executing only events x fan-out
needs element-level sparse execution. --probe measures that on one 80->80 conv (cuSPARSE SpMM of the sends + fold,
exactness checked in float64) against the dense cuDNN conv.

Timed rows (--rows; each is a separate 4 x 100 run, its ms reported on its own, r30 B):
  full          baseline: lean neuron (Inductor-fused), conv pinned to 'full' (no host decision)
  buf           (opt 2) every neuron state in one preallocated fp16 buffer, slid through one shared index map per
                resolution read inside the neuron (no slide pass), ActQ + neuron + state write + conv input in one inline
                op (QIn.forward swapped at run time; see 'buffered / fused neurons')
  fused         (opt 1) the same op as one Triton kernel per conv input (torch.library.custom_op; checked bit for bit
                against its torch reference at start: 'triton' in the JSON)
  fused_nocount (opt 3) no send counting in the timed path; its event price comes from an untimed replay of the same
                frames with counting on, whose outputs must be bit-identical (digests of every uint8 frame)
  fused_graphs  (opt 4) + CUDA graphs (Inductor reduce-overhead) for the reset frame and the two recurrent directions
  auto / tiles  lean neuron with per-frame tile choice / forced tile packing (not default: 99.6% of tiles are active
                at tau 1); dense = same-harness dense v4 (neurons off)
cuDNN: benchmark OFF for every warm-up, timed pass and replay (cuDNN's heuristic algorithm per shape: no tuning while
timed, the same choice in every process); every shape (reset, both state-buffer directions, CUDA-graph recording) is
warmed before a pass is timed. Per-frame trace (rows.<row>.per_frame): clip, t, reset, conv mode, active share, motion /
flow / step+output ms, allocator peak MB, compile attempts, executed G, event G, per-layer spike counts, sha256 of the
uint8 frame.

G per frame. Event G (the bars; owner 28 Nov): reset frame = dense frame-0 G; recurrent = SPyNet + sends x fan-out
(price90 accounting), from a counting replay of the same compiled forward over the same frames. Executed G (reported
alongside): MACs of the convs actually executed (full: every output pixel; tiles: packed pixels) + SPyNet.
Verdict , per row:
  eager_parity_bit_exact             the eager fp32 engines of that row's maths == forward_spiking (information)
  timed_row_replay_identical         every uint8 frame (sha256) of the timed pass == the counting replay, and the
                                     per-layer spike counts where the timed pass counts too
  timed_row_fresh_process_identical  a second timed pass + counting replay in a FRESH process (subprocess, same GPU,
                                     its own empty compile caches): every uint8 frame and every per-layer spike count
                                     identical (verdict row only; --fresh)
  timed_row_vs_fp32                  per clip: u8_max_diff, share_differ, psnr_delta = HR PSNR of the timed pass's own
                                     uint8 frames - HR PSNR of fp32 model.forward_spiking (fp32 live flow)
  qualifies = replay and fresh-process identical, |psnr_delta| <= 0.001 dB on every clip, event G <= 90 mean per clip
  and <= 116 every frame, <= 24 ms mean and <= 30 ms worst, under the protocol (CUDA, fp16, compiled, learned theta,
  >= 4 clips x 100 frames). "bit-exact" is used only for eager parity and timed == replay == fresh repeats.
Provisional verdicts (no fp32 comparison) are saved before the fp32 comparison; --record 1 writes record.json with the
frozen environment (checkpoint sha256, GPU, torch / CUDA / cuDNN / Triton versions) and the judged row's per-frame
hashes, spike counts and ms. Any checkpoint / clip set: --ckpt, --data (<data>/<clip:03d>/lr.npy, hr.npy), --clips.

Parity (eager, fp32, TF32 off, cuDNN deterministic), per clip on the first --parity_frames frames, at the deployed tau
and the extra --parity_taus (partial masks exercise the tile packing), with the same live fp32 SPyNet flows fed to both:
  R_fp32 = model.forward_spiking (the repo's own path; per-frame features / sends / final neuron states captured by
           wrapping the instance's _step_spk, as price90.py does)
  E_model_full, E_cached_full_h (fp16 states), E_buf_full, E_fused_full : bit-identical to R_fp32 (outputs, features,
           states; sends: exact for the lean neuron, within 1e-6 of the reference's fp32-accumulated count for the
           buffered ones, which count exact integers)
  E_cached_tiles : fp32 conv sums depend on the conv shape: tolerance + code flips reported
  R_int = forward_spiking with integer-accumulation convs; E_int_full, E_int_tiles : bit-identical to R_int
fp32 comparison (after the provisional verdicts are saved): fp32 model.forward_spiking runs one clip at a time on the
GPU (fallback on OOM: the eager lean driver, frame by frame, identical to it by parity E_model_full); every spiking
row's timed uint8 frames are compared on the CPU one frame at a time: max |u8 diff|, share of differing values,
identical frames, HR PSNR of each side when hr.npy exists.
The dense row ('dense': model.step with neurons off, the bench_speed / bench_v5 configuration on the same checkpoint,
clips and timer) catches a slow harness (bench_v5 s5b: v4_n12 14.13 ms mean, 15.37 worst).

Usage (CUDA): python -m scripts.bench_spk_packed --ckpt release/deltasr-130k.pt --name packed-latency
local smoke:  bench_spk_packed.py --name tmp/spk --cfg '{"arch":"v4","c_f":8,"n_feat":1,"c_r":8,"n_rec":2,"up":[8,4],
              "c_o":4}' --device cpu --compile 0 --half 0 --clips 240 --frames 5 --crop 64,96 --parity_frames 4"""
import argparse, contextlib, hashlib, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from lv.ckpt import build, load_eval_model
from lv.model import QIn
from lv import charge as ch
from lv.motion import block_motion, warp_int
from lv.gate import clear_tile_history, model_tile_tau, tile_mask, up_mask
from lv.flow import flow_half, get_spynet
from lv.macs import MacCounter
from lv.quant import ActQ, QConv2d
from packed_block import Plan, gather, scatter_, gemm, qw_int   # (importing it turns TF32 off)

H_FULL, W_FULL = 180, 320
REF_S5B = dict(steady_mean_ms=14.130, worst_ms=15.370, note='bench_v5 s5b v4_n12 dense ref (untrained, same GPU type)')
CX = ch.CX
PATCH = dict(conv='full', arith='cached', state_dtype=None, plans=None, pack=1, diag=None)


# ------------------------------------------------------------------------------------------------ conv executors
def _step_of(conv):
    return conv._pk['aq'].step.abs() + 1e-6          # = the step QIn passes to the neuron (detached there)


def _int_valid(conv, codes):
    """Valid conv of integer codes (halo / padding already in place), integer accumulation, then rescale + bias."""
    pk = conv._pk
    if 'wi' not in pk:
        pk['wi'], pk['sw'] = (t.detach() for t in qw_int(conv))
    hi = torch.round(codes / 32)
    n = codes.shape[0]
    o = gemm(pk['wi'], torch.cat([hi, codes - 32 * hi]))
    S = torch.round(o[:n]).double() * 32 + torch.round(o[n:]).double()
    sc = (_step_of(conv).detach().double() * pk['sw'].double())[None, :, None, None]
    return (S * sc).float() + conv.bias.detach()[None, :, None, None]


def _valid(conv, xr):
    ar = PATCH['arith']
    if ar == 'int':
        return _int_valid(conv, torch.round(xr / _step_of(conv).detach()))
    w = conv.qweight() if ar == 'model' else conv._pk['w']
    return F.conv2d(xr, w, conv.bias)


def tiles_macs(conv, pl):
    w = conv.weight
    return pl.N * pl.T * pl.T * w.shape[0] * w.shape[1] * w.shape[2] * w.shape[3]


@torch._dynamo.disable
def _tiles(conv, x):
    """Packed active tiles (+ 1-px halo from the state buffer for 3x3), valid conv, scatter. Graph break under compile
    (data-dependent tile count)."""
    f = x.shape[-2] // CX.lr_hw[0]
    pl = PATCH['plans'][f]
    k = conv.kernel_size[0]
    idx = pl.core if k == 1 else pl.halo
    y = _valid(conv, gather(pl.padt(x), idx))
    out = torch.zeros(1, y.shape[1], pl.Hp, pl.Wp, device=y.device, dtype=y.dtype)
    scatter_(out, pl.core, y)
    if PATCH.get('count') is not None:
        PATCH['count'][0] += tiles_macs(conv, pl)
    return pl.unpad(out)


class PkConv(QConv2d):
    """A QIn conv whose arithmetic / packing is chosen at run time (PATCH); see the module docstring."""

    def forward(self, x):
        if PATCH['conv'] == 'tiles' and CX.mask is not None:
            return _tiles(self, x)
        ar = PATCH['arith']
        if ar == 'cached':
            return F.conv2d(x, self._pk['w'], self.bias, self.stride, self.padding)
        if ar == 'int':
            p = self.padding[0]
            c = torch.round(x / _step_of(self).detach())
            return _int_valid(self, F.pad(c, (p, p, p, p)) if p else c)
        return F.conv2d(x, self.qweight(), self.bias, self.stride, self.padding)   # 'model' (= QConv2d.forward)


def lean_neuron(x_q, step, theta, fan, i):
    """lv.charge.neuron's forward values with the hard rule only (bit-identical, see the test): the send decision,
    the new receiver state and the hard work count; no surrogate, soft cost or dense counter."""
    r = CX.states_in[i]
    r = torch.zeros_like(x_q) if r is None else r.to(x_q.dtype)
    m = ch.mask_at(x_q)
    d = (x_q / step).round() - r
    hard = (d.abs() >= theta.clamp(1, ch.KMAX)[None, :, None, None]).to(x_q.dtype)
    if m is not None:
        hard = hard * m
    rn = r + hard * d
    sd = PATCH['state_dtype']
    CX.states_out[i] = rn if sd is None else rn.to(sd)
    CX.cost_hard = CX.cost_hard + hard.sum() * fan
    dg = PATCH['diag']
    if dg is not None:
        dg(i, hard, r, rn, fan)
    return rn * step


@contextlib.contextmanager
def patched(model, conv='full', arith='cached', neuron='lean', state_dtype=None):
    """Swap the conv executors (and, for neuron='lean', the charge neuron) in; everything restored on exit."""
    qins = [q for q in model.modules() if isinstance(q, QIn)]
    old = dict(PATCH)
    neuron0 = ch.neuron
    for q in qins:
        c = q.conv
        c.__class__ = PkConv
        c._pk = dict(aq=q.aq, w=c.qweight().detach())
    PATCH.update(conv=conv, arith=arith, state_dtype=state_dtype)
    if neuron == 'lean':
        ch.neuron = lean_neuron
    try:
        yield
    finally:
        ch.neuron = neuron0
        for q in qins:
            q.conv.__class__ = QConv2d
            del q.conv._pk
        PATCH.clear(); PATCH.update(old)


def make_plans(m, H, W, P):
    """Tile plans for the three resolutions of the v4 convs (LR, 2x after up1, 4x after up2)."""
    out = {}
    for f in (1, 2, 4):
        mf = m.repeat_interleave(f, 2).repeat_interleave(f, 3)
        pl = Plan(mf, H * f, W * f, P, 1)
        pl.halo = pl.region(1)
        out[f] = pl
    return out


# ------------------------------------------------------------------------------------------------ frame functions
def st_tuple(st):
    return st['rfeat'], st['hist'], list(st['bank']), list(st['fls'])


def spk_frame0(model, x):
    """Reset frame of forward_spiking: fresh state, every tile on, neurons start from r = 0."""
    ch.reset_frame(None, None, tuple(x.shape[-2:]))
    sr, st, _ = model.step(x, {'mem': None}, None, None)
    rf, hist, bank, fls = st_tuple(st)
    return sr, x, sr.clamp(0, 1), rf, hist, bank, fls, list(CX.states_out), CX.cost_hard


def spk_pre(x, ref, v, tau):
    ref_w = warp_int(ref, v)
    return ref_w, tile_mask(x, ref_w, tau)


def spk_core(model, x, prev, v, fl, ref_w, m, out, rfeat, hist, bank, fls, states):
    """One recurrent frame of LiveVSR4.forward_spiking (batch 1), same order of operations."""
    H, W = x.shape[-2:]
    states = ch.slide_states(states, v, (H, W))
    ch.reset_frame(states, m, (H, W))
    st = dict(mem=None, t=1, prev=prev, rfeat=rfeat, out=out, bank=bank, fls=fls, hist=hist)
    sr_d, s2, _ = model.step(x, st, None, None, fl)
    r_new, flm = s2['rfeat'], s2['fls'][0]
    states_out, ev = list(CX.states_out), CX.cost_hard
    sr = torch.where(up_mask(m, 16, 4 * H, 4 * W), sr_d, warp_int(out, v, scale=4))
    mlo = up_mask(m, 4, H, W)
    rf = torch.where(mlo, r_new, warp_int(rfeat, v))
    ref_n = torch.where(mlo, x, ref_w)
    out_n = sr.clamp(0, 1)
    a = model._advance(st, rf, flm, x, out_n)
    return sr, ref_n, out_n, a['rfeat'], a['hist'], list(a['bank']), list(a['fls']), states_out, ev, r_new


def dense_frame0(model, x):
    sr, st, _ = model.step(x, {'mem': None}, None, None)
    return (sr,) + tuple([st['out']] + list(st_tuple(st)))


def dense_rec(model, x, prev, fl, out, rfeat, hist, bank, fls):
    st = dict(mem=None, t=1, prev=prev, rfeat=rfeat, out=out, bank=bank, fls=fls, hist=hist)
    sr, s2, _ = model.step(x, st, None, None, fl)
    return (sr,) + tuple([s2['out']] + list(st_tuple(s2)))


def cudagraph_safe(fn):
    """CUDA-graph compile modes: outputs live in the graph's static memory and the next replay overwrites them, but
    the state (neuron states, bank, stored flows) is carried across frames: clone every returned tensor (as
    lv.tiles.deploy_step does)."""
    def cl(v):
        return v.clone() if torch.is_tensor(v) else ([cl(u) for u in v] if isinstance(v, (list, tuple)) else v)

    def run(*args, **kw):
        torch.compiler.cudagraph_mark_step_begin()
        return cl(fn(*args, **kw))
    return run


class Runner:
    """Per-frame driver of the deployed spiking path (eager or compiled) and of the dense reference."""

    def __init__(self, model, tau, compile_=False, backend='inductor', mode='default'):
        self.m, self.tau = model, tau
        f0 = lambda x: spk_frame0(model, x)
        pre = lambda x, ref, v: spk_pre(x, ref, v, model_tile_tau(model, tau))
        core = lambda *a: spk_core(model, *a)
        d0 = lambda x: dense_frame0(model, x)
        dr = lambda *a: dense_rec(model, *a)
        if compile_:
            kw = dict(dynamic=False, backend=backend)
            if mode != 'default' and backend == 'inductor':
                kw['mode'] = mode
            f0, pre, core, d0, dr = (torch.compile(fn, **kw) for fn in (f0, pre, core, d0, dr))
            if backend == 'inductor' and mode in ('reduce-overhead', 'max-autotune'):
                f0, pre, core, d0, dr = (cudagraph_safe(fn) for fn in (f0, pre, core, d0, dr))
        self.f0, self.pre, self.core, self.d0, self.dr = f0, pre, core, d0, dr

    def spk(self, x, prev, v, fl, S, conv='full', tile_max_share=0.5, P=1):
        """One frame. S None = reset. Returns sr, new S, info (mode used, active share or None)."""
        CX.on = True
        if S is None:
            PATCH['conv'] = 'full'
            sr, ref, out, rf, hist, bank, fls, states, ev = self.f0(x)
            return sr, dict(ref=ref, out=out, rfeat=rf, hist=hist, bank=bank, fls=fls, states=states, ev=ev,
                            r_new=rf), dict(mode='reset', share=1.0, m=None)
        ref_w, m = self.pre(x, S['ref'], v)
        share = None
        use = conv
        if conv == 'auto':
            share = float(m.float().mean())
            use = 'tiles' if share <= tile_max_share else 'full'
        PATCH['conv'] = use
        PATCH['plans'] = make_plans(m, x.shape[-2], x.shape[-1], P) if use == 'tiles' else None
        res = self.core(x, prev, v, fl, ref_w, m, S['out'], S['rfeat'], S['hist'], S['bank'], S['fls'], S['states'])
        sr, ref, out, rf, hist, bank, fls, states, ev, r_new = res
        PATCH['plans'] = None
        return sr, dict(ref=ref, out=out, rfeat=rf, hist=hist, bank=bank, fls=fls, states=states, ev=ev, r_new=r_new), \
            dict(mode=use, share=share, m=m)

    def dense(self, x, prev, fl, S):
        CX.on = False
        if S is None:
            sr, out, rf, hist, bank, fls = self.d0(x)
        else:
            sr, out, rf, hist, bank, fls = self.dr(x, prev, fl, S['out'], S['rfeat'], S['hist'], S['bank'], S['fls'])
        return sr, dict(out=out, rfeat=rf, hist=hist, bank=bank, fls=fls), dict(mode='dense', share=1.0, m=None)


# ------------------------------------------------------------------------------------------------ buffered / fused neurons
# Every neuron state lives in one preallocated fp16 buffer (NCHW per layer, layers back to back;
# double-buffered: frame t reads buffer t-1 through ONE shared slide index map per resolution and writes buffer t, so
# the state slide costs no pass of its own). QIn.forward is swapped (at run time, lv/ untouched) for one op per conv
# input that does ActQ + slide read + send rule + state write + conv-input write (+ optional send count) in one pass:
#   impl 'inline' : that op as traced torch code (Inductor fuses it)                       -> row 'buf'   (opt 2)
#   impl 'op'     : a Triton kernel behind torch.library.custom_op (CPU: the torch reference) -> rows 'fused*' (opt 1)
# Values are the model's exactly (eager fp32: IEEE division div_rn, round half to even, the LSQ step computed once in
# eager); checked bit for bit against forward_spiking in the parity pass and the kernel against the reference at start.
AMAX = 511
FUSE = dict(layout=None, prev=None, nxt=None, cnt=None, idx=None, mask=None, impl='inline', count=True, half=False,
            use_triton=False, wt=1, dummy=None)
FS = (1, 2, 4)
QIN_FWD0 = QIn.forward

try:
    import triton
    import triton.language as tl
    try:
        from triton.language.extra import libdevice as _LD
    except Exception:
        try:
            from triton.language.extra.cuda import libdevice as _LD
        except Exception:
            _LD = tl.math
    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False

if HAVE_TRITON:
    @triton.jit
    def _neuron_kernel(x_ptr, prev_ptr, nxt_ptr, out_ptr, idx_ptr, mask_ptr, theta_ptr, seff_ptr, step_ptr, cnt_ptr,
                       off, HW, Wf, wt, tpx, nid, ZERO_PREV: tl.constexpr, HAS_MASK: tl.constexpr,
                       COUNT: tl.constexpr, OUT_HALF: tl.constexpr, BLOCK: tl.constexpr):
        c = tl.program_id(1)
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = p < HW
        base = c * HW
        x = tl.load(x_ptr + base + p, mask=ok, other=0.0).to(tl.float32)
        seff = tl.load(seff_ptr)
        step = tl.load(step_ptr)
        q = _LD.rint(_LD.div_rn(x, seff))                       # ActQ (LSQ): round(x / s) clamped, times s
        q = tl.minimum(tl.maximum(q, -511.0), 511.0) * seff
        codes = _LD.rint(_LD.div_rn(q, step))                   # charge neuron: integer code
        if ZERO_PREV:
            r = tl.zeros([BLOCK], dtype=tl.float32)
        else:
            src = tl.load(idx_ptr + p, mask=ok, other=0)        # slid receiver state (shared index map)
            r = tl.load(prev_ptr + off + base + src, mask=ok, other=0.0).to(tl.float32)
        if HAS_MASK:
            yy = p // Wf
            xx = p - yy * Wf
            mk = tl.load(mask_ptr + (yy // tpx) * wt + xx // tpx, mask=ok, other=0)
            r = tl.where(mk == 2, 0.0, r)
        d = codes - r
        k = tl.minimum(tl.maximum(tl.load(theta_ptr + c), 1.0), 32.0)
        send = tl.abs(d) >= k
        if HAS_MASK:
            send = send & (mk != 0)
        send = send & ok
        rn = tl.where(send, r + d, r)
        tl.store(nxt_ptr + off + base + p, rn.to(tl.float16), mask=ok)
        o = rn * step
        if OUT_HALF:
            tl.store(out_ptr + base + p, o.to(tl.float16), mask=ok)
        else:
            tl.store(out_ptr + base + p, o, mask=ok)
        if COUNT:
            tl.atomic_add(cnt_ptr + nid, tl.sum(send.to(tl.int64), axis=0))


def neuron_ref(x, prev, nxt, idx, mask, theta, seff, step, cnt, off, C, Hf, Wf, wt, tpx, nid, zero_prev, has_mask,
               count, out_half):
    """The fused op in plain torch (eager semantics; the reference for the Triton kernel and its CPU path)."""
    HW = Hf * Wf
    q = torch.round(x.reshape(C, HW).float() / seff).clamp(-AMAX, AMAX) * seff
    codes = torch.round(q / step)
    r = torch.zeros_like(codes) if zero_prev else prev.narrow(0, off, C * HW).view(C, HW)[:, idx.long()].float()
    if has_mask:
        pp = torch.arange(HW, device=x.device)
        active = mask[(pp // Wf // tpx) * wt + (pp % Wf) // tpx][None]
        r = r.masked_fill(active == 2, 0)
    d = codes - r
    send = d.abs() >= theta.clamp(1, ch.KMAX)[:, None]
    if has_mask:
        send = send & (active != 0)
    rn = torch.where(send, r + d, r)
    nxt.narrow(0, off, C * HW).view(C, HW).copy_(rn.to(nxt.dtype))
    if count:
        cnt[nid] += send.sum()
    o = (rn * step).view(1, C, Hf, Wf)
    return o.half() if out_half else o


if hasattr(torch.library, 'custom_op'):
    @torch.library.custom_op('spkvsr::neuron', mutates_args=('nxt', 'cnt'))
    def neuron_op(x: torch.Tensor, prev: torch.Tensor, nxt: torch.Tensor, idx: torch.Tensor, mask: torch.Tensor,
                  theta: torch.Tensor, seff: torch.Tensor, step: torch.Tensor, cnt: torch.Tensor, off: int, C: int,
                  Hf: int, Wf: int, wt: int, tpx: int, nid: int, zero_prev: bool, has_mask: bool, count: bool,
                  out_half: bool, use_triton: bool) -> torch.Tensor:
        if not (use_triton and HAVE_TRITON and x.is_cuda):
            return neuron_ref(x, prev, nxt, idx, mask, theta, seff, step, cnt, off, C, Hf, Wf, wt, tpx, nid, zero_prev,
                              has_mask, count, out_half)
        HW = Hf * Wf
        out = torch.empty((1, C, Hf, Wf), device=x.device, dtype=torch.float16 if out_half else torch.float32)
        BLOCK = 1024
        _neuron_kernel[(triton.cdiv(HW, BLOCK), C)](
            x.contiguous(), prev, nxt, out, idx, mask, theta.detach().contiguous(), seff, step, cnt, off, HW, Wf, wt,
            tpx, nid, ZERO_PREV=zero_prev, HAS_MASK=has_mask, COUNT=count, OUT_HALF=out_half, BLOCK=BLOCK)
        return out

    @neuron_op.register_fake
    def _(x, prev, nxt, idx, mask, theta, seff, step, cnt, off, C, Hf, Wf, wt, tpx, nid, zero_prev, has_mask, count,
          out_half, use_triton):
        return x.new_empty((1, C, Hf, Wf), dtype=torch.float16 if out_half else torch.float32)


def idx_map(v, H, W, f):
    """Shared slide index map at resolution f (= lv.charge.slide_states / warp_int(block 8, scale f)): flat source
    pixel of every destination pixel, int32 [Hf*Wf]."""
    Hf, Wf = H * f, W * f
    vv = v.repeat_interleave(8 * f, 2).repeat_interleave(8 * f, 3)[:, :, :Hf, :Wf] * f
    yy = (torch.arange(Hf, device=v.device)[:, None] + vv[0, 0]).clamp(0, Hf - 1)
    xx = (torch.arange(Wf, device=v.device)[None, :] + vv[0, 1]).clamp(0, Wf - 1)
    return (yy * Wf + xx).reshape(-1).to(torch.int32)


def fused_qin_forward(self, x):
    """QIn.forward with the buffered neuron (one op per conv input), conv unchanged (PkConv)."""
    if not CX.on:
        return QIN_FWD0(self, x)
    L = FUSE['layout'][self.nid]
    f, C, Hf, Wf = L['f'], L['C'], L['Hf'], L['Wf']
    zero = FUSE['prev'] is None
    hm = FUSE['mask'] is not None
    dm = FUSE['dummy']
    if FUSE['impl'] == 'op':
        xin = torch.ops.spkvsr.neuron(x.contiguous(), dm['f16'] if zero else FUSE['prev'], FUSE['nxt'],
                                      dm['i32'] if zero else FUSE['idx'][f], FUSE['mask'] if hm else dm['u8'],
                                      self.theta, L['seff'], L['step'], FUSE['cnt'], L['off'], C, Hf, Wf, FUSE['wt'],
                                      4 * f, self.nid, zero, hm, FUSE['count'], FUSE['half'], FUSE['use_triton'])
    else:   # inline torch (traced, Inductor-fused): the same maths
        HW = Hf * Wf
        q = torch.round(x.reshape(C, HW).float() / L['seff']).clamp(-AMAX, AMAX) * L['seff']
        codes = torch.round(q / L['step'])
        r = torch.zeros_like(codes) if zero else \
            FUSE['prev'].narrow(0, L['off'], C * HW).view(C, HW)[:, FUSE['idx'][f].long()].float()
        if hm and FUSE['refresh']:
            r = r.masked_fill(FUSE['mfull'][f][None] == 2, 0)
        d = codes - r
        send = d.abs() >= self.theta.clamp(1, ch.KMAX)[:, None]
        if hm:
            send = send & (FUSE['mfull'][f][None] != 0)
        rn = torch.where(send, r + d, r)
        FUSE['nxt'].narrow(0, L['off'], C * HW).view(C, HW).copy_(rn.to(FUSE['nxt'].dtype))
        if FUSE['count']:
            FUSE['cnt'][self.nid] += send.sum()
        xin = (rn * L['step']).view(1, C, Hf, Wf)
        if FUSE['half']:
            xin = xin.half()
    return self.conv(xin)


def make_layout(model, tab1, H, W):
    """Per neuron id: buffer offset, channels, resolution, the LSQ effective step and the neuron step (computed once,
    eagerly, exactly as ActQ.forward / QIn.forward compute them per call)."""
    lay, off = {}, 0
    for n, q in model.named_modules():
        if isinstance(q, QIn):
            f = tab1[n + '.conv'][0]
            C, Hf, Wf = q.conv.in_channels, H * f, W * f
            with torch.no_grad():
                s = q.aq.step.abs() + 1e-6
                g = 1.0 / (float(C * Hf * Wf) * AMAX) ** 0.5
                seff = (s * g + (s - s * g)).reshape(1).contiguous()
                step = (q.aq.step.abs() + 1e-6).reshape(1).contiguous()
            w = q.conv.weight
            lay[q.nid] = dict(off=off, C=C, f=f, Hf=Hf, Wf=Wf, seff=seff, step=step,
                              fan=w.shape[0] * w.shape[2] * w.shape[3])
            off += C * Hf * Wf
    return lay, off


@contextlib.contextmanager
def buffered(model, layout, impl='inline', count=True, half=False, use_triton=False):
    assert all(bool(q.aq.q) for q in model.modules() if isinstance(q, QIn)), 'buffered neurons need the quantisers on'
    dev = next(model.parameters()).device
    old = dict(FUSE)
    FUSE.update(layout=layout, impl=impl, count=count, half=half, use_triton=use_triton,
                dummy=dict(f16=torch.zeros(1, device=dev, dtype=torch.float16),
                           i32=torch.zeros(1, device=dev, dtype=torch.int32),
                           u8=torch.zeros(1, device=dev, dtype=torch.uint8)))
    QIn.forward = fused_qin_forward
    try:
        with patched(model, 'full', 'cached', neuron='orig'):
            yield
    finally:
        QIn.forward = QIN_FWD0
        FUSE.clear(); FUSE.update(old)


def _set_frame(bufp, bufn, cnt, v, m, H, W, refresh_tiles=None):
    """Per-frame op inputs (item assignment: dynamo traces it; dict.update would break the graph)."""
    if FUSE['count']:
        cnt.zero_()
    FUSE['prev'] = bufp
    FUSE['nxt'] = bufn
    FUSE['cnt'] = cnt
    FUSE['wt'] = W // TILE_PX
    FUSE['refresh'] = refresh_tiles is not None
    if m is None:
        FUSE['idx'] = None
        FUSE['mask'] = None
        FUSE['mfull'] = None
    else:
        FUSE['idx'] = {f: idx_map(v, H, W, f) for f in FS}
        if refresh_tiles is not None:
            # Packed mask values: 0 skips, 1 uses the carried receiver, 2 starts it from zero.
            m = m.to(torch.uint8) + refresh_tiles.to(torch.uint8)
        FUSE['mask'] = m.reshape(-1).to(torch.uint8)
        FUSE['mfull'] = {f: up_mask(m, 4 * f, H * f, W * f).reshape(-1) for f in FS} if FUSE['impl'] == 'inline' \
            else None


TILE_PX = 4


def buf_frame0(model, x, bufn, cnt, codec=None):
    H, W = x.shape[-2:]
    bufn.zero_()                                  # layers that do not run on a reset frame keep r = 0
    _set_frame(None, bufn, cnt, None, None, H, W)
    ch.reset_frame(None, None, (H, W))
    sr, st, _ = model.step(x, {'mem': None}, None, None,
                          **({'codec': codec} if codec is not None else {}))
    rf, hist, bank, fls = st_tuple(st)
    return sr, x, sr.clamp(0, 1), rf, hist, bank, fls, rf


def buf_core(model, tau, x, prev, v, fl, ref, out, rfeat, hist, bank, fls, bufp, bufn, cnt,
             refresh_tiles=None, codec=None, *, reset_codec_history=True):
    """spk_core with the tile mask inside (no host decision) and the buffered neurons."""
    H, W = x.shape[-2:]
    ref_w = warp_int(ref, v)
    m = tile_mask(x, ref_w, model_tile_tau(model, tau))
    carried_rfeat, carried_out = rfeat, out
    if refresh_tiles is not None:
        m = m | refresh_tiles
        prev, rfeat, out, bank, fls = clear_tile_history(x, prev, rfeat, out, bank, fls, refresh_tiles)
    _set_frame(bufp, bufn, cnt, v, m, H, W, refresh_tiles)
    ch.reset_frame(None, m, (H, W))
    st = dict(mem=None, t=1, prev=prev, rfeat=rfeat, out=out, bank=bank, fls=fls, hist=hist)
    priors = dict(codec=codec, reset_codec_history=reset_codec_history) if codec is not None else {}
    sr_d, s2, _ = model.step(x, st, None, None, fl, **priors)
    r_new, flm = s2['rfeat'], s2['fls'][0]
    sr = torch.where(up_mask(m, 16, 4 * H, 4 * W), sr_d, warp_int(carried_out, v, scale=4))
    mlo = up_mask(m, 4, H, W)
    rf = torch.where(mlo, r_new, warp_int(carried_rfeat, v))
    ref_n = torch.where(mlo, x, ref_w)
    out_n = sr.clamp(0, 1)
    a = model._advance(st, rf, flm, x, out_n)
    return sr, ref_n, out_n, a['rfeat'], a['hist'], list(a['bank']), list(a['fls']), r_new, m


class BufRunner:
    """Driver for the buffered rows. Two state buffers (A: written by reset frames, then alternating), per-layer send
    counts (int64; only written when counting). graphs=True: CUDA graphs (reduce-overhead) for reset and recurrent
    frames, the buffers and counts marked static, every carried output cloned out of the graph memory."""

    def __init__(self, model, tau, layout, total, compile_=False, backend='inductor', graphs=False,
                 *, reset_codec_history=True):
        dev = next(model.parameters()).device
        self.m, self.lay = model, layout
        self.A = torch.zeros(total, device=dev, dtype=torch.float16)
        self.B = torch.zeros(total, device=dev, dtype=torch.float16)
        self.cnt = torch.zeros(len(layout), device=dev, dtype=torch.int64)
        self.cur = None
        # two recurrent functions with distinct code objects, one per buffer direction (A->B, B->A): each compiled
        # graph (and each CUDA graph) always sees the same static buffers at the same argument positions
        f0 = lambda *a_: buf_frame0(model, *a_)
        core_ab = lambda *a_: buf_core(model, tau, *a_, reset_codec_history=reset_codec_history)
        core_ba = lambda *a_: buf_core(model, tau, *a_, reset_codec_history=reset_codec_history)
        if compile_:
            kw = dict(dynamic=False, backend=backend)
            if graphs and backend == 'inductor':
                kw['mode'] = 'reduce-overhead'
                for t_ in (self.A, self.B, self.cnt):
                    torch._dynamo.mark_static_address(t_)
            f0, core_ab, core_ba = (torch.compile(fn, **kw) for fn in (f0, core_ab, core_ba))
            if graphs and backend == 'inductor':
                f0, core_ab, core_ba = (cudagraph_safe(fn) for fn in (f0, core_ab, core_ba))
        self.f0, self.core_ab, self.core_ba = f0, core_ab, core_ba

    def spk(self, x, prev, v, fl, S, *_, refresh_tiles=None, codec=None, **__):
        CX.on = True
        if S is None:
            sr, ref, out, rf, hist, bank, fls, r_new = self.f0(x, self.A, self.cnt, *((codec,) if codec is not None else ()))
            self.cur = self.A
            return sr, dict(ref=ref, out=out, rfeat=rf, hist=hist, bank=bank, fls=fls, r_new=r_new), \
                dict(mode='reset', share=1.0, m=None)
        ab = self.cur is self.A
        nxt = self.B if ab else self.A
        core = self.core_ab if ab else self.core_ba
        args = (x, prev, v, fl, S['ref'], S['out'], S['rfeat'], S['hist'],
                S['bank'], S['fls'], self.cur, nxt, self.cnt)
        if refresh_tiles is not None or codec is not None:
            args += (refresh_tiles,)
        if codec is not None:
            args += (codec,)
        sr, ref, out, rf, hist, bank, fls, r_new, m = core(*args)
        self.cur = nxt
        return sr, dict(ref=ref, out=out, rfeat=rf, hist=hist, bank=bank, fls=fls, r_new=r_new), \
            dict(mode='full', share=None, m=m)

    def events(self):
        """Sends x fan-out of the last frame (exact integers), from the per-layer counts."""
        c = self.cnt.tolist()
        return float(sum(c[i] * L['fan'] for i, L in self.lay.items()))

    def states(self):
        return [self.cur.narrow(0, L['off'], L['C'] * L['Hf'] * L['Wf']).view(1, L['C'], L['Hf'], L['Wf']).float()
                for _, L in sorted(self.lay.items())]


def triton_selftest(dev, n_tries=3):
    """The Triton kernel against neuron_ref on random states / masks / index maps, every flag combination."""
    if not (HAVE_TRITON and dev.startswith('cuda') and hasattr(torch.library, 'custom_op')):
        return dict(ran=False, triton=HAVE_TRITON)
    g = torch.Generator(device='cpu').manual_seed(0)
    ok, cases = True, 0
    for zp in (False, True):
        for hm in (False, True):
            for oh in (False, True):
                for xh in (False, True):
                    C, Hf, Wf, tpx = 19, 24, 40, 8
                    HW = Hf * Wf
                    x = (torch.randn(1, C, Hf, Wf, generator=g) * 0.3).to(dev)
                    x = x.half() if xh else x
                    prev = torch.randint(-40, 40, (3 * C * HW,), generator=g).half().to(dev)
                    idx = torch.randint(0, HW, (HW,), generator=g).int().to(dev)
                    scores = torch.rand(Hf // tpx * Wf // tpx, generator=g)
                    mask = ((scores > 0.4).to(torch.uint8) + (scores > 0.75).to(torch.uint8)).to(dev)
                    th = (0.5 + 4 * torch.rand(C, generator=g)).to(dev)
                    seff = torch.tensor([0.0123], device=dev); step = torch.tensor([0.0119], device=dev)
                    res = []
                    for tri in (True, False):
                        nxt = torch.zeros(3 * C * HW, device=dev, dtype=torch.float16)
                        cnt = torch.zeros(4, device=dev, dtype=torch.int64)
                        o = torch.ops.spkvsr.neuron(x, prev, nxt, idx, mask, th, seff, step, cnt, C * HW, C, Hf, Wf,
                                                    Wf // tpx, tpx, 2, zp, hm, True, oh, tri)
                        res.append((o, nxt, cnt))
                    ok &= all(torch.equal(u, w) for u, w in zip(*res))
                    cases += 1
    return dict(ran=True, triton=True, cases=cases, bit_identical=bool(ok))


# ------------------------------------------------------------------------------------------------ work accounting
@torch.no_grad()
def layer_table(model, x0, x1, fl):
    """Per conv: (resolution factor, out channels x in channels x k x k = MACs per output pixel, output pixels), on a
    reset frame and on a recurrent frame of the spiking path (eager)."""
    H = x0.shape[-2]
    tabs = []
    for frame in (0, 1):
        tab = {}
        hooks = []
        for n, mod in model.named_modules():
            if isinstance(mod, QConv2d):
                def hk(mod_, inp, out, n=n):
                    w = mod_.weight
                    tab[n] = (out.shape[-2] // H, w.shape[0] * w.shape[1] * w.shape[2] * w.shape[3],
                              out.shape[-2] * out.shape[-1])
                hooks.append(mod.register_forward_hook(hk))
        try:
            r = Runner(model, 1.0)
            with patched(model, 'full', 'cached'):
                _, S, _ = r.spk(x0, None, None, None, None)
                if frame == 1:
                    tab.clear()
                    v = block_motion(x1, x0)[0]
                    r.spk(x1, x0, v, fl, S)
        finally:
            for h in hooks:
                h.remove()
            CX.on = False
        tabs.append(tab)
    return tabs


def dense_g(tab):
    return sum(pp * npx for _, pp, npx in tab.values()) / 1e9


def executed_g(tab, mode, plans=None):
    """Executed conv G of one frame: 'full' / 'reset' = every output pixel; 'tiles' = packed pixels (N x T^2)."""
    if mode != 'tiles':
        return dense_g(tab)
    return sum(pp * plans[f].N * plans[f].T ** 2 for f, pp, _ in tab.values()) / 1e9


def spynet_g(spy, x1, x0):
    mc = MacCounter(spy)
    with torch.no_grad():
        flow_half(spy, x1, x0)
    g = mc.total / 1e9
    mc.remove()
    return g


# ------------------------------------------------------------------------------------------------ parity
def capture_ref(model, x, v, fl, tau, keep_r=True):
    """forward_spiking on one clip; per recurrent frame: rfeat (new features before compositing), sends x fan-out;
    final neuron states (last frame)."""
    rec = dict(r=[], ev=[], m=[], states=None)
    orig = model._step_spk

    def wrap(*args, **kw):
        res = orig(*args, **kw)
        if keep_r:
            rec['r'].append(res[1].detach().clone())
            rec['m'].append(CX.mask.clone())
        rec['ev'].append(float(CX.cost_hard))
        rec['states'] = [None if s is None else s.detach() for s in res[4:]]
        return res
    model._step_spk = wrap
    try:
        with torch.no_grad():
            srs, _, _, hard, act = model.forward_spiking(x[None], v[None], tau=tau, flows=fl[None])
    finally:
        del model._step_spk
        CX.on = False
    rec['sr'] = srs[0]
    return rec


def run_engine(model, x, v, fl, tau, conv, arith, state_dtype=None, P=1):
    """The deployed driver (eager) over one clip with the given executors; same outputs as capture_ref."""
    out = dict(sr=[], r=[], ev=[], states=None, modes=[])
    r = Runner(model, tau)
    S = None
    with torch.no_grad(), patched(model, conv, arith, 'lean', state_dtype):
        for t in range(x.shape[0]):
            sr, S, info = r.spk(x[t:t + 1], x[t - 1:t] if t else None, v[t:t + 1] if t else None,
                                fl[t:t + 1] if t else None, S, conv=conv, tile_max_share=2.0, P=P)
            out['sr'].append(sr[0])
            out['modes'].append(info['mode'])
            if t:
                out['r'].append(S['r_new'])
                out['ev'].append(float(S['ev']))
    CX.on = False
    out['states'] = [None if s is None else s.float() for s in S['states']]
    out['sr'] = torch.stack(out['sr'])
    return out


def run_engine_buf(model, x, v, fl, tau, impl, layout, total, use_triton=False):
    """The buffered driver (eager, fp32 conv inputs, fp16 states, counting on) over one clip."""
    out = dict(sr=[], r=[], ev=[], states=None, modes=[])
    r = BufRunner(model, tau, layout, total)
    S = None
    with torch.no_grad(), buffered(model, layout, impl, True, False, use_triton):
        for t in range(x.shape[0]):
            sr, S, info = r.spk(x[t:t + 1], x[t - 1:t] if t else None, v[t:t + 1] if t else None,
                                fl[t:t + 1] if t else None, S)
            out['sr'].append(sr[0])
            out['modes'].append(info['mode'])
            if t:
                out['r'].append(S['r_new'])
                out['ev'].append(r.events())
    CX.on = False
    out['states'] = r.states()
    out['sr'] = torch.stack(out['sr'])
    return out


def u8(sr):
    return (sr.clamp(0, 1) * 255).round().to(torch.uint8)


def compare(ref, eng, active_only=False, ev_rtol=0.0):
    """Bit-exactness of outputs (every frame), new features and sends (recurrent frames), final neuron states; plus
    max |diff|, uint8 values differing, state code flips. active_only (tile packing): the new features (before
    compositing) are compared on active tiles only; the packed path never computes them on skipped tiles, where the
    compositing keeps the slid previous features (compared through the outputs, states and later frames)."""
    sr_eq = torch.equal(ref['sr'], eng['sr'])
    rr, re = ref['r'], eng['r']
    if active_only:
        H, W = rr[0].shape[-2:]
        am = [up_mask(m, 4, H, W).expand_as(a) for m, a in zip(ref['m'], rr)]
        rr, re = [a[k] for a, k in zip(rr, am)], [b[k] for b, k in zip(re, am)]
    r_eq = len(rr) == len(re) and all(torch.equal(a, b) for a, b in zip(rr, re))
    ev_eq = len(ref['ev']) == len(eng['ev']) and all(abs(x_ - y_) <= ev_rtol * max(abs(x_), 1.0)
                                                     for x_, y_ in zip(ref['ev'], eng['ev']))
    st_eq, flips, n_st = True, 0, 0
    for a, b in zip(ref['states'], eng['states']):
        if (a is None) != (b is None):
            st_eq = False; continue
        if a is None:
            continue
        st_eq &= torch.equal(a.float(), b.float())
        flips += int((a.float() != b.float()).sum()); n_st += a.numel()
    du = (u8(ref['sr']).int() - u8(eng['sr']).int()).abs()
    return dict(bit_exact=bool(sr_eq and r_eq and ev_eq and st_eq), sr_equal=sr_eq, rfeat_equal=r_eq, sends_equal=ev_eq,
                states_equal=bool(st_eq), sr_max_abs=float((ref['sr'] - eng['sr']).abs().max()),
                rfeat_max_abs=max([float((a - b).abs().max()) if a.numel() else 0.0 for a, b in zip(rr, re)] or [0.0]),
                rfeat_compared='active tiles' if active_only else 'every pixel',
                u8_values_differ=int((du > 0).sum()), u8_max_diff=int(du.max()), state_code_flips=flips,
                state_codes=n_st, sends_max_rel_diff=max([abs(a - b) / max(a, 1.0) for a, b in zip(ref['ev'], eng['ev'])]
                                                         or [0.0]))


class BlockDiag:
    """Send density per layer at element and block granularity (what a delta / block-sparse conv could skip)."""
    GRAN = (('element', 1, 1), ('1ch_4x4', 1, 4), ('16ch_1px', 16, 1), ('allch_1px', 0, 1), ('allch_4x4', 0, 4))

    def __init__(self):
        self.acc = {g[0]: 0.0 for g in self.GRAN}
        self.dense = 0.0
        self.frames = 0
        self.probe = None
        self.probe_nid = None

    def __call__(self, i, hard, r, rn, fan):
        if CX.mask is None:   # reset frame: not counted (every receiver starts at 0)
            return
        C = hard.shape[1]
        n = hard.numel()
        self.dense += n * fan
        for name, gc, s in self.GRAN:
            h = hard[0]
            if gc == 0:
                h = h.amax(0, keepdim=True)
            elif gc > 1:
                pad = (-C) % gc
                hp = F.pad(h, (0, 0, 0, 0, 0, pad)) if pad else h
                h = hp.view(-1, gc, *h.shape[-2:]).amax(1)
            if s > 1:
                h = F.max_pool2d(h[None], s, s, ceil_mode=True)[0]
            self.acc[name] += float(h.float().mean()) * n * fan
        if self.probe_nid is not None and i == self.probe_nid and self.probe is None:
            self.probe = (r.detach().clone(), rn.detach().clone())

    def result(self, g_flow, frames):
        return {k: dict(conv_g_per_frame=v / 1e9 / max(frames, 1), share=v / max(self.dense, 1.0),
                        with_flow_g=v / 1e9 / max(frames, 1) + g_flow) for k, v in self.acc.items()}


def parity(model, clips_x, flows, vs, taus, nfr, P, g_flow, tab1, probe_nid=None, layout=None, use_triton=False):
    """Per clip and tau: R_fp32 / R_int (forward_spiking) vs the engine configurations (module docstring)."""
    out = {}
    tf = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
          torch.backends.cudnn.deterministic)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    diag = BlockDiag()
    diag.probe_nid = probe_nid
    try:
        for c, x in clips_x.items():
            n = min(nfr, x.shape[0])
            xs, fs, v = x[:n], flows[c][:n], vs[c][:n]
            for tau in taus:
                key = f'{c}@tau{tau:g}'
                row = {}
                ref = capture_ref(model, xs, v, fs, tau)
                PATCH['diag'] = diag if tau == taus[0] else None
                e = run_engine(model, xs, v, fs, tau, 'full', 'model')
                PATCH['diag'] = None
                if tau == taus[0]:
                    diag.frames += n - 1
                row['E_model_full'] = compare(ref, e)
                row['E_cached_full_h'] = compare(ref, run_engine(model, xs, v, fs, tau, 'full', 'cached', torch.float16))
                e = run_engine(model, xs, v, fs, tau, 'tiles', 'cached', None, P)
                row['E_cached_tiles'] = compare(ref, e, active_only=True)
                if layout is not None:   # buffered neurons (rows buf / fused*): sends compared as exact integer
                    lay, tot = layout   # counts vs the reference's fp32-accumulated count (rtol 1e-6); states exact
                    row['E_buf_full'] = compare(ref, run_engine_buf(model, xs, v, fs, tau, 'inline', lay, tot),
                                                ev_rtol=1e-6)
                    row['E_fused_full'] = compare(ref, run_engine_buf(model, xs, v, fs, tau, 'op', lay, tot,
                                                                      use_triton), ev_rtol=1e-6)
                with patched(model, 'full', 'int', neuron='orig'):
                    ref_i = capture_ref(model, xs, v, fs, tau)
                row['R_int_vs_R_fp32'] = compare(ref, ref_i)
                row['E_int_full'] = compare(ref_i, run_engine(model, xs, v, fs, tau, 'full', 'int'))
                row['E_int_tiles'] = compare(ref_i, run_engine(model, xs, v, fs, tau, 'tiles', 'int', None, P), active_only=True)
                row['frames'] = n
                row['work_ref'] = [e_ / (dense_g(tab1) * 1e9) for e_ in ref['ev']]   # sends x fan-out / dense
                row['active_ref'] = [float(m_.float().mean()) for m_ in ref['m']]    # tile share, frames >= 1
                out[key] = row
                print(f"  parity {key} (active {np.mean(row['active_ref']):.3f}): " + ', '.join(f"{k} {'EXACT' if v_['bit_exact'] else 'diff'}"
                                                      for k, v_ in row.items() if isinstance(v_, dict)) +
                      f" | tiles fp32 max|sr| {row['E_cached_tiles']['sr_max_abs']:.2e} u8 "
                      f"{row['E_cached_tiles']['u8_values_differ']} flips {row['E_cached_tiles']['state_code_flips']}",
                      flush=True)
                del ref, ref_i
    finally:
        PATCH['diag'] = None
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
         torch.backends.cudnn.deterministic) = tf
    req = ('E_model_full', 'E_cached_full_h', 'E_int_full', 'E_int_tiles') + \
        (('E_buf_full', 'E_fused_full') if layout is not None else ())
    summ = dict(all_required_bit_exact=bool(out) and all(r[k]['bit_exact'] for r in out.values() for k in req),
                required=list(req), by_config={k: bool(out) and all(r[k]['bit_exact'] for r in out.values())
                                               for k in req},
                tiles_fp32=dict(max_sr_abs=max(r['E_cached_tiles']['sr_max_abs'] for r in out.values()),
                                u8_values_differ=sum(r['E_cached_tiles']['u8_values_differ'] for r in out.values()),
                                u8_max_diff=max(r['E_cached_tiles']['u8_max_diff'] for r in out.values()),
                                state_code_flips=sum(r['E_cached_tiles']['state_code_flips'] for r in out.values())),
                int_vs_fp32_model=dict(max_sr_abs=max(r['R_int_vs_R_fp32']['sr_max_abs'] for r in out.values()),
                                       u8_values_differ=sum(r['R_int_vs_R_fp32']['u8_values_differ'] for r in out.values()),
                                       state_code_flips=sum(r['R_int_vs_R_fp32']['state_code_flips'] for r in out.values())))
    return out, summ, diag


@torch.no_grad()
def event_probe(conv, step, r, rn, reps=20, dev='cuda'):
    """One conv, executed two ways on the real states of one recurrent frame: dense cuDNN on the new state (fp16 and
    fp32), and events only (the sends d = rn - r extracted with nonzero, a sparse [pixels x Cin] matrix, SpMM with the
    weights -> [pixels x Cout*k*k], fold; MACs = sends x Cout x k x k). Exactness in float64 integer codes and int8
    weights: conv(r) + events(d) == conv(rn)."""
    cuda = dev.startswith('cuda')
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    w = conv.qweight().detach()
    Co, Ci, k, _ = w.shape
    _, _, h, wd = rn.shape
    d = (rn - r)[0]                                       # [Ci, h, w] integer codes

    def ev_conv(dd, ww):
        c_, y_, x_ = dd.nonzero(as_tuple=True)
        sp = torch.sparse_coo_tensor(torch.stack([y_ * wd + x_, c_]), dd[c_, y_, x_], (h * wd, Ci))
        g = torch.sparse.mm(sp, ww.flip(-1, -2).permute(1, 0, 2, 3).reshape(Ci, Co * k * k))   # [P, Co*k*k]
        return F.fold(g.t()[None], (h, wd), k, padding=k // 2)
    nnz = int((d != 0).sum())
    res = dict(layer_cin=Ci, layer_cout=Co, pixels=h * wd, sends=nnz, send_density=nnz / (Ci * h * wd),
               event_macs_g=nnz * Co * k * k / 1e9, dense_macs_g=Ci * Co * k * k * h * wd / 1e9)
    try:
        wi = qw_int(conv)[0].detach().double()
        lhs = F.conv2d(r.double(), wi, padding=k // 2) + ev_conv(d.double(), wi)
        res['exact_float64'] = bool(torch.equal(lhs, F.conv2d(rn.double(), wi, padding=k // 2)))
    except Exception as e_:
        res['exact_float64'] = None; res['exact_error'] = repr(e_)[:300]

    def timeit(fn):
        for _ in range(3):
            fn()
        sync(); ts = []
        for _ in range(reps):
            sync(); t0 = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(ts))
    xs = (rn * step).contiguous()
    b = conv.bias.detach()
    res['dense_fp32_ms'] = timeit(lambda: F.conv2d(xs, w, b, padding=k // 2))
    if cuda:
        xh, wh, bh = xs.half(), w.half(), b.half()
        res['dense_fp16_ms'] = timeit(lambda: F.conv2d(xh, wh, bh, padding=k // 2))
    df = (d * step).float()
    try:
        res['events_fp32_ms'] = timeit(lambda: ev_conv(df, w))
    except Exception as e_:
        res['events_fp32_ms'] = None; res['events_error'] = repr(e_)[:300]
    return res


# ------------------------------------------------------------------------------------------------ verdict
def verdict(row, worst_ms, mean_ms, clip_mean_g, frame_max_g, eager_parity, replay, fresh, vs_fp32, protocol,
            recompiles):
    """the deployed model is the timed row itself. Fields: eager_parity_bit_exact (information),
    timed_row_replay_identical (u8 + spike counts per frame), timed_row_fresh_process_identical (second timed pass in a
    fresh process: u8 per frame, replay spike counts per frame), timed_row_vs_fp32 per clip {u8_max_diff, share_differ,
    psnr_delta = HR PSNR of the timed u8 - HR PSNR of fp32 forward_spiking}. qualifies = replay identical and fresh
    identical and |psnr_delta| <= 0.001 dB on every clip and event G <= 90 mean per clip and <= 116 every frame and
    <= 24 ms mean and <= 30 ms worst, under the protocol (CUDA, fp16, compiled, learned theta, >= 4 clips x 100)."""
    priced = bool(clip_mean_g) and None not in clip_mean_g.values() and frame_max_g is not None
    g_mean_ok = priced and all(g <= 90.0 for g in clip_mean_g.values())
    g_frame_ok = priced and frame_max_g <= 116.0
    deltas = None if not vs_fp32 else [d['psnr_delta'] for d in vs_fp32.values()]
    psnr_ok = bool(deltas) and None not in deltas and all(abs(d) <= 0.001 for d in deltas)
    time_ok = mean_ms <= 24.0 and worst_ms <= 30.0
    v = dict(row=row, eager_parity_bit_exact=bool(eager_parity), timed_row_replay_identical=replay,
             timed_row_fresh_process_identical=fresh, timed_row_vs_fp32=vs_fp32,
             psnr_delta_within_0_001_every_clip=psnr_ok if deltas else None,
             event_mean_g_per_clip=clip_mean_g, event_mean_le_90_every_clip=g_mean_ok, event_frame_max_g=frame_max_g,
             event_le_116_every_frame=g_frame_ok, mean_ms=mean_ms, worst_ms=worst_ms,
             time_mean_le_24_worst_le_30=time_ok,
             time_class_r25=('<= 30 ms worst' if worst_ms <= 30 else '30-33 ms' if worst_ms <= 33 else '> 33 ms'),
             recompiles_during_timing=recompiles, protocol=protocol)
    v['qualifies'] = bool(replay is True and fresh is True and psnr_ok and g_mean_ok and g_frame_ok and time_ok and
                          protocol)
    if not protocol:
        v['note_protocol'] = ('NOT A VERDICT: not the agreed protocol (CUDA, fp16, compiled, learned theta, '
                              '>= 4 clips x 100 frames)')
    misses = [n for n, bad in (('replay not identical', replay is not True),
                               ('fresh-process pass missing or not identical', fresh is not True),
                               ('no fp32 comparison / HR PSNR', not deltas or None in deltas),
                               ('|psnr_delta| > 0.001 dB on a clip', bool(deltas) and None not in deltas and not psnr_ok),
                               ('event price missing', not priced),
                               ('event mean > 90 G on a clip', priced and not g_mean_ok),
                               ('a frame > 116 G', priced and not g_frame_ok),
                               ('time: mean > 24 or worst > 30 ms', not time_ok)) if bad]
    if recompiles:
        misses.append(f'warning: {recompiles} compile attempts during timing')
    if misses:
        v['misses'] = misses
    return v


def stats(vals):
    v = np.asarray(vals, float)
    return dict(mean=float(v.mean()), p99=float(np.percentile(v, 99)), worst=float(v.max()), n=int(v.size)) \
        if v.size else None


# ------------------------------------------------------------------------------------------------ main
ROWS = {
    'full': dict(kind='lean', conv='full', opt='baseline: lean neuron (Inductor-fused), conv full pinned, no host decision'),
    'auto': dict(kind='lean', conv='auto', opt='lean neuron, per-frame host choice full / tiles'),
    'tiles': dict(kind='lean', conv='tiles', opt='lean neuron, packed active tiles'),
    'buf': dict(kind='buf', impl='inline', count=True, graphs=False,
                opt='(2) one fp16 state buffer + one shared slide map, neuron as one inline op (Inductor)'),
    'fused': dict(kind='buf', impl='op', count=True, graphs=False, opt='(1) + one Triton kernel per conv input'),
    'fused_nocount': dict(kind='buf', impl='op', count=False, graphs=False,
                          opt='(3) + send count out of the timed path (priced by an untimed replay)'),
    'fused_graphs': dict(kind='buf', impl='op', count=False, graphs=True,
                         opt='(4) + CUDA graphs for reset and recurrent frames'),
    'dense': dict(kind='dense', opt='same-harness dense v4 (neurons off)'),
}


def set_dynamo_limits():
    """The tile row breaks the graph at every conv: dynamo then compiles a resume frame per layer (shape / neuron id
    specialization checks), ~2 x 37 entries for QIn.forward alone; the default cap (8) would silently fall back to eager."""
    import torch._dynamo
    for k_, v_ in (('cache_size_limit', 256), ('recompile_limit', 256), ('accumulated_cache_size_limit', 2048)):
        if hasattr(torch._dynamo.config, k_):
            setattr(torch._dynamo.config, k_, max(getattr(torch._dynamo.config, k_), v_))


def env_info(dev, ckpt_sha):
    """The frozen software / hardware environment of a record run ."""
    import platform
    e = dict(ckpt_sha256=ckpt_sha, torch=torch.__version__, cuda=torch.version.cuda,
             cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
             triton=getattr(triton, '__version__', None) if HAVE_TRITON else None, python=platform.python_version(),
             numpy=np.__version__, device=dev)
    if dev.startswith('cuda'):
        pr = torch.cuda.get_device_properties(dev)
        e.update(gpu=pr.name, capability=f'{pr.major}.{pr.minor}', gpu_memory_mb=pr.total_memory // 2 ** 20)
    return e


def frame_sha(y_cpu):
    return hashlib.sha256(y_cpu.contiguous().numpy().tobytes()).hexdigest()


def frames_identical(A, B, what=('sha256',)):
    """Per-frame equality of the named fields (None if any compared value is missing)."""
    if len(A) != len(B) or not A:
        return False
    for k in what:
        if any(x_.get(k) is None or y_.get(k) is None for x_, y_ in zip(A, B)):
            return None
    return all(all(x_[k] == y_[k] for k in what) for x_, y_ in zip(A, B))


COUNT_KEYS = ('layer_spikes', 'events')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='runs/v4-spkA3/snap_60000.pt'); p.add_argument('--weights', default='ema')
    p.add_argument('--cfg', default='', help='JSON build() args: untrained random model (tests); overrides --ckpt')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--name', required=True)
    p.add_argument('--data', default='assets/reds', help='clip root: <data>/<clip:03d>/lr.npy (+ hr.npy to score PSNR)')
    p.add_argument('--clips', default='240,245,250,255', help='clip ids (dev 240,245,250,255; REDS4 0,11,15,20)')
    p.add_argument('--frames', type=int, default=100); p.add_argument('--crop', default='', help='h,w top-left crop')
    p.add_argument('--tau', type=float, default=1.0)
    p.add_argument('--reset_at', type=int, default=0, help='extra reset (cut) at this frame of every clip; 0 = none')
    p.add_argument('--rows', default='full,buf,fused,fused_nocount,fused_graphs,dense', help='timed rows: ' +
                   ' | '.join(ROWS))
    p.add_argument('--verdict_row', default='fused_graphs', help='the deployed model : the row judged')
    p.add_argument('--fresh', type=int, default=1, help='second timed pass of the verdict row in a fresh process')
    p.add_argument('--record', type=int, default=0, help='write record.json: frozen environment + per-frame hashes')
    p.add_argument('--tile_max_share', type=float, default=0.5); p.add_argument('--pack', type=int, default=1)
    p.add_argument('--state_half', type=int, default=1, help='store neuron states in fp16 (exact codes)')
    p.add_argument('--half', type=int, default=1); p.add_argument('--compile', type=int, default=1)
    p.add_argument('--compile_mode', default='default'); p.add_argument('--backend', default='inductor')
    p.add_argument('--compile_flow', type=int, default=1)
    p.add_argument('--warmup', type=int, default=8)
    p.add_argument('--parity_frames', type=int, default=8); p.add_argument('--parity_taus', default='4')
    p.add_argument('--parity_clips', default='', help='default: every timed clip')
    p.add_argument('--deploy_check', type=int, default=1, help='fp32 forward_spiking over every frame vs the timed output')
    p.add_argument('--probe', type=int, default=1); p.add_argument('--device', default='')
    p.add_argument('--worker_out', default='', help=argparse.SUPPRESS)        # fresh-process worker (internal)
    p.add_argument('--worker_triton', type=int, default=-1, help=argparse.SUPPRESS)
    a = p.parse_args()
    worker = bool(a.worker_out)
    dev = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    cuda = dev.startswith('cuda')
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    from torch._dynamo.utils import counters as DYN
    set_dynamo_limits()
    od = os.path.join('runs', a.name); os.makedirs(od, exist_ok=True)
    res = dict(args=vars(a), device=torch.cuda.get_device_name() if cuda else 'cpu', torch=torch.__version__,
               harness=dict(timer='perf_counter with CUDA sync at frame start, after motion, after flow, after the uint8 '
                                  'output (bench_v5 convention)', ref_s5b=REF_S5B,
                            cudnn='benchmark off for every warm-up and timed pass (heuristic algorithm per shape: no '
                                  'tuning, same choice in every process); every shape warmed before timing'))
    jpath = a.worker_out if worker else os.path.join(od, 'spk_packed.json')
    save = lambda: json.dump(res, open(jpath, 'w'), indent=1, default=float)

    # ---- model (learned thresholds untouched)
    ck_sha = None
    if a.cfg:
        torch.manual_seed(a.seed)
        model = build(json.loads(a.cfg)).to(dev).eval()
        g = torch.Generator().manual_seed(a.seed + 1)
        with torch.no_grad():
            for n_, p_ in model.named_parameters():
                if n_.endswith('conv.weight'):
                    p_.copy_((torch.randn(p_.shape, generator=g) * 0.1).to(dev))
                elif n_.endswith('theta'):
                    p_.copy_((1 + 3 * torch.rand(p_.shape, generator=g)).to(dev))
            for q in model.modules():
                if isinstance(q, ActQ):
                    q.ready.fill_(True)
        wl, done = 'untrained-random', 0
    else:
        h_ = hashlib.sha256()
        with open(a.ckpt, 'rb') as fh:   # the scored file, hashed before loading (price90.py convention)
            for blk in iter(lambda: fh.read(1 << 22), b''):
                h_.update(blk)
        ck_sha = res['sha256'] = h_.hexdigest()
        model, ck, wl, done = load_eval_model(a.ckpt, dev, a.weights)
    model.ckpt = False
    model.number_neurons()
    res['env'] = env_info(dev, ck_sha)
    th = torch.cat([q.theta.detach().flatten() for q in model.modules() if isinstance(q, QIn)])
    res['model'] = dict(ckpt=a.ckpt if not a.cfg else None, cfg=a.cfg or None, weights=wl, done=done,
                        neurons=ch.N_LAYERS['n'], theta=dict(mean=float(th.mean()), std=float(th.std()),
                                                            min=float(th.min()), max=float(th.max()), n=th.numel()))
    learned = bool(th.std() > 0)
    print(f"{'[fresh worker] ' if worker else ''}model {wl} done {done} neurons {ch.N_LAYERS['n']} theta mean "
          f"{th.mean():.3f} [{th.min():.3f}, {th.max():.3f}] device {res['device']}", flush=True)

    # ---- data
    clips = [int(c) for c in a.clips.split(',')]
    crop = [int(z) for z in a.crop.split(',')] if a.crop else None

    def load_lr(c):
        x = np.load(os.path.join(a.data, f'{c:03d}', 'lr.npy'), mmap_mode='r')[:a.frames]
        if crop:
            x = x[:, :crop[0], :crop[1]]
        t = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).contiguous()
        return t.pin_memory() if cuda else t
    LR = {c: load_lr(c) for c in clips}
    H, W = LR[clips[0]].shape[-2:]
    to_dev = lambda u: u.to(dev, non_blocking=True).float().div_(255.0)
    spy = get_spynet(dev)
    x0, x1 = to_dev(LR[clips[0]][:1]), to_dev(LR[clips[0]][1:2])
    with torch.no_grad():
        fl01 = flow_half(spy, x1, x0)
    tab0, tab1 = layer_table(model, x0, x1, fl01)
    g_flow = spynet_g(spy, x1, x0)
    g_reset, g_rec = dense_g(tab0), dense_g(tab1)
    res['cost'] = dict(g_reset=g_reset, g_student=g_rec, g_flow=g_flow, dense_recurrent_frame=g_rec + g_flow,
                       convs_reset=len(tab0), convs_recurrent=len(tab1), H=H, W=W)
    print('cost', json.dumps(res['cost']), flush=True)
    layout, total = make_layout(model, tab1, H, W)
    res['state_buffer'] = dict(elements=total, mb_fp16=2 * total / 2 ** 20, layers=len(layout))
    if worker and a.worker_triton >= 0:
        use_triton = bool(a.worker_triton)   # the parent's decision, so both processes run the same op
        res['triton'] = dict(used=use_triton, from_parent=True)
    else:
        try:
            tst = triton_selftest(dev)
        except Exception as e_:   # e.g. a libdevice name missing in this Triton: fall back to the torch reference op
            tst = dict(ran=True, triton=HAVE_TRITON, bit_identical=False, error=repr(e_)[:600])
        use_triton = bool(tst.get('bit_identical'))
        res['triton'] = dict(tst, used=use_triton, note=None if use_triton or not tst.get('ran') else
                             'kernel != reference: fused rows fall back to the torch reference inside the op')
    print('triton', json.dumps(res['triton']), flush=True)

    # ---- eager parity (fp32, live fp32 flows): parent only
    FL32, V = {}, {}
    if not worker:
        pclips = [int(c) for c in a.parity_clips.split(',')] if a.parity_clips else clips
        need = sorted(set(pclips) | (set(clips) if a.deploy_check else set()))
        with torch.no_grad():
            for c in need:
                xs = to_dev(LR[c])
                T = xs.shape[0]
                f_ = torch.zeros(T, 2, H, W, device=dev)
                v_ = torch.zeros(T, 2, -(-H // 8), -(-W // 8), dtype=torch.long, device=dev)
                for t in range(1, T):
                    f_[t] = flow_half(spy, xs[t:t + 1], xs[t - 1:t])[0]
                    v_[t] = block_motion(xs[t:t + 1], xs[t - 1:t])[0][0]
                FL32[c], V[c] = f_, v_
        probe_nid = model.rec[0].c1.nid if (a.probe and hasattr(model, 'rec')) else None
        if a.parity_frames > 0:
            taus = [a.tau] + [float(z) for z in a.parity_taus.split(',') if z and float(z) != a.tau]
            t0 = time.time()
            pr, ps, diag = parity(model, {c: to_dev(LR[c][:a.parity_frames]) for c in pclips}, FL32, V, taus,
                                  a.parity_frames, a.pack, g_flow, tab1, probe_nid, (layout, total), use_triton)
            res['parity'] = dict(rows=pr, summary=ps, taus=taus, frames=a.parity_frames,
                                 minutes=(time.time() - t0) / 60,
                                 note='eager fp32 engines vs model.forward_spiking (integer-code arithmetic configs vs '
                                      'the integer-convolution forward_spiking): bit for bit')
            res['blocks'] = dict(note='send density by granularity at the deployed tau (parity frames >= 1): the share '
                                      'of dense conv work a block-sparse conv at that granularity would still execute',
                                 frames=diag.frames, by_granularity=diag.result(g_flow, diag.frames))
            print('parity summary', json.dumps(ps), flush=True)
            print('blocks', json.dumps({k: round(v['share'], 4) for k, v in res['blocks']['by_granularity'].items()}),
                  flush=True)
            if a.probe and diag.probe is not None:
                q = model.rec[0].c1
                try:
                    res['probe'] = event_probe(q.conv, float(q.aq.step.abs() + 1e-6), *diag.probe, dev=dev)
                except Exception as e_:
                    res['probe'] = dict(error=repr(e_)[:400])
                print('probe', json.dumps(res['probe']), flush=True)
            save()

    # ---- timing. cuDNN benchmark OFF for every pass from here on (no tuning; the heuristic algorithm per shape is
    # the same in every process); every shape is warmed before a pass is timed.
    torch.backends.cudnn.benchmark = False
    FLOW = dict(fn=flow_half, compiled=False, error=None)
    if a.compile and a.compile_flow:
        FLOW.update(fn=torch.compile(flow_half, dynamic=False, backend=a.backend), compiled=True)

    def flow_fn(x, prev):
        if FLOW['compiled']:
            try:
                return FLOW['fn'](spy, x, prev)
            except Exception as e_:
                FLOW.update(fn=flow_half, compiled=False, error=repr(e_)[:400])
                print('flow compile failed, eager flow:', FLOW['error'], flush=True)
        return flow_half(spy, x, prev)
    bm = torch.compile(block_motion, dynamic=False, backend=a.backend) if (a.compile and cuda) else block_motion
    autocast = lambda: torch.autocast('cuda' if cuda else 'cpu', dtype=torch.float16, enabled=bool(a.half) and cuda)
    graphs = lambda: int(DYN['frames'].get('total', 0))

    def make_runner(row, compiled):
        cfg = ROWS[row]
        if cfg['kind'] == 'buf':
            gr = bool(cfg['graphs'] and cuda and compiled)
            return BufRunner(model, a.tau, layout, total, compiled, a.backend, gr)
        return Runner(model, a.tau, compiled, a.backend, a.compile_mode)

    def row_ctx(row, count=None):
        cfg = ROWS[row]
        if cfg['kind'] == 'buf':
            return buffered(model, layout, cfg['impl'], cfg['count'] if count is None else count,
                            bool(a.half and cuda), use_triton)
        if cfg['kind'] == 'lean':
            return patched(model, 'full', 'cached', 'lean', torch.float16 if a.state_half else None)
        return contextlib.nullcontext()

    def run_row(row, runner, clip_ids, nframes, store=None, counting=None):
        """Per frame: timed upload + motion + flow + step + uint8 output, then (untimed) the trace: mode, active
        share, allocator peak, compile attempts, executed / event G, per-layer spike counts, sha256 of the uint8
        frame. No cuDNN switch in here (benchmark stays off)."""
        cfg = ROWS[row]
        kind = cfg['kind']
        counting = (cfg.get('count', True) if kind == 'buf' else kind == 'lean') if counting is None else counting
        out = []
        with torch.no_grad(), autocast():
            for c in clip_ids:
                S = prev = None
                for t in range(min(nframes, LR[c].shape[0])):
                    reset = t == 0 or (a.reset_at > 0 and t == a.reset_at)
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    g0_ = graphs()
                    sync(); t0 = time.perf_counter()
                    x = to_dev(LR[c][t:t + 1])
                    if reset:
                        v = fl = None; S = None
                        sync(); t1 = t2 = time.perf_counter()
                    else:
                        v = bm(x, prev)[0]
                        sync(); t1 = time.perf_counter()
                        fl = flow_fn(x, prev)
                        sync(); t2 = time.perf_counter()
                    if kind == 'dense':
                        sr, S, info = runner.dense(x, prev, fl, S)
                    elif kind == 'lean':
                        sr, S, info = runner.spk(x, prev, v, fl, S, cfg['conv'], a.tile_max_share, a.pack)
                    else:
                        sr, S, info = runner.spk(x, prev, v, fl, S)
                    y = u8(sr)
                    sync(); t3 = time.perf_counter()
                    # ---- untimed bookkeeping
                    mode, share = info['mode'], info['share']
                    if info['m'] is not None and share is None:
                        share = float(info['m'].float().mean())
                    plans = make_plans(info['m'], H, W, a.pack) if mode == 'tiles' else None
                    ex = executed_g(tab0 if reset else tab1, mode, plans) + (0.0 if reset else g_flow)
                    ev, spk = None, None
                    if counting and kind == 'lean':
                        ev = float(S['ev'])
                    elif counting and kind == 'buf':
                        spk = runner.cnt.tolist()
                        ev = float(sum(spk[i] * L['fan'] for i, L in layout.items()))
                    if kind == 'dense':
                        price = ex
                    elif reset:
                        price = g_reset
                    else:
                        price = None if ev is None else g_flow + ev / 1e9
                    yc = y[0].cpu()
                    if store is not None:
                        store[c][t].copy_(yc)
                    out.append(dict(clip=c, t=t, reset=int(reset), mode=mode, share=share, ms_motion=(t1 - t0) * 1e3,
                                    ms_flow=(t2 - t1) * 1e3, ms_step=(t3 - t2) * 1e3, ms=(t3 - t0) * 1e3,
                                    peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None,
                                    compiles=graphs() - g0_, executed_g=ex, events=ev,
                                    event_g=None if ev is None else ev / 1e9, layer_spikes=spk,
                                    spikes=None if spk is None else int(sum(spk)), price_g=price, sha256=frame_sha(yc)))
                    prev = x
        CX.on = False
        return out

    def summarise(rows):
        rec = [r for r in rows if not r['reset']]
        light = lambda r: {k: v for k, v in r.items() if k not in ('sha256', 'layer_spikes')}
        out = dict(all_frames=stats([r['ms'] for r in rows]), recurrent=stats([r['ms'] for r in rec]),
                   reset=stats([r['ms'] for r in rows if r['reset']]),
                   components_recurrent=dict(motion=stats([r['ms_motion'] for r in rec]),
                                             flow=stats([r['ms_flow'] for r in rec]),
                                             step_out=stats([r['ms_step'] for r in rec])),
                   worst_frame=light(max(rows, key=lambda r: r['ms'])),
                   slowest10=[light(r) for r in sorted(rows, key=lambda r: -r['ms'])[:10]],
                   modes={m_: sum(1 for r in rows if r['mode'] == m_) for m_ in {r['mode'] for r in rows}},
                   active_share_recurrent=stats([r['share'] for r in rec if r['share'] is not None]),
                   peak_mb_max=max([r['peak_mb'] for r in rows if r['peak_mb'] is not None] or [0.0]),
                   compiles_during_timing=sum(r['compiles'] for r in rows))
        per = {}
        for c in sorted({r['clip'] for r in rows}):
            rc = [r for r in rows if r['clip'] == c]
            pg = [r['price_g'] for r in rc]
            per[str(c)] = dict(executed_mean_g=float(np.mean([r['executed_g'] for r in rc])),
                               executed_max_g=max(r['executed_g'] for r in rc),
                               price_mean_g=None if None in pg else float(np.mean(pg)),
                               price_max_g=None if None in pg else max(pg), worst_ms=max(r['ms'] for r in rc),
                               mean_ms=float(np.mean([r['ms'] for r in rc])))
        out['per_clip'] = per
        out['executed_frame_max_g'] = max(r['executed_g'] for r in rows)
        pg = [r['price_g'] for r in rows]
        out['price_frame_max_g'] = None if None in pg else max(pg)
        return out

    def time_row(row, store=None):
        """Warm (every shape: reset, both state-buffer directions, CUDA-graph recording), then one timed pass."""
        cfg = ROWS[row]
        torch._dynamo.reset(); DYN.clear()
        with row_ctx(row):
            run_row(row, make_runner(row, False), [clips[0]], 3)   # eager: quantiser ready flags
            runner = make_runner(row, bool(a.compile))
            run_row(row, runner, [clips[0]], max(a.warmup, 4))
            if cfg['kind'] == 'buf' and cfg['graphs']:
                run_row(row, runner, [clips[0]], max(a.warmup, 4))   # cudagraph trees record after warm runs
            rows = run_row(row, runner, clips, a.frames, store)
            del runner
        return rows

    def replay_row(row):
        """Untimed counting replay of the same forward over the same frames (per-frame sends -> event G)."""
        torch._dynamo.reset()
        with row_ctx(row, count=True):
            rp = make_runner(row, bool(a.compile))
            run_row(row, rp, [clips[0]], max(a.warmup, 4), counting=True)
            if ROWS[row]['kind'] == 'buf' and ROWS[row]['graphs']:
                run_row(row, rp, [clips[0]], max(a.warmup, 4), counting=True)
            rr = run_row(row, rp, clips, a.frames, counting=True)
            del rp
        return rr

    rows_req = [r_ for r_ in a.rows.split(',') if r_]
    for r_ in rows_req:
        assert r_ in ROWS, f'unknown row {r_}: {sorted(ROWS)}'

    # ---- fresh-process worker: the timed pass + counting replay of the requested rows, nothing else
    if worker:
        res['rows'] = {}
        for row in rows_req:
            tr = time_row(row)
            rp = replay_row(row) if ROWS[row]['kind'] != 'dense' else None
            res['rows'][row] = dict(timed=tr, replay=rp, summary=summarise(tr))
            save()
        return

    res['rows'] = {}
    res['row_info'] = {r_: ROWS[r_]['opt'] for r_ in rows_req}
    stores = {}
    for row in rows_req:
        cfg = ROWS[row]
        t_row = time.time()
        st_ = None
        if a.deploy_check and cfg['kind'] != 'dense':
            st_ = {c: torch.zeros(min(a.frames, LR[c].shape[0]), 3, 4 * H, 4 * W, dtype=torch.uint8) for c in clips}
        try:
            rows = time_row(row, st_)
        except Exception as e_:
            import traceback
            res['rows'][row] = dict(error=repr(e_)[:600], trace=traceback.format_exc()[-2000:])
            print(f'row {row} FAILED: {e_!r}', flush=True)
            save(); CX.on = False
            continue
        s = summarise(rows)
        s['per_frame'] = rows
        s['opt'] = cfg['opt']
        s['minutes'] = (time.time() - t_row) / 60
        if st_ is not None:
            stores[row] = st_
        res['rows'][row] = s
        q = s['all_frames']
        print(f"row {row:13s} mean {q['mean']:.2f} p99 {q['p99']:.2f} worst {q['worst']:.2f} ms | recurrent mean "
              f"{s['recurrent']['mean']:.2f} reset worst {s['reset']['worst']:.2f} | flow "
              f"{s['components_recurrent']['flow']['mean']:.2f} step {s['components_recurrent']['step_out']['mean']:.2f}"
              f" | executed {s['executed_frame_max_g']:.2f} | peak {s['peak_mb_max']:.0f} MB | compiles while timing "
              f"{s['compiles_during_timing']} | worst frame clip {s['worst_frame']['clip']} t {s['worst_frame']['t']}",
              flush=True)
        save()
        if cuda:
            torch.cuda.empty_cache()

    # ---- counting replay of every spiking row: per-frame sends -> event G; u8 (and, where the timed pass counted,
    # spike counts) must equal the timed pass frame for frame
    for row in rows_req:
        r = res['rows'].get(row)
        if r is None or 'error' in r or ROWS[row]['kind'] == 'dense':
            continue
        try:
            rr = replay_row(row)
            u8_same = frames_identical(r['per_frame'], rr)
            cnt_same = frames_identical(r['per_frame'], rr, COUNT_KEYS)   # None: the timed pass does not count
            for x_, y_ in zip(rr, r['per_frame']):
                y_['price_g'], y_['event_g'] = x_['price_g'], x_['event_g']
                y_['replay_layer_spikes'], y_['replay_events'] = x_['layer_spikes'], x_['events']
            r2 = summarise(r['per_frame'])
            r['per_clip'], r['price_frame_max_g'] = r2['per_clip'], r2['price_frame_max_g']
            r['replay'] = dict(u8_identical=bool(u8_same), spike_counts_identical=cnt_same, frames=len(rr),
                               identical=bool(u8_same) and cnt_same is not False, per_frame=[
                                   dict(sha256=x_['sha256'], layer_spikes=x_['layer_spikes'], events=x_['events'])
                                   for x_ in rr],
                               note='untimed replay of the same compiled forward with send counting on; prices the '
                                    'frames; spike counts compared where the timed pass also counted')
            print(f"replay {row}: u8 identical {u8_same}, spike counts identical {cnt_same}, event G clip means "
                  f"{[round(v['price_mean_g'], 2) for v in r['per_clip'].values()]}", flush=True)
        except Exception as e_:
            r['replay'] = dict(error=repr(e_)[:600], identical=False, u8_identical=False)
        save()
    res['flow'] = dict(compiled=FLOW['compiled'], error=FLOW['error'])

    # ---- second timed pass (+ counting replay) of the verdict row in a FRESH process on the same GPU, with its own
    # empty compile caches: every u8 frame and every replay spike count must equal this process's
    vr = a.verdict_row
    if a.fresh and vr in res['rows'] and 'error' not in res['rows'][vr]:
        import subprocess, tempfile, gc
        torch._dynamo.reset()   # drop this process's compiled graphs / CUDA-graph pools before the worker shares the GPU
        try:
            from torch._inductor.cudagraph_trees import reset_cudagraph_trees
            reset_cudagraph_trees()
        except Exception:
            pass
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        fdir = tempfile.mkdtemp(prefix='fresh_', dir=od)
        wout = os.path.join(fdir, 'worker.json')
        args_ = []
        skip = {'rows', 'worker_out', 'worker_triton', 'fresh', 'record', 'deploy_check', 'parity_frames', 'probe',
                'verdict_row', 'parity_taus', 'parity_clips', 'name'}
        for k_, v_ in vars(a).items():
            if k_ not in skip:
                args_ += [f'--{k_}', str(v_)]
        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=os.path.join(fdir, 'inductor'),
                   TRITON_CACHE_DIR=os.path.join(fdir, 'triton'))
        cmd = [sys.executable, os.path.abspath(__file__), '--name', os.path.join(a.name, 'fresh'), '--rows', vr,
               '--worker_out', wout, '--worker_triton', str(int(use_triton)), '--parity_frames', '0', '--probe', '0',
               '--deploy_check', '0', '--fresh', '0'] + args_
        t_f = time.time()
        pr_ = subprocess.run(cmd, capture_output=True, text=True, env=env)
        fr = dict(returncode=pr_.returncode, minutes=(time.time() - t_f) / 60, log_tail=(pr_.stdout[-1500:] +
                                                                                        pr_.stderr[-1500:]))
        if pr_.returncode == 0 and os.path.exists(wout):
            W_ = json.load(open(wout))['rows'][vr]
            mine = res['rows'][vr]
            fr.update(u8_identical=bool(frames_identical(mine['per_frame'], W_['timed'])),
                      replay_u8_identical=bool(frames_identical(mine['replay']['per_frame'], W_['replay'])),
                      replay_spike_counts_identical=frames_identical(mine['replay']['per_frame'], W_['replay'],
                                                                     COUNT_KEYS),
                      timed_spike_counts_identical=frames_identical(mine['per_frame'], W_['timed'], COUNT_KEYS),
                      time_ms=dict(mean=W_['summary']['all_frames']['mean'], p99=W_['summary']['all_frames']['p99'],
                                   worst=W_['summary']['all_frames']['worst']))
            fr['identical'] = bool(fr['u8_identical'] and fr['replay_u8_identical'] and
                                   fr['replay_spike_counts_identical'] is True and
                                   fr['timed_spike_counts_identical'] is not False)
            fr.pop('log_tail')
        else:
            fr['identical'] = False
        res['rows'][vr]['fresh_process'] = fr
        import shutil
        shutil.rmtree(os.path.join(fdir, 'inductor'), ignore_errors=True)
        shutil.rmtree(os.path.join(fdir, 'triton'), ignore_errors=True)
        print('fresh process', vr, json.dumps({k: v for k, v in fr.items() if k != 'log_tail'}), flush=True)
        save()

    base = res['rows'].get('full')
    for row, r in res['rows'].items():
        if base is not None and 'error' not in r and 'error' not in base and row != 'full':
            r['outputs_identical_to_full_row'] = bool(frames_identical(r['per_frame'], base['per_frame']))

    def all_verdicts(dcheck):
        by_cfg = res.get('parity', {}).get('summary', {}).get('by_config', {})
        base_req = ('E_model_full', 'E_cached_full_h', 'E_int_full', 'E_int_tiles')
        out = {}
        for row, r in res['rows'].items():
            cfg = ROWS[row]
            if 'error' in r or cfg['kind'] == 'dense':
                continue
            need = base_req + {'lean': (), 'buf': ('E_buf_full',)}[cfg['kind']] + \
                (('E_fused_full',) if cfg.get('impl') == 'op' else ())
            protocol = bool(cuda and a.half and a.compile and learned and not a.cfg and not crop and
                            a.frames >= 100 and len(clips) >= 4)
            vs = None
            if dcheck is not None:
                vs = {c: dict(u8_max_diff=d['rows'][row]['u8_max_diff'], share_differ=d['rows'][row]['u8_share_differ'],
                              psnr_delta=d['rows'][row].get('psnr_hr_delta_db')) for c, d in dcheck.items()
                      if row in d['rows']}
            fp = r.get('fresh_process')
            v = verdict(row, r['all_frames']['worst'], r['all_frames']['mean'],
                        {k: x_['price_mean_g'] for k, x_ in r['per_clip'].items()}, r['price_frame_max_g'],
                        eager_parity=bool(by_cfg) and all(by_cfg.get(k) for k in need),
                        replay=r.get('replay', {}).get('identical', False),
                        fresh=None if fp is None else bool(fp.get('identical')), vs_fp32=vs, protocol=protocol,
                        recompiles=r['compiles_during_timing'])
            v['eager_parity_configs'] = list(need)
            v['executed_gpu_g'] = dict(note='GPU-executed MACs, reported alongside (the bars count event MACs)',
                                       mean_per_clip={k: x_['executed_mean_g'] for k, x_ in r['per_clip'].items()},
                                       frame_max=r['executed_frame_max_g'])
            if fp is not None and 'time_ms' in fp:
                v['fresh_process_time_ms'] = fp['time_ms']
            out[row] = v
        return out

    res['verdicts'] = all_verdicts(None)   # provisional (no fp32 comparison yet): saved before the deploy check
    res['verdict_row'] = vr
    if 'dense' in res['rows'] and 'error' not in res['rows']['dense']:
        d = res['rows']['dense']
        res['dense_ref'] = dict(mean_ms=d['all_frames']['mean'], worst_ms=d['all_frames']['worst'], s5b=REF_S5B,
                                slow_harness_flag=bool(d['recurrent']['mean'] > 1.25 * REF_S5B['steady_mean_ms'])
                                if cuda else None)
    save()

    # ---- timed rows vs fp32 model.forward_spiking (fp32 live flow), one clip at a time on the GPU, compared one
    # frame at a time on the CPU; HR PSNR of each row from its own timed uint8 frames
    if a.deploy_check and stores:
        dc = {}
        try:
            for c in clips:
                n = min(a.frames, LR[c].shape[0])
                hp = os.path.join(a.data, f'{c:03d}', 'hr.npy')
                hr = np.load(hp, mmap_mode='r') if (os.path.exists(hp) and not crop) else None
                if cuda:
                    torch.cuda.empty_cache()
                ref_kind = 'model.forward_spiking'
                try:
                    with torch.no_grad():
                        rec = capture_ref(model, to_dev(LR[c][:n]), V[c][:n], FL32[c][:n], a.tau, keep_r=False)
                    ref_u8 = [u8(rec['sr'][t])[...].cpu() for t in range(n)]
                    ev_m = rec['ev']
                    del rec
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()   # fallback: the eager lean driver, bit-identical to it (E_model_full)
                    ref_kind = 'eager lean driver (== forward_spiking, parity E_model_full), frame by frame'
                    ref_u8, ev_m, S = [], [], None
                    r_ = Runner(model, a.tau)
                    with torch.no_grad(), patched(model, 'full', 'model', 'lean', None):
                        for t in range(n):
                            sr, S, _ = r_.spk(to_dev(LR[c][t:t + 1]), to_dev(LR[c][t - 1:t]) if t else None,
                                              V[c][t:t + 1] if t else None, FL32[c][t:t + 1] if t else None, S, 'full')
                            ref_u8.append(u8(sr)[0].cpu())
                            if t:
                                ev_m.append(float(S['ev']))
                    CX.on = False
                acc = {row: dict(u8_max_diff=0, u8_values_differ=0, identical=0, psnr_hr=[]) for row in stores}
                ps_m = []
                for t in range(n):
                    ru = ref_u8[t]
                    g_ = torch.from_numpy(np.ascontiguousarray(hr[t])).permute(2, 0, 1).double() if hr is not None \
                        else None
                    if g_ is not None:
                        ps_m.append(float(10 * torch.log10(255.0 ** 2 / (ru.double() - g_).pow(2).mean())))
                    for row, st_ in stores.items():
                        du = (ru.int() - st_[c][t].int()).abs()
                        A_ = acc[row]
                        A_['u8_max_diff'] = max(A_['u8_max_diff'], int(du.max()))
                        nd = int((du > 0).sum())
                        A_['u8_values_differ'] += nd
                        A_['identical'] += int(nd == 0)
                        if g_ is not None:
                            A_['psnr_hr'].append(float(10 * torch.log10(255.0 ** 2 / (st_[c][t].double() - g_)
                                                                        .pow(2).mean())))
                row_out = {}
                for row, A_ in acc.items():
                    row_out[row] = dict(u8_max_diff=A_['u8_max_diff'],
                                        u8_share_differ=A_['u8_values_differ'] / (n * 3 * 16 * H * W),
                                        frames_identical=A_['identical'])
                    if A_['psnr_hr']:
                        row_out[row].update(psnr_hr_timed=float(np.mean(A_['psnr_hr'])),
                                            psnr_hr_delta_db=float(np.mean(A_['psnr_hr']) - np.mean(ps_m)))
                dc[str(c)] = dict(frames=n, reference=ref_kind,
                                  model_fp32_psnr_hr=float(np.mean(ps_m)) if ps_m else None,
                                  model_fp32_event_price_mean_g=(g_reset + sum(g_flow + e_ / 1e9 for e_ in ev_m)) / n,
                                  rows=row_out)
                print(f'  vs fp32 {c}: ' + json.dumps(dc[str(c)]), flush=True)
                res['deploy_check'] = dc
                save()
        except Exception as e_:
            import traceback
            res['deploy_check_error'] = dict(error=repr(e_)[:600], trace=traceback.format_exc()[-2000:])
            print('deploy check failed', repr(e_), flush=True)
        if len(dc) == len(clips):
            res['verdicts'] = all_verdicts(dc)
    for row, v in res['verdicts'].items():
        print(f'VERDICT {row}', json.dumps(v), flush=True)
    ok_rows = [k for k, v in res['verdicts'].items() if v['qualifies']]
    res['summary'] = dict(verdict_row=vr, verdict_row_qualifies=bool(res['verdicts'].get(vr, {}).get('qualifies')),
                          qualifying_rows=ok_rows,
                          table={k: dict(mean=r['all_frames']['mean'], p99=r['all_frames']['p99'],
                                         worst=r['all_frames']['worst'], reset_worst=r['reset']['worst'],
                                         step_mean=r['components_recurrent']['step_out']['mean'])
                                 for k, r in res['rows'].items() if 'error' not in r})
    save()
    print('SUMMARY', json.dumps(res['summary']), flush=True)

    # ---- record mode: the frozen environment and the per-frame hashes of the judged row
    if a.record and vr in res['rows'] and 'error' not in res['rows'][vr]:
        r = res['rows'][vr]
        rec = dict(env=res['env'], args=vars(a), verdict_row=vr, verdict=res['verdicts'].get(vr),
                   theta=res['model']['theta'], clips=clips, frames=a.frames,
                   hr_psnr_timed={c: d['rows'][vr].get('psnr_hr_timed') for c, d in res.get('deploy_check', {}).items()
                                  if vr in d['rows']},
                   per_frame=[dict(clip=x_['clip'], t=x_['t'], reset=x_['reset'], sha256=x_['sha256'], ms=x_['ms'],
                                   events=x_.get('replay_events'), layer_spikes=x_.get('replay_layer_spikes'),
                                   event_g=x_['event_g']) for x_ in r['per_frame']])
        json.dump(rec, open(os.path.join(od, 'record.json'), 'w'), indent=1, default=float)
        print('record written', os.path.join(od, 'record.json'), flush=True)

if __name__ == '__main__':
    main()
