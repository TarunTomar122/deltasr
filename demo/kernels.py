"""Metal kernels for tile-sparse DeltaSR inference (torch.mps.compile_shader: they run on MPS tensors with no copies).

Layouts
  neuron state  half, channels last [H][W][CP] (CP = channels padded to 8): integer codes, exact in fp16
  activations   float, NCHW [C][H][W] (shared with the torch glue ops)
  weights       half [k*k][CINP][COUTP]: the int8 weight values (exact in fp16); scale = neuron step x weight scale
A work item is one 4x4 pixel block at the layer's resolution; an active low-res tile covers SCALE x SCALE of them.
Convolutions multiply integer codes by integer weights with fp32 accumulation (simdgroup 8x8 matrices)."""
import torch

HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

CONV = r"""
// Sparse convolution, WI work items (4x4 output pixels each) per threadgroup, SGM x SGN simdgroups, each holding
// MB x NB 8x8 fp32 accumulators. Epilogue: scale, bias, residual, leaky ReLU, pixel shuffle; then optionally writes
// the float output (OUTF) and updates up to two consumer neuron states at the same pixels (NXT).
inline int2 origin_NAME(int work, device const int* tiles) {
    const int tile = tiles[work / (SCALE * SCALE)], sub = work % (SCALE * SCALE);
    return int2((tile % TW) * 4 * SCALE + (sub % SCALE) * 4, (tile / TW) * 4 * SCALE + (sub / SCALE) * 4);
}
inline bool neuron_NAME(float v, device half* st, device const float* th, device const float* pr, int at, int ch) {
    const float s_eff = pr[1], s = pr[2];
    const float q = clamp(rint(precise::divide(v, s_eff)), -511.0f, 511.0f) * s_eff;
    const float code = rint(precise::divide(q, s));
    const float r = float(st[at]);
    if (fabs(code - r) >= th[ch]) { st[at] = half(code); return true; }
    return false;
}
kernel void conv_NAME(device const half* state [[buffer(0)]],
                      device const half* wt [[buffer(1)]],
                      device const float* scale [[buffer(2)]],
                      device const float* bias [[buffer(3)]],
                      device const float* res [[buffer(4)]],
                      device float* out [[buffer(5)]],
                      device const int* tiles [[buffer(6)]],
                      device half* sa [[buffer(7)]], device const float* ta [[buffer(8)]],
                      device const float* pa [[buffer(9)]], device atomic_uint* ca [[buffer(10)]],
                      device half* sb [[buffer(11)]], device const float* tb [[buffer(12)]],
                      device const float* pb [[buffer(13)]], device atomic_uint* cb [[buffer(14)]],
                      constant uint& nwork [[buffer(15)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]])
{
    constexpr int NT = 32 * SGM * SGN;
    constexpr int ROWS = (KS == 3) ? 6 : 4;
    constexpr int PER = ROWS * 4 * CHUNK;
    constexpr int STAGE = KS * PER;
    constexpr int PAD = (KS == 3) ? 1 : 0;
    threadgroup float smem[SMEM];
    threadgroup half* sbuf = (threadgroup half*)smem;
    const int sgm = sg / SGN, sgn = sg % SGN;
    const int work0 = tg * WI;

    simdgroup_float8x8 acc[MB][NB];
    for (int i = 0; i < MB; i++)
        for (int j = 0; j < NB; j++) acc[i][j] = simdgroup_float8x8(0.0f);

    for (int k0 = 0; k0 < CINP; k0 += CHUNK) {
        for (int idx = tid; idx < WI * STAGE / 4; idx += NT) {   // 4 channels per load
            const int e = idx * 4;
            const int w = e / STAGE, rem = e % STAGE;
            const int dx = rem / PER, r2 = rem % PER;
            const int p = r2 / CHUNK, ci = r2 % CHUNK;
            half4 v = half4(0.0h);
            if (work0 + w < int(nwork)) {
                const int2 o = origin_NAME(work0 + w, tiles);
                const int y = o.y - PAD + p / 4, x = o.x - PAD + (p % 4) + dx;
                if (y >= 0 && y < H && x >= 0 && x < W)
                    v = *((device const half4*)(state + (y * W + x) * CINP + k0 + ci));
            }
            *((threadgroup half4*)(sbuf + e)) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int dy = 0; dy < KS; dy++) {
            for (int dx = 0; dx < KS; dx++) {
                const int tap = dy * KS + dx;
                for (int kb = 0; kb < CHUNK; kb += 8) {
                    simdgroup_half8x8 a[MB];
                    for (int i = 0; i < MB; i++) {
                        const int m = sgm * MB + i;
                        simdgroup_load(a[i], &sbuf[(m / 2) * STAGE + dx * PER + (dy * 4 + (m % 2) * 8) * CHUNK + kb], CHUNK);
                    }
                    for (int j = 0; j < NB; j++) {
                        const int n0 = (sgn * NB + j) * 8;
                        if (n0 < COUTP) {
                            simdgroup_half8x8 b;
                            simdgroup_load(b, wt + (tap * CINP + k0 + kb) * COUTP + n0, COUTP);
                            for (int i = 0; i < MB; i++) simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < MB; i++)
        for (int j = 0; j < NB; j++) {
            const int n0 = (sgn * NB + j) * 8;
            if (n0 < COUTP) simdgroup_store(acc[i][j], &smem[((sgm * MB + i) * 8) * COUTP + n0], COUTP);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int HO = H * SHUF, WO = W * SHUF;
    uint na = 0, nb = 0;
    for (int idx = tid; idx < WI * 16 * COUT; idx += NT) {
        const int co = idx % COUT, pw = idx / COUT;
        const int w = pw / 16, p = pw % 16;
        if (work0 + w >= int(nwork)) continue;
        const int2 o = origin_NAME(work0 + w, tiles);
        const int y = o.y + p / 4, x = o.x + p % 4;
        float v = smem[pw * COUTP + co] * scale[co] + bias[co];
        int oc = co, oy = y, ox = x;
        if (SHUF > 1) {
            oc = co / (SHUF * SHUF);
            oy = y * SHUF + (co / SHUF) % SHUF;
            ox = x * SHUF + co % SHUF;
        }
        const int fo = (oc * HO + oy) * WO + ox;
        if (RES) v += res[fo];
        if (ACT) v = v >= 0.0f ? v : 0.1f * v;
        if (OUTF) out[fo] = v;
        if (NXT >= 1) na += neuron_NAME(v, sa, ta, pa, (oy * WO + ox) * CPA + DCA + oc, DCA + oc) ? 1 : 0;
        if (NXT >= 2) nb += neuron_NAME(v, sb, tb, pb, (oy * WO + ox) * CPB + DCB + oc, DCB + oc) ? 1 : 0;
    }
    if (NXT >= 1) { na = simd_sum(na); if (lane == 0 && na) atomic_fetch_add_explicit(ca, na, memory_order_relaxed); }
    if (NXT >= 2) { nb = simd_sum(nb); if (lane == 0 && nb) atomic_fetch_add_explicit(cb, nb, memory_order_relaxed); }
}
"""

NEURON = r"""
// Charge neuron update on the active pixels: src (float NCHW, channels [SC0, SC0 + NC)) -> state channels [DC0, DC0 + NC).
// params: [s_pre (0 = no pre-quantiser), s_eff, s]; theta: per destination channel threshold (clamped to 1..32)
kernel void neuron_NAME(device const float* src [[buffer(0)]],
                        device half* state [[buffer(1)]],
                        device const float* theta [[buffer(2)]],
                        device const int* tiles [[buffer(3)]],
                        device atomic_uint* sends [[buffer(4)]],
                        device const float* params [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]])
{
    constexpr int SUBS = SCALE * SCALE;
    const int c = gid.y;
    const int work = gid.x / 16, p = gid.x % 16;
    const int tile = tiles[work / SUBS];
    const int sub = work % SUBS;
    const int ty = tile / TW, tx = tile % TW;
    const int y = ty * 4 * SCALE + (sub / SCALE) * 4 + p / 4;
    const int x = tx * 4 * SCALE + (sub % SCALE) * 4 + p % 4;
    uint sent = 0;
    if (c < NC && y < H && x < W) {
        float v = src[(SC0 + c) * H * W + y * W + x];
        const float s_pre = params[0], s_eff = params[1], s = params[2];
        if (s_pre > 0.0f) v = clamp(rint(precise::divide(v, s_pre)), -511.0f, 511.0f) * s_pre;
        const float q = clamp(rint(precise::divide(v, s_eff)), -511.0f, 511.0f) * s_eff;
        const float code = rint(precise::divide(q, s));
        const int at = (y * W + x) * CP + DC0 + c;
        const float r = float(state[at]);
        if (fabs(code - r) >= theta[DC0 + c]) { state[at] = half(code); sent = 1; }
    }
    const uint total = simd_sum(sent);
    if (lane == 0 && total) atomic_fetch_add_explicit(sends, total, memory_order_relaxed);
}
"""

SLIDE = r"""
// Slide a channels-last half state by whole-pixel block motion, only on moved blocks (two passes through tmp).
// blocks: [n][3] = (block index, dy, dx) at low res; the state is at SCALE x low res; block size 8 low-res pixels.
kernel void slide_gather_NAME(device const half* state [[buffer(0)]], device half* tmp [[buffer(1)]],
                              device const int* blocks [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    constexpr int B = 8 * SCALE;
    const int b = gid.y, e = gid.x;                     // e over B*B*CP
    const int c = e % CP, p = e / CP;
    const int bi = blocks[3 * b], dy = blocks[3 * b + 1] * SCALE, dx = blocks[3 * b + 2] * SCALE;
    const int by = bi / BW, bx = bi % BW;
    const int y = by * B + p / B, x = bx * B + p % B;
    if (y >= H || x >= W) return;
    const int sy = clamp(y + dy, 0, H - 1), sx = clamp(x + dx, 0, W - 1);
    tmp[(b * B * B + p) * CP + c] = state[(sy * W + sx) * CP + c];
}
kernel void slide_scatter_NAME(device half* state [[buffer(0)]], device const half* tmp [[buffer(1)]],
                               device const int* blocks [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    constexpr int B = 8 * SCALE;
    const int b = gid.y, e = gid.x;
    const int c = e % CP, p = e / CP;
    const int bi = blocks[3 * b];
    const int by = bi / BW, bx = bi % BW;
    const int y = by * B + p / B, x = bx * B + p % B;
    if (y >= H || x >= W) return;
    state[(y * W + x) * CP + c] = tmp[(b * B * B + p) * CP + c];
}
"""


_PENDING = {}    # tag -> (source, function names), compiled together by build()
_FUNCS = {}      # function name -> compiled kernel


def _register(tag, defines, body, funcs):
    if tag in _PENDING or funcs[0] in _FUNCS:
        return
    undef = "".join(f"#undef {k}\n" for k in defines)
    _PENDING[tag] = (_defines(**defines) + body + undef, funcs)


def build():
    """Compile every registered kernel in one Metal library (one compiler run instead of one per layer shape)."""
    if not _PENDING:
        return
    lib = torch.mps.compile_shader(HEADER + "\n".join(src for src, _ in _PENDING.values()))
    for _, funcs in _PENDING.values():
        for fn in funcs:
            _FUNCS[fn] = getattr(lib, fn)
    _PENDING.clear()


def kernel(fn):
    if fn not in _FUNCS:
        build()
    return _FUNCS[fn]


WARP = r"""
// Bilinear reads at the active low-res pixels (lv.flow.flow_warp: border padding, align_corners=True), NCHW float.
// MODE 0: out[c] = src[c] at p + flow                           (g0; bank reads with VMASK)
// MODE 1: out[c] = conf[g] * src[c] at p + flow + off[g]       (group_warp, 4 groups)
// MODE 2: pixel_unshuffle(flow_warp(src 4x, 4 * nearest(flow)), 4)  (g_o; src is the 4x output, 3 channels)
inline float bilin(device const float* plane, float ix, float iy, int h, int w) {
    ix = clamp(ix, 0.0f, float(w - 1)); iy = clamp(iy, 0.0f, float(h - 1));
    const int x0 = int(floor(ix)), y0 = int(floor(iy));
    const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    const float ax = ix - float(x0), ay = iy - float(y0);
    const float top = plane[y0 * w + x0] * (1.0f - ax) + plane[y0 * w + x1] * ax;
    const float bot = plane[y1 * w + x0] * (1.0f - ax) + plane[y1 * w + x1] * ax;
    return top * (1.0f - ay) + bot * ay;
}
kernel void warp_NAME(device const float* src [[buffer(0)]], device const float* flow [[buffer(1)]],
                      device const float* aux [[buffer(2)]], device float* out [[buffer(3)]],
                      device const int* tiles [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    const int c = gid.y;
    const int p = gid.x % 16;
    const int tile = tiles[gid.x / 16];
    const int y = (tile / TW) * 4 + p / 4, x = (tile % TW) * 4 + p % 4;
    if (c >= NC) return;
    const int hw = H * W, at = y * W + x;
    const float fx = flow[at], fy = flow[hw + at];
    float v;
    if (MODE == 0) {
        v = bilin(src + c * hw, float(x) + fx, float(y) + fy, H, W);
        if (VMASK) v *= aux[at];
    } else if (MODE == 1) {
        const int g = c / (NC / 4);
        const float ox = aux[(2 * g) * hw + at], oy = aux[(2 * g + 1) * hw + at];
        const float cf = aux[(8 + g) * hw + at];
        v = cf * bilin(src + c * hw, float(x) + fx + ox, float(y) + fy + oy, H, W);
    } else {
        const int ch = c / 16, i = (c / 4) % 4, j = c % 4;
        const int X = 4 * x + j, Y = 4 * y + i;
        v = bilin(src + ch * 16 * hw, float(X) + 4.0f * fx, float(Y) + 4.0f * fy, 4 * H, 4 * W);
    }
    out[(OC0 + c) * hw + at] = v;
}
"""


class Warp:
    """Sparse bilinear reads at the active low-res pixels; see WARP."""

    def __init__(self, mode, nc, oc0=0, vmask=False, h=180, w=320, tw=80):
        name = "_".join(map(str, (mode, nc, oc0, int(vmask), h, w, tw)))
        self.fn = f"warp_{name}"
        _register(self.fn, dict(MODE=mode, NC=nc, OC0=oc0, VMASK=int(vmask), H=h, W=w, TW=tw),
                  WARP.replace("NAME", name).replace("inline float bilin", f"inline float bilin_{name}")
                  .replace("bilin(", f"bilin_{name}("), [self.fn])
        self.nc = nc
        self._kernel = None

    def __call__(self, src, flow, aux, out, tiles, n_tiles):
        if n_tiles == 0:
            return
        if self._kernel is None:
            self._kernel = kernel(self.fn)
        self._kernel(src, flow, aux, out, tiles, threads=(n_tiles * 16, self.nc), group_size=(64, 1))


MOTION = r"""
// Whole-pixel block motion (lv.motion.block_motion): for each 8x8 block of the current luma, the shift (dy, dx) within
// +-8 whose replicate-padded previous-frame block has the smallest mean |difference| plus 1e-7 (|dy| + |dx|); ties go to
// the earliest shift in the search order (rank). One threadgroup per block, one thread per candidate shift.
inline float luma_m(device const float* x, int y, int xx) {
    const int hw = MH * MW, at = y * MW + xx;
    return 0.299f * x[at] + 0.587f * x[hw + at] + 0.114f * x[2 * hw + at];
}
kernel void motion(device const float* cur [[buffer(0)]], device const float* prev [[buffer(1)]],
                   device const int* rank [[buffer(2)]], device int* vec [[buffer(3)]],
                   uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    constexpr int R = 8, K = 2 * R + 1, BWM = (MW + 7) / 8, BHM = (MH + 7) / 8;
    threadgroup float a[64];
    threadgroup float b[24 * 24];
    threadgroup float sad[K * K];
    const int by = tg / BWM, bx = tg % BWM;
    const int y0 = by * 8, x0 = bx * 8;
    for (int i = tid; i < 64; i += 320) {
        const int y = min(y0 + i / 8, MH - 1), x = min(x0 + i % 8, MW - 1);
        a[i] = luma_m(cur, y, x);
    }
    for (int i = tid; i < 576; i += 320) {
        const int y = clamp(y0 - R + i / 24, 0, MH - 1), x = clamp(x0 - R + i % 24, 0, MW - 1);
        b[i] = luma_m(prev, y, x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int rows = min(8, MH - y0), cols = min(8, MW - x0);
    if (tid < K * K) {
        const int dy = int(tid) / K - R, dx = int(tid) % K - R;
        float s = 0.0f;
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                s += fabs(a[i * 8 + j] - b[(i + R + dy) * 24 + (j + R + dx)]);
        sad[tid] = s / float(rows * cols) + 1e-7f * float(abs(dy) + abs(dx));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float best = INFINITY; int bi = 0, br = 1 << 30;
        for (int c = 0; c < K * K; c++) {
            const float v = sad[c];
            if (v < best || (v == best && rank[c] < br)) { best = v; bi = c; br = rank[c]; }
        }
        vec[tg] = bi / K - R;
        vec[BHM * BWM + tg] = bi % K - R;
    }
}
"""


class Motion:
    """GPU block motion for 320x180 frames: returns int32 [1, 2, 23, 40] (dy, dx) like lv.motion.block_motion."""

    def __init__(self, h=180, w=320, device="mps"):
        from lv.motion import _shifts
        self.h, self.w = h, w
        self.bh, self.bw = -(-h // 8), -(-w // 8)
        order = _shifts(8)
        rank = torch.empty(17 * 17, dtype=torch.int32)
        for r, (dy, dx) in enumerate(order):
            rank[(dy + 8) * 17 + (dx + 8)] = r
        self.rank = rank.to(device)
        _register("motion", dict(MH=h, MW=w), MOTION, ["motion"])
        self.out = torch.zeros(1, 2, self.bh, self.bw, device=device, dtype=torch.int32)
        self.sads = 17 * 17 * h * w

    def __call__(self, cur, prev):
        kernel("motion")(cur, prev, self.rank, self.out, threads=self.bh * self.bw * 320, group_size=320)
        return self.out, self.sads


def pad8(n):
    return (n + 7) // 8 * 8


def _sub(src, **kw):
    for k, v in kw.items():
        src = src.replace(k, str(v))
    return src


def _defines(**kw):
    return "".join(f"#define {k} {int(v)}\n" for k, v in kw.items())


class Conv:
    """One sparse convolution: integer codes from a neuron state x int8 weights, then the epilogue (see CONV).
    nxt: up to two consumers (state [h*shuf][w*shuf][cp] half, theta, params, count, cp, dc0) whose neurons take the
    output at the same pixels."""
    SMEM_FLOATS = 7680

    def __init__(self, conv, h, w, scale, act=False, res=False, shuf=1, outf=True, nxt=(), tw=80, device="mps",
                 cfg=None):
        wq = conv.qweight().detach().float()
        cout, cin, kh, kw = wq.shape
        assert kh == kw and kh in (1, 3)
        ws = conv.weight.detach().abs().flatten(1).amax(1).clamp_min(1e-8) / 127   # as QConv2d.qweight
        wint = torch.round(conv.weight.detach() / ws[:, None, None, None]).clamp(-127, 127)
        assert torch.equal(wint * ws[:, None, None, None], wq), "weights are not int8 x per-channel scale"
        self.cin, self.cout, self.ks = cin, cout, kh
        self.cinp, self.coutp = pad8(cin), pad8(cout)
        packed = torch.zeros(kh * kw, self.cinp, self.coutp)
        packed[:, :cin, :cout] = wint.permute(2, 3, 1, 0).reshape(kh * kw, cin, cout)
        self.wt = packed.to(device, torch.float16).contiguous()
        self.wscale = torch.zeros(self.coutp, device=device)
        self.wscale[:cout] = ws.to(device)
        self.bias = torch.zeros(self.coutp, device=device)
        if conv.bias is not None:
            self.bias[:cout] = conv.bias.detach().to(device)
        self.scale = self.wscale.clone()
        self.h, self.w, self.sc, self.shuf = h, w, scale, shuf
        self.fanout = cout * kh * kw
        rows = 6 if kh == 3 else 4
        # Two work items per threadgroup, 2 x sgn simdgroups, at most 2 x 5 accumulators each (more spills registers).
        wi, sgm = 2, 2
        nb = self.coutp // 8
        sgn = -(-nb // 5)
        chunk = 16 if self.cinp % 16 == 0 else 8   # small chunks: less threadgroup memory, more resident groups
        if cfg:   # tuning override: wi, sgm, sgn, chunk
            wi, sgm, sgn = cfg.get("wi", wi), cfg.get("sgm", sgm), cfg.get("sgn", sgn)
            chunk = cfg.get("chunk", chunk)
        nbps = -(-nb // sgn)
        mb = 2 * wi // sgm
        smem = max(-(-wi * kh * rows * 4 * chunk // 2), wi * 16 * self.coutp)
        self.wi, self.nt = wi, 32 * sgm * sgn
        self.nxt = list(nxt)
        na = len(self.nxt)
        assert na <= 2
        cpa, dca = (self.nxt[0][4], self.nxt[0][5]) if na >= 1 else (8, 0)
        cpb, dcb = (self.nxt[1][4], self.nxt[1][5]) if na >= 2 else (8, 0)
        key = (cin, self.cinp, cout, self.coutp, kh, h, w, scale, chunk, wi, sgm, sgn, mb, nbps, int(act), int(res),
               shuf, int(outf), na, cpa, dca, cpb, dcb, tw)
        name = "_".join(map(str, key))
        self.fn = f"conv_{name}"
        _register(self.fn, dict(CIN=cin, CINP=self.cinp, COUT=cout, COUTP=self.coutp, KS=kh, H=h, W=w, SCALE=scale,
                                CHUNK=chunk, WI=wi, SGM=sgm, SGN=sgn, MB=mb, NB=nbps, ACT=int(act), RES=int(res),
                                SHUF=shuf, OUTF=int(outf), NXT=na, CPA=cpa, DCA=dca, CPB=cpb, DCB=dcb, TW=tw,
                                SMEM=smem),
                  CONV.replace("NAME", name), [self.fn])
        self._kernel = None
        self.dummy = torch.zeros(8, device=device)
        self.dummy_h = torch.zeros(8, device=device, dtype=torch.float16)
        self.dummy_i = torch.zeros(1, device=device, dtype=torch.int32)

    def set_step(self, s):
        """s: the input neuron's step (0-dim tensor); the output scale is s x weight scale."""
        self.scale = (self.wscale * s).contiguous()

    @property
    def kernel(self):
        if self._kernel is None:
            self._kernel = kernel(self.fn)
        return self._kernel

    def __call__(self, state, out, tiles, n_tiles, res=None):
        if n_tiles == 0:
            return
        work = n_tiles * self.sc * self.sc
        groups = -(-work // self.wi)
        targets = []
        for k in range(2):
            if k < len(self.nxt):
                st, th, pr, cnt = self.nxt[k][:4]
                targets += [st, th, pr, cnt]
            else:
                targets += [self.dummy_h, self.dummy, self.dummy, self.dummy_i]
        self.kernel(state, self.wt, self.scale, self.bias, self.dummy if res is None else res,
                    self.dummy if out is None else out, tiles, *targets, work,
                    threads=groups * self.nt, group_size=self.nt)


class Neuron:
    """Charge-neuron update of channels [dc0, dc0 + nc) of a state from channels [sc0, sc0 + nc) of a float source."""
    def __init__(self, nc, cp, sc0, dc0, h, w, scale, tw=80):
        name = "_".join(map(str, (nc, cp, sc0, dc0, h, w, scale, tw)))
        self.fn = f"neuron_{name}"
        _register(self.fn, dict(NC=nc, CP=cp, SC0=sc0, DC0=dc0, H=h, W=w, SCALE=scale, TW=tw),
                  NEURON.replace("NAME", name), [self.fn])
        self._kernel = None
        self.nc, self.sc = nc, scale

    @property
    def kernel(self):
        if self._kernel is None:
            self._kernel = kernel(self.fn)
        return self._kernel

    def __call__(self, src, state, theta, tiles, n_tiles, sends, params):
        if n_tiles == 0:
            return
        px = n_tiles * self.sc * self.sc * 16
        self.kernel(src, state, theta, tiles, sends, params, threads=(px, self.nc), group_size=(64, 1))


class Slide:
    def __init__(self, cp, h, w, scale, bw):
        name = "_".join(map(str, (cp, h, w, scale, bw)))
        _register(f"slide_{name}", dict(CP=cp, H=h, W=w, SCALE=scale, BW=bw), SLIDE.replace("NAME", name),
                  [f"slide_gather_{name}", f"slide_scatter_{name}"])
        self.name = name
        self.per = (8 * scale) ** 2 * cp

    def __call__(self, state, tmp, blocks, n):
        if n == 0:
            return
        if not hasattr(self, "gather"):
            self.gather, self.scatter = kernel(f"slide_gather_{self.name}"), kernel(f"slide_scatter_{self.name}")
        self.gather(state, tmp, blocks, threads=(self.per, n), group_size=(min(256, self.per), 1))
        self.scatter(state, tmp, blocks, threads=(self.per, n), group_size=(min(256, self.per), 1))
