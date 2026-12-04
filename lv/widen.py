"""Function-preserving widening of a trained checkpoint."""
import contextlib
import torch
import torch.nn.functional as F


def widen_tensor(pv, init, zero_new_rows=False):
    pv = pv.detach()
    if tuple(pv.shape) == tuple(init.shape):
        return pv.clone()
    assert pv.dim() == init.dim() and all(a <= b for a, b in zip(pv.shape, init.shape)) and \
        tuple(pv.shape[2:]) == tuple(init.shape[2:]), f'cannot widen {tuple(pv.shape)} -> {tuple(init.shape)}'
    t = init.detach().clone().to(device=pv.device, dtype=pv.dtype)
    o = pv.shape[0]
    if zero_new_rows:
        t[o:] = 0
    if pv.dim() >= 2:
        t[:o, pv.shape[1]:] = 0
        t[:o, :pv.shape[1]] = pv
    else:
        t[:o] = pv
    return t


def widen_moment(pv, shape):
    t = torch.zeros(shape, dtype=pv.dtype, device=pv.device)
    t[tuple(slice(0, n) for n in pv.shape)] = pv
    return t


def widen_state(parent_sd, child_sd, zero_rows=()):
    """-> (widened state dict in the child's key order, list of widened keys)."""
    miss = [k for k in child_sd if k not in parent_sd]
    extra = [k for k in parent_sd if k not in child_sd]
    assert not miss and not extra, f'widen: key sets differ (child-only {miss[:6]}, parent-only {extra[:6]})'
    out, changed = {}, []
    for k, v in child_sd.items():
        out[k] = widen_tensor(parent_sd[k], v, k in zero_rows)
        if tuple(parent_sd[k].shape) != tuple(v.shape):
            changed.append(k)
    return out, changed


def widen_adam(opt_sd, names, shapes):
    """Adam state dict of the parent (one parameter group, parameters in model order = names) -> the child's
    (same names / order, shapes = child shapes)."""
    assert len(opt_sd['param_groups']) == 1, 'widen: one Adam parameter group expected'
    idx = opt_sd['param_groups'][0]['params']
    assert len(idx) == len(names) == len(shapes), 'widen: optimizer does not match the parameter list'
    state = {}
    for i, n, shp in zip(idx, names, shapes):
        if i not in opt_sd['state']:
            continue
        st = {}
        for k, v in opt_sd['state'][i].items():
            if torch.is_tensor(v) and k != 'step' and v.dim() > 0:
                st[k] = widen_moment(v, shp)
            else:
                st[k] = v.clone() if torch.is_tensor(v) else v
        state[i] = st
    return dict(state=state, param_groups=[dict(g) for g in opt_sd['param_groups']])


def widen_checkpoint(ck, parent, child, child_args, zero_rows=(), info=None, post=None):
    """ck: the parent's training checkpoint (model / ema / opt / args ...); parent: a model built from ck['args'] (for
    parameter names); child: the freshly built (seeded) child model whose init supplies the new rows. post: optional
    name-keyed dict -> dict transform applied after widening to the raw and EMA state dicts AND to each Adam moment
    (by parameter name), e.g. the H60 trunk group permutation (rw_model.permute_state_dict, --rw_perm). Returns a new
    checkpoint dict (shallow copy of ck) and the widen record (also stored in ck['anchors']['widen'])."""
    csd = child.state_dict()
    out = dict(ck)
    out['model'], changed = widen_state(ck['model'], csd, zero_rows)
    if 'ema' in ck:
        out['ema'], _ = widen_state(ck['ema'], csd, zero_rows)
    pn = [n for n, _ in parent.named_parameters()]
    cp = list(child.named_parameters())
    assert pn == [n for n, _ in cp], 'widen: parameter names / order differ between parent and child'
    if 'opt' in ck:
        out['opt'] = widen_adam(ck['opt'], pn, [tuple(p.shape) for _, p in cp])
    if post is not None:
        out['model'] = post(out['model'])
        if 'ema' in out:
            out['ema'] = post(out['ema'])
        if 'opt' in out:
            idx = out['opt']['param_groups'][0]['params']
            for mk in ('exp_avg', 'exp_avg_sq'):
                d = {n: out['opt']['state'][i][mk] for i, n in zip(idx, pn) if i in out['opt']['state']}
                d2 = post(d)
                for i, n in zip(idx, pn):
                    if n in d2:
                        out['opt']['state'][i][mk] = d2[n]
    rec = dict(at=int(ck['done']) if 'done' in ck else int(ck['it']), keys=changed, zero_rows=list(zero_rows),
               parent_arch=ck['args'].get('arch'), child_arch=child_args.get('arch'),
               rec_width=child_args.get('rec_width'), rw=({k: child_args.get(k) for k in ('rw_mode', 'rw_cb', 'rw_ce', 'rw_perm')}
                                                          if child_args.get('arch') == 'v4rw' else None),
               **(info or {}))
    out['anchors'] = dict(ck.get('anchors', {}), widen=rec)
    out['args'] = dict(ck['args'], **{k: v for k, v in child_args.items()
                                      if k in ('arch', 'rec_width', 'rw_mode', 'rw_cb', 'rw_ce', 't_k', 't_hold',
                                               'rw_sel', 'rw_impl', 'rw_perm')})
    return out, rec


# ------------------------------------------------------------------------------------------- integer reference
def _int_conv_padded(conv, q, s_used):
    """F.conv2d(q, qweight, bias, stride, padding) with exact integer accumulation (float64 sums of int8 x code)."""
    w = conv.weight
    sw = w.detach().abs().flatten(1).amax(1).clamp_min(1e-8) / 127
    wi = (w.detach() / sw[:, None, None, None]).round().clamp(-127, 127).double()
    codes = (q.detach() / s_used).round().double()
    o = F.conv2d(codes, wi, None, conv.stride, conv.padding)   # float64 conv of integers < 2^53: exact in any order
    return (o * (s_used.double() * sw.double())[None, :, None, None]).float() + conv.bias.detach()[None, :, None, None]


@contextlib.contextmanager
def int_reference(model):
    """Every QIn of the model (charge mode off) computes its conv with integer accumulation. The codes are the ActQ's
    own (forward value s*g + (s - s*g), shape-dependent g honoured via ActQ.g_ch). Eval / no_grad use only."""
    from .model import QIn
    from .quant import AMAX
    from . import charge as ch
    saved = []

    def fwd(self, x):
        assert not ch.CX.on, 'int_reference: dense only'
        q = self.aq(x)
        if not (self.aq.q and self.conv.q):
            return self.conv(q.contiguous())
        s = self.aq.step.detach().abs() + 1e-6
        n = x.numel() / x.shape[0] if self.aq.g_ch is None else \
            float(self.aq.g_ch * (x.numel() // (x.shape[0] * x.shape[1])))
        g = 1.0 / (n * AMAX) ** 0.5
        s_used = s * g + (s - s * g)          # the value ActQ.forward multiplies the codes by
        return _int_conv_padded(self.conv, q, s_used)

    for m in model.modules():
        if isinstance(m, QIn):
            saved.append((m, m.forward))
            m.forward = fwd.__get__(m, type(m))
    try:
        yield model
    finally:
        for m, f in saved:
            m.forward = f
