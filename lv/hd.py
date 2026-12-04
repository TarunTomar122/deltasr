"""History distillation : train the student's full-history minus k-frame
prediction to match the causal teacher's W_hi - W_lo residual where the teacher's longer window helps (0 inference MACs).

Matching rule (exact windows, no burn-in): a training window starts from a fresh state at window frame 0, so at window
frame j the student has seen j + 1 frames. The teacher's W-frame causal output for the same clip frame sees exactly those
frames iff W = j + 1. A teacher window W therefore pairs with the student's window frame j = W - 1 (W = 15 -> the last
frame of a T = 15 window), and the teacher's W_lo window with the student's history cut to k = W_lo frames (fresh state at
frame j - k + 1). The teacher files hold D = round(255 (T_hi - T_lo)) (int8) and M = per 16x16 HR tile
MSE(T_hi, GT) < MSE(T_lo, GT) (bool), written by scripts/prep_hd.py.

loss_hd = sum over points and pixels of  M (1 - rep) |(S_full_j - sg(S_trunc_j)) - D_j|  /  numel(S_full)
i.e. per pixel the same scale as the mean GT term (lambda = 1: a distilled pixel weighs as much as its GT pixel). The
truncated prediction is detached (no_grad): the loss can only move the full-history prediction, never make the short-
history one worse (a short history is exactly the state after a reset)."""
import torch
import torch.nn.functional as F

TILE = 16


def parse_his(s):
    return tuple(int(z) for z in str(s).split(',') if z)


def points(his, T, lo):
    """Window frame index j = W - 1 for each teacher window W (exact match); checks the window holds them."""
    js = tuple(w - 1 for w in his)
    assert all(lo <= j < T for j in js), f'hd points {js} need {lo} <= j < T={T} (teacher windows {his}, k={lo})'
    assert len(set(js)) == len(js)
    return js


@torch.no_grad()
def trunc_last(model, lr, fl, k, js):
    """The model's output for each window frame j in js with its history cut to k frames (fresh state at frame j-k+1),
    as float [P, B, 3, 4h, 4w]. The P truncated windows run stacked along the batch axis. Frame 0 of each runs
    model.step from init_state (no flow), the later frames the training forward's per-frame function (model._step_c
    if compiled, else _step_t), as LiveVSR4.forward / burn do. No gradients, no state kept, no RNG."""
    B = lr.shape[0]
    x = torch.cat([lr[:, j - k + 1:j + 1] for j in js])
    f = None if fl is None else torch.cat([fl[:, j - k + 1:j + 1] for j in js])
    fn = model._step_c if getattr(model, '_step_c', None) is not None else model._step_t
    sr, st, _ = model.step(x[:, 0], model.init_state(x[:, 0]), None, None, None)
    for t in range(1, k):
        sr, r, flm = fn(x[:, t], st['prev'], st['rfeat'], st['out'], None if f is None else f[:, t], st['hist'],
                        *st['bank'], *st['fls'], *st.get('lrh', ()))
        if t < k - 1:
            st = model._advance(st, r, flm, x[:, t], sr.clamp(0, 1))
    return sr.float().view(len(js), B, *sr.shape[1:])


def hd_loss(sr, trunc, d, m, rep, js, use_mask=True):
    """sr [B,T,3,H,W] (student, full history, with grad); trunc [P,B,3,H,W] (detached); d [B,P,3,H,W] teacher residual;
    m [B,P,1,H/16,W/16] teacher-gain tile mask; rep [B]. Returns (loss, stats)."""
    full = torch.stack([sr[:, j] for j in js], 1)
    gap = full - trunc.transpose(0, 1).detach()
    w = (m if use_mask else torch.ones_like(m)).float()
    w = w.repeat_interleave(TILE, -2).repeat_interleave(TILE, -1) * (1 - rep.float()).view(-1, 1, 1, 1, 1)
    loss = (w * (gap - d).abs()).sum() / sr.numel()
    with torch.no_grad():
        n_w = w.sum().clamp_min(1)
        stats = dict(hd_cov=float(w.mean()), hd_d_abs=float((w * d.abs()).sum() / (3 * n_w)),
                     hd_gap_abs=float((w * gap.abs()).sum() / (3 * n_w)),
                     hd_err=float((w * (gap - d).abs()).sum() / (3 * n_w)))
    return loss, stats


@torch.no_grad()
def student_gain_db(sr, trunc, hr, rep, js):
    """Student's own history gain on this batch: 10 log10(MSE(trunc) / MSE(full)) over the non-repeat samples at the
    distilled frames (None if the batch has no non-repeat sample)."""
    keep = rep.float() < 0.5
    if not bool(keep.any()):
        return None
    full = torch.stack([sr[:, j] for j in js], 1)[keep]
    tr = trunc.transpose(0, 1)[keep]
    gt = torch.stack([hr[:, j] for j in js], 1)[keep]
    return float(10 * torch.log10(F.mse_loss(tr, gt) / F.mse_loss(full, gt).clamp_min(1e-12)))
