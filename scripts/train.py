"""Train LiveVSR on REDS (integer from step one). Logs every 50 steps and evaluates every --eval_every steps:
dev PSNR (4 held-out clips, first --dev_frames frames, causal, RGB) and the settle test (one dev frame repeated 30x).
Writes runs/<name>/log.jsonl, last.pt, best.pt."""
import argparse, json, os, sys, time, math
import numpy as np
import torch
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy(os.environ.get('LV_SHARING', 'file_system'))   # file_system: avoid fd exhaustion;
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv.model import LiveVSR, carry_forward
from lv.model9 import add_v9_args, v9_block_counts
from lv.ckpt import build, load_checked
from lv.gate import run_clip_spiking
from lv.data import REDSWindows, load_full, load_flow, DEV
from lv import evaluate as ev, metrics_data as md

p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--data', default='assets/reds')
STILL_DEFAULTS = dict(mix='', vcd_data='assets/vcd_train', h264_frac=0.0, reds_h264_data='assets/reds_h264',
                      still_temporal_w=0.0, train_reuse=0, init_from_ema=0, codec_adapter=0, codec_data="")
p.add_argument('--mix', default=STILL_DEFAULTS['mix'])
p.add_argument('--vcd_data', default=STILL_DEFAULTS['vcd_data'])
p.add_argument('--h264_frac', type=float, default=STILL_DEFAULTS['h264_frac'])
p.add_argument('--reds_h264_data', default=STILL_DEFAULTS['reds_h264_data'])
p.add_argument('--still_temporal_w', type=float, default=STILL_DEFAULTS['still_temporal_w'])
p.add_argument('--train_reuse', type=int, choices=[0, 1], default=0)
p.add_argument('--init_from_ema', type=int, choices=[0, 1], default=0)
p.add_argument('--codec_adapter', type=int, choices=[0, 1], default=0)
p.add_argument('--codec_data', default=STILL_DEFAULTS['codec_data'])
p.add_argument('--iters', type=int, default=100000)
p.add_argument('--batch', type=int, default=8)
p.add_argument('--T', type=int, default=15)
p.add_argument('--crop', type=int, default=64)
p.add_argument('--lr', type=float, default=4e-4)
p.add_argument('--settle', type=float, default=0.002)   # weight of the settling lesson (0 = control twin)
p.add_argument('--p_rep', type=float, default=0.2)
p.add_argument('--c', type=int, default=64)
p.add_argument('--n_mem', type=int, default=8)
p.add_argument('--n_rec', type=int, default=5)
p.add_argument('--quant', type=int, default=1)
p.add_argument('--arch', default='v1')
p.add_argument('--c_f', type=int, default=48)
p.add_argument('--n_feat', type=int, default=2)
p.add_argument('--c_s', type=int, default=16)
p.add_argument('--c_m', type=int, default=96)
p.add_argument('--c_r', type=int, default=64)
p.add_argument('--c_o', type=int, default=32)       # v4: planes per older bank read (t-2, t-4)
p.add_argument('--ages', default='2,4')               # v4: older bank reads (frames back)
p.add_argument('--subpel', type=int, default=0)      # v2: sub-pixel memory alignment head
p.add_argument('--sub_tau', type=float, default=1.0)
p.add_argument('--resid', type=int, default=0)
p.add_argument('--reads', type=int, default=0)
p.add_argument('--ema', type=float, default=0.0)       # >0: keep an exponential moving average of the weights; evaluate it
p.add_argument('--sched_from', type=int, default=0)   # cosine restart: schedule runs from this step to --iters
p.add_argument('--teacher', type=int, default=0)       # distillation: causal teacher window (15 = teacher_c15.npy); 0 = off
p.add_argument('--kd_lambda', type=float, default=0.25) # teacher weight on gated tiles (ramped from 0 over 2k steps)
p.add_argument('--flowfuse', type=int, default=0)
p.add_argument('--wide', type=int, default=0)         # v3: flow-aligned previous recon features + previous output into rec_in
p.add_argument('--fullwrite', type=int, default=0)    # moving tiles write fully (ramped 0.5 -> 1 over 2k steps)
p.add_argument('--float_mem', type=int, default=0)    # float twin: continuous memory update     # v2: previous reconstruction features aligned by SPyNet flow
p.add_argument('--flow_src', default='lr')            # lr (half-LR SPyNet) | sharp (oracle: SPyNet on sharp frames)        # v2: direct reads of LR frames 1 and 8 back along trajectories        # v2: residual memory update (identity path)
p.add_argument('--spike_start', type=float, default=2.0)  # fraction of the run after which skipping + charge are on (>1 = dense twin)
p.add_argument('--pen_max', type=float, default=0.02)     # final work-penalty weight
p.add_argument('--pen_ramp', type=float, default=0.3)     # fraction of the run over which the penalty rises from 0
p.add_argument('--tau', type=float, default=2.0)          # tile gate threshold (0-255 units)
p.add_argument('--eval_every', type=int, default=2500)
p.add_argument('--dev_frames', type=int, default=30)
p.add_argument('--workers', type=int, default=6)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--compile', type=int, default=1)
p.add_argument('--amp', type=int, default=1)   # bf16 convolutions in training (evaluation stays fp32)
p.add_argument('--snap_at', default='')         # comma list of completed-update counts: immutable snapshots + sha256
p.add_argument('--max_hours', type=float, default=46.0)
p.add_argument('--stop_at', type=int, default=-1)
# --- carried-state training  ---
p.add_argument('--burn_in', type=int, default=0)          # N > 0: windows of N+T frames; the first N run without
#   gradients and the detached recurrent state (+ boundary motion/flow) carries into the T scored frames. 0 = unchanged.
p.add_argument('--burn_in_control', type=int, default=0)  # 1: the matched control: same N+T windows (same batches),
#   state reset right before the T scored frames (the N burn-in frames are not run: their state would be discarded)
p.add_argument('--halt_at', type=int, default=-1)         # evaluate at this completed-update count, then exit 0 (done:
#   py.sbatch does not resubmit); for fixed-length forks on the long schedule (--stop_at exits 3 = resubmit)
# --- end carried-state args ---
# --- tile expert  ---
p.add_argument('--n_base', type=int, default=6)     # v5: v4 reconstruction blocks kept on the whole frame
p.add_argument('--t_blocks', type=int, default=7)   # v5: expert blocks (lean 7, deep 14)
p.add_argument('--t_k', type=int, default=30)       # v5: tiles per frame out of the 6 x 10 grid (lean 30, deep 20)
p.add_argument('--t_hold', type=int, default=4)     # v5: minimum hold in frames + 1/5 rotation; 0 = pure top-k
# --- end tile expert args ---
# --- spiking work target and threshold learning rate  ---
p.add_argument('--work_target', type=float, default=-1.0)   # >= 0: work penalty pen * relu(w_hard + (w_soft -
#   w_soft.detach()) - target): the batch's hard work fraction decides, the soft surrogate carries the gradient, nothing
#   below the target. -1 = pen * w_soft (unchanged). Calibrate the target with scripts/calib_work.py.
p.add_argument('--work_nonrep', type=int, default=0)   # r18: 1 = hinge on the non-repeat batch mean (ch.hinge_nonrep); target then refers to non-repeat work
p.add_argument('--rep_tiles_on', type=int, default=0)   # r24 (c): 1 = in spiking training the repeat windows (rep) run with
#   every tile forced on, every frame (forward_spiking(force=rep)): the active-tile recurrence is computed and gets pixel
#   loss on held frames. Their sends stay out of work_soft / work_hard (so out of the penalty / hinge; pair with
#   --work_nonrep 1) and out of `active`; logged as work_rep / active_rep. Non-repeat samples are unchanged. Deployment,
#   dev eval and price90 never force tiles. 0 = unchanged.
p.add_argument('--theta_init', type=float, default=-1.0)   # r17 build: set every theta (raw + EMA) to this once at the first start of a fork (anchors['theta_init']); 1.5 = cutoff 2 off the integer cliff
p.add_argument('--theta_lr_mult', type=float, default=1.0)  # != 1: charge thresholds (*.theta) in their own Adam group
#   at lr x mult (same schedule); 1 = one parameter group (unchanged)
p.add_argument('--freeze_act_step', type=int, default=0)   # r21: 1 = the step of every charge-input quantiser (the aq of
#   each QIn: the ActQ whose codes the charge neuron receives) is not trained: requires_grad False, so it gets no gradient,
#   Adam skips it (no moment / lr / decay update; its saved Adam state is kept untouched), it is left out of the grad-norm
#   clip, and its EMA copy is not averaged: raw and EMA steps stay bit-identical to their values at the fork (first start).
#   Other ActQs (v4 out_q, the previous-output grid; v1-v3 mem_q, the memory grid) do not feed a neuron directly
#   (their codes are re-quantised by the next QIn) and keep training. Applies for the whole run (meant for forks that
#   spike from the fork step). 0 = unchanged.
p.add_argument('--out_q_fixed', type=float, default=-1.0)   # r22 (fork "O"): X > 0 pins the previous-output gather grid:
#   after load, out_q.step (raw and EMA) is set so that its EFFECTIVE step |step| + 1e-6 (fp32) equals fp32(X) exactly
#   (lv.quant.pinned_step: stored ~ X - 1e-6); requires_grad False (no gradient, not clipped), its Adam state is removed
#   (none is created), the EMA loop skips it, and every log row asserts raw / EMA are unchanged (out_q_step_effective)
#   and logs out_q_clip_frac = share of gathered values at the +-511 code limit, measured OUTSIDE the training step: one
#   no_grad eager dense forward of the raw weights on that row's batch (same autocast), with a temporary hook on out_q
#   (nothing is hooked while the compiled / checkpointed training step runs). anchors['out_q_fixed'] records the value
#   and the fork-time steps. Composes with --freeze_act_step (disjoint parameters). -1 = unchanged.
p.add_argument('--out_q_clip_log', type=int, default=1)   # r22: 0 = skip the out_q_clip_frac forward (test: the
#   measurement does not change training: same l_pix / weights with 1 and 0)
p.add_argument('--zero_go_cols', type=int, default=0)   # r22 : 1 = once, at the first start of a fork
#   (anchors['zero_go_cols']), zero rec_in.conv.weight[:, c_f + c_r : c_f + c_r + 48] (the 48 previous-output gather g_o
#   input columns) in raw AND EMA, and the Adam moments (exp_avg, exp_avg_sq) of those entries, so restoring out_q's range
#   does not shock rec_in; the columns train normally afterwards. v4 only. Note: rec_in's int8 weight scale is the max-abs
#   per output channel over the whole row: if a row's max sat in those columns its other weights re-round (counted in
#   the anchor). 0 = unchanged.
# --- end r17 args ---
p.add_argument('--ckpt_minutes', type=float, default=10.0)   # also save last.pt every N minutes of wall time
p.add_argument('--log_every', type=int, default=50)   # updates between training log records
# --- r28 Large / r26+r29 H60 hybrid (every option off by default: the default path is unchanged) ---
p.add_argument('--rec_width', type=int, default=0)   # v4 Large (r28): > 0 = width of the 12 reconstruction blocks (104);
#   rec_in's c_r outputs are zero-padded to it, the first c_r block outputs go to up1 / the state / the bank. Forking from
#   a narrower (v4) checkpoint widens it on the first start (lv/widen.py: inherited weights / EMA / Adam copied, new rows
#   default-init, every new -> inherited weight 0, new moments 0; anchors['widen']). 0 = v4 unchanged.
p.add_argument('--rw_mode', default='hybrid')         # --arch v4rw (scripts/rw_model.py): routed-width mode
p.add_argument('--rw_cb', type=int, default=60)       # v4rw: always-on channels (H60: 60)
p.add_argument('--rw_ce', type=int, default=60)       # v4rw: channels on the cores (H60: 60 = v4's 60-79 + 40 new)
p.add_argument('--rw_sel', default='route')           # v4rw: 'route' = LR-gradient top-k (ranked arm), 'uniform' arm
p.add_argument('--rw_impl', default='masked')         # v4rw: 'masked' full-frame reference (bit-equal to v4 at quota 60)
p.add_argument('--rw_q_from', type=int, default=60)   # v4rw quota anneal: from (at the fork) ...
p.add_argument('--rw_q_to', type=int, default=15)     # ... to (cores of the 60-core 180x320 frame) ...
p.add_argument('--rw_q_steps', type=int, default=2000)   # ... linearly over this many updates after the fork (rw_model.quota_at)
p.add_argument('--rw_perm', default='')   # v4rw (r29 rescue #1): trunk group order, e.g. 1,3,2,0 (routes v4 group 0);
#   applied by the first-start widen (rw_model.permute_state_dict on raw, EMA and Adam moments) and pinned in
#   anchors['widen']; '' = v4's order (unchanged)
p.add_argument('--rw_train_tile', type=int, default=0)   # v4rw, > 0 = training-only crop-local grid of these
#   tiles (32: 2x2 on 64-px crops); every crop routes exactly round(crop^2 * quota / 60) px (whole tiles first, then the
#   next tile's first pixels, both arms); ranked = tiles by LR gradient energy, uniform = UNIFORM_ORDER4 rotated by
#   (seed + absolute sample index) % 4. Asserted on every crop and frame; logged as rw_px_share. Eval stays 30x32 / 60.
p.add_argument('--pkd_parent', default='')   # H60 (r26/r29): frozen parent checkpoint; unit L1 to its RGB output (raw
#   weights, same batch, own causal state, no_grad, same autocast). '' = off. Its sha256 is pinned in anchors['pkd'].
p.add_argument('--pkd_w', type=float, default=1.0)      # parent-distillation weight ...
p.add_argument('--pkd_hold', type=int, default=2000)    # ... held for this many updates after the fork ...
p.add_argument('--pkd_fade', type=int, default=1000)    # ... then linearly to 0 over this many (no parent forward after)
# --- r31 far reads (far reads) and the r30 recovery recipe (every option off by default: unchanged) ---
p.add_argument('--far_ages', default='')   # v4: matched far reads of the stored features at these ages (R: 6,8; C: 2,4);
#   '' = v4 unchanged. Forking a v4 checkpoint: the zero-init far projections are the new parameters (warm start).
p.add_argument('--far_q4', type=int, default=0)   # 1: the aligner's sub-pixel part rounded to 1/4 LR px (deploy form)
p.add_argument('--fit_new', type=int, default=0)   # N > 0: the first N updates after the fork are the new-part fit. With
#   --lr_two_group 0 only the parameters new at the fork train (the rest requires_grad False: no gradient, no Adam
#   update; a model with none, the twin, skips backward / step and keeps its weights); with --lr_two_group 1 the trunk
#   trains at --lr_floor instead (its schedule below). anchors['fit'] records the fork step and the new names.
p.add_argument('--lr_const', type=float, default=-1.0)   # option A: > 0 = every group at this LR on every update (the
#   cosine of --lr / --sched_from is NOT applied). -1 = unchanged.
p.add_argument('--lr_two_group', type=int, default=None)   # default: 2 for corrective learned, 0 otherwise
# option B: 1 = two Adam groups, 'trunk' and 'new' (the
#   new_param_prefixes of the model); rel = updates since the fork: new at --lr_new until --fit_new + --lr_warm;
#   trunk at --lr_floor until --fit_new, linear warm-up to --lr_trunk_peak over --lr_warm updates; from
#   --fit_new + --lr_warm both cosine to --lr_floor at --lr_horizon. A model without new parts (twin) has the trunk group only.
#   2 (r42) = the same two groups, trunk on the plain schedule (--lr x cosine, exactly as without the option: the
#   parent continuing is the control); new = --lr_new x min(1, (rel + 1) / --lr_new_warm) x cosine(it) / cosine(fork).
#   Both modes record the parameter names of each group in anchors['opt_groups'] and a resume verifies them.
p.add_argument('--lr_new', type=float, default=1e-4)
p.add_argument('--lr_floor', type=float, default=3.27e-7)
p.add_argument('--lr_trunk_peak', type=float, default=6.5e-5)
p.add_argument('--lr_warm', type=int, default=500)
p.add_argument('--lr_horizon', type=int, default=10000)
p.add_argument('--hd', default='')   # history distillation : teacher file
#   tag (hd_<tag>_d<W>_<lo>.npy / _m, scripts/prep_hd.py); '' = off (the original trainer, bit for bit)
p.add_argument('--hd_hi', default='15')      # teacher window(s) W; each pairs with window frame j = W - 1 (exact history)
p.add_argument('--hd_lo', type=int, default=4)   # teacher short window = the student's truncated history (frames)
p.add_argument('--hd_lambda', type=float, default=1.0)   # per-pixel weight relative to the GT term (lv/hd.hd_loss) ...
p.add_argument('--hd_ramp', type=int, default=2000)      # ... ramped from 0 over this many updates after the fork
p.add_argument('--hd_mask', type=int, default=1)         # 1: only tiles where the teacher's long window helps (file M)
p.add_argument('--v6_pick', default='')   # --arch v6: picks per pixel (r38 lean: 2; '' = 3)
p.add_argument('--v6_ages', default='')   # --arch v6 : candidate ages, e.g. 2,3,4 if the G0 pick screen drops the far ages; '' = 2,3,4,6,8,12
p.add_argument('--v6_rank', default='')    # --arch v6: 'sad'  | 'learned' (key score, 10k twin)
p.add_argument('--v6_neurons', default='')   # --arch v6 charge-neuron placement (r38): 'all' (also '') | 'r2' (none on
#   up2 / last) | 'r2r3' (+ none on c2 of every LR / context RB); dense QAT is the same for every placement
p.add_argument('--v6_ctx', default='')    # --arch v6 : context-branch blocks n_ctx ('' = 4; 0 = no context branch)
p.add_argument('--v6_cx', default='')     # --arch v6: context-branch width ('' = 96)
p.add_argument('--v6_cv', default='')     # --arch v6: stored value channels per ring entry ('' = 32)
p.add_argument('--v6_cp', default='')     # --arch v6: pick-reduction output channels ('' = 48)
p.add_argument('--v6_key_init', default='')   # --v6_rank learned: 'rand' for the original key head, 'sad' for a zero query,
#   beta 32 and hysteresis in SAD units. Defaults to 'sad' for corrective, 'rand' for top-k.
p.add_argument('--v6_key_train', type=int, choices=(0, 1), default=0,
               help='1 trains stored corrective keys on writes inside the supervised window')
p.add_argument('--v6_state', default='')   # --arch v6 : '' = off;
#   'ctx' = the context branch carries a gated, age-1-flow-warped state (+ s_gate 1x1, zero-init); N = an independent
#   half-res branch of N RB(--v6_cs) with the same state (works with --v6_ctx 0; s_gate and s_out zero-init). Forking a
#   checkpoint without it: the new parts start at zero (warm start), the fork step's output == the parent's
p.add_argument('--v6_cs', default='')     # --arch v6 --v6_state N: state-branch width ('' = 128)
p.add_argument('--v6_write_hr', default='')   # --arch v6 : 1 = the write head also reads
#   pixel_unshuffle(4) of the up head's 4x features through a zero-init dense 1x1 (write_hr); '' / 0 = off
p.add_argument('--v6_sdrop', default='', help='p,t_lo,t_hi,tile: per-sample drop probability, inclusive full-window '
               'frame range, and LR tile size. Drop half the tiles (rounded up) at one frame per selected sample.')
p.add_argument('--v6_wloss', default='')   # final supervised frame: weight,warm_updates,grad_cap,margin_db
p.add_argument('--v6_wloss_params', choices=('write', 'all'), default='write',
               help='write loss trains the write head and pick_red (write) or all replay parameters (all)')
p.add_argument('--v6_aux_w', type=float, default=-1.0)   # > 0 (with --v6_rank learned): + w x cross-entropy of the
#   learned scores toward the HR-oracle best candidate (lv.model6.aux_rank_loss; HR of the burn-in frames is loaded
#   for it, batch_sha still hashes the scored frames' HR only). 0 = off (unchanged). -1 (default) = the mode's
#   default: 0.01 with --v6_slots corrective, else 0 (off, unchanged); the resolved value is what args.json records
p.add_argument('--v6_slots', default='')   # --arch v6 : '' = top-n_pick (unchanged); 'banded' = slot 1 best near (ages <= 4) by SAD, slot 2 best far by SAD
#   where valid (else next near), rank sad, no new parameters; 'corrective' (with --v6_rank learned --v6_key_init sad)
#   = slot 1 best near by SAD, slot 2 learned over every other candidate (key heads new at a fork of a SAD run)
p.add_argument('--v6_aux_target', default='')   # with --v6_aux_w > 0: 'oracle' = aux_rank_loss (HR-oracle best of all
#   candidates; the default without --v6_slots corrective, unchanged); 'hr_gain' = aux_slot2_loss (slot 2 toward the
#   candidate with the largest HR error reduction over slot 1, default with corrective); 'hr_gain_far' compares the
#   valid far winner against the valid near winner (ages <= 4), both chosen by HR block PSNR
p.add_argument('--v6_aux_margin_db', type=float, default=0.5)   # minimum 4x4 HR block-PSNR gain (dB) for either gain target
p.add_argument('--v6_aux_warm', type=int, default=-1)   # aux weight ramps linearly from 0 over N updates after the
#   start / fork (anchors['aux']); -1 = mode default: 500 for gain targets, 0 (no ramp) for oracle
p.add_argument('--v6_aux_cap', type=float, default=-1.0)   # c > 0: every --v6_aux_cap_every updates the aux and the
#   pixel gradient norms on the shared trunk (the non-new parameters the aux loss reaches: the encoder, through key_q)
#   are measured exactly (separate autograd.grad of the aux loss) and the aux weight is capped so that aux trunk norm
#   <= c x pixel trunk norm; the cap (an absolute weight) holds until the next measurement. 0 = measure + log only;
#   -1 = mode default: 0.1 for gain targets, off (no measurement) for oracle
p.add_argument('--v6_aux_cap_every', type=int, default=50)
p.add_argument('--lr_new_warm', type=int, default=None)   # --lr_two_group 2: new group's linear warm-up (default 500)
p.add_argument('--ckpt', type=int, default=1)   # r41 (audit finding 5): 1 = gradient checkpointing of the per-frame
#   training step (unchanged); 0 = the same (compiled) per-frame function called directly (lv.model.LiveVSR.recompute):
#   identical outputs and gradients, no backward recompute, activations of every frame kept (more GPU memory). Training
#   only; may change at a resume (the sample stream does not depend on it)
p.add_argument('--snap_every', type=int, default=0)   # r41 (finding 9): N > 0 = also an immutable snapshot (+ dev eval,
#   sha256 in the log) at every completed-update count divisible by N, as --snap_at; 0 = --snap_at only (unchanged)
p.add_argument('--ema_from', type=int, default=-1)   # r41: S >= 0 (needs --ema > 0, the decay) = shadow EMA created from
#   the raw weights when the run has S completed updates (before that update and the eval / snapshot at S), on a resume
#   before or after S; anchors['ema_start']['at'] = S (later only if the run starts past S without EMA: then its resume
#   step, with a warning). Dev rows stay raw and add ema_dev_psnr once it exists. -1 = off (unchanged)
p.add_argument('--ema2_from', type=int, help='start a second EMA at S completed updates, with the --ema decay')
p.add_argument('--v8_shortcut_drop', type=float, default=0,
               help='probability of masking v8 shortcut reads for a whole training sequence')
add_v9_args(p)
p.add_argument('--mem_profile', type=int, default=0)    # 1: every log row has GPU peak memory (since start and since the
#   previous row), and a final mem_profile record is written on exit (pair with --halt_at for an N-update smoke)
a = p.parse_args()
if not 0 <= a.h264_frac <= 1 or not math.isfinite(a.still_temporal_w) or a.still_temporal_w < 0:
    p.error('--h264_frac needs [0, 1] and --still_temporal_w needs a nonnegative finite value')
if a.h264_frac and a.flow_src != 'lr':
    p.error('--h264_frac requires --flow_src lr')
if (a.mix or a.h264_frac) and (a.teacher or a.hd):
    p.error('mixed or compressed training requires dataset distillation to be off')
if a.train_reuse and (a.arch != 'v4' or a.tau != 1 or a.T < 2 or a.burn_in or a.rep_tiles_on
                      or a.far_ages or not a.quant or a.work_nonrep or not math.isfinite(a.pen_max) or a.pen_max < 0):
    p.error('--train_reuse requires quantized v4, tau 1, T >= 2 and nonnegative pen_max, without burn-in, forced tiles, '
            'far reads or a non-repeat work hinge')
if a.init_from_ema and (a.arch != 'v4' or not 0 < a.ema < 1 or a.ema_from >= 0
                        or a.ema2_from is not None or a.theta_init > 0 or a.zero_go_cols):
    p.error('--init_from_ema requires v4 and a from-start EMA with no initialization overrides')

if a.codec_data or a.codec_adapter:
    if not (a.codec_data and a.codec_adapter and a.arch == 'v4' and a.init_from_ema and a.h264_frac
            and a.fit_new > 0 and not (a.lr_two_group or a.burn_in or a.train_reuse or a.spike_start <= 1
            or a.pen_max or a.far_ages)):
        p.error('codec fork requires --codec_adapter 1, --codec_data, v4 EMA, compressed draws, a positive '
                '--fit_new, dense training and --pen_max 0, without burn-in, far reads or LR groups')


def training_args():
    return {k: v for k, v in vars(a).items() if k not in STILL_DEFAULTS or v != STILL_DEFAULTS[k]}


def still_temporal_loss(sr, hr):
    # BT.601 limited-range Y, in normalized code units. The offset cancels in each frame difference.
    coeff = sr.new_tensor((65.481, 128.553, 24.966)).view(1, 1, 3, 1, 1) / 255

    def delta(x):
        return (x.diff(dim=1) * coeff).sum(dim=2)

    dh = delta(hr)
    still = dh.abs() <= (1 + 1e-5) / 255
    err = (delta(sr.clamp(0, 1)) - dh).abs()
    return (err * still).sum() / still.sum().clamp_min(1)

if a.v9_nbr and a.arch != 'v9':
    p.error('--v9_nbr requires --arch v9')
if not 0 <= a.v8_shortcut_drop <= 1 or (a.v8_shortcut_drop and a.arch != 'v8'):
    p.error('--v8_shortcut_drop must be in [0, 1] and requires --arch v8 when enabled')
SDROP = None
if a.v6_sdrop:
    try:
        prob, lo, hi, tile = a.v6_sdrop.split(',')
        SDROP = float(prob), int(lo), int(hi), int(tile)
    except ValueError:
        p.error('--v6_sdrop expects p,t_lo,t_hi,tile (one float and three integers)')
    prob, lo, hi, tile = SDROP
    if a.arch != 'v6' or not (0 <= prob <= 1 and a.burn_in <= lo <= hi < a.burn_in + a.T and tile > 0):
        p.error('--v6_sdrop requires --arch v6, 0 <= p <= 1, burn_in <= t_lo <= t_hi < burn_in + T, and tile > 0')
    sdrop_rng = torch.Generator()
WLOSS = None
if a.v6_wloss:
    try:
        weight, warm, cap, margin = a.v6_wloss.split(',')
        WLOSS = dict(w=float(weight), warm=int(warm), cap=float(cap), margin_db=float(margin))
    except ValueError:
        p.error('--v6_wloss expects weight,warm_updates,grad_cap,margin_db')
    if not (all(math.isfinite(v) for v in WLOSS.values()) and WLOSS['w'] > 0 and WLOSS['warm'] >= 0
            and WLOSS['cap'] > 0 and WLOSS['margin_db'] >= 0):
        p.error('--v6_wloss requires positive weight and cap, nonnegative warm_updates and margin_db')
    if a.arch != 'v6' or a.spike_start <= 1.0:
        p.error('--v6_wloss requires dense --arch v6 training')
# r42: mode defaults of the aux options (resolved here, so args.json / checkpoints record the values used)
_COR = str(a.v6_slots or '').strip().lower() == 'corrective'
_COR_LEARNED = _COR and a.v6_rank == 'learned'
if _COR_LEARNED and not a.v6_key_init:
    a.v6_key_init = 'sad'
if a.lr_two_group is None:
    a.lr_two_group = 2 if _COR_LEARNED else 0
if a.lr_new_warm is None:
    a.lr_new_warm = 500 if a.lr_two_group == 2 else 0
if a.v6_aux_w < 0:
    a.v6_aux_w = 0.01 if _COR else 0.0
if not a.v6_aux_target:
    a.v6_aux_target = 'hr_gain' if _COR else 'oracle'
assert a.v6_aux_target in ('oracle', 'hr_gain', 'hr_gain_far'), a.v6_aux_target
assert a.v6_aux_target == 'oracle' or _COR, '--v6_aux_target hr_gain or hr_gain_far needs --v6_slots corrective'
if a.v6_aux_warm < 0:
    a.v6_aux_warm = 0 if a.v6_aux_target == 'oracle' else 500
if a.v6_aux_cap < 0 and a.v6_aux_target != 'oracle':
    a.v6_aux_cap = 0.1
assert a.lr_two_group in (0, 1, 2) and (a.lr_new_warm == 0 or (a.lr_two_group == 2 and a.lr_new_warm > 0)), \
    '--lr_two_group 0|1|2; --lr_new_warm requires mode 2'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
od = os.path.join('runs', a.name); os.makedirs(od, exist_ok=True)
import glob as _glob, hashlib as _hl
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_h = _hl.sha256()
for _f in sorted(_glob.glob(os.path.join(_root, 'lv', '*.py'))) + [os.path.abspath(__file__)]:
    _h.update(open(_f, 'rb').read())
CODE_SHA = _h.hexdigest()[:16]   # hash of the code this run executes (lv/*.py + train.py), logged with every attempt
use_flow = bool(a.flowfuse or a.wide or a.arch in ('v4', 'v5', 'v4rw', 'v6', 'v8', 'v9'))
if a.v8_shortcut_drop:
    from lv.model8 import LiveVSR8

    class ShortcutDropVSR8(LiveVSR8):
        shortcut_mask = None

        def __init__(self):
            super().__init__()
            self.fuse_in.register_forward_pre_hook(self._mask_fuse_input)

        def _rec_start(self, f, full):
            if self.training and self.shortcut_mask is not None:
                full = full.masked_fill(self.shortcut_mask, 0)
            return super()._rec_start(f, full)

        def _mask_fuse_input(self, module, args):
            if module.training and self.shortcut_mask is not None:
                fused, = args
                if module.aq.q and not getattr(module.aq, '_ready', False):
                    # A fully masked reset cannot prime LSQ before the checkpointed recurrent frames.
                    with torch.no_grad():
                        module.aq(fused)
                shortcuts, older = fused.split((2 * self.c_bank, 3 * self.c_bank), dim=1)
                return (torch.cat((shortcuts.masked_fill(self.shortcut_mask, 0), older), dim=1),)

    shortcut_rng = torch.Generator(device='cpu')
    model = ShortcutDropVSR8().to(dev)
else:
    model = build(vars(a)).to(dev)
if WLOSS is not None and (model.n_pick < 2 or min(model.ages) > model.near_max
                         or not any(model.near_max < age < a.T for age in model.ages)):
    p.error('--v6_wloss needs at least two picks, a near age and a far age smaller than T')
model.set_quant(bool(a.quant))
assert a.ckpt in (0, 1), '--ckpt 0 | 1'
if not a.ckpt:   # r41: no gradient checkpointing (same per-frame function, called directly)
    model.recompute = False
AUXW = a.v6_aux_w > 0
if a.v6_key_train and not (_COR_LEARNED and AUXW and a.arch == 'v6'):
    p.error('--v6_key_train requires learned corrective v6 with a positive aux weight')
if AUXW:   # optional learned ranking's aux loss (v6 only)
    assert a.arch == 'v6' and a.v6_rank == 'learned' and a.spike_start > 1.0 and not a.burn_in_control, \
        '--v6_aux_w: --arch v6 --v6_rank learned, dense, no --burn_in_control'
    from lv.model6 import aux_rank_loss
    if a.v6_aux_target != 'oracle':
        from lv.model6 import aux_slot2_loss

        def aux_rank_loss(model, hr_all, nb, *, collect_stats):
            return aux_slot2_loss(model, hr_all, nb, a.v6_aux_margin_db,
                                  far_only=a.v6_aux_target == 'hr_gain_far', collect_stats=collect_stats)

    model.aux_on = True
    model.key_train = bool(a.v6_key_train)
AUXM = AUXW and a.v6_aux_cap >= 0   # r42: aux / pixel trunk gradient norms measured (and the aux weight capped if > 0)
RW_ON = a.arch == 'v4rw'
assert not a.rec_width or a.arch == 'v4', '--rec_width: v4 only'
if RW_ON:
    RW = sys.modules['rw_model']   # imported by lv.ckpt.build
    from lv.tiles import grid_of as _grid_of, quota as _quota
    _R, _C = _grid_of(a.crop, a.crop)   # training windows: the core grid of an LR crop

    def rw_quota(it_):
        """Logical quota (cores of 60 at 180x320) at completed-update count it_, and the quota the training forward
        uses: the smallest k in the anneal range with the same core count on the crop grid (selection depends only on
        that count), so the compiled step sees one value per distinct core count instead of one per k."""
        k_ = RW.quota_at(it_ - anchors['rw']['at'], a.rw_q_steps, a.rw_q_from, a.rw_q_to)
        n_ = _quota(k_, _R, _C)
        lo_, hi_ = min(a.rw_q_from, a.rw_q_to), max(a.rw_q_from, a.rw_q_to)
        return k_, min(kk for kk in range(lo_, hi_ + 1) if _quota(kk, _R, _C) == n_), n_
    if a.compile:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
    if a.rw_train_tile:   # r32: training-only crop-local grid
        assert a.rw_impl == 'masked' and a.burn_in == 0 and a.spike_start > 1.0
        assert a.crop % a.rw_train_tile == 0, '--rw_train_tile must divide --crop'
        model.set_train_grid(a.rw_train_tile)

    def rw_spec(it_, k_):
        """[B,2] long: routed-pixel target of every crop, uniform offset (seed + absolute sample index) % 4."""
        tgt_ = RW.train_px(k_, a.crop, a.crop)
        off_ = [(a.seed + it_ * a.batch + b_) % 4 for b_ in range(a.batch)]
        return torch.tensor([[tgt_, o_] for o_ in off_], dtype=torch.long), tgt_
if a.compile:
    if AUXM or WLOSS is not None:
        from torch._functorch import config as aot_config
        # Cap samples can revisit the compiled history with retain_graph=True.
        if hasattr(aot_config, 'donated_buffer'):
            aot_config.donated_buffer = False
    model.compile_step()
# --- r21: charge-input quantiser steps frozen (--freeze_act_step 1), before the optimizer / EMA exist ---
FROZEN = []   # parameter names of the frozen steps (empty = the original path)
if a.freeze_act_step:
    from lv.model import QIn as _QIn, charge_input_steps
    assert a.arch != 'v5', '--freeze_act_step: the v5 tile expert has no charge neurons'
    FROZEN = charge_input_steps(model)
    for n_, p_ in model.named_parameters():
        if n_ in FROZEN:
            p_.requires_grad_(False)
    print('frozen charge-input quantiser steps:', len(FROZEN), flush=True)
# --- r22: --out_q_fixed X > 0: the previous-output gather step is pinned (value set after load, below) ---
OUTQ = a.out_q_fixed > 0
if OUTQ:
    from lv.quant import pinned_step, AMAX as _AMAX
    assert isinstance(getattr(model, 'out_q', None), torch.nn.Module), '--out_q_fixed: the model has no out_q (v4 / v3-wide)'
    model.out_q.step.requires_grad_(False)
    OUTQ_STORED = pinned_step(a.out_q_fixed)                       # fp32 value stored in the parameter
    OUTQ_EFF = torch.tensor(float(a.out_q_fixed), dtype=torch.float32)   # the effective step it gives, exactly
# --- r17: thresholds in their own Adam group (--theta_lr_mult != 1); otherwise the original single group ---
from lv.quant import ActQ
from lv.charge import KMAX
from lv import charge as ch


def _group_names(n_groups):
    """Parameter names in optimizer order: 1 group = model order; 2 groups = non-theta params, then the thresholds."""
    names = [n_ for n_, _ in model.named_parameters()]
    if n_groups == 1:
        return names
    return [n_ for n_ in names if not n_.endswith('.theta')] + [n_ for n_ in names if n_.endswith('.theta')]


NEWP = tuple(getattr(model, 'new_param_prefixes', ()))   # r31: names of the parts new at a fork (far_proj.)
assert not (a.lr_two_group and a.theta_lr_mult != 1.0), '--lr_two_group and --theta_lr_mult are exclusive'
assert not (a.lr_two_group and a.lr_const > 0), '--lr_two_group and --lr_const are exclusive'
if a.lr_two_group and NEWP:   # option B: trunk group, then the new parts' group
    _pn = list(model.named_parameters())
    opt = torch.optim.Adam([dict(params=[p_ for n_, p_ in _pn if not n_.startswith(NEWP)], tag='trunk'),
                            dict(params=[p_ for n_, p_ in _pn if n_.startswith(NEWP)], tag='new')],
                           lr=a.lr, betas=(0.9, 0.99))
elif a.lr_two_group:          # twin (no new parts): the trunk group only
    opt = torch.optim.Adam([dict(params=list(model.parameters()), tag='trunk')], lr=a.lr, betas=(0.9, 0.99))
elif a.theta_lr_mult != 1.0:
    _pn = dict(model.named_parameters())
    _gn = _group_names(2)
    _nt = sum(1 for n_ in _gn if n_.endswith('.theta'))
    opt = torch.optim.Adam([dict(params=[_pn[n_] for n_ in _gn[:len(_gn) - _nt]]),
                            dict(params=[_pn[n_] for n_ in _gn[len(_gn) - _nt:]], lr_mult=a.theta_lr_mult)],
                           lr=a.lr, betas=(0.9, 0.99))
else:
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.99))   # (unchanged)
OPT_GROUPS = None
if a.lr_two_group:   # r42: parameter names of each group (anchors['opt_groups'] at the first start; a resume verifies)
    _id2n = {id(p_): n_ for n_, p_ in model.named_parameters()}
    OPT_GROUPS = {g_['tag']: [_id2n[id(p_)] for p_ in g_['params']] for g_ in opt.param_groups}


def load_opt_regrouped(sd, new_params=()):
    """Match Adam moments by parameter name when adding parameters or changing the group count."""
    old = [n for n in _group_names(len(sd['param_groups'])) if n not in new_params]
    old_idx = [i for g in sd['param_groups'] for i in g['params']]
    if len(old) != len(old_idx):
        raise ValueError('saved optimizer does not match the model parameters')
    by_name = {n_: sd['state'][i] for n_, i in zip(old, old_idx) if i in sd['state']}
    cur = opt.state_dict()
    cur_idx = [i for g in cur['param_groups'] for i in g['params']]
    state = {i: by_name[n_] for n_, i in zip(_group_names(len(cur['param_groups'])), cur_idx) if n_ in by_name}
    if len(sd['param_groups']) == len(cur['param_groups']):
        groups = [dict(saved, params=current['params'])
                  for saved, current in zip(sd['param_groups'], cur['param_groups'])]
    else:
        base = {k: v for k, v in sd['param_groups'][0].items() if k not in ('params', 'lr_mult')}
        groups = [dict(base, **{k: v for k, v in g.items() if k in ('params', 'lr_mult')}) for g in cur['param_groups']]
    opt.load_state_dict(dict(state=state, param_groups=groups))
    print('optimizer regrouped:', len(sd['param_groups']), '->', len(groups), 'groups,', len(state), 'states', flush=True)


def act_steps(mdl):
    return {n_: float(q_.step.detach().abs()) for n_, q_ in mdl.named_modules() if isinstance(q_, ActQ)}


def spk_stats(mdl, ref_key='act_step0'):
    """Charge-training state: ActQ step ratios to the values at the start of spiking training (anchors[ref_key]),
    threshold mean/range and the effective send cutoffs ceil(clamp(theta, 1, KMAX)) (an integer |d| >= theta sends)."""
    out = {}
    ref = anchors.get(ref_key)
    if ref:
        qs = [(n_, q_) for n_, q_ in mdl.named_modules() if isinstance(q_, ActQ) and n_ in ref]
        if qs:
            # r21: +1e-6 on both sides (a near-zero step at the fork no longer inflates the ratio, e.g. 3962x)
            r = ((torch.stack([q_.step.detach().abs().float() for _, q_ in qs]).cpu().numpy().astype(np.float64) + 1e-6)
                 / (np.array([ref[n_] for n_, _ in qs]) + 1e-6))
            out.update(step_ratio_med=float(np.median(r)), step_ratio_p10=float(np.percentile(r, 10)),
                       step_ratio_p90=float(np.percentile(r, 90)), step_ratio_min=float(r.min()),
                       step_ratio_max=float(r.max()))
    th = [p_.detach().flatten().float() for n_, p_ in mdl.named_parameters() if n_.endswith('.theta')]
    if th:
        th = torch.cat(th)
        cut = th.clamp(1, KMAX).ceil()
        out.update(theta_mean=float(th.mean()), theta_min=float(th.min()), theta_max=float(th.max()),
                   cutoff_counts={'1': int((cut == 1).sum()), '2': int((cut == 2).sum()), '3': int((cut == 3).sum()),
                                  '4+': int((cut >= 4).sum())})
    return out
# --- end r17 optimizer / stats ---
import hashlib


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def save_atomic(obj, path, keep_prev=False):
    """Write to a temp file in the same directory, fsync, then rename over the target (never a half-written file)."""
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    with open(tmp, 'rb') as f:
        os.fsync(f.fileno())
    if keep_prev and os.path.exists(path):
        os.replace(path, path.replace('.pt', '.prev.pt'))
    os.replace(tmp, path)


def load_ckpt(od):
    """last.pt, falling back to last.prev.pt if the newest file is unreadable."""
    for fn in ('last.pt', 'last.prev.pt'):
        p_ = os.path.join(od, fn)
        if os.path.exists(p_):
            try:
                return torch.load(p_, map_location=dev, weights_only=False), fn
            except Exception as e:   # truncated / corrupt
                print('cannot read', fn, repr(e)[:120], flush=True)
    lg = os.path.join(od, 'log.jsonl')
    if any(os.path.exists(os.path.join(od, fn)) for fn in ('last.pt', 'last.prev.pt')) or \
            (os.path.exists(lg) and os.path.getsize(lg) > 0):
        print('existing run with no readable checkpoint -> stop (never start over)', flush=True); sys.exit(2)
    return None, None


# one live job per run directory (no duplicate launches)
lock = os.path.join(od, 'RUNNING')
jid = os.environ.get('SLURM_JOB_ID', 'local-%d' % os.getpid())


def _holder_alive(other):
    if not other or other == jid:
        return False
    if other.startswith('local-'):
        try:
            os.kill(int(other.split('-')[1]), 0); return True
        except Exception:
            return False
    import subprocess
    try:
        r = subprocess.run(['squeue', '-h', '-o', '%i'], capture_output=True, text=True, timeout=60)
    except Exception:
        return None
    if r.returncode != 0:
        return None
    return other in r.stdout.split()


for _try in range(2):
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, jid.encode()); os.close(fd); break
    except FileExistsError:
        other = open(lock).read().strip()
        alive = _holder_alive(other)
        if alive is None:
            print('scheduler unavailable: lock owner unknown -> exit', flush=True); sys.exit(0)
        if alive:
            print('another job holds this run:', other, '-> exit', flush=True); sys.exit(0)
        os.replace(lock, lock + '.stale.%d' % int(time.time()))   # holder gone: take over (trace kept)
else:
    print('could not take the run lock -> exit', flush=True); sys.exit(0)

done = 0          # completed optimizer updates (weights in a checkpoint reflect exactly this many updates)
warm = False
anchors = {}      # persisted ramp anchors: completed-update count where KD / full-write started
best, best_proto = -1.0, None
ck, src = load_ckpt(od)
ema_fork = a.init_from_ema and ck is not None and 'ema_fork' not in ck.get('anchors', {})
if a.init_from_ema and ck is None:
    os.unlink(lock)
    p.error('--init_from_ema needs a verified source checkpoint')
if ck is not None and ('ema_fork' in ck.get('anchors', {}) or a.init_from_ema) and not ema_fork:
    for key in (*STILL_DEFAULTS, 'data', 'seed', 'batch', 'T', 'crop', 'p_rep', 'tau', 'pen_max', 'work_target',
                *(('fit_new', 'lr_const') if a.codec_adapter else ())):
        if ck['args'].get(key, STILL_DEFAULTS.get(key)) != getattr(a, key):
            os.unlink(lock)
            p.error(f'EMA fork resume changed --{key}')
saved_nbr = bool(ck is not None and ck['args'].get('v9_nbr', 0))
v10_fork = ck is not None and a.v9_nbr and not saved_nbr
if ck is not None and (a.v9_nbr or saved_nbr):
    if a.arch != 'v9' or ck['args'].get('arch') != 'v9' or (saved_nbr and not a.v9_nbr):
        os.unlink(lock)
        p.error('v10 requires a v9 parent or a v10 resume with --arch v9 --v9_nbr 1')
if ck is not None and a.arch == 'v9' and ck['args'].get('arch') == 'v9':
    if v9_block_counts(vars(a)) != v9_block_counts(ck['args']):
        os.unlink(lock)
        p.error('v9 resume requires the checkpoint\'s --v9_fuse_blocks and --v9_post_rb80')
if ck is not None and (a.rec_width or RW_ON):   # r28 / r26: first start of a widened fork from a narrower checkpoint
    _msd = model.state_dict()
    if any(k_ in _msd and tuple(_msd[k_].shape) != tuple(v_.shape) for k_, v_ in ck['model'].items()):
        from lv.widen import widen_checkpoint
        _post = (lambda d_: RW.permute_state_dict(d_, a.rw_perm)) if RW_ON and RW.parse_gperm(a.rw_perm) else None
        ck, _wrec = widen_checkpoint(ck, build(ck['args']), model, vars(a), info=dict(seed=a.seed, src=src), post=_post)
        print('widened', src, 'into', a.arch, 'rec_width', a.rec_width or None, json.dumps(_wrec), flush=True)
if ema_fork:
    try:
        with open(os.path.join(od, 'fork_manifest.json')) as f:
            manifest = json.load(f)
        done = int(ck['done'])
        digest = sha256(os.path.join(od, src))
        if manifest['sha256'] != digest or manifest['completed_updates'] != done:
            raise ValueError('source hash or update count differs')
        weights = dict(ck['ema'])
        if a.train_reuse and 'tile_log_scale' not in weights:
            weights['tile_log_scale'] = model.tile_log_scale.detach().clone()
        if a.codec_adapter:
            for key, value in model.state_dict().items():
                if key.startswith(('codec_align.', 'codec_rec.')):
                    weights.setdefault(key, value.detach().clone())
        load_checked(model, weights, 'fork EMA', src)
        anchors['ema_fork'] = dict(at=done, sha256=digest)
        # EMA weights and a fresh optimizer are the starting point in both arms.
        ck = dict(ck, model=weights, ema=weights)
        ck.pop('ema2', None)
        print(f'forked from EMA at {done} completed updates, source sha256 {digest}', flush=True)
    except (OSError, KeyError, ValueError, RuntimeError):
        os.unlink(lock)
        raise
elif ck is not None:
    miss, unexp = model.load_state_dict(ck['model'], strict=False)
    saved_groups = ck.get('anchors', {}).get('opt_groups')
    if saved_groups is not None and (OPT_GROUPS is not None or _COR_LEARNED):
        assert saved_groups == OPT_GROUPS, 'optimizer groups differ from the ones this run started with'
    if _COR_LEARNED and OPT_GROUPS is not None and ck['args'].get('v6_slots') == 'corrective':
        assert saved_groups is not None, 'corrective resume lacks its optimizer group names'
    new_params = [k for k in miss if not k.endswith('.ready') and not k.endswith('.theta')]
    if a.v9_nbr:
        expected = {'nbr.' + k for k in model.nbr.state_dict()} if v10_fork else set()
        if set(miss) != expected or unexp:
            os.unlink(lock)
            p.error(f'v10 checkpoint mismatch: missing {miss}, unexpected {unexp}')
    if v10_fork:
        load_opt_regrouped(ck['opt'], new_params)
        print('v10 fork: new parameters', new_params, flush=True)
        warm = True
    elif not new_params:
        try:
            if len(ck['opt']['param_groups']) != len(opt.param_groups):   # r17: --theta_lr_mult regrouping
                load_opt_regrouped(ck['opt'])
            else:
                opt.load_state_dict(ck['opt'])
        except ValueError:
            if a.v9_nbr:
                os.unlink(lock)
                raise
            new_params = ['(parameter list changed)']
    if new_params and not v10_fork:
        # function-preserving warm start: new layers start with zero output; existing parameters keep their Adam
        # state (matched by name); new parameters start fresh; new quantisers initialise from the next batch.
        old = build(ck['args'])
        old_names = [n for n, _ in old.named_parameters()]
        by_name = {old_names[i]: v for i, v in ck['opt']['state'].items() if i < len(old_names)}
        for n, p_ in model.named_parameters():
            if n in by_name:
                opt.state[p_] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in by_name[n].items()}
        print('warm start: new', [k for k in miss if 'theta' not in k], 'unexpected', unexp, flush=True)
        warm = True
    # legacy checkpoints stored 'it' = the loop index evaluated BEFORE that update, i.e. it completed updates
    done = int(ck['done']) if 'done' in ck else int(ck['it'])
    anchors = dict(ck.get('anchors', {}))
    if ck.get('best_proto') is not None:
        best, best_proto = ck.get('best', -1.0), ck['best_proto']
    print(f'resumed from {src}: {done} completed updates', flush=True)
    # ActQ keeps a python-side "_ready" flag (not saved). On a plain resume it starts False, so the first checkpointed
    # training step would flip it mid-forward and the recompute would take a different (compiled) path ->
    # CheckpointError. Arm every quantiser the checkpoint marks as initialised; any that are not get initialised from
    # one batch outside the checkpointed step (the warm path below).
    from lv.quant import ActQ
    unready = []
    for n_, q_ in model.named_modules():
        if isinstance(q_, ActQ):
            if bool(q_.ready):
                q_._ready = True
            else:
                unready.append(n_)
    if unready:
        print('quantisers not initialised in the checkpoint:', unready, flush=True)
        warm = True


def outq_eff(mdl):
    """r22: the effective out_q step as ActQ.forward computes it (fp32 0-dim, on the model's device)."""
    return mdl.out_q.step.detach().abs() + 1e-6


if OUTQ:   # r22: pin the raw step now (before any forward); the EMA copy is pinned where it is built / loaded
    _fork_raw = float(model.out_q.step.detach())
    if 'out_q_fixed' in anchors:   # a resume of an O run: same value, and the step must still be the pinned one
        assert anchors['out_q_fixed']['value'] == a.out_q_fixed, \
            f"--out_q_fixed {a.out_q_fixed} differs from this run's pinned value {anchors['out_q_fixed']['value']}"
        assert torch.equal(model.out_q.step.detach().cpu(), OUTQ_STORED), 'out_q step changed since it was pinned'
    with torch.no_grad():
        model.out_q.step.copy_(OUTQ_STORED.to(model.out_q.step.device))
    assert torch.equal(outq_eff(model).cpu(), OUTQ_EFF), 'out_q effective step is not exactly --out_q_fixed'
    _dropped = opt.state.pop(model.out_q.step, None) is not None   # no Adam state (moments of the learned step)
# r41 shadow EMA (audit finding 1): --ema > 0 on a checkpoint without EMA (a resume / fork of a run trained with --ema 0)
# starts the average from the current weights (anchors['ema_start']) and keeps it in every checkpoint and snapshot; the
# dev evaluation stays on the raw weights (the run's series, best.pt baseline and spiking rows unchanged) and also scores
# the EMA (ema_dev_psnr / ema_dev_clips). Training never reads the EMA. A run that started with --ema > 0 is unchanged.
EMA_FROM = a.ema_from >= 0   # r41 --ema_from S: the shadow EMA starts at S completed updates
assert not EMA_FROM or a.ema > 0, '--ema_from S needs --ema > 0 (the decay)'
assert not (EMA_FROM and ck is not None and 'ema' in ck and 'ema_start' not in anchors), \
    '--ema_from: this run already has a from-start EMA (its dev rows score it)'
EMA_SHADOW = a.ema > 0 and (EMA_FROM or (ck is not None and 'ema' not in ck)
                            or bool((anchors.get('ema_start') or {}).get('shadow')))
if a.ema <= 0 and ck is not None and 'ema' in ck:
    print('WARNING: the checkpoint has EMA weights but --ema 0: they are not carried into new checkpoints', flush=True)
saved_ema2_from = ck['args'].get('ema2_from', -1) if ck is not None and not ema_fork else -1
ema2_from = saved_ema2_from if a.ema2_from is None else a.ema2_from
ema2_start = anchors.get('ema2_start')
ema2_saved = ck is not None and 'ema2' in ck
ema2_error = None
if ema2_from < -1 or (ema2_from >= 0 and not 0 < a.ema < 1):
    ema2_error = '--ema2_from requires a nonnegative step and 0 < --ema < 1 (-1 disables it)'
elif saved_ema2_from >= 0 and ema2_from != saved_ema2_from:
    ema2_error = f'this run already set --ema2_from {saved_ema2_from}'
elif ema2_saved and ema2_start != dict(at=ema2_from, decay=a.ema):
    ema2_error = f'EMA2 settings differ from checkpoint start {ema2_start}'
elif ema2_from >= 0 and done > ema2_from and not ema2_saved:
    ema2_error = f'{done} updates completed without EMA2: resume at or before --ema2_from {ema2_from}'
if ema2_error:
    os.remove(lock)
    p.error(ema2_error)
if ema2_from >= 0:
    a.ema2_from = ema2_from
else:
    del a.ema2_from
proto = dict(dev_frames=a.dev_frames, weights='ema' if a.ema > 0 and not EMA_SHADOW else 'raw', clips=list(DEV))
if best_proto != proto:   # evaluation protocol changed: best.pt gets a new baseline
    best, best_proto = -1.0, proto
if a.teacher and 'kd' not in anchors:
    anchors['kd'] = done
if a.fullwrite and 'fw' not in anchors:
    anchors['fw'] = done
FIT = None
if a.fit_new > 0 or a.lr_two_group:   # r30 recovery: fork anchor and the new parts (names) at the first start
    fit_prefixes = NEWP + (('oh1.', 'oh2.') if a.codec_adapter else ())
    recon_prefixes = fit_prefixes + ('rec_in.', 'rec.', 'up1.', 'up2.', 'last.', 'out_q.')
    if 'fit' not in anchors:
        anchors['fit'] = dict(at=done, n=a.fit_new, new=[n_ for n_, _ in model.named_parameters() if n_.startswith(fit_prefixes)],
                              mode=({1: 'two_group', 2: 'two_group_sched'}[a.lr_two_group] if a.lr_two_group else
                                    ('const' if a.lr_const > 0 else 'sched')))
    _orig_rg = {n_: p_.requires_grad for n_, p_ in model.named_parameters()}
    FIT = dict(phase=None, trainable=True, n_trainable=sum(_orig_rg.values()))

    def fit_freeze(it_):
        """Fit phase (rel < --fit_new) without --lr_two_group: only the new parts train."""
        ph = (not a.lr_two_group) and (it_ - anchors['fit']['at']) < a.fit_new
        if ph == FIT['phase']:
            return
        for n_, p_ in model.named_parameters():
            eligible = n_ in anchors['fit']['new'] if ph else (
                not a.codec_adapter or n_.startswith(recon_prefixes))
            p_.requires_grad_(_orig_rg[n_] and eligible)
        FIT.update(phase=ph, n_trainable=sum(p_.requires_grad for p_ in model.parameters()))
        FIT['trainable'] = FIT['n_trainable'] > 0
        print('fit phase' if ph else 'joint phase', 'from', it_, 'trainable params', FIT['n_trainable'], flush=True)

    def lr_two_group(tag, rel):
        """Option B: per-group LR at rel updates after the fork."""
        if a.lr_two_group == 2:   # r42: trunk = the plain schedule; new = --lr_new, warm-up, the same cosine factor
            at_ = anchors['fit']['at']
            if tag == 'trunk':
                return a.lr * sched(at_ + rel)
            return a.lr_new * min(1.0, (rel + 1) / max(a.lr_new_warm, 1)) * sched(at_ + rel) / sched(at_)
        fit_, w_, hz, fl_ = a.fit_new, a.lr_warm, a.lr_horizon, a.lr_floor
        c0 = fit_ + w_

        def cos_(peak):
            span = max(hz - c0, 1)
            return fl_ + (peak - fl_) * 0.5 * (1 + math.cos(math.pi * min(max(rel - c0, 0), span) / span))
        if tag == 'new':
            return a.lr_new if rel < c0 else cos_(a.lr_new)
        if rel < fit_:
            return fl_
        if rel < c0:
            return fl_ + (a.lr_trunk_peak - fl_) * (rel - fit_) / max(w_, 1)
        return cos_(a.lr_trunk_peak)
if OPT_GROUPS is not None:   # r42: the optimizer groups must hold the same parameters as when this run started
    anchors['opt_groups'] = OPT_GROUPS
    print('optimizer groups:', {k_: len(v_) for k_, v_ in OPT_GROUPS.items()}, 'new:', OPT_GROUPS.get('new'), flush=True)


def aux_cap_weight(cap, n_pix, n_aux):
    return cap * n_pix / n_aux if n_aux > 0 else float('inf')


@torch.no_grad()
def add_aux_gradients(params, grads, weight):
    for p_, g_ in zip(params, grads):
        if g_ is not None:
            p_.grad = weight * g_ if p_.grad is None else p_.grad.add_(g_, alpha=weight)


AUXS = None
if AUXW and (a.v6_aux_warm > 0 or AUXM):   # r42: aux ramp origin + the weight cap state (anchors['aux'])
    if 'aux' not in anchors:
        anchors['aux'] = dict(at=done, w=a.v6_aux_w, warm=a.v6_aux_warm, cap=a.v6_aux_cap, target=a.v6_aux_target)
    AUXS = dict(w_cap=float(anchors['aux'].get('w_cap', float('inf'))), meas=None)

    def aux_weight(it_):
        """The aux weight at it_: --v6_aux_w x linear ramp from 0 over --v6_aux_warm updates, capped by the last
        measured trunk-gradient cap (--v6_aux_cap > 0)."""
        w_ = a.v6_aux_w * (min(1.0, (it_ - anchors['aux']['at']) / a.v6_aux_warm) if a.v6_aux_warm > 0 else 1.0)
        return min(w_, AUXS['w_cap']) if a.v6_aux_cap > 0 else w_

    def aux_backward(loss_main, l_aux, it_):
        """Measurement update: g_aux = d l_aux / d params (separate autograd.grad, graph kept), then loss_main.backward();
        trunk = the parameters the aux loss reaches outside the new key parts (the encoder, through key_q). Pixel
        trunk norm = |grad of loss_main| there (exact: the aux term is not in it), aux trunk norm = w x |g_aux| there.
        --v6_aux_cap c > 0: w_cap = c x pixel norm / |g_aux| (held until the next measurement, persisted in anchors).
        Adds w x g_aux (w = aux_weight with the new cap) to every parameter's gradient; returns w."""
        pn = [(n_, p_) for n_, p_ in model.named_parameters() if p_.requires_grad]
        ga = torch.autograd.grad(l_aux, [p_ for _, p_ in pn], retain_graph=True, allow_unused=True)
        loss_main.backward()
        # The encoder is shared by SR and the key head. Compiled backward can supply zeros for unrelated parameters.
        tr_ = [(p_, g_) for (n_, p_), g_ in zip(pn, ga) if n_.startswith(('stem.', 'feat.'))]
        n_pix = math.sqrt(sum(float(p_.grad.float().pow(2).sum()) for p_, _ in tr_ if p_.grad is not None))
        n_aux = math.sqrt(sum(float(g_.float().pow(2).sum()) for _, g_ in tr_ if g_ is not None))
        if a.v6_aux_cap > 0 and n_aux > 0:
            AUXS['w_cap'] = aux_cap_weight(a.v6_aux_cap, n_pix, n_aux)
            anchors['aux']['w_cap'] = AUXS['w_cap']
        w_ = aux_weight(it_)
        add_aux_gradients([p_ for _, p_ in pn], ga, w_)
        AUXS['meas'] = dict(it=it_, aux_trunk_gn=w_ * n_aux, pix_trunk_gn=n_pix, aux_trunk_gn_unit=n_aux,
                            ratio=(w_ * n_aux / n_pix) if n_pix > 0 else None, w=w_,
                            w_cap=AUXS['w_cap'] if math.isfinite(AUXS['w_cap']) else None, n_trunk_params=len(tr_))
        return w_
if WLOSS is not None:
    wloss_anchor = anchors.setdefault('wloss', dict(at=done, params=a.v6_wloss_params, **WLOSS))
    if (any(wloss_anchor[k] != v for k, v in WLOSS.items())
            or wloss_anchor.setdefault('params', 'all') != a.v6_wloss_params):
        p.error('--v6_wloss or --v6_wloss_params differs from the checkpoint configuration')
    wloss_params = [p_ for n_, p_ in model.named_parameters()
                    if a.v6_wloss_params == 'all' or n_.startswith(model.WRITE_LOSS_PREFIXES)]
    wloss_bwd_s = 0.0

    def wloss_norm(grads):
        parts = [g.detach().float().square().sum() for g in grads if g is not None]
        return math.sqrt(float(torch.stack(parts).sum())) if parts else 0.0

    def wloss_timer():
        if dev == 'cpu':
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def wloss_elapsed(timers):
        if dev == 'cpu':
            return sum(end - start for start, end in timers)
        return sum(start.elapsed_time(end) for start, end in timers) / 1000

if RW_ON and 'widen' in anchors:   # the stored trunk layout must be the one this model is built with
    assert RW.parse_gperm(anchors['widen'].get('rw', {}).get('rw_perm') or '') == RW.parse_gperm(a.rw_perm), \
        f"--rw_perm {a.rw_perm!r} differs from this run's widened layout {anchors['widen'].get('rw')}"
if RW_ON and 'rw' not in anchors:   # quota anneal origin (the fork step)
    anchors['rw'] = dict(at=done, q_from=a.rw_q_from, q_to=a.rw_q_to, steps=a.rw_q_steps, sel=a.rw_sel)
PKD = None
if a.pkd_parent:   # frozen parent for RGB distillation (H60): raw weights, eval mode, never trained
    from lv.ckpt import load_eval_model
    assert a.burn_in == 0 and a.spike_start > 1.0 and not a.teacher, '--pkd_parent: dense, no burn-in, no dataset teacher'
    _psha = sha256(a.pkd_parent)
    if 'pkd' in anchors:
        assert anchors['pkd']['sha256'] == _psha, f"--pkd_parent {a.pkd_parent} is not the parent this run started with"
    else:
        anchors['pkd'] = dict(path=a.pkd_parent, sha256=_psha, at=done, w=a.pkd_w, hold=a.pkd_hold, fade=a.pkd_fade)
    PKD, _pck, _plab, _pdone = load_eval_model(a.pkd_parent, dev, 'raw')
    del _pck
    PKD.requires_grad_(False)
    for q_ in PKD.modules():
        if isinstance(q_, ActQ) and bool(q_.ready):
            q_._ready = True
    print('parent distillation from', a.pkd_parent, _plab, _pdone, 'updates, sha256', _psha[:16], flush=True)

    def pkd_weight(it_):
        r_ = it_ - anchors['pkd']['at']
        if r_ < a.pkd_hold:
            return a.pkd_w
        return a.pkd_w * max(0.0, 1.0 - (r_ - a.pkd_hold) / max(a.pkd_fade, 1))
snaps = {int(x) for x in a.snap_at.split(',') if x}
assert a.snap_every >= 0, '--snap_every N >= 0'


def snap_due(it_):
    """An immutable snapshot is written at it_ completed updates: --snap_at, or (r41) a multiple of --snap_every whose
    snapshot does not exist yet (a resume exactly at one does not re-evaluate)."""
    if it_ in snaps:
        return True
    return a.snap_every > 0 and it_ > 0 and it_ % a.snap_every == 0 and not os.path.exists(
        os.path.join(od, f'snap_{it_}.pt'))
sched = lambda it: 0.5 * (1 + math.cos(math.pi * min(max(it - a.sched_from, 0), a.iters - a.sched_from)
                                       / max(a.iters - a.sched_from, 1))) * (1 - 1e-3) + 1e-3
assert a.burn_in >= 0 and (a.burn_in > 0 or not a.burn_in_control), 'burn_in_control needs burn_in > 0'
assert a.burn_in == 0 or a.spike_start > 1.0, 'burn_in: dense training only (forward_spiking does not take a state)'
HD = None
if a.hd:   # rescue #3: the exact-history pairing needs fresh-state windows (no burn-in), dense v4, no other distillation
    from lv import hd as HDL
    assert a.arch == 'v4' and a.burn_in == 0 and a.spike_start > 1.0 and not a.teacher and not a.pkd_parent, \
        '--hd: dense v4, no --burn_in, no --teacher / --pkd_parent'
    _his = HDL.parse_his(a.hd_hi)
    HD = dict(tag=a.hd, his=_his, lo=a.hd_lo, js=HDL.points(_his, a.T, a.hd_lo))
    _hd_rec = dict(tag=a.hd, his=list(_his), lo=a.hd_lo, js=list(HD['js']))
    if 'hd' in anchors:   # a resume must distil the same targets
        assert {k_: anchors['hd'][k_] for k_ in _hd_rec} == _hd_rec, f"--hd targets {_hd_rec} differ from {anchors['hd']}"
    else:
        anchors['hd'] = dict(_hd_rec, at=done, lam=a.hd_lambda, ramp=a.hd_ramp, mask=a.hd_mask)
NB = a.burn_in   # carried-state: windows are NB + T frames (NB = 0: the original T-frame windows, same sample stream)
# hr_from = NB: the dataset builds HR (and teacher) targets for the T scored frames only (same samples, crops and flips;
# the targets equal frames NB.. of the full window)
if a.mix or a.h264_frac:
    from lv.data import MixedWindows
    try:
        ds = MixedWindows(a.data, a.mix, a.vcd_data, a.h264_frac, a.reds_h264_data, T=a.T + NB, crop=a.crop,
                          p_rep=a.p_rep, seed=a.seed * 1000003, flow=a.flow_src if use_flow else '',
                          hr_from=0 if AUXW else NB, codec_root=a.codec_data)
        previous = anchors.setdefault('train_manifests', ds.manifest_sha256)
        if previous != ds.manifest_sha256:
            raise ValueError('training data manifests changed since the checkpoint')
    except (OSError, ValueError, KeyError):
        os.unlink(lock)
        raise
elif HD is None:   # (unchanged; --v6_aux_w: HR of every window frame, the same samples)
    ds = REDSWindows(a.data, T=a.T + NB, crop=a.crop, p_rep=a.p_rep, seed=a.seed * 1000003,
                     flow=a.flow_src if use_flow else '', teacher=a.teacher, hr_from=0 if AUXW else NB)
else:            # same samples; the hd targets are appended last (no RNG draws)
    ds = REDSWindows(a.data, T=a.T + NB, crop=a.crop, p_rep=a.p_rep, seed=a.seed * 1000003,
                     flow=a.flow_src if use_flow else '', teacher=a.teacher, hr_from=NB,
                     hd=dict(tag=HD['tag'], lo=HD['lo'], pairs=tuple(zip(HD['his'], HD['js']))))
# sample i of the whole run is always the same window: update u uses samples u*batch .. u*batch+batch-1
dl = iter(DataLoader(ds, batch_size=a.batch, sampler=range(done * a.batch, 10 ** 9), num_workers=a.workers,
                     pin_memory=True, persistent_workers=a.workers > 0))
dev_clips = [(f'{c}', *load_full(a.data, c, a.dev_frames)) for c in DEV]
dev_clips = [(n, lr, hr, mv) + ((load_flow(a.data, int(n), a.dev_frames, a.flow_src),) if use_flow else ())
             for n, lr, hr, mv in dev_clips]
settle_frame = dev_clips[0][1][:1]
if warm:   # initialise the new layers' quantisers from one training batch, outside the checkpointed step
    with torch.no_grad():   # samples from the far end of the index space, so the training batch stream is unchanged
        items = [ds[10 ** 9 - 1 - j] for j in range(a.batch)]
        lr0 = torch.stack([it_[0] for it_ in items]); mv0 = torch.stack([it_[2] for it_ in items])
        fl0 = torch.stack([it_[4] for it_ in items]).to(dev) if use_flow else None
        model.train(); model(lr0.to(dev), mv0.to(dev), fl0)
    print('new quantisers initialised', flush=True)
log = open(os.path.join(od, 'log.jsonl'), 'a')
t0 = time.time()
t_data = t_step = 0.0; n_t = 0
t_wloss = 0.0
json.dump(dict(training_args(), code_sha=CODE_SHA, job=jid), open(os.path.join(od, 'args.json'), 'w'), indent=1)
log.write(json.dumps(dict(attempt=jid, code_sha=CODE_SHA, resumed_at=done, data=a.data)) + '\n'); log.flush()
last_save = time.time()
print('params', sum(p_.numel() for p_ in model.parameters()), 'train clips', len(ds.ids), flush=True)


def charb(x, y, mask=None):
    err = torch.sqrt((x - y) ** 2 + 1e-6)
    if mask is None:
        return err.mean()
    return (err * mask).sum() / (mask.sum() * x.shape[1]).clamp_min(1)


import copy


def new_ema():
    if AUXW:
        model.aux_out = []
    e_ = copy.deepcopy(model).eval().requires_grad_(False)
    e_._step_c = None
    return e_


def ema_anchor(src_):
    """r41: record (and log) the start of a shadow EMA at the current completed-update count."""
    _prev_es = anchors.get('ema_start')
    anchors['ema_start'] = dict(at=done, decay=a.ema, shadow=True, src=src_, **({'prev': _prev_es} if _prev_es else {}))
    print('shadow EMA started from the raw weights at', done, 'updates (decay', a.ema, ', from', src_, ')', flush=True)
    if EMA_FROM and done != a.ema_from:
        print('WARNING --ema_from', a.ema_from, ': the run starts past it without EMA, EMA starts at', done, flush=True)
    log.write(json.dumps(dict(ema_start=anchors['ema_start'])) + '\n'); log.flush()


ema = None
if v10_fork:
    # Both shadows start their new head at the same zero output as raw.
    head = {'nbr.' + k: v for k, v in model.nbr.state_dict().items()}
    for key in ('ema', 'ema2'):
        if key in ck:
            ck[key] = {**ck[key], **head}
if a.ema > 0 and (not EMA_FROM or (ck is not None and 'ema' in ck) or done >= a.ema_from):
    ema = new_ema()
    if ck is not None and 'ema' in ck:
        if a.v9_nbr:
            load_checked(ema, ck['ema'], 'ema', src, raw=model.state_dict())
        else:
            ema.load_state_dict(ck['ema'], strict=False)
    elif ck is not None or EMA_FROM:   # r41 shadow EMA: from the current (raw) weights at this resume / --ema_from
        ema_anchor('ema_from' if EMA_FROM else src)
ema2 = None
if ema2_saved:
    ema2 = new_ema()
    load_checked(ema2, ck['ema2'], 'ema2', src, raw=ck['model'])


def start_ema2():
    e = new_ema()
    anchors['ema2_start'] = dict(at=done, decay=a.ema)
    row = json.dumps(dict(ema2_start=anchors['ema2_start']))
    print(row, flush=True)
    log.write(row + '\n'); log.flush()
    return e


EMA_SKIP = set()   # id() of raw parameters whose EMA copy is not averaged (r21 frozen steps, r22 pinned out_q)
if OUTQ:
    _fork_ema = float(ema.out_q.step.detach()) if ema is not None else None
    if ema is not None:
        if 'out_q_fixed' in anchors:
            assert torch.equal(ema.out_q.step.detach().cpu(), OUTQ_STORED), 'EMA out_q step changed since it was pinned'
        with torch.no_grad():
            ema.out_q.step.copy_(OUTQ_STORED.to(ema.out_q.step.device))
        assert torch.equal(outq_eff(ema).cpu(), OUTQ_EFF), 'EMA out_q effective step is not exactly --out_q_fixed'
    if 'out_q_fixed' not in anchors:   # first start of the fork: record the pin and what it replaced
        anchors['out_q_fixed'] = dict(value=a.out_q_fixed, stored=float(OUTQ_STORED), effective=float(OUTQ_EFF), at=done,
                                      fork_raw_step=_fork_raw, fork_ema_step=_fork_ema,
                                      fork_raw_effective=abs(_fork_raw) + 1e-6,
                                      fork_ema_effective=None if _fork_ema is None else abs(_fork_ema) + 1e-6,
                                      adam_state_dropped=_dropped)
        print('out_q step pinned at', done, 'updates (raw + EMA): effective', float(OUTQ_EFF), 'stored',
              float(OUTQ_STORED), 'replacing raw', _fork_raw, 'EMA', _fork_ema, flush=True)
    EMA_SKIP.add(id(model.out_q.step))
    @torch.no_grad()
    def outq_clip_frac(lr_, mv_, fl_, amp_):
        """Share of the gathered values (out_q's input) at the +-511 code limit in one no_grad eager dense forward of the
        raw weights on this batch (train mode, all quantisers ready: no state changes; under no_grad LiveVSR4.forward
        never takes the compiled / checkpointed path). The hook exists only during this call."""
        cnt = [0, 0]

        def _hook(mod, inp, out):
            x_ = inp[0].detach().float()
            cnt[0] += int(((x_ / (mod.step.detach().abs() + 1e-6)).round().abs() >= _AMAX).sum())
            cnt[1] += x_.numel()
        from lv import quant as _qm
        h_ = model.out_q.register_forward_hook(_hook)
        fn_ = _qm._LSQ['fn']
        _qm._LSQ['fn'] = _qm._lsq   # plain LSQ here: no new compiles of the standalone compiled _lsq (one per scale g)
        try:
            with amp_():
                model(lr_, mv_, fl_)
        finally:
            h_.remove()
            _qm._LSQ['fn'] = fn_
        return cnt[0] / cnt[1] if cnt[1] else None

    def outq_check(lr_, mv_, fl_, amp_):
        """Assert raw / EMA pinned steps are unchanged; -> the log fields."""
        ok_raw = torch.equal(model.out_q.step.detach().cpu(), OUTQ_STORED)
        ok_ema = ema is None or torch.equal(ema.out_q.step.detach().cpu(), OUTQ_STORED)
        if not (ok_raw and ok_ema) or model.out_q.step in opt.state or model.out_q.step.grad is not None:
            raise AssertionError(f'--out_q_fixed violated: raw {float(model.out_q.step)} '
                                 f'EMA {None if ema is None else float(ema.out_q.step)} stored {float(OUTQ_STORED)} '
                                 f'adam_state {model.out_q.step in opt.state} grad {model.out_q.step.grad is not None}')
        rec_ = dict(out_q_step_effective=float(outq_eff(model)),
                    out_q_clip_frac=outq_clip_frac(lr_, mv_, fl_, amp_) if a.out_q_clip_log else None)
        if ema is not None:
            rec_['out_q_step_effective_ema'] = float(outq_eff(ema))
        return rec_
if a.zero_go_cols and 'zero_go_cols' not in anchors:   # r22: once per fork; later resumes train the columns normally
    from lv.model import LiveVSR4 as _V4
    assert a.arch == 'v4' and type(model) is _V4, '--zero_go_cols: v4 only'
    _g0 = model.stem.conv.out_channels + model.c_r
    _gc = slice(_g0, _g0 + 48)
    assert model.rec_in.conv.in_channels >= _g0 + 48
    _zinfo = dict(at=done, cols=[_g0, _g0 + 48])
    with torch.no_grad():
        for _tag, _mm in [('raw', model)] + ([('ema', ema)] if ema is not None else []):
            _w = _mm.rec_in.conv.weight
            _s0 = _w.abs().flatten(1).amax(1)
            _zinfo[_tag + '_go_col_norm_mean'] = float(_w[:, _gc].flatten(2).norm(dim=(0, 2)).mean())   # per input column
            _zinfo[_tag + '_rest_col_norm_mean'] = float(torch.cat([_w[:, :_g0], _w[:, _g0 + 48:]], 1)
                                                         .flatten(2).norm(dim=(0, 2)).mean())
            _w[:, _gc] = 0
            _zinfo[_tag + '_scale_changed_rows'] = int((_w.abs().flatten(1).amax(1) != _s0).sum())
        _st = opt.state.get(model.rec_in.conv.weight, {})
        _zm = [k_ for k_ in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq') if torch.is_tensor(_st.get(k_))]
        for k_ in _zm:
            _st[k_][:, _gc] = 0
    _zinfo['adam_moments_zeroed'] = _zm
    anchors['zero_go_cols'] = _zinfo
    print('rec_in g_o columns zeroed (raw + EMA + Adam moments):', json.dumps(_zinfo), flush=True)
    if _zinfo['raw_scale_changed_rows'] or _zinfo.get('ema_scale_changed_rows'):
        print('WARNING --zero_go_cols: rec_in rows whose int8 scale changed (their other weights re-round):',
              _zinfo['raw_scale_changed_rows'], _zinfo.get('ema_scale_changed_rows'), flush=True)
if a.theta_init > 0 and 'theta_init' not in anchors:   # once per fork; later resumes keep the learned thresholds
    with torch.no_grad():
        for mm_ in [model] + ([ema] if ema is not None else []):
            for q_ in mm_.modules():
                if hasattr(q_, 'theta') and isinstance(q_.theta, torch.nn.Parameter):
                    q_.theta.data.fill_(a.theta_init)
    anchors['theta_init'] = dict(value=a.theta_init, at=done)
    print('theta initialised to', a.theta_init, 'at', done, 'updates (raw + EMA)', flush=True)
FROZEN_IDS = set()   # id() of the frozen raw parameters (the EMA loop skips them)
if FROZEN:
    _fpn = dict(model.named_parameters())
    FROZEN_IDS = {id(_fpn[n_]) for n_ in FROZEN}
    _pe = dict(ema.named_parameters()) if ema is not None else {}

    def frozen_values():
        return dict(raw={n_: float(_fpn[n_]) for n_ in FROZEN}, ema={n_: float(_pe[n_]) for n_ in FROZEN if n_ in _pe})

    if 'act_step_frozen' not in anchors:   # the fork values (first start); later resumes are checked against them
        _unready = [n_ for n_, m_ in model.named_modules() if isinstance(m_, _QIn) and not bool(m_.aq.ready)]
        assert not _unready, f'--freeze_act_step needs initialised quantisers (fork from a trained snapshot): {_unready}'
        anchors['act_step_frozen'] = dict(frozen_values(), at=done)
        print('charge-input steps frozen at', done, 'updates (raw + EMA)', flush=True)

    def frozen_drift():
        """Largest |value - fork value| over the frozen raw and EMA steps (0.0 = bit-identical)."""
        now, ref_ = frozen_values(), anchors['act_step_frozen']
        return max([abs(now[k_][n_] - ref_[k_][n_]) for k_ in ('raw', 'ema') for n_ in now[k_] if n_ in ref_.get(k_, {})]
                   or [0.0])

    if frozen_drift() != 0.0:
        print('WARNING: frozen steps differ from their fork values on resume:', frozen_drift(), flush=True)
def make_ck(n):
    return dict(model=model.state_dict(), opt=opt.state_dict(), it=n, done=n, args=training_args(), anchors=anchors,
                best=best, best_proto=best_proto, lr_sched=dict(lr=a.lr, sched_from=a.sched_from, iters=a.iters),
                code_sha=CODE_SHA, **({'ema': ema.state_dict()} if ema is not None else {}),
                **({'ema2': ema2.state_dict()} if ema2 is not None else {}),
                **({'rw_quota': rw_quota(n)[0]} if RW_ON else {}))


MEMP = dict(rows=[])
if a.mem_profile and dev == 'cuda':
    torch.cuda.reset_peak_memory_stats()


def mem_row():
    """GPU memory (GiB): peak allocated / reserved since start, and peak allocated since the previous row."""
    if dev != 'cuda':
        return dict(gpu_peak_gb=None)
    r_ = dict(gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
              gpu_reserved_peak_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 3),
              gpu_total_gb=round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 3))
    MEMP['rows'].append(r_['gpu_peak_gb'])
    return r_


start = done
it = done
if ema2 is None and done == ema2_from:
    ema2 = start_ema2()
while True:
    it = done   # number of completed updates; evaluations and checkpoints are labelled with it
    if EMA_FROM and ema is None and it >= a.ema_from:   # r41 --ema_from S reached: the shadow EMA starts here
        ema = new_ema()
        ema_anchor('ema_from')
    snap_now = snap_due(it)
    if snap_now or (it % a.eval_every == 0 and (it > start or start == 0)) or it == a.iters or it == a.halt_at:
        model.eval()
        em = ema if (ema is not None and not EMA_SHADOW) else model
        if RW_ON:   # dev clips are 180x320: the logical quota
            em.set_quota(rw_quota(it)[0])
        q = ev.quality(em, dev_clips, y=False, dev=dev)
        shadow = {}
        if EMA_SHADOW and ema is not None:   # r41: the shadow EMA's dense dev score (same clips / frames / protocol as dev_psnr)
            if RW_ON:
                ema.set_quota(rw_quota(it)[0])
            qe = ev.quality(ema, dev_clips, y=False, dev=dev)
            shadow = dict(ema_dev_psnr=qe['mean_psnr'], ema_dev_clips={k: v['psnr'] for k, v in qe.items() if k != 'mean_psnr'},
                          ema_since=anchors['ema_start']['at'], ema_decay=a.ema)
        if ema2 is not None:
            if RW_ON:
                ema2.set_quota(rw_quota(it)[0])
            qe2 = ev.quality(ema2, dev_clips, y=False, dev=dev)
            shadow.update(ema2_dev_psnr=qe2['mean_psnr'],
                          ema2_dev_clips={k: v['psnr'] for k, v in qe2.items() if k != 'mean_psnr'},
                          ema2_since=anchors['ema2_start']['at'], ema2_decay=a.ema)
        s = ev.settle(em, settle_frame, 30, dev)
        spk = {}
        if a.train_reuse or it / a.iters >= a.spike_start:   # same weights as the dense dev row (EMA when --ema > 0; audit 1805)
            ps_, wk_, ac_ = [], [], []
            for item_ in dev_clips:
                n_, lr_, hr_, mv_ = item_[:4]
                sr_, wk, ac = run_clip_spiking(em, lr_, a.tau, dev, item_[4] if len(item_) > 4 else None)
                ps_.append(float(np.mean(md.psnr_frames(sr_, hr_, False)))); wk_.append(wk); ac_.append(ac)
            _wh = hashlib.sha1()   # identity of the evaluated weights (one object for the dense and the spiking rows)
            for _k, _v in em.state_dict().items():
                _wh.update(_k.encode()); _wh.update(_v.detach().float().cpu().numpy().tobytes())
            spk = dict(spk_psnr=float(np.mean(ps_)), spk_work=float(np.mean(wk_)), spk_active=float(np.mean(ac_)),
                       spk_weights=proto['weights'], eval_weights_sha=_wh.hexdigest()[:16])
            spk['spk_state_raw'] = spk_stats(model)   # r17: step ratios / thresholds of the raw and evaluated weights
            if em is not model:
                spk['spk_state_eval'] = spk_stats(em, 'act_step0_ema')
        model.train()
        rec = dict(it=it, weights=proto['weights'], dev_frames=a.dev_frames, dev_psnr=q['mean_psnr'], **spk,
                   rec_changed_last=(s['rec_changed'][-1] if s['rec_changed'] else None),
                   out_drift_last=(s['out_drift'][-1] if s['out_drift'] else None), dev_clips={k: v['psnr'] for k, v in q.items() if k != 'mean_psnr'},
                   mem_changed_f5=s['mem_changed'][3], mem_changed_f10=s['mem_changed'][8],
                   mem_changed_last=s['mem_changed'][-1], neurons_changed_f5=s['neurons_changed'][3],
                   neurons_changed_last=s['neurons_changed'][-1], **shadow, min=(time.time() - t0) / 60)
        if OUTQ:   # r22: the pinned step of the raw and evaluated weights (clip share: training log rows)
            rec.update(out_q_step_effective=float(outq_eff(model)), out_q_step_effective_eval=float(outq_eff(em)))
        if RW_ON:
            rec.update(rw_quota=rw_quota(it)[0], rw_sel=a.rw_sel)
        if a.mem_profile:
            rec.update(mem_row())
        if q['mean_psnr'] > best:
            best = q['mean_psnr']; is_best = True
        else:
            is_best = False
        ck = make_ck(it)
        save_atomic(ck, os.path.join(od, 'last.pt'), keep_prev=True); last_save = time.time()
        if is_best:
            save_atomic(ck, os.path.join(od, 'best.pt'))
        if snap_now:
            sp = os.path.join(od, f'snap_{it}.pt')
            if not os.path.exists(sp):
                save_atomic(ck, sp); os.chmod(sp, 0o444)
                rec['snapshot'] = dict(path=sp, sha256=sha256(sp))
        print('EVAL', json.dumps(rec), flush=True)   # logged only after the checkpoint is durably on disk
        log.write(json.dumps(rec) + '\n'); log.flush()
        if it >= a.iters:
            break
        if a.halt_at >= 0 and it >= a.halt_at:   # fixed-length fork finished: clean exit 0 (no resubmit)
            print('halt_at reached at', it, 'completed updates -> exit 0', flush=True)
            if a.mem_profile:
                _mp = dict(mem_profile=dict(updates=it - start, **mem_row(), rows_peak_max=max(MEMP['rows'] or [0]),
                                            batch=a.batch, T=a.T, crop=a.crop, amp=a.amp, compile=a.compile,
                                            arch=a.arch, rec_width=a.rec_width, pkd=bool(a.pkd_parent)))
                print('MEMPROFILE', json.dumps(_mp), flush=True); log.write(json.dumps(_mp) + '\n'); log.flush()
            break
        if (time.time() - t0) / 3600 > a.max_hours or (a.stop_at >= 0 and it == a.stop_at and it > start):   # leave before the Slurm limit; the wrapper resubmits
            print('time budget reached at', it, 'completed updates -> exit 3 (resume)', flush=True)
            os.remove(lock); sys.exit(3)
    if FIT:   # r30 recovery: the fit phase decides which parameters train (option A / plain fit: new parts only)
        fit_freeze(it)
    if a.lr_const > 0:   # option A: constant, no cosine
        for g in opt.param_groups:
            g['lr'] = a.lr_const
    elif a.lr_two_group:   # option B (groups in order trunk, new; tags by index: a 1-group load drops extra keys)
        for i_, g in enumerate(opt.param_groups):
            g['tag'] = ('trunk', 'new')[i_]
            g['lr'] = lr_two_group(g['tag'], it - anchors['fit']['at'])
    else:
        for g in opt.param_groups:
            g['lr'] = a.lr * sched(it)
            if 'lr_mult' in g:   # r17: threshold group (--theta_lr_mult)
                g['lr'] = g['lr'] * g['lr_mult']
    td = time.time()
    batch = next(dl)
    batch_hash = hashlib.sha1(batch[0][:, :, :, :4, :4].numpy().tobytes()).hexdigest()[:12]
    if it % a.log_every == 0:   # full batch digest (every tensor) for pairing checks
        # with --burn_in N the HR tensor holds the T scored frames only (dataset hr_from = N; batch_sha_v 2): equal
        # between the carried and control arms of one code version, not comparable to pre-hr_from burn-in logs
        _bh = hashlib.sha1()
        for _t in (batch[:-1] if a.teacher or a.codec_adapter else (batch[:-2] if HD else batch)):   # shared tensors only (teacher / hd
            #                                                                    targets are arm-only)
            _bh.update((_t[:, NB:] if (AUXW and _t is batch[1]) else _t).numpy().tobytes())
        batch_sha = _bh.hexdigest()[:16]
    lr, hr, mv, rep = batch[:4]   # hr: the T scored frames only (dataset hr_from = NB)
    fl = batch[4] if use_flow else None
    codec = batch[-1].to(dev, non_blocking=True) if a.codec_adapter else None
    if NB and a.burn_in_control:   # the control never runs the burn-in frames: drop them before the device transfer
        lr, mv, fl = lr[:, NB:], mv[:, NB:], (None if fl is None else fl[:, NB:])
    fl = fl.to(dev, non_blocking=True) if fl is not None else None
    tch = batch[-1].to(dev, non_blocking=True) if a.teacher else None
    if HD:   # hd targets (appended last by the dataset)
        hdd, hdm = batch[-2].to(dev, non_blocking=True), batch[-1].to(dev, non_blocking=True)
    lr, hr, mv, rep = lr.to(dev, non_blocking=True), hr.to(dev, non_blocking=True), mv.to(dev), rep.to(dev)
    if AUXW:   # whole-window HR for the oracle; the pixel loss scores the T frames as before
        hr_all, hr = hr, hr[:, NB:]
    tc = time.time(); t_data += tc - td
    if RW_ON and a.rw_train_tile:   # r32: spec in, then check the masks this batch gets on every crop and frame
        rwq = rw_quota(it)
        model.set_quota(rwq[0])
        _spec, _tgt = rw_spec(it, rwq[0])
        _spec = _spec[:lr.shape[0]].to(dev)
        model.rec.train_spec = _spec
        _cnt = torch.stack([RW.train_mask(lr[:, t_], _spec, model.rec.train_tile, a.rw_sel == 'uniform')
                            .flatten(1).sum(1) for t_ in range(lr.shape[1])])
        if not bool((_cnt == _tgt).all()):
            raise AssertionError(f'r32 routing mask covers {_cnt.tolist()} px, expected {_tgt} on every crop')
        rw_px = dict(rw_px_target=_tgt, rw_px_share=float(_cnt.double().mean()) / (lr.shape[-2] * lr.shape[-1]))
    elif RW_ON:
        rwq = rw_quota(it)
        model.set_quota(rwq[1])
    frac = it / a.iters
    if a.fullwrite:   # ramp the moving-tile write fraction from 1/2 to 1 over 2k steps after the fork
        model.fw = round(min(1.0, 0.5 + 0.5 * (it - anchors['fw']) / 2000.0) * 20) / 20   # 11 levels (few recompiles)
        if ema is not None:
            ema.fw = model.fw
        if ema2 is not None:
            ema2.fw = model.fw
    spiking = a.train_reuse or frac >= a.spike_start
    pen = a.pen_max if a.train_reuse else a.pen_max * min(1.0, (frac - a.spike_start) / a.pen_ramp) if spiking else 0.0
    amp = lambda: torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(a.amp) and dev == 'cuda')
    log_step = it % a.log_every == 0
    if a.v8_shortcut_drop:
        # Recreate one mask per absolute update, shared by burn-in, scored frames and backward recompute.
        shortcut_rng.manual_seed((a.seed * 1000003 + done) % (1 << 64))
        shortcut_drop = torch.rand(lr.shape[0], generator=shortcut_rng) < a.v8_shortcut_drop
        model.shortcut_mask = shortcut_drop.view(-1, 1, 1, 1).to(dev, non_blocking=True)
    sdrop_args = {}
    if SDROP is not None:
        prob, lo, hi, tile = SDROP
        # An absolute update seed reproduces the mask after resume without consuming the trainer RNG.
        sdrop_rng.manual_seed((a.seed * 1000003 + done) % (1 << 64))
        b, _, _, h, w = lr.shape
        tile = min(tile, max(h, w))
        at = torch.randint(lo - NB, hi - NB + 1, (b,), generator=sdrop_rng)
        drop = torch.rand(b, generator=sdrop_rng) < prob
        if not NB or a.burn_in_control:
            drop &= at > 0   # frame zero already starts from reset state
        selected = drop.nonzero(as_tuple=True)[0].tolist()
        nh, nw = math.ceil(h / tile), math.ceil(w / tile)
        tiles = torch.zeros(b, nh * nw, dtype=torch.bool)
        n_drop_tiles = (nh * nw + 1) // 2
        for j in selected:
            tiles[j, torch.randperm(nh * nw, generator=sdrop_rng)[:n_drop_tiles]] = True
        tiles = tiles.view(b, 1, nh, nw)
        sdrop_args['sdrop'] = {t: ((tiles & (at == t)[:, None, None, None]).to(dev, non_blocking=True), tile)
                               for t in at[drop].unique().tolist()}
        sdrop_frac = len(selected) / b
        sdrop_tile_frac = len(selected) * n_drop_tiles / (b * nh * nw)
    if WLOSS is not None:
        wloss_times = []
        wloss_bwd_time = None
    if spiking:
        with amp():
            if a.rep_tiles_on:   # r24: repeat windows with every tile on, outside the counted work
                sr, dm, w_soft, w_hard, w_act = model.forward_spiking(lr, mv, a.tau, fl, force=rep.bool(), **sdrop_args)
            else:
                sr, dm, w_soft, w_hard, w_act = model.forward_spiking(lr, mv, a.tau, fl, **sdrop_args)
    elif a.codec_adapter:
        with amp():
            sr, dm = model(lr, mv, fl, codec=codec)
        w_soft, w_hard, w_act = None, None, None
    elif WLOSS is not None or sdrop_args.get('sdrop'):
        state = None
        if NB and not a.burn_in_control:
            with amp():
                state = model.burn(lr[:, :NB], mv[:, :NB], fl[:, :NB])
            lr_sr, mv_sr, fl_sr = lr[:, NB:], mv[:, NB:], fl[:, NB:]
        else:
            lr_sr, mv_sr, fl_sr = lr, mv, fl
        with amp():
            if WLOSS is None:
                sr, dm = model(lr_sr, mv_sr, fl_sr, state=state, **sdrop_args)
            else:
                sr, dm, (incoming, trk, *writes) = model(lr_sr, mv_sr, fl_sr, state=state, return_last_input=True,
                                                         write_only=a.v6_wloss_params == 'write', **sdrop_args)
                wloss_start = wloss_timer()
                replay, lr_mask = model.write_loss_replay(lr_sr[:, -1], incoming, trk, hr, WLOSS['margin_db'], *writes)
                hr_mask = F.interpolate(lr_mask.float(), scale_factor=4, mode='nearest')
                l_wloss = charb(replay.float(), hr[:, -1], hr_mask)
                wloss_times.append((wloss_start, wloss_timer()))
                del incoming, trk, writes, replay, hr_mask
        w_soft, w_hard, w_act = None, None, None
    else:
        # NB = 0: one autocast scope, as before. Carried state: burn-in (no gradients) and the scored frames in separate
        # autocast scopes (lv.model.carry_forward). Control: fresh state at the first scored frame (window frames NB..,
        # i.e. clip frames >= NB; NOT the same samples as ordinary T-frame training); its inputs are already sliced.
        sr, dm = carry_forward(model, lr, mv, fl, NB, amp, control=bool(a.burn_in_control))
        w_soft, w_hard, w_act = None, None, None
    if spiking and 'act_step0' not in anchors:   # r17: quantiser steps at the start of spiking training (persisted)
        anchors['act_step0'] = act_steps(model)
        if ema is not None:
            anchors['act_step0_ema'] = act_steps(ema)
    sr = sr.float()
    if a.teacher:
        # distillation : per 16x16 HR tile, copy the causal teacher only where it is closer to the
        # ground truth than the (detached) student; never on repeated-frame windows
        B_, T_ = sr.shape[:2]
        se = ((sr.detach() - hr) ** 2).flatten(0, 1).mean(1, keepdim=True)
        te = ((tch - hr) ** 2).flatten(0, 1).mean(1, keepdim=True)
        gate = (F.avg_pool2d(te, 16) < F.avg_pool2d(se, 16)).float()
        gate = gate * (1 - rep.float()).repeat_interleave(T_)[:, None, None, None]
        gate = F.interpolate(gate, scale_factor=16, mode='nearest').view(B_, T_, 1, *sr.shape[-2:])
        lam = a.kd_lambda * min(1.0, (it - anchors['kd']) / 2000.0)
        e_gt = torch.sqrt((sr - hr) ** 2 + 1e-6)
        e_tc = torch.sqrt((sr - tch) ** 2 + 1e-6)
        l_pix = ((1 - lam * gate) * e_gt + lam * gate * e_tc).mean()
        nonrep = (1 - rep.float()).repeat_interleave(T_).mean()
        kd_cov = dict(kd_cov_eligible=float(gate.mean() / nonrep.clamp_min(1e-6)), kd_cov_overall=float(gate.mean()),
                      kd_lambda=lam)
    else:
        l_pix = charb(sr, hr)
        kd_cov = None
    if dm:
        d = torch.stack(dm[1:], 1) if len(dm) > 1 else torch.stack(dm, 1)   # skip the first update after frame 0
        l_set = (d.mean(1) * rep.float()).sum() / rep.float().sum().clamp_min(1)
    else:
        l_set = torch.zeros((), device=dev)
    hinge = None; work_nr = nr_share = None
    if spiking and a.work_target >= 0 and a.work_nonrep:   # r18: non-repeat batch mean (repeat-count noise removed)
        hinge, work_nr, nr_share = ch.hinge_nonrep(w_hard, w_soft, rep, a.work_target)
    elif spiking and (a.work_target >= 0 or a.train_reuse):   # r17: price only the hard work above the target, soft-surrogate gradient
        hinge = torch.relu(w_hard + (w_soft - w_soft.detach()) - max(a.work_target, 0.0))
    if hinge is not None:
        loss = l_pix + a.settle * l_set + pen * hinge
    else:
        loss = l_pix + a.settle * l_set + (pen * w_soft if spiking else 0.0)
    if a.still_temporal_w:
        l_still = still_temporal_loss(sr, hr)
        loss = loss + a.still_temporal_w * l_still
    aux_st = None
    aux_meas = False
    if AUXW:
        l_rank, aux_st = aux_rank_loss(model, hr_all, NB, collect_stats=log_step)
        model.aux_out = []   # release the scored-frame graph before evaluation, checkpointing or EMA deepcopy
        if AUXS is None:
            loss = loss + a.v6_aux_w * l_rank   # (unchanged)
        else:   # r42: ramped / capped weight; on a measurement update the aux term is added in aux_backward instead
            aux_meas = AUXM and it % max(a.v6_aux_cap_every, 1) == 0 and l_rank.requires_grad
            if not aux_meas:
                loss = loss + aux_weight(it) * l_rank
            aux_st = dict(aux_st, v6_aux_w_eff=aux_weight(it))
    l_hd = None
    if HD:   # rescue #3: (full - k-frame) prediction -> teacher (W_hi - W_lo) on its gain tiles; truncated run detached
        lam_hd = a.hd_lambda * min(1.0, (it - anchors['hd']['at']) / max(a.hd_ramp, 1))
        with amp():   # own autocast scope, after the main forward (its quantisers are all initialised by then)
            trunc_hd = HDL.trunc_last(model, lr, fl, HD['lo'], HD['js'])
        l_hd, hd_stats = HDL.hd_loss(sr, trunc_hd, hdd, hdm, rep, HD['js'], bool(a.hd_mask))
        hd_stats.update(hd_lambda=lam_hd, l_hd=float(l_hd),
                        hd_student_gain_db=HDL.student_gain_db(sr.detach(), trunc_hd, hr, rep, HD['js']))
        loss = loss + lam_hd * l_hd
    l_pkd = None
    if PKD is not None:
        w_pkd = pkd_weight(it)
        if w_pkd > 0:   # unit L1 to the frozen parent's RGB output on the same batch (own causal state from frame 0)
            with torch.no_grad():
                with amp():
                    t_sr = PKD(lr, mv, fl)[0]
            l_pkd = (sr - t_sr.float()).abs().mean()
            loss = loss + w_pkd * l_pkd
    opt.zero_grad(set_to_none=True)
    wl_grads = None
    if WLOSS is not None:
        wl_mask_share = float(lr_mask.float().mean())
        since_fork = it - wloss_anchor['at']
        wl_ramp = WLOSS['w'] * (min(1.0, since_fork / WLOSS['warm']) if WLOSS['warm'] else 1.0)
        wl_cap = wloss_anchor.get('w_cap', float('inf'))
        wl_weight = 0.0
        wl_ratio = None
        wl_fused = False
        if wl_mask_share > 0 and l_wloss.requires_grad:
            wl_sample = it % max(a.v6_aux_cap_every, 1) == 0 or 'w_cap' not in wloss_anchor
            wl_params = [p_ for p_ in wloss_params if p_.requires_grad] if wl_sample else []
            if wl_params:
                wloss_start = wloss_timer()
                wl_grads = torch.autograd.grad(l_wloss, wl_params, retain_graph=True, allow_unused=True)
                wloss_bwd_time = (wloss_start, wloss_timer())
                wloss_times.append(wloss_bwd_time)
                wloss_start = wloss_timer()
                wl_pix = (torch.autograd.grad(l_pix, wl_params, retain_graph=True, allow_unused=True)
                          if AUXW or l_pkd is not None else None)
                wloss_times.append((wloss_start, wloss_timer()))
            elif not wl_sample:
                wl_weight = min(wl_ramp, wl_cap)
                if wl_weight > 0:
                    loss = loss + wl_weight * l_wloss
                    wl_fused = True
    if not (FIT and not FIT['trainable']):   # a frozen fit phase leaves the weights alone
        if aux_meas:   # r42: exact aux / pixel trunk gradient norms, the cap updated, then the aux gradient added
            aux_st['v6_aux_w_eff'] = aux_backward(loss, l_rank, it)
        else:
            loss.backward()
        if wl_grads is not None:
            wloss_start = wloss_timer()
            n_pix = wloss_norm(wl_pix if wl_pix is not None else (p_.grad for p_ in wl_params))
            n_aux = wloss_norm(wl_grads)
            wl_cap = aux_cap_weight(WLOSS['cap'], n_pix, n_aux)
            wloss_anchor['w_cap'] = wl_cap
            wl_weight = min(wl_ramp, wl_cap)
            if wl_weight > 0:
                add_aux_gradients(wl_params, wl_grads, wl_weight)
            wl_ratio = wl_weight * n_aux / n_pix if n_pix else None
            wloss_times.append((wloss_start, wloss_timer()))
            del wl_grads, wl_pix
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if ema is not None:
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                if id(pm) in FROZEN_IDS or id(pm) in EMA_SKIP:   # r21 frozen steps / r22 pinned out_q: EMA copy kept
                    continue
                pe.lerp_(pm, 1 - a.ema)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
    if ema2 is not None:
        with torch.no_grad():
            for pe, pm in zip(ema2.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - a.ema)
            for be, bm in zip(ema2.buffers(), model.buffers()):
                be.copy_(bm)
    if dev == 'cuda':
        torch.cuda.synchronize()
    if WLOSS is not None:
        replay_s = wloss_elapsed(wloss_times)
        if wloss_bwd_time is not None:
            wloss_bwd_s = wloss_elapsed([wloss_bwd_time])
    done += 1
    if ema2 is None and done == ema2_from:
        ema2 = start_ema2()
    step_s = time.time() - tc
    if WLOSS is not None:
        # Estimate fused replay backward from the last sample unless startup or stale timings exceed this step.
        if wl_fused and replay_s + wloss_bwd_s <= step_s:
            replay_s += wloss_bwd_s
        t_wloss += replay_s
    t_step += step_s; n_t += 1
    if time.time() - last_save > a.ckpt_minutes * 60:   # durability between evaluations (resume loses <= N minutes)
        save_atomic(make_ck(done), os.path.join(od, 'last.pt'), keep_prev=True); last_save = time.time()
        log.write(json.dumps(dict(ckpt=done, min=(time.time() - t0) / 60)) + '\n'); log.flush()
    if log_step:
        rec = dict(it=it, l_pix=float(l_pix), l_settle=float(l_set), lr=opt.param_groups[0]['lr'],
                   **(dict(pen=pen, work_soft=float(w_soft), work_hard=w_hard, active=w_act) if spiking else {}),
                   **(kd_cov if kd_cov is not None else {}), sample_hash=batch_hash, batch_sha=batch_sha,
                   data_s=t_data / max(n_t, 1), step_s=t_step / max(n_t, 1), min=(time.time() - t0) / 60,
                   **(dict(batch_sha_v=2) if NB else {}))
        if a.v8_shortcut_drop:
            rec['v8_shortcut_drop_frac'] = float(shortcut_drop.float().mean())
        if SDROP is not None:
            rec.update(v6_sdrop_frac=sdrop_frac, v6_sdrop_tile_frac=sdrop_tile_frac)
        if WLOSS is not None:
            rec.update(l_wloss=float(l_wloss.detach()), v6_wloss_mask=wl_mask_share, v6_wloss_w=wl_weight,
                       v6_wloss_w_ramp=wl_ramp, v6_wloss_w_cap=wl_cap if math.isfinite(wl_cap) else None,
                       v6_wloss_cap_active=wl_weight < wl_ramp and wl_mask_share > 0 and wl_cap < wl_ramp,
                       v6_wloss_grad_ratio=wl_ratio, v6_wloss_extra_s=t_wloss / max(n_t, 1),
                       v6_wloss_step_share=t_wloss / max(t_step, 1e-9))
        if a.still_temporal_w:
            rec['l_still'] = float(l_still.detach())
        if a.train_reuse:
            from lv.gate import model_tile_tau
            rec['tile_threshold'] = float(model_tile_tau(model, a.tau).detach())
        if spiking:   # r17: step ratios, thresholds / cutoffs, hinge
            rec.update(spk_stats(model))
            if hinge is not None:
                rec.update(hinge=float(hinge), work_target=a.work_target)
                if work_nr is not None:
                    rec.update(work_nr=work_nr, nr=nr_share)
            if len(opt.param_groups) > 1 and not a.lr_two_group:
                rec['lr_theta'] = opt.param_groups[1]['lr']
            if a.rep_tiles_on:   # r24: the forced repeat samples' own hard work / active share (None: no repeat in batch)
                rec.update(n_rep=int(rep.sum()), work_rep=model.rep_work, active_rep=model.rep_active)
        if FROZEN:   # r21: 0.0 = every frozen raw / EMA step still bit-identical to its fork value
            rec['frozen_step_drift'] = frozen_drift()
        if OUTQ:     # r22: raises if the pinned raw / EMA out_q step moved or got a gradient / Adam state
            rec.update(outq_check(lr, mv, fl, amp))
        if NB and dev == 'cuda':   # carried-state runs: peak GPU memory so far (2080 Ti fit check)
            rec['gpu_peak_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        if RW_ON and a.rw_train_tile:
            rec.update(rw_quota=rwq[0], **rw_px)
        elif RW_ON:
            rec.update(rw_quota=rwq[0], rw_quota_train=rwq[1], rw_cores_train=rwq[2])
        if PKD is not None:
            rec.update(pkd_w=w_pkd, l_pkd=None if l_pkd is None else float(l_pkd))
        if HD:
            rec.update(hd_stats)
        if aux_st is not None:
            rec.update(aux_st, v6_aux_w=a.v6_aux_w)
        if AUXS is not None and AUXS['meas'] is not None:   # r42: the last trunk gradient-norm measurement
            rec['aux_gn'] = AUXS['meas']
            rec['v6_aux_cap_ratio_sampled'] = AUXS['meas']['ratio']
        if FIT or a.lr_const > 0 or a.lr_two_group:   # r30/r31: the LR actually applied, per group
            rec['lr_groups'] = {g.get('tag', str(i_)): g['lr'] for i_, g in enumerate(opt.param_groups)}
            if FIT:
                rec.update(fit_phase=FIT['phase'], n_trainable=FIT['n_trainable'])
        if a.mem_profile:
            rec.update(mem_row())
            if dev == 'cuda':
                rec['gpu_peak_since_prev_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
                torch.cuda.reset_peak_memory_stats()
        t_data = t_step = t_wloss = 0.0; n_t = 0
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if WLOSS is not None:
        del l_wloss
os.remove(lock)
