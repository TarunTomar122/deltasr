# Train DeltaSR and DeltaSR-C

Run the commands from the repository root in Bash. Use a CUDA PyTorch environment for the training recipe and install [requirements.txt](../requirements.txt). Training used an NVIDIA H200 1g/18 GB slice, BF16 convolution autocast and FP32 weights. CPU can run small correctness checks. CUDA and Triton are required for the fused deployed benchmark. Install FFmpeg, FFprobe, a C compiler and Make for data preparation.

## Prepare the training inputs

Download the REDS training and validation sharp and ×4 bicubic archives from the [REDS dataset](https://huggingface.co/datasets/snah/REDS). The four filenames below match the prep script. Download the [BasicVSR++ REDS4 checkpoint](https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth) for SPyNet. Its SHA-256 is `db622b2fd4caae0a4c63ab5e54f1cfef7a62a0f3b8ad101aba2eae068d928549`.

```bash
export LV_SPYNET="$PWD/assets/basicvsrpp_reds4.pth"
REDS="$PWD/assets/reds"
VCD="$PWD/assets/vcd-train"
VCD_RAW="$PWD/assets/vcd-raw"
VCD_AUDIT="$PWD/assets/vcd-split-audit"
CODEC="$PWD/assets/codec-crf23-train"

mkdir -p assets/reds-zips
for part in train_sharp train_sharp_bicubic val_sharp val_sharp_bicubic; do
    curl -fL --retry 3 "https://huggingface.co/datasets/snah/REDS/resolve/main/$part.zip" \
        -o "assets/reds-zips/$part.zip"
done
python scripts/prep_reds.py assets/reds-zips "$REDS"
python scripts/prep_flow.py "$REDS" "$LV_SPYNET"

bash bench_scenes/codec/build.sh
python -m scripts.prep_still download --raw "$VCD_RAW"
python -m scripts.prep_still audit --raw "$VCD_RAW" --out "$VCD_AUDIT"
```

The preparer assigns REDS validation clip IDs 240–269. Training uses 262 of the 270 clips. It excludes REDS4 IDs 000, 011, 015 and 020 and development IDs 240, 245, 250 and 255.

VCD preparation needs the selection file tied to the audit hash. For a new split, use the generated contact sheet to set every `keep` decision and add pseudonymous person, room and take group labels for the six holdouts and eligible clips. Exclude people, rooms and takes shared with the holdouts. The published split has 31 training clips. The exact 31-clip decision file and its source audit were unavailable in the release sources.

```bash
python -m scripts.prep_still vcd --raw "$VCD_RAW" --audit "$VCD_AUDIT" \
    --review "$VCD_AUDIT/review.json" --out "$VCD" --seed 61 --device cuda
python -m scripts.prep_still codec --reds "$REDS" --vcd "$VCD" --out "$CODEC"
```

The codec preparer freezes CRF 23 I/P video for both domains and stores decoder motion vectors, luma residual magnitude, block validity and the I-frame flag. Clean input arrays retain their SPyNet flow.

## DeltaSR: 0 to 130,000 updates

Run the stages in order. `--halt_at` stops at an absolute completed-update count while preserving the learning-rate schedule horizon. The same run directory resumes from its checkpoint with Adam state and the absolute batch offset. The fork helper verifies the parent snapshot digest against the training log before staging a copy. Start with unused run names.

```bash
arch=(--arch v4 --c_f 48 --n_feat 2 --c_r 80 --n_rec 12 --c_o 32 --ages 2,4 --quant 1)
base=("${arch[@]}" --data "$REDS" --batch 8 --T 15 --crop 64 --p_rep 0.2 \
      --settle 0.002 --tau 1 --seed 0 --workers 8 --eval_every 2500 --compile 1 --amp 1)

# Dense training, 0–25k. The initial cosine has a 100k horizon.
python scripts/train.py --name deltasr-base "${base[@]}" --lr 0.0004 \
    --iters 100000 --dev_frames 30 --snap_at 10000,25000 --halt_at 25000

# Dense continuation, 25k–100k. Use the continuous 600k-horizon cosine and start EMA.
python scripts/train.py --name deltasr-base "${base[@]}" --lr 0.0003414799349 \
    --sched_from 25000 --iters 600000 --ema 0.999 --dev_frames 100 \
    --snap_at 30000,35000,40000,45000,50000,100000 --halt_at 100000

# Spiking continuation, 100k–130k. Preserve Adam and EMA and use a 30k cosine tail.
python scripts/fork_pair.py runs/deltasr-base/snap_100000.pt runs/deltasr-base/log.jsonl \
    deltasr-spiking - '' '' ''
python scripts/train.py --name deltasr-spiking "${base[@]}" --lr 0.000327359 \
    --sched_from 100000 --iters 130000 --ema 0.999 --dev_frames 100 \
    --snap_at 110000,120000,130000 --halt_at 130000 \
    --spike_start 0.7692307 --pen_max 0.002 --pen_ramp 0.015384615 \
    --theta_init 1.5 --theta_lr_mult 1 --work_nonrep 1 \
    --work_target 0.7816 --freeze_act_step 1 --rep_tiles_on 0
```

The dense stages use Adam (β 0.9, 0.99) and Charbonnier reconstruction loss on every frame. In 20% of training windows, the same low-resolution frame is shown 15 times. Every output in those windows is scored against the same high-resolution target. This gives the recurrent model practice keeping a static scene steady.

### What the repeated-frame stability penalty measures

The trainer flag `--settle` sets the weight of an optional penalty on changes to the model’s internal memory when it sees the same frame repeatedly. The older training comparison used three weights: 0 for reconstruction loss alone, 0.002 for a small penalty and 0.01 for a larger penalty. The flag changes the strength of this extra loss. The repeated-frame inputs still contribute to the reconstruction loss.

The published DeltaSR launch supplied `--settle 0.002`. The included v4 forward passes return no memory-change terms, so the extra loss is zero for this architecture. The repeated-frame windows still train the model through the reconstruction loss. During inference, **still refresh** periodically rebuilds the recurrent state after a quiet stretch to limit drift. [Architecture](ARCHITECTURE.md)

### Charge thresholds and compute penalty

The spiking stage enables charge and tile gating from update 100k. The penalty coefficient rises from zero to 0.002 over 2,000 updates. Its hinge applies above 0.7816 of dense work on non-repeated windows, with gradients through the soft send surrogate. Learned thresholds start at 1.5 activation codes. The training gate is τ=1. Repeated windows use zero tile work, and convolution input quantiser scales are frozen for the spiking stage. The exported weights use EMA 0.999. In the included trainer, `ema_dev_psnr` records the EMA validation score when EMA starts on resume.

## DeltaSR-C: 130,000 to 140,000 updates

Start from the 130k EMA weights with fresh Adam. The training draws are 50% REDS and 50% VCD, with CRF 23 inputs selected on half the draws. Use 100-frame windows, batch 2, 64×64 LR crops and seed 61. Train only the two zero-initialised codec adapters for 500 updates, then train all weights at constant LR 0.00005. The published training saved and resumed at 132.5k. Use Charbonnier reconstruction alone. The 132.5k, 135k and 137.5k snapshots correspond to comparison rows in the paper.

```bash
python scripts/fork_pair.py runs/deltasr-spiking/snap_130000.pt runs/deltasr-spiking/log.jsonl \
    deltasr-codec - '' '' ''
for stop in 132500 140000; do
    python scripts/train.py --name deltasr-codec "${arch[@]}" \
        --data "$REDS" --vcd_data "$VCD" --codec_data "$CODEC" \
        --mix reds:0.5,vcd:0.5 --h264_frac 0.5 --codec_adapter 1 --init_from_ema 1 \
        --batch 2 --T 100 --crop 64 --seed 61 --workers 6 --burn_in 0 \
        --settle 0 --p_rep 0 --tau 1 --amp 1 --compile 0 --fit_new 500 --pen_max 0 \
        --lr 0.00005 --lr_const 0.00005 --sched_from 130000 --iters 140000 --halt_at "$stop" \
        --ema 0.999 --eval_every 2500 --snap_every 2500 --dev_frames 100
done

python -m scripts.export_checkpoint runs/deltasr-spiking/snap_130000.pt runs/export/deltasr-130k.pt
python -m scripts.export_checkpoint runs/deltasr-codec/snap_140000.pt runs/export/deltasr-c-140k.pt
```

The commands export to a separate directory to preserve the published weights and checksums. All three stages ran on a single NVIDIA H200 MIG slice (`1g.18gb`, one-seventh of the GPU, 18 GB): dense 0–100k took about 17 hours (0.61 s per update), the spiking phase 100k–130k about 12.5 hours (about 40 updates per minute), and the DeltaSR-C fine-tune 130k–140k about 14 hours. That is about 43 slice-hours in total, roughly 6 full-H200 hours. Exact software versions for the historical runs were not recorded. The [validation figure](figs/curves.png) plots the recorded points in [validation.csv](../results/training/validation.csv). The legend identifies the evaluation window and weights for each point. EMA weights are an exponential moving average of the training weights. The trainer writes JSON Lines metrics under `runs/<name>/log.jsonl` for new runs, and [plot_curves.py](../scripts/plot_curves.py) plots them.

## Ablations and figures

- **Dense/spiking REDS4 comparison.** Stage the official REDS4 PNG pairs under `assets/data/REDS4/lq/<clip>/` and `assets/data/REDS4/gt/<clip>/`. Fork the 100k snapshot to `deltasr-dense` and run the spiking-continuation command with the same schedule, omitting the flags from `--spike_start` onward. Evaluate with `python scripts/reds4_once.py --data "$REDS" --ack dev-only-selection --tag dense-spiking`. The dense model is the 130k dense control and the spiking model uses the released 130k weights.
- **Fine-tuning controls.** Prepare REDS pixel-only compressed arrays with `python -m scripts.prep_still reds-h264 --reds "$REDS" --out assets/reds-h264 --seed 61 --device cuda`. Fork the same 130k EMA source separately for each arm. In the codec training command, replace `--codec_data "$CODEC" --codec_adapter 1` with `--reds_h264_data assets/reds-h264`, and omit `--fit_new 500` and `--lr_const 0.00005`. For the reconstruction-only control use `--compile 0`. The gated control adds `--train_reuse 1 --still_temporal_w 0.10 --pen_max 0.002 --work_target 0`. Score both with optical flow on the clean and compressed inputs described in [REPRODUCE.md](REPRODUCE.md).
- **Timing and work.** The benchmark's `--deployed` option enables fused FP16 inference with CUDA graphs. [price90.py](../scripts/price90.py) and [calib_work.py](../scripts/calib_work.py) measure quality and work at specified thresholds and calibrate the non-repeat target.
- **Alertness, still refresh, frame reuse and compressed-protocol rows.** Use [REPRODUCE.md](REPRODUCE.md) and the [published ablation values](../results/ablations.csv). Use [paper_figures.py](../scripts/paper_figures.py) for the paper figures and [spike_demo.py](../scripts/spike_demo.py) for the demo frames.
