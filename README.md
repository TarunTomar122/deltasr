# DeltaSR: Spiking Video Upscaling with Online Alertness Tuning

[![arXiv](https://img.shields.io/badge/arXiv-2612.07397-b31b1b.svg)](https://arxiv.org/abs/2612.07397) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-tarat122%2Fdeltasr-yellow)](https://huggingface.co/tarat122/deltasr) [![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Spaces-orange)](https://huggingface.co/spaces/tarat122/deltasr) [![One-pager](https://img.shields.io/badge/One--pager-taruntomar122.github.io%2Fdeltasr-blue)](https://taruntomar122.github.io/deltasr/)

**Causal $\times 4$ video super-resolution whose compute follows scene activity, with one run-time alertness setting ($\tau$) that trades quality for compute with no retraining.**

**DeltaSR** upscales each frame as it arrives. It carries features and the previous output from one frame to the next, so an unchanged patch of background can reuse its last result. **Alertness** $\tau$ sets how much a $4\times 4$ patch must change before DeltaSR recomputes it. At $\tau=1$, small changes can wake a patch. Raising $\tau$ reuses more patches, saving work at some cost to image quality. Inside an active patch, each charge neuron has its own learned threshold for when to send an activation update.

**DeltaSR-C** also uses motion and other signals already available from an H.264 decoder. The benchmark commands use `v4` as the model identifier and select these signals with `--flow codec` and the DeltaSR-C checkpoint.

Read the paper on [arXiv:2612.07397](https://arxiv.org/abs/2612.07397) ([PDF](https://arxiv.org/pdf/2612.07397)) or the [interactive one-page summary](https://taruntomar122.github.io/deltasr/).

[![A bear crosses a driveway at night: compute stays low until it moves, and only the tiles it touches spike](docs/figs/bear.gif)](demos/bear.mp4)

*A bear crosses a driveway at night. Left: the 320×180 input. Right: DeltaSR's 1280×720 output with charge spikes overlaid. Event compute stays near 5 G per frame on the empty scene and rises only while the bear moves through.*

---

## Headline results

Each 180×320 input frame becomes a 720×1280 output. Y-PSNR measures the match to the reference frame on the luminance channel (BT.601, full frame, no crop). Higher dB means a closer match. **G per frame** counts billions of multiply-adds for the work triggered by neural events plus dense operations such as optical flow. The same counter charges rivals their full per-frame cost.

### Compressed video (H.264 CRF 23, GOP 30)

DeltaSR-C ($\tau=2$, H.264 decoder motion vectors, still refresh off) vs. **CDA-VSR** (78.7 G per frame, CVPR 2026) and **Mobile RRN** (27.3 G per frame):

| Scene set | Clips | DeltaSR-C (ours) | CDA-VSR (78.7 G/frame) | Mobile RRN (27.3 G/frame) | Compute ratio vs. CDA-VSR |
|---|---:|---|---|---|---:|
| Calls (Xiph) | 6 | **31.89 dB** @ 18.5 G | 31.62 dB | 30.96 dB | 4.3× less |
| Webcams (VCD) | 6 | **38.34 dB** @ 25.9 G | 37.77 dB | 36.89 dB | 3.0× less |
| Doorbells (Wikimedia) | 5 | **37.29 dB** @ 17.3 G | 36.70 dB | 36.18 dB | 4.5× less |
| CCTV (`cctv-meva`) | 40 | **27.62 dB** @ 8.4 G | 27.40 dB | 27.30 dB | 9.4× less |
| Webcams (`webcams-vcd2`) | 50 | **36.56 dB** @ 24.2 G | 36.15 dB | 35.38 dB | 3.3× less |

*(Final 140k checkpoint on calls, webcams, doorbells; 135k checkpoint on `cctv-meva` and `webcams-vcd2`. Paired bootstrap 95% intervals over clips/cameras are strictly positive on all five sets: $+0.22$ [$+0.15$, $+0.31$] dB on 39/40 MEVA clips and $+0.42$ [$+0.32$, $+0.52$] dB on 49/50 VCD2 clips.)*

![Compressed H.264: DeltaSR-C vs. CDA-VSR and other live models, quality vs. compute](docs/paper/figs/frontier_h264.png)

### Clean video ($\times 4$ MATLAB bicubic)

| Scene set | Clips | DeltaSR ($\tau=2$ + refresh) | DeltaSR-C ($\tau=2$ + refresh) | Mobile RRN (27.3 G) | FRVSR (63.6 G) | EDSR-baseline (114.2 G) |
|---|---:|---|---|---|---|---|
| Calls | 6 | 34.11 dB @ 26.1 G | **34.13 dB** @ 25.6 G | 33.55 dB | 33.54 dB | 34.10 dB |
| Webcams | 6 | 42.28 dB @ 33.0 G | **42.41 dB** @ 32.1 G | 41.73 dB | 42.02 dB | 41.84 dB |
| Doorbells | 5 | 40.32 dB @ 20.6 G | 40.37 dB @ 19.9 G | 39.76 dB | 40.63 dB | **40.87 dB** |
| REDS dev (busy) | 4 | **31.48 dB** @ 79.0 G | 31.39 dB @ 78.1 G | 29.71 dB | 29.88 dB | 29.71 dB |
| CCTV (`cctv-meva`) | 40 | **28.18 dB** @ 14.5 G | 28.15 dB @ 14.4 G | 27.91 dB | 27.77 dB | — |
| Webcams (`webcams-vcd2`) | 50 | 39.50 dB @ 49.8 G | **39.90 dB** @ 49.2 G | 39.79 dB | 39.49 dB | — |

![Clean video: DeltaSR across alertness settings vs. other live models, quality vs. compute](docs/paper/figs/frontier_clean.png)

---

## What it is

Fixed-camera video—video calls, desktop webcams, doorbells, security cameras—is mostly still background. Standard live VSR networks still run the same dense convolutions on every pixel of every frame.

This repository provides **DeltaSR** (1.8 M parameters, 8-bit weights, 10-bit activations) and its compressed-stream counterpart **DeltaSR-C**:

- **Causal:** every 720p output frame is emitted before the next 180p input frame is read.
- **Activity-proportional:** on an empty doorbell scene, compute drops to ~5 G per frame and rises to ~13–70 G per frame only while an object moves through the frame.
- **Online alertness tuning:** one run-time alertness setting `--tau` ($\tau \in [1, 8]$) trades quality for compute without retraining. On clean calls, DeltaSR scales from **34.23 dB at 49.5 G per frame** ($\tau=1$) to **33.40 dB at 17.0 G per frame** ($\tau=8$).
- **Real-time on GPU:** with a fused FP16 kernel and CUDA graphs on a single RTX 2080 Ti, spiking DeltaSR runs at **21.5–23.2 ms mean** and **23–26 ms worst** per frame (43–46 fps). Note that a conventional GPU still executes ~112 G per frame densely; the event counts above reflect what event-driven hardware executes.

---

## Quick start

### 1. Install

```bash
cd deltasr
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For `--codec` mode, H.264 bitstream priors (motion vectors, residual magnitude, inter/skip validity, I-frame flag) are extracted via a patched FFmpeg 7.1.3 decoder; see [docs/REPRODUCE.md](docs/REPRODUCE.md) for setup details.

### 2. Set up optical flow

The inference checkpoints are in [release/](release/). Use the [BasicVSR++ REDS4 checkpoint](https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth) for frozen SPyNet optical flow. Set `LV_SPYNET` to that file or save it as `assets/basicvsrpp_reds4.pth`.

### 3. Upscale a video

The input must be 320×180. Add `--make-lr` to downscale a larger video for the clean path.

```bash
# Clean video (DeltaSR or DeltaSR-C with still refresh)
python scripts/upscale_video.py in.mp4 out.mp4 --tau 2

# Compressed H.264 stream (DeltaSR-C: decoder motion vectors + codec priors)
python scripts/upscale_video.py in.mp4 out.mp4 --tau 2 --codec
```

Adjust `--tau` at run time (for example `--tau 1` for maximum quality, `--tau 4` or `--tau 6` for lower event compute).

---

## Live demo

**Try it in your browser, no install:** the [DeltaSR Space on Hugging Face](https://huggingface.co/spaces/tarat122/deltasr) upscales any uploaded video ×4 on a GPU, with the alertness dial, the recomputed-tile overlay and per-run compute savings.

**Run it locally in real time:** upscale your webcam or any video live in the browser, with the spike overlay and the alertness dial:

```bash
./demo/run_demo.sh   # then open http://localhost:8770
```

On an Apple M1 Max, custom Metal kernels that compute only the active tiles run DeltaSR at **31–43 fps** on still-camera
clips (video call, doorbell) and about 12 fps on busy moving-camera video. See [demo/README.md](demo/README.md).

![DeltaSR live demo: wipe between the 180p input and the 720p output, with recomputed tiles in orange](demo/docs/screenshot.png)

---

## Benchmark reproduction

Full instructions for preparing the benchmark inputs, running rivals, verifying the compute counter, and regenerating tables and figures are in [docs/REPRODUCE.md](docs/REPRODUCE.md). See [docs/TRAINING.md](docs/TRAINING.md) to retrain both checkpoints.

**Training compute.** Both released checkpoints were trained on a single 18 GB slice of one NVIDIA H200 (one-seventh of the GPU, MIG `1g.18gb`): about 17 hours for the 100k dense steps, 12.5 hours for the 30k-step spiking phase, and 14 hours for the 10k-step DeltaSR-C fine-tune. That is about 43 slice-hours in total, roughly 6 full-H200 hours. These figures cover the released training runs, not development experiments or benchmark evaluation.

---

## Results summary and honest losses

Where the model wins:
- **Compressed fixed-camera video:** DeltaSR-C beats CDA-VSR across all five compressed fixed-camera benchmarks at $1/3$ to $1/9$ of its compute, while keeping clean-video quality at or above DeltaSR.
- **Clean calls and webcams (small set):** DeltaSR leads at every compute budget from ~17 G per frame (calls) and ~28 G per frame (webcams) upward. On doorbells it leads up to ~31 G per frame.

Where the model does **not** win:
- **Clean webcams with constant gesturing (`webcams-vcd2`, 50 clips):** Mobile RRN reaches 39.79 dB at 27.3 G per frame, beating our 39.90 dB at 49.2 G per frame per unit compute.
- **Very low budgets on very still scenes:** Mobile RRN with change-triggered frame reuse is cheaper on clean `cctv-meva` (27.91 dB at 3.3 G per frame vs. our 28.18 dB at 14.5 G per frame).
- **Busy compressed video (REDS4 under CDA-VSR's protocol):** CDA-VSR leads at 26.55 dB RGB-PSNR vs. our 26.10 dB at similar compute (78.7 vs. 71.1–77.7 G per frame).
- **Clean REDS4 ceiling:** DeltaSR reaches 30.31 dB dense (30.30 dB spiking) on clean REDS4, below TS-Mamba's 30.73 dB at ~112 G per frame.
- **Hardware proxy:** event compute is a measured event multiply-add count (validated within 4% of BasicVSR++'s published count), not measured energy on neuromorphic or FPGA hardware.

---

## Method in short

1. **Architecture (DeltaSR):** Frozen half-resolution SPyNet optical flow (4.9 G per frame, non-spiking), 48-channel encoder, multi-age memory reads (4-group learned-offset read of $t-1$, quarter-pixel gather of previous output, and chained-flow reads at $t-2$ and $t-4$), 12 residual blocks of 80 channels, and a $\times 4$ pixel-shuffle upsampler added to bicubic enlargement.
2. **Charge neurons:** Every convolution input is a 10-bit integer charge neuron that transmits only when its change since the last send exceeds a learned per-channel threshold; receivers accumulate, preserving exact integer-network semantics.
3. **Tile gating and alertness ($\tau$) & still refresh:** $4\times 4$ low-res tiles whose mean absolute change is below $\tau$ (with a one-tile halo) reuse their last output and state. On clean streams, 16 consecutive quiet frames ($\ge 50\%$ inactive tiles) trigger a dense state refresh, eliminating a 4.7–6.5 dB long-clip drift.
4. **Codec-aware variant (DeltaSR-C):** On H.264 streams, decoded list-0 motion vectors replace SPyNet on P-frames, I-frames reset memory (so still refresh is disabled for 8–14% less work), and zero-initialised $1\times 1$ adapters inject residual magnitude, inter/skip validity, and the I-frame flag.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full details and [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for intended use, training data, and evaluation caveats.

---

## Repository map

- `lv/` — Model implementation (DeltaSR and DeltaSR-C), quantisation, charge neurons, tile gating, optical flow, and event compute counter.
- `scripts/` — Inference, training, benchmark evaluation, spike demonstration (`scripts/spike_demo.py`), and table generation (`scripts/paper_tables.py`).
- `docs/paper/` — LaTeX paper source (`main.tex`, `refs.bib`), compiled PDF (`main.pdf`), and figures.
- `docs/onepager/` — Interactive one-page overview (`index.html`).
- `docs/ARCHITECTURE.md` — Architecture specification for DeltaSR and DeltaSR-C.
- `docs/MODEL_CARD.md` — Model card (use cases, datasets, licences, limitations).
- `docs/REPRODUCE.md` — Benchmark and training reproduction guide.
- `bench_scenes/` — Frozen scene manifests and clip lists.
- [`results/`](results/) — Per-frame and per-clip metrics and summary tables. [Benchmark protocol](PROTOCOL.md)
- [`demos/`](demos/) — DeltaSR demonstrations.

---

## Datasets and attribution

Evaluation and training rely on the following public datasets under their respective licences:

- **REDS** (Nah et al., NTIRE 2019) — Public moving-camera VSR dataset (training + REDS dev / REDS4 evaluation).
- **Microsoft VCD & VCD2** — Video Conferencing Dataset, **CDLA-Permissive-2.0** (31 talking-head clips for fine-tuning; 6 held-out webcam clips + 50 VCD2 clips for testing, with people and rooms screened for non-overlap).
- **Xiph.org video conferencing clips** — Public domain (6 call clips).
- **Wikimedia Commons doorbell / home-camera clips** — Public domain (5 doorbell clips).
- **MEVA** (Corona et al., WACV 2021) — **CC BY 4.0** (40 ground-camera clips across 23 cameras and 4 sites).

## Citation

If you use DeltaSR, please cite:

```bibtex
@misc{tomar2026deltasr,
  title         = {DeltaSR: Spiking Video Upscaling with Online Alertness Tuning},
  author        = {Tomar, Tarun},
  year          = {2026},
  eprint        = {2612.07397},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.07397}
}
```

## Licence

DeltaSR is released under the [MIT License](LICENSE). Source datasets and third-party media retain their respective terms.
