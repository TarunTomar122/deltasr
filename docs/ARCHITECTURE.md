# Architecture: DeltaSR and DeltaSR-C

This document describes the final causal spiking video super-resolution architecture (**DeltaSR**) and its compressed-domain variant (**DeltaSR-C**). Both upscale a live $180\times 320$ stream $\times 4$ to $720\times 1280$, emitting frame $t$ before frame $t+1$ is read.

---

## 1. End-to-end data flow

```
Low-res frame t (3 x 180 x 320)
   │
   ├─► Tile gating (4x4 tiles, run-time threshold tau, 1-tile halo)
   │       └─► inactive tiles reuse last output & recurrent state
   │
   ├─► Motion estimation:
   │       • DeltaSR:     frozen half-res SPyNet (4.9 G/frame, non-spiking)
   │       • DeltaSR-C:    H.264 decoder list-0 motion vectors on P-frames (0 G flow);
   │                      I-frames reset recurrent memory (counted dense)
   │
   ├─► Encoder: 3x3 stem + 2 residual blocks (48 channels)
   │
   ├─► Multi-age memory reads:
   │       • t-1 features: warped by flow -> offset head predicts 4 groups of
   │                       learned offsets + confidence weights (80 ch = 4 x 20)
   │       • t-1 output:   quarter-pixel gather along 4x flow, pixel-unshuffled (48 ch)
   │       • t-2 & t-4:    sampled once from stored feature bank along chained flows,
   │                       projected via zero-initialised 1x1 layers (32 ch each)
   │       • [DeltaSR-C]    zero-init 1x1 adapters inject [|residual|/255, validity, I-flag]
   │                       into alignment head and reconstruction input
   │
   ├─► Reconstruction trunk: 12 residual blocks (80 channels)
   │       └─► every convolution input is a 10-bit charge neuron (int8 weights)
   │
   ├─► Upsampler: two 2x pixel-shuffle stages + final conv
   │       └─► added to bicubic x4 enlargement of frame t
   ▼
High-res frame t (3 x 720 x 1280)
```

- **Parameters:** 1.8 M weights.
- **Quantisation:** 8-bit weights and 10-bit activations from the first training step (quantisation-aware training).

---

## 2. Core components of DeltaSR

### Optical flow (DeltaSR)
A frozen SPyNet operates at half resolution to compute backward optical flow from frame $t$ to frame $t-1$, costing **4.9 G per frame** (non-spiking). On tiles whose input did not change, the flow is zeroed so static regions remain locked.

### Encoder and multi-age memory reads
A lightweight encoder (stem plus 2 residual blocks, 48 channels) extracts features from frame $t$.

The recurrent state stores unwarped 80-channel reconstruction features from recent frames, the previous displayed high-resolution output, and the masked per-frame flows:

1. **Previous frame ($t-1$) 4-group alignment:** The stored $t-1$ features are warped by the current flow and concatenated with current encoder features. A two-layer alignment head predicts per-pixel residual offsets and confidence weights for 4 feature groups (20 channels each).
2. **Previous output gather:** The previous high-resolution output is sampled at quarter-pixel resolution along the $\times 4$ flow and pixel-unshuffled into 48 channels.
3. **Older frames ($t-2$ and $t-4$):** Stored per-frame flows are chained to compute composed displacements back 2 and 4 frames. Each stored bank entry is sampled once from where it was originally computed (never repeatedly re-warped) and projected through a zero-initialised $1\times 1$ layer, masked where the path leaves the frame or predates a reset.

### Reconstruction trunk and upsampler
Concatenated encoder features, aligned $t-1$ features, gathered previous output, and $t-2$ / $t-4$ bank reads enter a trunk of **12 residual blocks with 80 channels**. Two pixel-shuffle stages ($\times 2$ each) and a final convolution predict a high-resolution residual added to a bicubic $\times 4$ enlargement of the input frame.

---

## 3. Charge neurons

Every convolution input is wrapped in a quantised **charge neuron** on the layer's 10-bit integer code grid:

- Each neuron stores the last integer code $r_{t-1}$ held by its downstream receivers.
- On frame $t$, it compares its new quantised code $q_t$ against $r_{t-1}$: $d = q_t - r_{t-1}$.
- It transmits $d$ only when $|d| \ge k_c$, where $k_c$ is a learned per-channel threshold.
- Downstream receivers accumulate incoming deltas ($r_t = r_{t-1} + d$), so the convolution output equals the underlying integer network whenever a spike is sent, and triggers zero multiply-adds when the neuron is silent.

During the final 30k steps of training, the hard send decision is used in the forward pass with a sigmoid surrogate gradient, allowing per-channel thresholds to be learned jointly under a small work penalty. On busy REDS video, learned charge neurons cut work to ~73% of dense cost while staying within 0.015 dB of dense (30.296 vs. 30.311 dB on REDS4).

---

## 4. Tile gating and online alertness $\tau$

Input frames are divided into $4\times 4$ low-resolution tiles. For each tile, the model computes the mean absolute change (in 8-bit pixel codes) relative to the input frame when that tile was last computed:

- Tiles with change $< \tau$ are marked inactive.
- Active tiles are dilated by a **one-tile halo** so convolutions around moving regions have full spatial context.
- All remaining inactive tiles are skipped: they emit no spikes and reuse their previous output and recurrent state.

Because $\tau$ is purely an inference-time input threshold, it can be adjusted on the fly with no retraining. Example sweep on clean video calls (DeltaSR + still refresh):

| $\tau$ | Y-PSNR (dB) | Event compute (G per frame) |
|---:|---:|---:|
| 1 | 34.23 | 49.5 |
| 2 | 34.11 | 26.1 |
| 3 | 34.01 | 22.8 |
| 4 | 33.91 | 21.0 |
| 6 | 33.67 | 18.6 |
| 8 | 33.40 | 17.0 |

---

## 5. Still refresh

On long static scenes, subtle lighting drift or sensor noise below $\tau$ can cause recurrent memory to drift over time (without refresh, frames 50–99 of clean calls fell 4.7–6.5 dB below frames 5–19).

**Rule:** After **16 consecutive quiet frames** (defined as $\ge 50\%$ of tiles inactive), the recurrent state is rebuilt from the current frame.
- Refresh frames are counted at full dense cost in the event compute ledger.
- On busy moving-camera video (REDS), the quiet condition is never triggered and still refresh never fires.

---

## 6. Codec-aware variant (DeltaSR-C)

When upscaling an H.264 stream, DeltaSR-C consumes bitstream priors exported by a patched FFmpeg 7.1.3 decoder (the same priors used by CDA-VSR):

1. **List-0 motion vectors (quarter-pel):** Replace SPyNet on P-frames, eliminating the 4.9 G per frame optical-flow cost. Swapping SPyNet for decoder motion vectors alone (even with no retraining) reduces work by 7–16% while changing PSNR by $\le 0.03$ dB.
2. **I-frame memory reset:** On I-frames, recurrent memory resets cleanly (counted dense). Because GOP 30 streams already reset every 30 frames, still refresh is turned off on compressed streams, preserving identical quality with **8–14% less work** (e.g., calls: 31.63 dB at 18.9 G per frame vs. 31.63 dB at 21.7 G per frame with refresh).
3. **Zero-initialised $1\times 1$ codec adapters:** A 3-channel map—residual magnitude ($|\text{residual}| / 255$), inter/skip block validity, and the binary I-frame flag—is fed through two zero-initialised $1\times 1$ convolutions into the alignment head and the reconstruction input. Zero initialisation preserves DeltaSR behaviour at the start of fine-tuning and keeps clean-video quality intact when codec priors are absent.

---

## 7. Compute accounting and runtime

- **Event compute (G per frame):** Multiply-adds triggered by spikes across all spiking layers plus the full dense cost of every non-spiking layer (SPyNet when used, codec adapters, interpolation, heads), with cold starts, I-frame restarts, and still refreshes counted dense. Video decoding is excluded for all models.
- **Dense GPU cost:** ~112 G per frame on a conventional GPU.
- **Measured GPU speed:** On one RTX 2080 Ti with a fused FP16 neuron kernel and CUDA graphs, spiking DeltaSR runs at **21.5–23.2 ms mean** and **23–26 ms worst** per frame (**43–46 fps**).
