# Benchmark protocol

Every model in this repository was scored with the same code on the same frozen frames. Per-clip SHA-256 hashes of the high-res and low-res frames are in [`results/per_clip.csv`](results/per_clip.csv) (hash over the C-order RGB uint8 bytes of all frames), so anyone can check they are scoring the same inputs.

## Task

- ×4 upscaling, 320×180 → 1280×720, 100 frames per clip.
- **Causal:** each output frame is produced before the next input frame is read; no future frames.
- **High-res frames:** a centred 1280×720 crop of the source video, converted to RGB (BT.601 limited-range for untagged YUV).
- **Low-res frames:** MATLAB-style bicubic ×4 downscale of the high-res frames (Keys cubic a = −0.5, half-pixel centres, symmetric edges, antialiased), rounded to uint8.

## Tracks

- **Clean:** the low-res frames as above.
- **H.264 CRF 23:** the low-res frames encoded with x264 (`-preset medium -tune zerolatency -bf 0 -refs 1 -g 30 -sc_threshold 0 -crf 23 -maxrate 1000k -bufsize 1000k`, yuv420p, BT.601 limited range), then decoded. Every model sees the same decoded frames. DeltaSR-C additionally reads the decoder's motion vectors and residual information; other models get only the decoded pixels.
- **REDS4 under CDA-VSR's protocol:** CDA-VSR's own setup (FFmpeg 4.3.8 libx264 medium, 24 fps, GOP 25, no B-frames, CRF 23 capped at 500 kb/s, RGB PSNR, no crop). Our run of CDA-VSR there gives 26.545 dB versus 26.70 dB in its paper.

## Test sets

| Set | Clips | Source | Licence |
|---|---:|---|---|
| Video calls | 6 | Xiph.org derf collection: FourPeople, Johnny, KristenAndSara, vidyo1, vidyo3, vidyo4 (https://media.xiph.org/video/derf/) | Public domain |
| Webcams | 6 | Microsoft VCD talking-head clips (ids in `per_clip.csv`), people and rooms held out from training | CDLA-Permissive-2.0 |
| Doorbells | 5 | Wikimedia Commons home/doorbell camera clips (ids: bear, encounter, fuentes, hilliard, largo) | Public domain on Commons |
| REDS dev | 4 | REDS training clips 240, 245, 250, 255, held out from training as a busy-motion control | REDS terms |
| Webcams (VCD2) | 50 | Microsoft VCD2, 50 people, chosen by a fixed hash order with camera-motion screening and a blind overlap review against the training people and rooms, before any scoring | CDLA-Permissive-2.0 |
| Security cameras (MEVA) | 40 | MEVA ground cameras, 23 cameras at 4 sites, selected the same way | CC BY 4.0 |

## Metrics

- **Y-PSNR:** BT.601 luma (Y = 16 + 65.481 R + 128.553 G + 24.966 B, with R, G, B in [0, 1]), full frame, no border crop, computed per frame and averaged over the 100 frames of a clip, then over the clips of a set.
- **RGB-PSNR** and Y-SSIM (11×11 Gaussian window, σ 1.5) are also listed per clip.
- The scorer is [`tools/score_frames.py`](tools/score_frames.py).

## Compute

`event G per frame` is billions of multiply-adds per output frame, averaged over the clip.

- **DeltaSR / DeltaSR-C:** multiply-adds triggered by neuron events, plus the full cost of every part that does not spike (optical flow for DeltaSR, interpolation, the bicubic skip). Cold starts, still refreshes and I-frame restarts are counted at full dense cost. Video decoding is excluded for every model.
- **Other models:** their full per-frame cost with the same counter. The counter matches BasicVSR++'s published count within 4%.
- **Frame-reuse baselines** (Mobile RRN + frame reuse) skip whole frames whose input changed less than a threshold and refresh every 30 frames.
- On a normal GPU DeltaSR still executes about 112 G per frame; the event count is what an event-driven chip would execute.

## Rival models

Mobile RRN, FRVSR, TecoGAN, CDA-VSR and EDSR-baseline were run from their released weights on the same frames. COMISR and EGVSR are not included: their released weights are trained for blur-downsampling and score below bicubic on these bicubic inputs.

## Statistics

Paired bootstrap of the per-clip difference (DeltaSR-C minus CDA-VSR), resampling whole clips (whole cameras for MEVA), 20,000 resamples, 95% percentile intervals.
