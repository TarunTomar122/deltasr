# Scene benchmark

Run commands from the checkout root. New results and assets are ignored by the repo. The benchmark prepares paired inputs from the sources in [manifest.py](manifest.py). The REDS development split is reported separately.

## Setup

Use the PyTorch CUDA venv with matching torchvision. TMP's CUDA extension needs a CUDA toolkit matching that installation, a C++ compiler and Ninja. The optional `fused_graphs` replay uses the repo's Triton and Inductor stack.

```bash
export PY="$PWD/.venv/bin/python"
"$PY" -m pip install scipy opencv-python-headless matplotlib ninja
# TensorFlow is used only for the one-time Mobile RRN conversion.
"$PY" -m pip install tensorflow
mkdir -p runs/logs

bash bench_scenes/download_data.sh calls webcams doorbells gameplay
bash bench_scenes/download_data.sh --fetch-reds reds-dev reds-dev-official

bash bench_scenes/baselines/fetch.sh bicubic edsr mobile-rrn frvsr tecogan
bash bench_scenes/baselines/fetch.sh tmp
```

Allow at least 60 GB for the public originals and prepared pairs, plus the REDS archives if needed. Freeze before running any model. Files are downloaded via curl, hashed in full and decoded with FFmpeg without cadence conversion. A manifest records the source, licence tag, original RGB stream digest, native PTS, centered crop, render metadata and both frame hashes. Prepared REDS and legacy Calm record hashes of the exact local artifacts used. REDS PNGs carry no native timestamps. The original and prepared frame streams are independent of the legacy PIL resize.

Commons currently lists the Fuentes part 1 upload at 1920×1080. Its original is used; the manifest records the dimensions received. Some Commons files are marked for license review. Gameplay sources have no blanket game-content licence. Keep the material in the benchmark workspace. [Commons category](https://commons.wikimedia.org/wiki/Category:Ring_doorbell_camera_footage) · [HD-dSEQUA](https://arete.tele.agh.edu.pl/hd-dsequa/)

TMP uses the official BI_REDS4 checkpoint. If SharePoint blocks curl, stage the author's `BI_degradation_REDS.pth` as `assets/bench_scenes/baselines/tmp.pth`, then rerun the fetch command for its SHA256. A working public equivalent URL can be passed as `TMP_REDS_URL`. The harness validates the architecture, requires strict parameter coverage and records the loaded file's SHA256. It does not switch to the Vimeo model. [TMP checkpoints](https://github.com/xtudbxk/TMP)

The v4 run uses `release/deltasr-130k.pt` and frozen SPyNet from `LV_SPYNET`. The benchmark loads EMA weights and records both hashes. Score the paper operating points with the [reproduction commands](../docs/REPRODUCE.md).

Each scored row resets recurrence at clip start and scores all frames, including frame zero. After warm-up, five replays measure resident CUDA event time and synchronized wall time with host transfers. Reported values are warmed first-frame mean, all-frame mean, p95, and max. Strict FP32 has TF32 disabled. The optional FP16 result uses the fused Triton/CUDA-graph row and checks counting replay outputs against that same path. Neither path sparsifies the dense GPU convolution kernels. MAC counters run out of the timed pass. The CPU tests use synthetic sources.

## v4 still refresh

Refresh is opt-in. Each policy adds a v4 spiking row beside the stock rows. Add `--deployed` to score the same policy on the fused FP16 path and get a matching deployed baseline.

- `--refresh_period N` cold-starts on zero-based frames N, 2N, and so on. The ledger charges the full cold-frame dense MACs on each periodic refresh. `refresh_dense_overhead_macs` records the extra debit beyond the observed sends.
- `--still_refresh N` (also `--refresh N`) cold-starts after N consecutive quiet transitions. A collocated 4×4 LR tile is inactive when its mean RGB absolute change from the previous input is at most one code. A transition is quiet when the inactive fraction reaches `--refresh_frac` (default 0.95). Motion clears the quiet count.
- `--still_refresh N --refresh_mode tile` tracks that same inactivity per tile. After N consecutive inactive transitions, it expands the due tiles by one tile in every direction. It clears the expanded region's carried features, previous output, feature bank, stored flows and charge receivers, forces those tiles on for the current step, and restarts their ages. The usual recurrent convolutions still run over the frame with shared history age and receptive fields crossing the halo, so this approximates a local cold start. The ledger records the number of due and recomputed tiles in `refresh_tiles` and charges their observed sends alongside the normal fixed recurrent work. GPU convolution kernels remain dense.

Every refresh transition enters the flicker score. `refresh_event_macs` sums whole-frame event MACs on refresh frames, including ongoing work on other tiles. Whole-frame still refresh also reports the first motion after a refreshed quiet stretch. Use the baseline's `transitions_by_frame` for same-frame comparisons.

## Outputs

`runs/bench_scenes/<type>/<model>.json` stores frame-level metrics, timing summaries, and operator counts. Strict-FP32 v4 uses the same EMA across dense, forced-all-on, charge-only, tile-only and the tau sweep with learned thresholds. The dense and forced routes must have identical FP32 output stream hashes per clip. Legacy diagnostic NPZs include signed ΔY maps and HR/SR crops selected by GT motion. The automatic crops are motion crops and have no face annotations.

`report/summary.json` holds per-type and equally weighted pooled means, source-clustered paired 95% bootstrap intervals and every paired clip difference. The plots mark individual clips, type or pooled averages, and nondominated points. REDS dev is separate while training overlap for TMP and Mobile RRN is unresolved. Webcams pass the configured decision only when the lower bound on paired Y-PSNR improvement is positive and the upper bound on moving-region temporal MAE change meets the supplied tolerance.

### Convolution ledger at 180×320

| Model | Cold GMAC | Recurrent GMAC |
| --- | ---: | ---: |
| Bicubic | 0 | 0 |
| EDSR baseline | 114.239 | 114.239 |
| Mobile RRN-64 | 27.272 | 27.272 |
| FRVSR | 63.555 | 63.555 |
| TecoGAN | 63.555 | 63.555 |
| TMP | 176.074 | 176.074 |
| CDA-VSR | 118.477 (I) | 76.959 (P) |
| COMISR | 56.369 | 73.201 |
| EGVSR | 51.445 | 51.445 |
| v4 default | 104.385 | 111.914 |

One multiply-accumulate is one MAC. ConvTranspose uses input-grid fan-out. The v4 recurrent convolution total reconciles to **107.002368 G student + 4.9120344 G SPyNet = 111.9144024 G**, with no SPyNet on reset. The student includes the alignment and output heads. Each charge layer reports actual sends × full fan-out, including startup sends. Tile-only counts active fan-out slots with charge disabled. Dense cost includes every convolution slot. Plot axes add equivalent resampling MACs to both event and dense convolution totals, so bicubic has a nonzero cost. Nearest routing, pointwise expressions, memory traffic, and matching are outside the MAC total. The ledger records v4's SAD comparisons and routed values and identifies TMP's CUDA matcher separately. The small CPU TMP wrapper smoke can validate its streaming structure and convolution ledger. Real matching runs only on CUDA.

## Compressed-input track

CDA-VSR's paper applies ×4 downsampling before FFmpeg H.264 encoding. It uses capped CRF 18, 23 and 28 and restricts prediction to I/P frames. The paper specifies neither the downsampling kernel nor the exact preset, VBV, GOP, decoder build, or metadata extraction implementation. This track starts from the benchmark's frozen bicubic LR and sets libx264 medium, zerolatency, one reference, a 30-frame GOP and a 1 Mbit/s cap with a 1 Mbit buffer. It uses the nominal source rate or 30 fps for REDS PNGs, which have no native timestamps. The clean HR is shared across tracks. [CDA-VSR paper §4.1](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Compressed-Domain-Aware_Online_Video_Super-Resolution_CVPR_2026_paper.pdf)

The benchmark builds a pinned FFmpeg 7.1.3 native H.264 decoder. It decodes each encoded clip once to limited-range YUV420 and converts to BT.601 RGB. In the same decode pass it exports I/P flags, signed quarter-pixel vectors, and the absolute difference between motion-compensated and reconstructed luma before deblocking, with zero metadata for intra blocks. Manifests record the encoder arguments, decoder binary hash, clean and decoded RGB hashes, bitstream hash and metadata file hashes. Every model receives the same decoded RGB arrays and clean HR. CDA-VSR additionally receives the codec metadata and resets at every I-frame.

CDA-VSR uses the released `params` and torchvision's modulated deformable convolution. The plot label **4× + H.264** leaves the training downsampling filter unspecified. COMISR uses the official TensorFlow EMA converted to PyTorch. Its training degradation is **Gaussian BD (σ=1.5) + H.264**. It starts from zero state, skips warping on frame zero and scores all frames. EGVSR uses the released **BD (σ=1.5)** perceptual generator at iteration 420000 and starts with zero LR and HR state. Both run without the released five-frame startup reflection. [CDA-VSR weights](https://github.com/sspBIT/CDA-VSR/tree/main/pretrained_models) · [COMISR code](https://github.com/google-research/google-research/tree/master/comisr) · [COMISR degradation](https://openaccess.thecvf.com/content/ICCV2021/papers/Li_COMISR_Compression-Informed_Video_Super-Resolution_ICCV_2021_paper.pdf) · [EGVSR training config](https://github.com/Thmen/EGVSR/blob/master/experiments_BD/EGVSR/001/train.yml)

The CDA-VSR MAC ledger counts the deformable convolution's dense weight application and its bilinear sampling separately. The manifest and CDA-VSR result JSON record decoder time with export enabled, time inside the MV/residual hook, and counts of inter macroblocks, residual subtract/abs operations, MV component writes and metadata bytes. These are CPU measurements on the freeze host. The hook timer has microsecond resolution and covers prediction copies and metadata writes. A 100-frame 180×320 synthetic CRF 23 clip on the local arm64 CPU averaged 0.073 ms/frame in the hook and 0.315 ms/frame in decode with export enabled. The exported payload was 288,001 bytes/frame before tensor conversion. GPU resident timing starts with decoded RGB and codec maps on the device. Transfer timing also uploads those maps for CDA-VSR.

Install TensorFlow for COMISR conversion and use FFmpeg with libx264, a C compiler, make, patch and NASM on x86. Run the existing clean data setup or let the compressed command freeze missing clean pairs. The 100-frame, 180×320 clips add about 138 MB per clip across the three CRFs, plus bitstreams. The HR arrays are hard-linked within the freeze directory.

```bash
"$PY" -m pip install tensorflow scipy opencv-python-headless
bash bench_scenes/baselines/fetch.sh cda-vsr comisr egvsr
bash bench_scenes/codec/build.sh
bash bench_scenes/download_data.sh --compressed calls webcams doorbells gameplay reds-dev
"$PY" -m unittest bench_scenes.test_bench
```

Run the compressed models directly on a CUDA machine:

```bash
for model in bicubic edsr mobile-rrn frvsr tecogan cda-vsr; do
    "$PY" -m bench_scenes.run "$model" calls --crf 23
done
"$PY" -m bench_scenes.run v4 calls --crf 23 --tau 2 --deployed
```

Results go to `runs/bench_scenes/<scene>-crf<crf>/` with per-scene and pooled plots for each CRF. Clean scene results retain their existing directories and report names. The paired checks require identical HR, LR and manifest hashes within a track. CDA-VSR is available on the compressed track because it requires codec metadata.

## CDA-VSR REDS4 and COMISR Vid4 protocols

**REDS4.** CDA-VSR §3.4, §§4.1–4.2, Table 1, and CVPR Supplement §2 specify clips `000`, `011`, `015`, `020`, MATLAB antialiased bicubic ×4 (BI), and FFmpeg 4.3.8 / libx264, medium preset, 24 fps, a fixed 25-frame GOP, no B-frames, and scene-cut detection disabled. The bitrate caps for CRF 18/23/28 are 1000/500/300 kb/s. The CRF 18 example uses a 2000 kb VBV buffer. We apply its 2× cap ratio at CRF 23/28 (1000/600 kb). The command leaves reference count and pixel format to libx264/FFmpeg. An RGB PNG input with FFmpeg 4.3.8 selects 8-bit `yuv444p` in our check. We pin that format, keep the medium preset's reference count, and use the patched decoder's BT.601 limited-range RGB conversion. The decoder extracts actual motion vectors and luma residuals. The model wrappers receive a vector per pixel without a reference index and warp the previous model state.

The released evaluator starts CDA recurrence at frames 0/25/50/75 and scores all 100 frames. Its YAML specifies RGB PSNR/SSIM on quantized 8-bit images with zero border crop. We average frames within each clip, then weight the four clips equally. The CDA paper also reports LPIPS. The local paper columns report PSNR and SSIM. The clean scene is `reds4` and its generated compressed track is `reds4-crf23-cdaproto`. The inputs are regenerated with the repo's MATLAB-compatible resizer and patched decoder. Bitwise parity with the authors' released REDS4 inputs and priors is unverified. [CDA-VSR paper, Table 1](https://arxiv.org/html/2603.07694v1#S3.T1) · [CVPR supplement, §2](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wang_Compressed-Domain-Aware_Online_Video_CVPR_2026_supplemental.pdf) · [Released evaluator](https://github.com/sspBIT/CDA-VSR/blob/5630821e5df4e110878d0caae39bcc53f658e9a9/basicsr/models/video_recurrent_model.py#L303) · [Test YAML](https://github.com/sspBIT/CDA-VSR/blob/5630821e5df4e110878d0caae39bcc53f658e9a9/options/test/test_CDA-VSR_REDS4.yaml) · [Authors' processed-data release](https://github.com/sspBIT/CDA-VSR#dataset-and-pretrained-models)

| CDA-VSR Table 1, REDS4 | RGB PSNR (dB) | RGB SSIM | LPIPS |
| --- | ---: | ---: | ---: |
| CRF 18 | 27.76 | 0.7779 | 0.3251 |
| CRF 23 | 26.70 | 0.7384 | 0.3705 |
| CRF 28 | 25.30 | 0.6869 | 0.4230 |

Table 1 reports 10.8 ms/frame (93 FPS) on an RTX 3090 at 320×180 LR, 3.3 M parameters and 78 GMAC. CDA-VSR's other benchmark is Inter4K (§4.3, Table 2). The paper provides no CDA-VSR Vid4 result. [CDA-VSR paper](https://arxiv.org/html/2603.07694v1)

**Vid4.** COMISR §4.1 uses Gaussian blur (σ=1.5) followed by ×4 decimation (BD) for Vid4 and REDS4. We use the released clean Vid4 PNG pairs. The four clips have 41/34/49/47 frames in order `calendar`, `city`, `foliage`, `walk`. COMISR Figure 1 uses CRF 23 and RGB. Tables 1 and 2 show CRF 15/25/35, with Vid4 reported in Y and RGB and REDS4 in RGB. Their public FFmpeg example uses 10 fps, a CRF 0 H.264 intermediate, then libx264 CRF 25 with preset, GOP, B-frames and pixel format left at defaults. It illustrates the encoding process without specifying the full Figure 1 recipe. Our `vid4-crf23-comisr-causal` track follows that two-pass pattern with CRF 23, 8-bit `yuv444p`, `-bf 0 -refs 1` for causal codec priors, x264's default medium preset and GOP/scenecut, and no bitrate cap. It encodes the full clips and freezes the decoded pixels and priors from a single stream per clip. [COMISR paper, Fig. 1 and §§4.1–4.2](https://openaccess.thecvf.com/content/ICCV2021/papers/Li_COMISR_Compression-Informed_Video_Super-Resolution_ICCV_2021_paper.pdf) · [COMISR encoder example](https://github.com/google-research/google-research/blob/5b09c22d73a9d35eb6c5d2a99b95677a45053466/comisr/README.md#creating-compressed-frames)

COMISR's released Vid4 scorer excludes the first and last two frames after streaming inference. It center crops each HR dimension to the largest multiple of 32 at least 16 pixels smaller than the original dimension, then measures BT.601 Y PSNR and a 7×7 uniform-window Y SSIM with the SR frame's Y range. For Vid4 the top/bottom shave is 16 pixels and the left/right shave is 8 pixels for 720-wide frames or 16 for City. The JSON `paper_quality` fields at clip and scene level use that scorer. The JSON also retains the harness's uncropped, all-frame Y and RGB metrics. The Vid4 paper columns include the released Y convention and cropped RGB metrics for comparison with Figure 1. [COMISR evaluation loop](https://github.com/google-research/google-research/blob/5b09c22d73a9d35eb6c5d2a99b95677a45053466/comisr/inference_and_eval.py#L236) · [Metric implementation](https://github.com/google-research/google-research/blob/5b09c22d73a9d35eb6c5d2a99b95677a45053466/comisr/metrics.py#L69)

The manifest command downloads the two Vid4 archives automatically. No dataset redistribution licence was located. Cite Liu and Sun for the scenes and COMISR for these PNG pairs. Confirm permissions before redistributing the frames or derived media. [Vid4 HR ZIP](https://storage.googleapis.com/gresearch/comisr/data/vid4_hr.zip) · [Vid4 BD ×4 ZIP](https://storage.googleapis.com/gresearch/comisr/data/vid4_lr_4x.zip)

### Prepare REDS4 and Vid4

Place the REDS4 PNG ground truth under `assets/data/REDS4/gt` or set `REDS4_GT` to its directory.

```bash
export PY="$PWD/.venv/bin/python"
mkdir -p runs/logs
bash bench_scenes/baselines/fetch.sh bicubic cda-vsr mobile-rrn frvsr
bash bench_scenes/codec/build.sh

# FFmpeg needs the libx264 development library visible to pkg-config.
# Reuse an existing 4.3.8 encoder by exporting CDA_FFMPEG first.
if [[ -z ${CDA_FFMPEG:-} ]]; then
    cda_build=$(mktemp -d)
    curl -fsSL https://ffmpeg.org/releases/ffmpeg-4.3.8.tar.xz -o "$cda_build/ffmpeg-4.3.8.tar.xz"
    (cd "$cda_build" && printf '%s  %s\n' \
        103fd01f78c596c4c974ddf180dabaf149a86d234988895a0e566a5ff4afa444 ffmpeg-4.3.8.tar.xz | sha256sum -c -)
    tar -xJf "$cda_build/ffmpeg-4.3.8.tar.xz" -C "$cda_build"
    (cd "$cda_build/ffmpeg-4.3.8" && \
        ./configure --disable-x86asm --disable-autodetect --disable-everything --disable-doc \
        --disable-debug --disable-ffplay --disable-ffprobe --disable-network --enable-gpl \
        --enable-libx264 --enable-encoder=libx264 --enable-demuxer=rawvideo,mov \
        --enable-decoder=rawvideo,h264 --enable-muxer=mp4 --enable-protocol=file,pipe \
        --enable-filter=scale,format && make -j 4 ffmpeg)
    export CDA_FFMPEG="$cda_build/ffmpeg-4.3.8/ffmpeg"
fi
bash bench_scenes/download_data.sh --compressed --crf 23 --encoder "$CDA_FFMPEG" \
    --reds4-gt "${REDS4_GT:-assets/data/REDS4/gt}" reds4 vid4

CKPT=release/deltasr-130k.pt
for scene in reds4 vid4; do
    for model in bicubic mobile-rrn frvsr cda-vsr; do
        "$PY" -m bench_scenes.run "$model" "$scene" --crf 23
    done
    "$PY" -m bench_scenes.run_reuse mobile-rrn "$scene" --crf 23 --thresholds 1 --refresh 30
    "$PY" -m bench_scenes.run v4 "$scene" --crf 23 --checkpoint "$CKPT" --tau 1
done
```

Drop `--crf 23` for clean inference with v4 (SPyNet), Mobile RRN (both modes), FRVSR, and bicubic. The compression prep already writes the clean pairs. Compare the compressed `cda-vsr.json` scene aggregate with 26.70 dB / 0.7384 on REDS4. A gap can reflect differences in the source streams, prior extraction or inference implementation. The comparison with other models uses identical decoded inputs. Results live under `runs/bench_scenes/{reds4-crf23-cdaproto,vid4-crf23-comisr-causal}/`.

## Access stubs

- **PEViD-HD.** Request FTP access, accept research use with attribution, and select one distinct eligible indoor recording for walking, stealing, bag drop, and fighting. Group simultaneous views by event. [EPFL](https://www.epfl.ch/labs/mmspg/downloads/pevid-hd/)
- **VIRAT Ground 2.0.** Each person accessing the dataset signs the usage agreement. Select the first eligible original for each of the first five sorted distinct site IDs. [VIRAT](https://viratdata.org/)
- **CityFlow.** Request AI City Track 1 access. Select c001, c006, c010, c016 and c017, requiring 1280×720 or better and recording any camera substitution and site cluster. [AI City](https://www.aicitychallenge.org/ai-city-challenge-dataset-access/)

```bash
"$PY" -m unittest bench_scenes.test_bench -v
```
