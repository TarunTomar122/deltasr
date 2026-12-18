# DeltaSR live demo

No Mac handy? Try DeltaSR in the browser on the [Hugging Face Space](https://huggingface.co/spaces/tarat122/deltasr) (upload a video, GPU-backed).

Live ×4 upscaling (320×180 → 1280×720) of your webcam or any video, in the browser, with one recurrent DeltaSR stream
running locally.

![DeltaSR live demo](docs/screenshot.png)

## Run

```bash
./run_demo.sh            # or: python server.py
```

Then open the printed URL (default `http://localhost:8770`).

Requirements:

- The DeltaSR repository. The demo finds it as its parent folder (it lives at `demo/`) or from `DELTASR_REPO`.
- SPyNet weights from the [BasicVSR++ REDS4 checkpoint](https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth),
  at `assets/basicvsrpp_reds4.pth` in the repository or set with `LV_SPYNET`.
- Python 3.11+ with `requirements.txt` installed. `run_demo.sh` uses `.venv/bin/python` if present, else `$PYTHON` or `python3`.
- FFmpeg is not needed: the browser decodes the video.
- The Sparse path uses Metal kernels and needs an Apple Silicon Mac. On other machines, choose Dense or Exact (`--device cuda` or `cpu`).

Options: `--port`, `--tau` (initial alertness), `--device mps|cuda|cpu`, `--quality` (output JPEG quality),
`--no-compile`, `--gpu-flow`, `--checkpoint`.

## Use

- **Source:** camera, a video file (pick or drop mp4 / webm / mov), or a direct video URL (fetched through the local server).
- **Downscale:** squeezes the source to 320×180 (centre crop to 16:9) and starts DeltaSR. Press again to see the original.
- **Wipe / Side by side:** the 180p input (bicubic or raw pixels) or the original source against the DeltaSR output.
- **Spikes:** tints the 4×4 input tiles recomputed on each frame.
- **τ:** alertness, 1–8, applied on the next frame. Higher τ recomputes fewer tiles.
- **Sparse / Dense / Exact:** chooses the inference path (see below).
- **Every frame:** for files, plays at model speed and feeds every frame instead of the newest one.
- **Reset** (R) clears the recurrent state. Keys: Space = Downscale, S = Spikes, V = view.

Readouts: G per frame, the share of active tiles, displayed frames per second, and capture-to-display latency.

## How it runs

The browser downsizes each frame to 320×180 and sends the RGBA bytes over a WebSocket. The server holds one causal
DeltaSR stream (`release/deltasr-130k.pt`, still refresh after 16 quiet frames), runs one step on the newest frame and
drops older ones, and returns the 720p frame as JPEG with its statistics and tile mask.

Three paths, chosen in the page:

| Path | What runs | G readout |
|---|---|---|
| **Sparse** (default) | Custom Metal kernels (`kernels.py`, `sparse.py`) run the spiking step only on active 4×4 tiles: fused 3×3 / 1×1 convolutions (fp16 inputs, fp32 accumulation, simdgroup matrices) with the charge-neuron update, bias, activation, residual and pixel shuffle in one pass. Inactive tiles keep their previous output and state. Optical flow (SPyNet, Core ML) runs in a separate process one frame ahead. | The kernels' own send counts |
| **Dense** | Tile gating, reuse and still refresh as in DeltaSR, with the student convolutions run densely in PyTorch and no charge neurons. | Active tiles priced at dense cost: an upper bound |
| **Exact** | The repository's spiking inference path (`bench_scenes/v4.py`), bit-exact | The event counter: same per-frame event MACs as `stream_v4_ledger` |

Sparse output matches the exact path at 57.7–61.0 dB PSNR on call, doorbell and busy street clips, with identical tile
masks and event counts within 0.05% (`tools/check_sparse.py`). It is not bit-exact: the kernels sum integer codes times
integer weights in a different order from the MPS convolution, which occasionally moves one 10-bit code.

The exact path keeps the repository's arithmetic. These inference-only changes give identical outputs, event counts and
tile masks (checked by `tools/check_exact.py`):

- an index-based integer warp instead of an expanded gather;
- neuron and quantiser updates without the training-only surrogate terms, compiled with `torch.compile`;
- int8 weights quantised once;
- event MACs from the counted sends plus terms calibrated once from the full ledger.

## Speed (Apple M1 Max, 320×180 → 1280×720)

Full pipeline (flow, model step, JPEG encode), frames per second:

| Clip (share of tiles active) | Exact | Sparse |
|---|---:|---:|
| Video call (22%) | ~8 | **31–35** |
| Doorbell (15%) | ~8 | **43** |
| Busy moving-camera street (94%) | ~6 | 12 |

Sparse speed follows scene activity: still cameras run in real time, while scenes where nearly every tile changes run at
dense-equivalent cost. Other apps using the GPU slow everything down; the page shows the frame rate it actually gets.

`tools/` holds the checks: `check_exact.py` (exactness and speed of the exact path), `check_sparse.py` (Sparse vs.
Exact: PSNR, tile masks, events, ms per frame) and `pipe_sparse.py` (full-pipeline frame rate on a file).

Set `DEMO_MEM_CAP=1` to cap GPU memory at about 15% of unified memory (the exact path may not fit under the cap).
