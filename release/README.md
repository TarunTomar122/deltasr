# DeltaSR video super-resolution release

The two `.pt` files contain inference EMA weights, model arguments and the checkpoint step. `results.json` and `results.csv` contain the same benchmark rows. The [paper figures and captions](../docs/paper/figs/) are distributed with the paper. `MANIFEST.json` records SHA-256 hashes, source checkpoint hashes and benchmark data licences.

Run the upscaler from the repository root with PyTorch, NumPy, Pillow, SciPy, FFmpeg and FFprobe installed. Set `LV_SPYNET` to the official BasicVSR++ REDS checkpoint for SPyNet flow. Build the patched decoder with `bash bench_scenes/codec/build.sh` to use codec priors on compatible H.264 I/P video.

```bash
python scripts/upscale_video.py input.mp4 output.mp4 --checkpoint release/deltasr-130k.pt --stats stats.json
python scripts/upscale_video.py input.mp4 output.mp4 --codec --checkpoint release/deltasr-c-140k.pt
```

Original test videos and prepared frame arrays are held outside the package. The bear demonstration uses Wikimedia Commons footage with a source rights note recorded in the manifest.
