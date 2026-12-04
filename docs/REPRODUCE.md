# Reproduce the paper artifacts

Run from the repository root with the frozen benchmark inputs and the inference checkpoints. The preparation commands below use FFmpeg, FFprobe and a C toolchain. Download the [BasicVSR++ REDS4 checkpoint](https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth) for frozen SPyNet optical flow. Set `LV_SPYNET` to its path, or save it as `assets/basicvsrpp_reds4.pth`. The benchmark commands use a CUDA PyTorch environment with matching torchvision. The `--deployed` rows use the repo's fused CUDA path. [Benchmark setup and source details](../bench_scenes/README.md)

## Prepare the small benchmark sets

```bash
export PY="$PWD/.venv/bin/python"
"$PY" -m pip install scipy pillow opencv-python-headless matplotlib ninja tensorflow
export LV_SPYNET="${LV_SPYNET:-$PWD/assets/basicvsrpp_reds4.pth}"
mkdir -p runs/logs
bash bench_scenes/codec/build.sh
bash bench_scenes/baselines/fetch.sh bicubic edsr mobile-rrn frvsr tecogan cda-vsr comisr egvsr
bash bench_scenes/download_data.sh calls webcams doorbells gameplay
bash bench_scenes/download_data.sh --fetch-reds reds-dev reds-dev-official
bash bench_scenes/download_data.sh --compressed --crf 23 calls webcams doorbells gameplay reds-dev
```

If using locally prepared REDS arrays, omit `--fetch-reds` and set `--reds` to the array directory. For REDS4 and Vid4, use the FFmpeg 4.3.8 build and REDS4 GT setup in the benchmark README, then run the paper-protocol prep. [REDS4 and Vid4 setup](../bench_scenes/README.md#prepare-reds4-and-vid4)

```bash
bash bench_scenes/download_data.sh --compressed --crf 23 --encoder "$CDA_FFMPEG" \
    --reds4-gt "${REDS4_GT:-assets/data/REDS4/gt}" reds4 vid4
```

## Score the small sets

Use the following commands on a CUDA machine. The release includes the 130k and 140k weights. For historical 132.5k, 135k and 137.5k rows, train to the corresponding saved steps using the [training recipe](TRAINING.md). Export `CODEC_TRAIN_RUN` if that run uses a different directory. The shell loops skip missing intermediate weights.

```bash
bench() { "$PY" -m bench_scenes.run "$@" --repeats 0; }
reuse() { "$PY" -m bench_scenes.run_reuse "$@" --thresholds 0 1 2 3 4 8 --refresh 30 --repeats 0; }
parent=release/deltasr-130k.pt
codec_ckpt() {
    if [[ "$1" == 140000 ]]; then
        printf '%s\n' release/deltasr-c-140k.pt
    else
        printf '%s\n' "${CODEC_TRAIN_RUN:-runs/deltasr-codec}/snap_$1.pt"
    fi
}
refresh=(--only_refresh --still_refresh 16 --refresh_frac 0.5)

for scene in calls webcams doorbells reds-dev; do
    for model in bicubic edsr mobile-rrn frvsr tecogan; do
        bench "$model" "$scene"
        bench "$model" "$scene" --crf 23
    done
    bench cda-vsr "$scene" --crf 23
    reuse mobile-rrn "$scene"
    reuse mobile-rrn "$scene" --crf 23

    if [[ "$scene" != reds-dev ]]; then
        bench v4 "$scene" --checkpoint "$parent" --tau 1 --deployed "${refresh[@]}" \
            --out runs/still-refresh2/refresh16-frac0.5
    fi
    for tau in 2 3 4 6 8; do
        if [[ "$scene" == reds-dev && "$tau" -gt 4 ]]; then continue; fi
        if [[ "$scene" != webcams || "$tau" != 8 ]]; then
            bench v4 "$scene" --checkpoint "$parent" --tau "$tau" --deployed "${refresh[@]}" \
                --out "runs/still-refresh2/tau${tau}-r16f05"
        fi
    done
    for step in 132500 135000 137500 140000; do
        ckpt=$(codec_ckpt "$step")
        [[ -f "$ckpt" ]] || continue
        bench v4 "$scene" --checkpoint "$ckpt" --tau 2 --deployed "${refresh[@]}" \
            --out "runs/ft-eval/codec-nc-${step}"
    done
done

for scene in calls webcams doorbells; do
    bench v4 "$scene" --crf 23 --checkpoint "$parent" --tau 2 --deployed "${refresh[@]}" \
        --out runs/still-refresh2/crf23-tau2-r16f05
    for step in 132500 135000 137500 140000; do
        ckpt=$(codec_ckpt "$step")
        [[ -f "$ckpt" ]] || continue
        bench v4 "$scene" --crf 23 --flow codec --checkpoint "$ckpt" --tau 2 \
            --out "runs/ft-eval/codec-nc-${step}-norefresh"
    done
    for tau in 3 4 6; do
        [[ -f $(codec_ckpt 132500) ]] || break
        bench v4 "$scene" --crf 23 --flow codec --checkpoint "$(codec_ckpt 132500)" --tau "$tau" \
            --out runs/ft-eval/codec-nc-132500-norefresh
    done
done

[[ -f $(codec_ckpt 132500) ]] && bench v4 reds-dev --crf 23 --flow codec --checkpoint "$(codec_ckpt 132500)" --tau 2 \
    --deployed "${refresh[@]}" --out runs/ft-eval/codec-nc-132500

for scene in reds4 vid4; do
    for model in bicubic mobile-rrn frvsr cda-vsr; do
        bench "$model" "$scene" --crf 23
    done
    reuse mobile-rrn "$scene" --crf 23
    bench v4 "$scene" --crf 23 --checkpoint "$parent" --tau 1 --out runs/cdaproto/parent
    if [[ -f $(codec_ckpt 132500) ]]; then
        bench v4 "$scene" --crf 23 --flow codec --checkpoint "$(codec_ckpt 132500)" --tau 2 \
            --out runs/cdaproto/codec-132500
    fi
done
```

For the broader baseline checks, run `bench comisr doorbells --crf 23` and `bench egvsr doorbells --crf 23` on the BI input. Run `bench comisr vid4 --crf 23` for the BD protocol. TMP requires its released BI checkpoint and CUDA extension. With those staged, run `bash bench_scenes/baselines/fetch.sh tmp` then `bench tmp reds-dev`. The paper tables use the available frozen runs and omit these additional models. [Baseline setup](../bench_scenes/README.md)

## Still refresh and decoder motion ablations

Use the same frozen frames at each operating point. Compare `quality_by_frame` in the clean calls reports (frames 5–19 and 50–99) for long-clip drift. Score the 130k checkpoint with SPyNet and with decoder vectors on CRF 23 input to isolate the motion source. The 132.5k checkpoint isolates the additional cost of still refresh in codec mode.

```bash
bench v4 calls --checkpoint "$parent" --tau 2 --deployed --out runs/ablation/clean-no-refresh
for scene in calls doorbells webcams reds-dev; do
    bench v4 "$scene" --crf 23 --checkpoint "$parent" --tau 2 "${refresh[@]}" \
        --out runs/ablation/spynet
    bench v4 "$scene" --crf 23 --checkpoint "$parent" --flow codec --tau 2 "${refresh[@]}" \
        --out runs/ablation/decoder-mv
done
if [[ -f $(codec_ckpt 132500) ]]; then
    bench v4 calls --crf 23 --checkpoint "$(codec_ckpt 132500)" --flow codec --tau 2 "${refresh[@]}" \
        --out runs/ablation/codec-refresh
fi
```

## Prepare and score the larger sets

Stage the REDS training arrays, VCD training originals and the VCD split audit and review. The index is used only to screen test clips for overlap. [Selection rules and audit format](../scripts/prep_bigtest.py)

```bash
root=assets/bench_scenes
"$PY" -m scripts.prep_bigtest --root "$root" index --reds /path/to/reds-v1 \
    --vcd-raw assets/vcd-raw --vcd-review assets/vcd-split-audit/review.json
for scene in cctv-meva webcams-vcd2; do
    "$PY" -m scripts.prep_bigtest --root "$root" catalog "$scene"
    "$PY" -m scripts.prep_bigtest --root "$root" select "$scene"
done
```

Clip IDs, camera groupings and frame hashes for the published test sets are in [per_clip.csv](../results/per_clip.csv). The exact selection audit and source manifests are external inputs. A fresh selection uses the generated contact sheets and the `selection/<scene>/review.json` keep/reject and event or person/room/take labels. Repeat `select` when exclusions require replacements. The default targets are 40 MEVA and 50 VCD2 clips.

```bash
for scene in cctv-meva webcams-vcd2; do
    "$PY" -m scripts.prep_bigtest --root "$root" prep "$scene"
    "$PY" -m scripts.prep_bigtest --root "$root" freeze "$scene"

    for model in bicubic mobile-rrn frvsr; do
        bench "$model" "$scene"
        bench "$model" "$scene" --crf 23
    done
    bench cda-vsr "$scene" --crf 23
    reuse mobile-rrn "$scene"
    reuse mobile-rrn "$scene" --crf 23
    bench v4 "$scene" --deployed --checkpoint "$parent" --tau 2 "${refresh[@]}" --out runs/bigtest/parent
    [[ -f $(codec_ckpt 135000) ]] || continue
    bench v4 "$scene" --deployed --checkpoint "$(codec_ckpt 135000)" --tau 2 "${refresh[@]}" \
        --out runs/bigtest/codec-135000
    bench v4 "$scene" --crf 23 --flow codec --checkpoint "$(codec_ckpt 135000)" --tau 2 \
        --out runs/bigtest/codec-135000
done
```

## Bootstrap, figures and paper

The paired bootstrap checks clip IDs, clusters and source hashes first. For MEVA it resamples cameras. For VCD2 it resamples clips. The figure uses paired frame hashes from the released CSV. To bootstrap new run JSONs, use the following commands.

```bash
for scene in cctv-meva webcams-vcd2; do
    "$PY" -m scripts.paired_bootstrap --draws 20000 --pair \
        "runs/bigtest/codec-135000/$scene-crf23/v4-spk-tau2-codec.json" \
        "runs/bench_scenes/$scene-crf23/cda-vsr.json" > "runs/bigtest/paired-$scene.json"
done
# Optional table export from locally regenerated run JSONs
"$PY" scripts/paper_tables.py
```

The paper tables are embedded in [main.tex](paper/main.tex). The figure script uses [released summary rows](../release/results.json), paired per-clip data, the one-pager's per-frame compute data and the bundled bear stills. [Figure captions](paper/figs/captions.md)

```bash
"$PY" -m scripts.paper_figures
(cd docs/paper && tectonic main.tex)
```

To exercise the CLI with the bundled low-resolution bear clip:

```bash
mkdir -p runs/cli
"$PY" scripts/upscale_video.py docs/onepager/clips/doorbells_bear.mp4 runs/cli/bear.mp4 \
    --make-lr --tau 2 --device cpu --stats runs/cli/bear.json
```

The CLI reports end-to-end encoding throughput at a constant output frame rate. NumPy inputs default to 30 fps and accept `--fps`. Video inputs use the probed average frame rate. Use `--make-lr` to bicubically scale video to 320×180 before inference. The patched decoder handles compatible 8-bit H.264 I/P input at native LR size. Other streams and downscaled input use SPyNet.

See [training and ablation recipes](TRAINING.md) for the parent chain and comparison runs.
