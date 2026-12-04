#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${BASELINES:-assets/bench_scenes/baselines}
PY=${PY:-.venv/bin/python}
mkdir -p "$root"
repo() {
    local dest="$root/${1#*/}" rev=$2
    if [[ ! -d "$dest/.git" ]]; then
        git clone --no-checkout "https://github.com/$1.git" "$dest"
        git -C "$dest" checkout --detach "$rev"
    fi
    [[ $(git -C "$dest" rev-parse HEAD) == "$rev" ]]
}
weight() {
    local file="$root/$1"
    [[ -s $file ]] && return
    curl --fail --location --retry 2 --max-time 180 --output "$file.part" "$2"
    "$PY" - "$file.part" <<'PY'
import sys
import torch
torch.load(sys.argv[1], map_location="cpu", weights_only=True)
PY
    mv "$file.part" "$file"
}
download() {
    [[ -s $1 ]] && return
    curl --fail --location --retry 2 --max-time 600 --output "$1.part" "$2"
    mv "$1.part" "$1"
}
if (( $# == 0 )); then set -- bicubic edsr mobile-rrn frvsr tecogan tmp cda-vsr comisr egvsr; fi
for model in "$@"; do
    case "$model" in
        bicubic) ;;
        edsr)
            repo sanghyun-son/EDSR-PyTorch 8dba5581a7502b92de9641eb431130d6c8ca5d7f
            weight edsr.pth "https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x4-6b446fab.pt"
            ;;
        mobile-rrn)
            repo MediaTek-NeuroPilot/mai22-real-time-video-sr f49d6f56f7eb8f86fcbacdb22487f5638766ab87
            if [[ ! -s "$root/mobile-rrn.pth" ]]; then
                CUDA_VISIBLE_DEVICES="" "$PY" -m bench_scenes.baselines.convert_mobile \
                    "$root/mai22-real-time-video-sr/snapshot/mobile_rrn_64/ckpt-150" "$root/mobile-rrn.pth"
            fi
            ;;
        frvsr|tecogan)
            repo skycrapers/TecoGAN-PyTorch 903b070bd7dda27fb29111e39af837d589506f95
            id=1wejMAFwIBde_7sz-H7zwlOCbCvjt3G9L
            [[ $model != tecogan ]] || id=1ie1F7wJcO4mhNWK8nPX7F0LgOoPzCwEu
            weight "$model.pth" "https://drive.google.com/uc?export=download&id=$id"
            ;;
        tmp)
            repo xtudbxk/TMP e9420c5e3bd911a31f3348a52259466bf13f73ab
            weight tmp.pth "${TMP_REDS_URL:-https://connectpolyu-my.sharepoint.com/:u:/g/personal/22040257r_connect_polyu_hk/Eabm8iorllFBpZm7JU4DED0BFgDUqcA8IUBJ_nYfh62G2A?e=7JnYap&download=1}"
            ;;
        cda-vsr)
            repo sspBIT/CDA-VSR 5630821e5df4e110878d0caae39bcc53f658e9a9
            cp "$root/CDA-VSR/pretrained_models/best.pth" "$root/cda-vsr.pth.part"
            mv "$root/cda-vsr.pth.part" "$root/cda-vsr.pth"
            ;;
        egvsr)
            repo Thmen/EGVSR e8fe1aa2e43bfb46e50baa6b9078e13a166e4f33
            cp "$root/EGVSR/pretrained_models/EGVSR_iter420000.pth" "$root/egvsr.pth.part"
            mv "$root/egvsr.pth.part" "$root/egvsr.pth"
            ;;
        comisr)
            rev=5b09c22d73a9d35eb6c5d2a99b95677a45053466
            dir="$root/comisr"
            mkdir -p "$dir/lib"
            for file in README.md __init__.py inference_and_eval.py metrics.py requirements.txt \
                        lib/__init__.py lib/model.py lib/ops.py lib/dataloader.py; do
                download "$dir/$file" "https://raw.githubusercontent.com/google-research/google-research/$rev/comisr/$file"
            done
            for file in model.ckpt.index model.ckpt.data-00000-of-00001; do
                download "$dir/$file" "https://storage.googleapis.com/gresearch/comisr/model/$file"
            done
            if [[ ! -s "$root/comisr.pth" ]]; then
                CUDA_VISIBLE_DEVICES="" "$PY" -m bench_scenes.baselines.comisr "$dir/model.ckpt" "$root/comisr.pth"
            fi
            ;;
        *) echo "Unknown model: $model" >&2; exit 2 ;;
    esac
    if [[ -f "$root/$model.pth" ]]; then sha256sum "$root/$model.pth"; fi
done
