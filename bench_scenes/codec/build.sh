#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source_dir="$PWD/bench_scenes/codec"
root=${CODEC_ROOT:-assets/bench_scenes/codec}
mkdir -p "$root"
root=$(cd "$root" && pwd)
work=$(mktemp -d "$root/build.XXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
version=7.1.3
archive="$root/ffmpeg-$version.tar.xz"
if [[ ! -s $archive ]]; then
    curl -fsSL --retry 2 "https://ffmpeg.org/releases/ffmpeg-$version.tar.xz" -o "$work/archive"
    mv "$work/archive" "$archive"
fi
printf 'f0bf043299db9e3caacb435a712fc541fbb07df613c4b893e8b77e67baf3adbe  %s\n' "$archive" | sha256sum -c -
tar xf "$archive"
cd "ffmpeg-$version"
patch -p1 < "$source_dir/ffmpeg-priors.patch"
cp "$source_dir/priors.h" libavcodec/bench_priors.h
./configure --disable-x86asm --disable-autodetect --disable-everything --disable-programs --disable-doc \
    --disable-avdevice --disable-avfilter --disable-swresample --disable-network --disable-postproc \
    --enable-decoder=h264 --enable-demuxer=mov --enable-protocol=file
make -j "${BUILD_JOBS:-4}" libavformat/libavformat.a libavcodec/libavcodec.a libswscale/libswscale.a libavutil/libavutil.a
${CC:-cc} -O2 -I . "$source_dir/decode.c" libavformat/libavformat.a libavcodec/libavcodec.a \
    libswscale/libswscale.a libavutil/libavutil.a -lm -pthread -o "$work/cda-decode"
mv "$work/cda-decode" "$root/cda-decode"
