/* Single-pass decode of the benchmark's single-stream x264 MP4.
 * The native-endian records are consumed on the same host.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "libavcodec/avcodec.h"
#include "libavformat/avformat.h"
#include "libavutil/time.h"
#include "libswscale/swscale.h"
#include "priors.h"

#define CHECK(test) do { if (!(test)) { fprintf(stderr, "Codec error: %s\n", #test); exit(1); } } while (0)

static void write_data(const void *data, size_t bytes)
{
    CHECK(fwrite(data, 1, bytes, stdout) == bytes);
}

static int drain(AVCodecContext *dec, AVFrame *frame, struct SwsContext **sws,
                 uint8_t **rgb, int64_t start, int validity)
{
    for (;;) {
        int ret = avcodec_receive_frame(dec, frame);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF)
            return ret;
        CHECK(ret >= 0);
        uint64_t decode_us = av_gettime_relative() - start;
        start = av_gettime_relative();

        int w = frame->width, h = frame->height;
        CHECK(w == dec->width && h == dec->height);
        CHECK(frame->format == AV_PIX_FMT_YUV420P || frame->format == AV_PIX_FMT_YUV444P);
        CHECK(!(frame->flags & AV_FRAME_FLAG_INTERLACED));
        CHECK(frame->pict_type == AV_PICTURE_TYPE_I || frame->pict_type == AV_PICTURE_TYPE_P);
        if (!*sws) {
            *sws = sws_getContext(w, h, frame->format, w, h, AV_PIX_FMT_RGB24,
                                  SWS_BILINEAR | SWS_ACCURATE_RND, NULL, NULL, NULL);
            CHECK(*sws);
            const int *matrix = sws_getCoefficients(SWS_CS_ITU601);
            CHECK(sws_setColorspaceDetails(*sws, matrix, 0, matrix, 1, 0, 1 << 16, 1 << 16) >= 0);
            *rgb = av_malloc((size_t)w * h * 3 + AV_INPUT_BUFFER_PADDING_SIZE);
            CHECK(*rgb);
        }
        int rgb_stride[4] = {3 * w};
        uint8_t *rgb_planes[4] = {*rgb};
        CHECK(sws_scale(*sws, (const uint8_t * const *)frame->data, frame->linesize,
                        0, h, rgb_planes, rgb_stride) == h);
        const AVFrameSideData *side = av_frame_get_side_data(frame, BENCH_PRIORS);
        CHECK(side && side->size >= sizeof(BenchPriors));
        const BenchPriors *prior = (const BenchPriors *)side->data;
        CHECK(prior->stride >= (unsigned)w && prior->rows >= (unsigned)h);
        size_t padded = (size_t)prior->stride * prior->rows;
        CHECK(side->size == sizeof(*prior) + padded * 6);
        const uint8_t *residual = (const uint8_t *)(prior->maps + 2 * padded);
        uint64_t header[] = {frame->pict_type == AV_PICTURE_TYPE_I, decode_us,
                             prior->export_us, prior->inter_blocks, av_gettime_relative() - start};
        write_data(header, sizeof(header));
        write_data(*rgb, (size_t)w * h * 3);
        for (int y = 0; y < h; y++)
            write_data(prior->maps + 2 * (size_t)y * prior->stride, (size_t)w * 4);
        for (int y = 0; y < h; y++)
            write_data(residual + (size_t)y * prior->stride, w);
        if (validity) {
            const uint8_t *valid = residual + padded;
            for (int y = 0; y < h; y++)
                write_data(valid + (size_t)y * prior->stride, w);
        }
        av_frame_unref(frame);
        start = av_gettime_relative();
    }
}

int main(int argc, char **argv)
{
    CHECK(argc == 2 || (argc == 3 && !strcmp(argv[2], "--validity")));
    int validity = argc == 3;
    AVFormatContext *format = NULL;
    CHECK(avformat_open_input(&format, argv[1], NULL, NULL) >= 0);
    CHECK(format->nb_streams == 1 && format->streams[0]->codecpar->codec_id == AV_CODEC_ID_H264);
    AVCodecContext *dec = avcodec_alloc_context3(avcodec_find_decoder(AV_CODEC_ID_H264));
    CHECK(dec && avcodec_parameters_to_context(dec, format->streams[0]->codecpar) >= 0);
    dec->thread_count = 1;
    dec->err_recognition = AV_EF_EXPLODE;
    dec->flags |= AV_CODEC_FLAG_LOW_DELAY;
    dec->opaque = dec;  /* Enable the private motion/residual export hook. */
    CHECK(avcodec_open2(dec, dec->codec, NULL) >= 0);

    AVPacket *packet = av_packet_alloc();
    AVFrame *frame = av_frame_alloc();
    struct SwsContext *sws = NULL;
    uint8_t *rgb = NULL;
    CHECK(packet && frame);
    int ret;
    for (;;) {
        int64_t start = av_gettime_relative();
        ret = av_read_frame(format, packet);
        if (ret < 0)
            break;
        CHECK(packet->pts == packet->dts && avcodec_send_packet(dec, packet) >= 0);
        av_packet_unref(packet);
        CHECK(drain(dec, frame, &sws, &rgb, start, validity) == AVERROR(EAGAIN));
    }
    CHECK(ret == AVERROR_EOF && avcodec_send_packet(dec, NULL) >= 0);
    CHECK(drain(dec, frame, &sws, &rgb, av_gettime_relative(), validity) == AVERROR_EOF);
    CHECK(fflush(stdout) == 0);
    avcodec_free_context(&dec);
    avformat_close_input(&format);
    av_frame_free(&frame);
    av_packet_free(&packet);
    sws_freeContext(sws);
    av_free(rgb);
    return 0;
}
