/* Private AVFrame side data for the benchmark's H.264 decoder. */
#include <stdint.h>
#include "libavutil/frame.h"

#define BENCH_PRIORS AV_FRAME_DATA_REGIONS_OF_INTEREST

typedef struct {
    uint64_t export_us;
    uint32_t inter_blocks, stride, rows;
    /* Padded dx/dy in quarter pixels (int16 pairs), then |luma residual| and inter/skip validity (uint8 each). */
    int16_t maps[];
} BenchPriors;
