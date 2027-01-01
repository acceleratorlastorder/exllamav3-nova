// PR #845 for existing Windows/Linux wheels with the eight-argument binding.
#include <cuda_runtime.h>
#include "export.h"
#include "../../exllamav3/exllamav3_ext/routing_ds3_group.cuh"

NOVA_EXPORT int nova_ds3_logit(cudaStream_t stream, const float* logits, const float* bias, int64_t* ids,
                               half* weights, float scale, int act, int rows, int experts, int k,
                               int groups, int keep)
{
    if (!logits || !ids || !weights || rows <= 0 || rows > 1048576 ||
        experts <= 0 || experts > MAX_NUM_EXPERTS || groups <= 0 || experts % groups ||
        keep <= 0 || keep > groups || k <= 0 || k > 32 || k > keep * (experts / groups) ||
        (act != ROUTING_ACT_SIGMOID && act != ROUTING_ACT_SQRTSP)) return -1;
    int threads = ((experts + 31) / 32) * 32;
    size_t smem = 2 * experts * sizeof(float) + groups * (sizeof(float) + sizeof(int));
    auto kernel = act == ROUTING_ACT_SQRTSP
        ? routing_ds3_group_topk_kernel<ROUTING_ACT_SQRTSP, true>
        : routing_ds3_group_topk_kernel<ROUTING_ACT_SIGMOID, true>;
    kernel<<<rows, threads, smem, stream>>>(logits, bias, ids, weights, scale, experts, k, groups, keep);
    return cudaPeekAtLastError();
}
