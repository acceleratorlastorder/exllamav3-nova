// Short NemoChonk DS3 projection on SM86. Read the existing half tensors
// directly. Match the 32 consecutive K partitions of the tested FP32 GEMM.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int width = 3072;
constexpr int experts = 512;
constexpr int splits = 32;
constexpr int depth = width / splits;

template<int rows>
__global__ __launch_bounds__(32) void nova_gate_partial(
    const half* __restrict__ x, const half* __restrict__ gate, float* __restrict__ partial)
{
    const int part = blockIdx.x;
    const int col = blockIdx.y * 32 + threadIdx.x;
    float acc[rows] = {};

    // Lanes read successive experts. Broadcast eight input values to the
    // warp at a time and reuse each weight across every active token.
    #pragma unroll
    for (int j = 0; j < depth; j += 8)
    {
        const int k = part * depth + j;
        float w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            w[i] = __half2float(gate[(k + i) * experts + col]);

        #pragma unroll
        for (int r = 0; r < rows; ++r)
        {
            const uint4 pack = *reinterpret_cast<const uint4*>(x + r * width + k);
            const half* values = reinterpret_cast<const half*>(&pack);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[r] = __fmaf_rn(__half2float(values[i]), w[i], acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < rows; ++r)
        partial[(part * rows + r) * experts + col] = acc[r];
}

template<int rows>
__global__ void nova_gate_reduce(const float* __restrict__ partial, float* __restrict__ logits)
{
    const int i = blockIdx.x * 32 + threadIdx.x;
    float result = 0.f;
    #pragma unroll
    for (int s = 0; s < splits; ++s)
        result = __fadd_rn(result, partial[s * rows * experts + i]);
    logits[i] = result;
}

template<int rows>
int launch(cudaStream_t stream, const half* x, const half* gate, float* partial, float* logits)
{
    nova_gate_partial<rows><<<dim3(splits, experts / 32), 32, 0, stream>>>(x, gate, partial);
    if (auto status = cudaPeekAtLastError()) return status;
    nova_gate_reduce<rows><<<rows * experts / 32, 32, 0, stream>>>(partial, logits);
    return cudaPeekAtLastError();
}
} // namespace

extern "C" __attribute__((visibility("default")))
int nova_verify_gate(cudaStream_t stream, int rows, const half* x, const half* gate, float* partial, float* logits)
{
    if (!x || !gate || !partial || !logits || reinterpret_cast<uintptr_t>(x) % 16) return -1;
    switch (rows)
    {
        case 2: return launch<2>(stream, x, gate, partial, logits);
        case 3: return launch<3>(stream, x, gate, partial, logits);
        case 4: return launch<4>(stream, x, gate, partial, logits);
        case 5: return launch<5>(stream, x, gate, partial, logits);
        default: return -1;
    }
}
