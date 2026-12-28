#if !defined(USE_ROCM)

#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdio>
#include "nova_gdp_scan.cuh"
#include "util.h"
#include "util.cuh"
#include "graph.cuh"

namespace {
using bf = __nv_bfloat16;
constexpr int heads = 24, keys = 128, values = 64, slices = 4;
constexpr int columns = 32, pitch = 33, steps = 3;
constexpr int qkv_width = heads * (2 * keys + values);
constexpr int out_width = heads * values;

// Match scan_body's four 32-element XOR reductions and then its reduction
// of the four warp sums. One warp handles all 128 elements of one vector.
__device__ __forceinline__ void normalize(const bf* input, float* vec)
{
    int lane = threadIdx.x % 32;
    float x[slices], sum[slices];
    #pragma unroll
    for (int j = 0; j < slices; ++j)
    {
        x[j] = __bfloat162float(input[j * 32 + lane]);
        sum[j] = __fmul_rn(x[j], x[j]);
    }
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1)
    {
        #pragma unroll
        for (int j = 0; j < slices; ++j)
            sum[j] += __shfl_xor_sync(0xffffffff, sum[j], i);
    }
    float scale = rsqrtf(((sum[0] + sum[2]) + (sum[1] + sum[3])) + 1e-6f);
    #pragma unroll
    for (int j = 0; j < slices; ++j) vec[j * pitch + lane] = x[j] * scale;
}

// Each block owns half a head's V columns. A lane holds its 32 K rows
// across all steps and writes the state once. In a speculative pass the
// input is the sequence's base slot and the destination is its scratch slot.
__global__ void nova_gdp_scan_kernel(
    const bf* qkv, const float* decay, const bf* beta, float* state,
    bf* output, const int* slots, const int* slots_in, int rows, size_t stride)
{
    __shared__ float vec[steps + 1][slices * pitch];
    // Separate partials for each dot product let all warps consume the
    // previous reduction while the next one starts.
    __shared__ float dot[steps + 1][slices][columns];
    int slice = threadIdx.x / columns, col = threadIdx.x % columns;
    int head = blockIdx.y;
    int v = blockIdx.x * columns + col;
    int offset = (head * keys + 32 * slice) * values + v;
    const float* read = state + (slots_in ? slots_in[0] : slots[0]) * stride + offset;
    float* write = state + slots[0] * stride + offset;
    float st[32];
    #pragma unroll
    for (int e = 0; e < 32; ++e) st[e] = read[e * values];

    for (int row = 0; row < rows; ++row)
    {
        float val[steps], b[steps], g[steps];
        #pragma unroll
        for (int j = 0; j < steps; ++j)
        {
            val[j] = __bfloat162float(qkv[j * qkv_width + 2 * heads * keys + head * values + v]);
            b[j] = __bfloat162float(beta[j * heads + head]);
            g[j] = __expf(decay[j * heads + head]);
        }
        // Warps 0..2 normalize the three keys. Warp 3 normalizes the
        // only query retained by GDP, the one after the third update.
        int start = slice == steps ? (steps - 1) * qkv_width : slice * qkv_width + heads * keys;
        normalize(qkv + start + head * keys, vec[slice]);
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < steps; ++j)
        {
            float k[32];
            float sum = 0.f;
            #pragma unroll
            for (int e = 0; e < 32; ++e)
            {
                k[e] = vec[j][slice * pitch + e];
                sum += k[e] * st[e];
            }
            dot[j][slice][col] = sum;
            __syncthreads();
            float dot1 = 0.f;
            #pragma unroll
            for (int i = 0; i < slices; ++i) dot1 += dot[j][i][col];
            float delta = val[j] - dot1 * g[j];
            // Preserve the native FP32 rounding of the correction before
            // the fused decay and add. Reassociating these changes state.
            #pragma unroll
            for (int e = 0; e < 32; ++e) st[e] = fmaf(st[e], g[j], (k[e] * delta) * b[j]);
        }

        float sum = 0.f;
        #pragma unroll
        for (int e = 0; e < 32; ++e) sum += vec[steps][slice * pitch + e] * st[e];
        dot[steps][slice][col] = sum;
        __syncthreads();
        if (slice == 0)
        {
            float res = 0.f;
            #pragma unroll
            for (int i = 0; i < slices; ++i) res += dot[steps][i][col];
            output[row * out_width + head * values + v] = __float2bfloat16_rz(res * 0.088388347648f);
        }
        // All vector reads finished before the last barrier. The next
        // normalization barrier also protects reuse of the final dot.
        qkv += steps * qkv_width;
        decay += steps * heads;
        beta += steps * heads;
    }
    #pragma unroll
    for (int e = 0; e < 32; ++e) write[e * values] = st[e];
}
} // namespace

bool nova_gdp_scan(
    const at::Tensor& qkv, const at::Tensor& g, const at::Tensor& beta,
    at::Tensor& state, at::Tensor& out, const at::Tensor& slots,
    bool history, const c10::optional<at::Tensor>& slots_in, int rows, Graph* graph)
{
    const auto device = qkv.device();
    if (!qkv.is_cuda() || rows < 1 || rows > 16) return false;
    auto fits = [&](const at::Tensor& t, at::ScalarType type, at::IntArrayRef shape)
    {
        return t.device() == device && t.scalar_type() == type &&
               t.is_contiguous() && t.sizes() == shape;
    };
    if (!fits(qkv, at::kBFloat16, {1, steps * rows, qkv_width}) ||
        !fits(g, at::kFloat, {1, steps * rows, heads}) ||
        !fits(beta, at::kBFloat16, {1, steps * rows, heads}) ||
        !fits(out, at::kBFloat16, {1, rows, heads, values}) ||
        !fits(slots, at::kInt, {1}) ||
        (history && (!slots_in || !fits(*slots_in, at::kInt, {1}))) ||
        state.dim() != 5 || state.size(0) < 1 || state.size(1) < 1 ||
        !fits(state, at::kFloat, {state.size(0), state.size(1), heads, keys, values}))
        return false;
    const auto* prop = at::cuda::getDeviceProperties(qkv.get_device());
    if (prop->major != 8 || prop->minor != 6) return false;

    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    nova_gdp_scan_kernel<<<dim3(values / columns, heads), slices * columns, 0, stream>>>(
        (const bf*) qkv.data_ptr(), (const float*) g.data_ptr(), (const bf*) beta.data_ptr(),
        (float*) state.data_ptr(), (bf*) out.data_ptr(), (const int*) slots.data_ptr(),
        history ? (const int*) slots_in->data_ptr() : nullptr, rows, (size_t) state.stride(0));
    cuda_check(cudaPeekAtLastError());
    if (graph)
    {
        graph->record_param((void*) nova_gdp_scan_kernel, GP_gdn_rule_state, 3);
        graph->record_param((void*) nova_gdp_scan_kernel, GP_gdn_rule_slots, 5);
        if (history) graph->record_param((void*) nova_gdp_scan_kernel, GP_gdn_rule_slots_in, 6);
        graph->record_param((void*) nova_gdp_scan_kernel, GP_end, 0);
    }
    static const bool logged = [] {
        std::fprintf(stderr, "Nova SM86 active | compact GDP scan | FP32 state\n");
        return true;
    }();
    (void) logged;
    return true;
}
#endif
