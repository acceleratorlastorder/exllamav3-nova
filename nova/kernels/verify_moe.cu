// NemoChonk 2-bit mul1 experts on SM86. The input has one sequence, 3..5
// verification rows, 10 picks per row, a 768-wide latent and 4096 activations.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define EXL3_MOE_COOP_DEFINE_ROT
#include "quant/exl3_moe_coop_kernel.cuh"

namespace {
using namespace exl3_moe_coop_ns;
constexpr int H = 768, I = 4096, TOP = 10;
static_assert(ROWS == 8 && THREADS == 512);

// Two consecutive groups of four 16-bit trellis windows start eight bits
// apart. Share each shifted word between the two groups. Selecting bytes
// 1 and 2 and two zero bytes gives exactly (word >> 8) & 0xffff.
__device__ __forceinline__ void decode(uint32_t a, uint32_t v, int lane, FragB& f0, FragB& f1) {
    const uint32_t z = __funnelshift_r(v, a, ((~(lane << 3)) & 8) << 1);
    const uint32_t t1 = z >> 2, t2 = z >> 4, t3 = z >> 6;
    exl3_gemv_ns::decode8<102>(
        __byte_perm(t3, 0, 0x4421), __byte_perm(t2, 0, 0x4421),
        __byte_perm(t1, 0, 0x4421), __byte_perm(z, 0, 0x4421),
        t3 & 0xffff, t2 & 0xffff, t1 & 0xffff, z & 0xffff, f0, f1);
}

template <int Cols> __device__ __forceinline__ float4 sum4(const float4* sums) {
    float4 a = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v = sums[i * ROWS * (Cols / 4)];
        a.x += v.x;
        a.y += v.y;
        a.z += v.z;
        a.w += v.w;
    }
    return a;
}

// Keep the four K splits in native order. Up needs a complete 128-column
// group per block for the two Hadamards. Down can spread its 768 columns
// over 24 smaller blocks per expert, with one warp per K split.
template <bool Up> __global__ __launch_bounds__(Up ? 256 : 128, 4) void project(const MoeCoopParams p) {
    constexpr int K = Up ? H : I;
    constexpr int N = Up ? I : H;
    constexpr int steps = K / 64, PFETCH = 4;
    constexpr int W = Up ? 64 : 32;    // columns per warp
    constexpr int NW = Up ? 2 : 1;     // warps per K split
    constexpr int Cols = W * NW;
    static_assert(steps % PFETCH == 0 && N % Cols == 0);
    const int group = blockIdx.x % (N / Cols);
    const int run = blockIdx.x / (N / Cols);
    if (run >= p.runs[0])
        return;
    const int start = p.runs[2 + run];
    const int n = p.runs[3 + run] - start;
    const int* slots = p.runs + 3 + p.slots_max + start;
    const int local = int(p.sel[slots[0]]);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wk = warp / NW, wn = warp % NW;
    const int r = lane >> 2, q = lane & 3;
    const half2* input = (const half2*)(Up ? p.had_u : p.act_out);
    // All lanes must participate in every MMA. Reuse a valid slot for
    // padding rows and discard their results when writing shared memory.
    const int a_base = (r < n ? slots[r] : slots[0]) * (K / 2) + wk * (K / 8) + q;
    const auto* weights = reinterpret_cast<const uint32_t*>((Up ? p.u_trellis : p.d_trellis)[local]);
    const auto* b = weights + wk * steps * N + group * Cols + wn * W + lane;
    const int prev = ((lane >> 1) + 15) & 15;
    float4 acc[W / 16] = {};
    float sa = 0.f;
    uint32_t cache[PFETCH][W / 32];
#pragma unroll
    for (int i = 0; i < PFETCH; ++i) {
#pragma unroll
        for (int j = 0; j < W / 32; ++j)
            cache[i][j] = __ldcs(b + i * N + j * 32);
    }
#pragma unroll 1
    for (int base = 0; base < steps; base += PFETCH) {
#pragma unroll
        for (int d = 0; d < PFETCH; ++d) {
            const int i = base + d;
            uint32_t bw[W / 32];
#pragma unroll
            for (int j = 0; j < W / 32; ++j) {
                bw[j] = cache[d][j];
                if (i + PFETCH < steps)
                    cache[d][j] = __ldcs(b + (i + PFETCH) * N + j * 32);
            }
            const half2 a0 = input[a_base + 8 * i];
            const half2 a2 = input[a_base + 8 * i + 4];
            const float2 f = __half22float2(a0), g = __half22float2(a2);
            sa += (f.x + f.y) + (g.x + g.y);
#pragma unroll
            for (int t = 0; t < W / 16; ++t) {
                uint32_t u = bw[t / 2];
                int off = (t % 2) * 16;
                uint32_t a = __shfl_sync(0xffffffffu, u, off + prev);
                uint32_t v = __shfl_sync(0xffffffffu, u, off + (lane >> 1));
                FragB f0, f1;
                decode(a, v, lane, f0, f1);
                const uint32_t bits0 = *reinterpret_cast<const uint32_t*>(&a0),
                               bits2 = *reinterpret_cast<const uint32_t*>(&a2);
                // Native GEMV puts the activation rows in a 16-row A operand
                // and evaluates each half of the weight tile separately.
                // Put the two 8-column fragments in A and up to eight
                // activation rows in B. One MMA now covers the whole tile.
                const auto* lo = reinterpret_cast<const uint32_t*>(&f0);
                const auto* hi = reinterpret_cast<const uint32_t*>(&f1);
                auto& v4 = acc[t];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(v4.x), "+f"(v4.y), "+f"(v4.z), "+f"(v4.w)
                    : "r"(lo[0]), "r"(hi[0]), "r"(lo[1]), "r"(hi[1]), "r"(bits0), "r"(bits2));
            }
        }
    }
    sa += __shfl_xor_sync(0xffffffffu, sa, 1);
    sa += __shfl_xor_sync(0xffffffffu, sa, 2);
    __shared__ float4 sums[4 * ROWS * Cols / 4];
    // A lane now owns columns r and r+8 for rows 2*q and 2*q+1.
    // Broadcast the native mul1 row corrections to these output lanes.
    const float bias0 = -10.3828125f * __shfl_sync(0xffffffffu, sa, q * 8);
    const float bias1 = -10.3828125f * __shfl_sync(0xffffffffu, sa, q * 8 + 4);
    float* partial = reinterpret_cast<float*>(sums) + (wk * ROWS + 2 * q) * Cols + wn * W + r;
    if (2 * q < n) {
#pragma unroll
        for (int j = 0; j < W / 16; ++j) {
            partial[j * 16] = fmaf(0.00676727294921875f, acc[j].x, bias0);
            partial[j * 16 + 8] = fmaf(0.00676727294921875f, acc[j].z, bias0);
            if (2 * q + 1 < n) {
                partial[Cols + j * 16] = fmaf(0.00676727294921875f, acc[j].y, bias1);
                partial[Cols + j * 16 + 8] = fmaf(0.00676727294921875f, acc[j].w, bias1);
            }
        }
    }
    __syncthreads();
    // One thread per output float4. Up has a full warp per row, while
    // four down rows can share a warp because the reduction is separate.
    static_assert(ROWS * (Cols / 4) <= 4 * NW * 32);
    const int row = threadIdx.x / (Cols / 4);
    if (row >= n)
        return;
    const int col = group * Cols + 4 * (threadIdx.x % (Cols / 4));
    const int off = slots[row] * N + col;
    float4 v = sum4<Cols>(sums + threadIdx.x);
    if constexpr (Up) {
        // Preserve the native half-precision intermediate exactly, including
        // the rounding point before the output and input Hadamard transforms.
        float a = __half2float(__float2half_rn(v.x)), b = __half2float(__float2half_rn(v.y));
        float c = __half2float(__float2half_rn(v.z)), d = __half2float(__float2half_rn(v.w));
        had128(a, b, c, d, lane);
        scale_h4(((const half*)p.u_svh[local]) + col, a, b, c, d);
        auto relu = [&](float x) {
            return act_gate(MOE_COOP_ACT_CLAMPED_RELU2, false, x, x, p.act_limit, 0.f);
        };
        a = relu(a);
        b = relu(b);
        c = relu(c);
        d = relu(d);
        scale_h4(((const half*)p.d_suh[local]) + col, a, b, c, d);
        had128(a, b, c, d, lane);
        store_h4(p.act_out + off, a, b, c, d);
    } else {
        *reinterpret_cast<float4*>(p.d_out + off) = v;
    }
}

// A kernel boundary makes every down projection visible before reduction.
// Keep the native eight-warp slot order, including zero for all-CPU rows.
__global__ void reduce(const MoeCoopParams p) {
    __shared__ float4 parts[8][32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x / 6, col = blockIdx.x % 6 * 128 + lane * 4;
    float4 o = {};
#pragma unroll
    for (int k = warp; k < TOP; k += 8) {
        int s = row * TOP + k;
        const auto [token, expert, weight, active] = slot_info(p, s);
        if (!active)
            continue;
        float4 v = *reinterpret_cast<const float4*>(p.d_out + s * H + col);
        had128(v.x, v.y, v.z, v.w, lane);
        scale_h4(((const half*)p.d_svh[expert]) + col, v.x, v.y, v.z, v.w);
        o.x += weight * v.x;
        o.y += weight * v.y;
        o.z += weight * v.z;
        o.w += weight * v.w;
    }
    parts[warp][lane] = o;
    __syncthreads();
    if (warp == 0) {
        float4 sum = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const auto v = parts[k][lane];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        *reinterpret_cast<float4*>(p.out + row * H + col) = sum;
    }
}
} // namespace

extern "C" __attribute__((visibility("default"))) int
nova_experts(cudaStream_t stream, int n, int count, float limit, const half* input, const int64_t* ids,
             const half* weights, const int64_t* ut, const int64_t* us, const int64_t* uv,
             const int64_t* dt, const int64_t* ds, const int64_t* dv, half* had, half* act, float* down,
             int* runs, float* dst) {
    if (n < 3 || n > 5 || count < TOP || count > 512 || !(limit > 0.f))
        return -1;
    if (!input || !ids || !weights || !ut || !us || !uv || !dt || !ds || !dv || !had || !act || !down ||
        !runs || !dst)
        return -1;
    MoeCoopParams p = {};
    p.bsz = n;
    p.topk = TOP;
    p.H = H;
    p.Hi = H;
    p.Ho = H;
    p.H_out = H;
    p.I = I;
    p.x_stride = H;
    p.out_stride = H;
    p.x = input;
    p.sel = ids;
    p.rw = weights;
    p.out = dst;
    p.min_expert = 0;
    p.max_expert = count;
    p.n_local = count;
    p.u_trellis = ut;
    p.u_suh = us;
    p.u_svh = uv;
    p.d_trellis = dt;
    p.d_suh = ds;
    p.d_svh = dv;
    p.act = MOE_COOP_ACT_CLAMPED_RELU2;
    p.act_limit = limit;
    p.a_global = true;
    p.had_u = had;
    p.act_out = act;
    p.d_out = down;
    p.runs = runs;
    int slots = n * TOP;
    p.slots_max = slots;
    exl3_moe_coop_rot_kernel<<<(slots * 6 + 15) / 16, 512, 0, stream>>>(p);
    project<true><<<slots * (I / 128), 256, 0, stream>>>(p);
    project<false><<<slots * (H / 32), 128, 0, stream>>>(p);
    reduce<<<n * 6, 256, 0, stream>>>(p);
    return int(cudaPeekAtLastError());
}
