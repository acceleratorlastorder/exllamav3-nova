// Exact selection for paged, FP32 NemoChonk DSA prefill on SM86.
// One CTA owns a row. Retain up to 32 keys per lane. A coarse histogram
// narrows the threshold. Refine the actual ordered bits, including clamped tails.
#include <cuda_runtime.h>
#include <stdint.h>
namespace {
constexpr unsigned FULL = 0xffffffffu;
constexpr unsigned NEG_INF = 0x007fffffu;
constexpr int N = 1024;
constexpr int K = 2048;
constexpr int BIAS = (0xc0000000u >> 17) - 512;
__device__ __forceinline__ unsigned ordered(unsigned bits) {
    unsigned u = (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
    return u > NEG_INF ? u : 0;
}
__device__ __forceinline__ int coarse(unsigned u) {
    return min(1023, max(0, int(u >> 17) - BIAS));
}
__device__ __forceinline__ unsigned scan(unsigned x) {
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        unsigned prev = __shfl_up_sync(FULL, x, d);
        if ((threadIdx.x & 31) >= d) x += prev;
    }
    return x;
}
// All 32 warps search in parallel. The sole crossing lane publishes
// the bin and the residual rank within that bin.
__device__ __forceinline__ void descend(int *hist, unsigned *sums, int *answer, int need) {
    int t = threadIdx.x, w = t / 32, lane = t % 32;
    __syncthreads();
    unsigned val = hist[1023 - t];
    unsigned part = scan(val);
    if (lane == 31) sums[w] = part;
    __syncthreads();
    unsigned warp = sums[lane];
    unsigned incl = scan(warp);
    unsigned total = __shfl_sync(FULL, incl, w) + part - __shfl_sync(FULL, warp, w);
    if (total >= need && total - val < need) {
        answer[0] = 1023 - t;
        answer[1] = need - (total - val);
    }
    if (t == 1023 && total < need) { answer[0] = -1; answer[1] = 0; }
    __syncthreads();
}

template<int GROUPS, bool TILE>
__global__ __launch_bounds__(1024,1) void select2048(
        const uint4 *__restrict__ scores, int T, int *__restrict__ ids,
        unsigned *__restrict__ vals, int *__restrict__ counts, int slot, int offset) {
    __shared__ int hist[1024], hit[2];
    __shared__ unsigned sums[GROUPS][32], ends[GROUPS];
    int t = threadIdx.x, lane = t % 32, w = t / 32;
    const uint4 *row = scores + blockIdx.x * 8192;
    int out = TILE ? 2 * blockIdx.x + slot : blockIdx.x;
    unsigned keys[GROUPS * 8];
    hist[t] = 0;
    #pragma unroll
    for (int j = 0; j < 2*GROUPS; ++j) {
        int loc = 2 * (t + N * (j/2)) + j % 2;
        // Fixed 32768-column backing store. Never read a fully invisible vector.
        uint4 p = loc*4 < T ? row[loc] : make_uint4(0,0,0,0);
        unsigned v[4] = {p.x,p.y,p.z,p.w};
        #pragma unroll
        for (int a=0;a<4;++a) keys[4*j+a] = loc*4+a<T ? ordered(v[a]) : 0;
    }
    __syncthreads();
    #pragma unroll
    for (int i=0;i<GROUPS*8;++i)
        if (keys[i]) atomicAdd(hist + coarse(keys[i]), 1);
    descend(hist,sums[0],hit,K);
    int first = hit[0], need = hit[1];
    unsigned threshold = 0;
    if (first >= 0) {
        // Most thresholds have only 17 unresolved bits. For either outer
        // bucket run a full-width refinement, with identical comparison rules.
        bool inner = first != 0 && first != 1023;
        if (!inner) need = K;
        unsigned prefix = inner ? (unsigned(first + BIAS) << 17) : 0;
        int bits = inner ? 17 : 32;
        #pragma unroll 1
        while (bits > 0) {
            int next = max(0, bits - 9);
            unsigned mask = bits == 32 ? 0u : ~0u << bits;
            hist[t] = 0;
            __syncthreads();
            #pragma unroll
            for (int i=0;i<GROUPS*8;++i) {
                unsigned u = keys[i];
                if (u && ((u & mask) == prefix)) atomicAdd(hist + ((u >> next) & ((1u << (bits-next))-1u)), 1);
            }
            descend(hist,sums[0],hit,need);
            prefix |= unsigned(hit[0]) << next;
            need = hit[1];
            bits = next;
        }
        threshold = prefix;
    }
    // Count strictly greater keys and ties simultaneously. Each count fits
    // in 16 bits. Prefix order is group, warp, lane, then bit in each byte.
    unsigned gt=0, eq=0, before[GROUPS];
    #pragma unroll
    for (int i=0;i<GROUPS*8;++i) {
        gt |= unsigned(keys[i] > threshold) << i;
        eq |= unsigned(keys[i] == threshold && threshold != 0) << i;
    }
    #pragma unroll
    for (int g=0;g<GROUPS;++g) {
        unsigned n=__popc((gt>>(8*g))&255u) | (__popc((eq>>(8*g))&255u)<<16);
        unsigned sum=scan(n);
        before[g]=sum-n;
        if (lane==31) sums[g][w]=sum;
    }
    __syncthreads();
    if (w<GROUPS) {
        unsigned n=sums[w][lane], acc=scan(n);
        sums[w][lane]=acc-n;
        if (lane==31) ends[w]=acc;
    }
    __syncthreads();
    unsigned base=0;
    #pragma unroll
    for (int g=0;g<GROUPS;++g) {
        before[g] += base + sums[g][w];
        base += ends[g];
    }
    int more=base & 65535, count=min(K,more+int(base>>16));
    if (TILE) { if(t==0) counts[out]=count; }
    else { for (int i=t; i<K; i+=N) if (i>=count) ids[out*K+i]=-1; }
    #pragma unroll
    for (int g=0;g<GROUPS;++g) {
        unsigned m=((gt|eq)>>(8*g))&255u;
        int a=before[g]&65535, b=more+(before[g]>>16);
        while(m) {
            int bit=__ffs(m)-1;
            int idx=(g*N+t)*8+bit;
            int pos=(gt & (1u << (g*8+bit))) ? a++ : b++;
            if (pos<K) {
                ids[out*K+pos]=idx+offset;
                if (TILE) vals[out*K+pos]=reinterpret_cast<const unsigned*>(row)[idx];
            }
            m &= m-1;
        }
    }
}
}
extern "C" __attribute__((visibility("default"))) int run_radix(
        const uint4 *scores, int T, int rows, int *ids, unsigned *vals, int *counts,
        int slot, int offset, cudaStream_t stream) {
    if (T < K || T > 32768 || rows < 1 || rows > 1024) return cudaErrorInvalidValue;
    #define RUN(B) if (slot>=0) select2048<B,true><<<rows,N,0,stream>>>(scores,T,ids,vals,counts,slot,offset); \
                    else select2048<B,false><<<rows,N,0,stream>>>(scores,T,ids,vals,counts,slot,offset)
    if (T<=8192) {RUN(1);} else if (T<=16384) {RUN(2);}
    else if (T<=24576) {RUN(3);} else {RUN(4);}
    return cudaGetLastError();
}
