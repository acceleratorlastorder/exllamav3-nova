// SM86 NemoChonk prefill. Emit the exact ascending union for two or four DSA queries.
// Four bits per logical position replace sorting the packed int32 keys for each query group.
#include <cuda_runtime.h>
#include <cstdint>
namespace {
constexpr int N = 512, K = 2048, span = 32768;
constexpr unsigned all = 0xffffffffu;
__device__ __forceinline__ unsigned scan(unsigned v) {
    #pragma unroll
    for (int d=1; d<32; d*=2) {
        unsigned x=__shfl_up_sync(all,v,d);
        if ((threadIdx.x & 31)>=d) v+=x;
    }
    return v;
}
template<int G>
__global__ __launch_bounds__(N) void join_queries(
    const int *__restrict__ src, int rows, int pos, int stride,
    int *__restrict__ block, unsigned char *__restrict__ mask, int *__restrict__ len) {
    __shared__ unsigned map[span/8], counts[N/32];
    int t=threadIdx.x, g=blockIdx.x, lane=t%32, w=t/32;
    int end=min(pos+rows,pos+(g+1)*G);
    unsigned pick[G*K/N];
    #pragma unroll
    for(int j=0;j<G*K/N;++j) {
        int i=g*(G*K)+j*N+t;
        pick[j]= i<rows*K ? unsigned(src[i]) : ~0u;
    }
    unsigned written=0;
    for(unsigned base=0;base<unsigned(end);base+=span) {
        #pragma unroll
        for(int j=0;j<span/(N*8);++j) map[j*N+t]=0;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<G*K/N;++j) {
            unsigned rel=pick[j]-base;
            if (rel<span && pick[j]<unsigned(end))
                atomicOr(&map[rel/8],1u<<((rel%8)*4+j/(K/N)));
        }
        __syncthreads();
        constexpr int B=span/(N*8);
        // Each thread processes 8 contiguous nibbles per pass, in source order.
        unsigned a[B], prefix[B];
        #pragma unroll
        for(int j=0;j<B;++j) {
            unsigned bits=a[j]=map[t+j*N];
            unsigned nz=(bits|(bits>>1)|(bits>>2)|(bits>>3))&0x11111111u;
            unsigned n=__popc(nz);
            unsigned part=scan(n);
            prefix[j]=part-n;
            if(lane==31) counts[w]=part;
            __syncthreads();
            unsigned x=lane<N/32 ? counts[lane] : 0;
            unsigned sum=scan(x);
            prefix[j]+=written+__shfl_sync(all,sum-x,w);
            written+=__shfl_sync(all,sum,N/32-1);
            __syncthreads();
        }
        #pragma unroll
        for(int j=0;j<B;++j) {
            unsigned bits=a[j], dst=g*stride+prefix[j];
            while(bits) {
                int bit=(__ffs(bits)-1)&~3;
                block[dst]=base+(t+j*N)*8+bit/4;
                mask[dst++]=(bits>>bit)&15u;
                bits &= ~(15u<<bit);
            }
        }
    }
    if(t==0)len[g]=written;
}
}
extern "C" __attribute__((visibility("default"))) int build_union_grouped(
    const int *src, int rows, int pos, int stride, int group,
    int *block, unsigned char *mask, int *len, cudaStream_t stream) {
    if (rows<=0 || rows>65536 || pos<0 || pos>1048576-rows ||
        (group!=2 && group!=4) || stride < ((min(rows+pos,group*K)+3)/4)*4) return cudaErrorInvalidValue;
    if (group == 4)
        join_queries<4><<<(rows+3)/4,N,0,stream>>>(src,rows,pos,stride,block,mask,len);
    else
        join_queries<2><<<(rows+1)/2,N,0,stream>>>(src,rows,pos,stride,block,mask,len);
    return cudaGetLastError();
}
