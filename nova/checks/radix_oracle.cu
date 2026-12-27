// Small independent order and memory check. Uses the same source as the shared helper.
// The reference orders raw FP32 keys on the CPU, then compacts in source order.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "../kernels/radix.cu"
#define CUDA(expr) do {auto e=(expr); if (e!=cudaSuccess) { fprintf(stderr,"CUDA %s at %d\n",cudaGetErrorString(e),__LINE__); exit(2); }} while(0)
static unsigned order_cpu(unsigned x){ return x>>31 ? ~x : x|0x80000000u; }
int main(){
    constexpr int rows=9, stride=32768, keep=2048;
    std::mt19937 gen(317);
    std::vector<unsigned> x(rows*stride);
    auto bits=[](float f){unsigned r;std::memcpy(&r,&f,sizeof(r));return r;};
    for (int j=0;j<stride;j++) {
        x[j]=bits(float(gen()%1999)*.0625f);
        x[stride+j]=bits(float(gen()%1200)*1.e-15f);
        x[2*stride+j]=bits(float(gen()%400)*1.e17f);
        x[3*stride+j]=j%7 ? 0xff800000u : bits(0.f);
        x[4*stride+j]=0xff800000u;
        x[5*stride+j]=j<500 ? bits(float(j)) : bits(-1.f);
        x[6*stride+j]=j%2 ? 0u : 0x80000000u;
        x[7*stride+j]=gen();
        x[8*stride+j]=bits(8.f);
    }
    unsigned *dp,*vp;
    int *ip,*cp;
    std::vector<int> indexes(rows*2*keep),counts(rows*2);
    std::vector<unsigned> vals(rows*2*keep);
    CUDA(cudaMalloc(&dp,x.size()*4));
    CUDA(cudaMalloc(&ip,indexes.size()*4));
    CUDA(cudaMalloc(&vp,vals.size()*4));
    CUDA(cudaMalloc(&cp,counts.size()*4));
    CUDA(cudaMemcpy(dp,x.data(),x.size()*4,cudaMemcpyHostToDevice));
    int n=0;
    for(int width:{2048,2049,3839,8192,8193,16384,16385,24576,24577,32767,32768})
    for(int slot:{-1,0,1}){
        int shift=slot==1?stride:0;
        CUDA(cudaMemset(ip,0xfe,indexes.size()*4));
        CUDA(cudaMemset(vp,0xfe,vals.size()*4));
        CUDA(cudaMemset(cp,0xfe,counts.size()*4));
        CUDA(cudaError_t(run_radix(reinterpret_cast<uint4*>(dp),width,rows,ip,vp,cp,slot,shift,nullptr)));
        CUDA(cudaMemcpy(indexes.data(),ip,indexes.size()*4,cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(vals.data(),vp,vals.size()*4,cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(counts.data(),cp,counts.size()*4,cudaMemcpyDeviceToHost));
        for(int r=0;r<rows;r++){
            auto key=[&](int j){return order_cpu(x[r*stride+j]);};
            std::vector<unsigned> keys;
            for (int j=0;j<width;j++) if(key(j)>0x007fffffu) keys.push_back(key(j));
            std::sort(keys.begin(),keys.end(),std::greater<unsigned>());
            unsigned cutoff=keys.size()<keep?0x007fffffu:keys[keep-1];
            std::vector<int> expected;
            for(int j=0;j<width;j++) if(key(j)>cutoff) expected.push_back(j);
            if(cutoff>0x007fffffu) for(int j=0;j<width && expected.size()<keep;j++)
                if(key(j)==cutoff) expected.push_back(j);
            int off=slot<0?r:r*2+slot;
            if (slot>=0 && (counts[off]!=int(expected.size())||unsigned(counts[off^1])!=0xfefefefeu))return 3;
            for (int j=0;j<keep;j++){
                int pos=off*keep+j;
                if (j>=int(expected.size())){
                    if (slot<0 && indexes[pos]!=-1) return 4;
                    if (slot>=0 && unsigned(indexes[pos])!=0xfefefefeu) return 5;
                } else if(indexes[pos]!=shift+expected[j] || (slot>=0 && vals[pos]!=x[r*stride+expected[j]])){
                    fprintf(stderr,"Mismatch width=%d slot=%d row=%d pos=%d\n",width,slot,r,j);
                    return 6;
                }
                if(slot>=0 && (unsigned(indexes[(off^1)*keep+j])!=0xfefefefeu || vals[(off^1)*keep+j]!=0xfefefefeu))return 7;
            }
            n++;
        }
    }
    CUDA(cudaFree(cp)); CUDA(cudaFree(ip)); CUDA(cudaFree(vp)); CUDA(cudaFree(dp));
    CUDA(cudaDeviceReset());
    printf("PASS for %d rows against CPU sort, including tie order and slot guards\n",n);
    return 0;
}
