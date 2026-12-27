#include "../kernels/union.cu"
#include <cstdio>
#include <vector>
#include <random>
#include <cstdlib>
#include <map>
#define CUDA(expr) do { auto err=(expr); if(err!=cudaSuccess){ fprintf(stderr,"%s at %d\n",cudaGetErrorString(err),__LINE__); std::exit(1);} }while(0)
int main(){
    std::mt19937 random(921);
    int tests=0;
    for(int group: {2,4}) for(int rows: {1,2,3,4,9,17,31,34}) for(int end:{64,2048,2049,32767,32768,32769,65700,131072,261888,262144}){
        int count=(rows+group-1)/group, pos=end-rows, stride=((std::min(end,2049*group)+3)/4)*4;
        std::vector<int> in(rows*2048), out(stride*count),length(count);
        std::vector<unsigned char> masks(stride*count);
        std::vector<std::map<int,int>> expected(count);
        for(int r=0;r<rows;r++) for(int j=0;j<2048;j++) {
            int x=int(random()%(pos+r+1));
            if(r<4 && j%3==0)x=-1;
            if(r>=4 && r<8)x=pos+r;
            if(r>=8 && r<12)x=-1;
            if(r>=12 && r<16 && pos>=8192)x=(r-12)*2048+j;
            in[r*2048+j]=x;
            if(x>=0)expected[r/group][x]|=1<<(r%group);
        }
        int *src,*ids,*len;unsigned char *mask;
        CUDA(cudaMalloc(&src,in.size()*4));
        CUDA(cudaMalloc(&ids,out.size()*4));
        CUDA(cudaMalloc(&mask,masks.size()));
        CUDA(cudaMalloc(&len,count*4));
        CUDA(cudaMemcpy(src,in.data(),in.size()*4,cudaMemcpyHostToDevice));
        CUDA(cudaError_t(build_union_grouped(src,rows,pos,stride,group,ids,mask,len,0)));
        CUDA(cudaMemcpy(out.data(),ids,out.size()*4,cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(masks.data(),mask,masks.size(),cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(length.data(),len,count*4,cudaMemcpyDeviceToHost));
        for(int g=0;g<count;g++){
            if (length[g]!=int(expected[g].size()))return 3;
            int idx=g*stride;
            for(auto x:expected[g]){
                if (x.first!=out[idx]||x.second!=masks[idx])return 4;
                idx++;
            }
        }
        CUDA(cudaFree(src));CUDA(cudaFree(ids));CUDA(cudaFree(mask));CUDA(cudaFree(len));
        tests++;
    }
    CUDA(cudaDeviceReset());
    printf("PASS %d shapes, including duplicate, padded, empty and disjoint rows and 256K boundary\n",tests);
}
