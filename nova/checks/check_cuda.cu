#include <initializer_list>
#include "../kernels/prefill.cu"
#include "../kernels/scatter.cu"
#include <cstdio>
#include <cstdlib>
#define OK(x) do{auto rc=x; if(rc!=0){printf("err %d %d\n",int(rc),__LINE__);exit(1);}}while(0)
template <class T> T* alloc(size_t n){T* t; OK(cudaMalloc(&t,n*sizeof(T)));OK(cudaMemset(t,0,n*sizeof(T)));return t;}
int main(){
 const int N=32768;
 auto x=alloc<Quad>(3*N*768),y=alloc<Quad>(N*768);
 auto w=alloc<float>(3);
 auto gamma=alloc<Weights>(768);
 auto post=alloc<Result>(N*768),pre=alloc<Result>(N*768);
 auto tok=alloc<int64_t>(N+1),off=alloc<int64_t>(16),cnt=alloc<int64_t>(16);
 auto weight=alloc<half>(N+1);
 auto down=alloc<float4>(N*192);
 auto out=alloc<float>((N+1)*768);
 int64_t ci[16],oi[16];
 for(int i=0;i<16;i++){ci[i]=2048-i;oi[i]=i*2048;}
 OK(cudaMemcpy(cnt,ci,sizeof(ci),cudaMemcpyHostToDevice));
 OK(cudaMemcpy(off,oi,sizeof(oi),cudaMemcpyHostToDevice));
 for(int n:{128,129,4096,32512,32768}){
    OK(prefill(0,n,x,y,w,w,w,gamma,post,1e-6f,w,gamma,pre));
    OK(prefill(0,n,x,y,w,w,w,gamma,post,1e-5f,nullptr,nullptr,nullptr));
 }
 OK(accumulate(tok,weight,off,cnt,down,out,16,2048,0));
 OK(cudaDeviceSynchronize());
 for(void* ptr:{(void*)x,(void*)y,(void*)w,(void*)gamma,(void*)post,(void*)pre,(void*)tok,(void*)off,(void*)cnt,(void*)weight,(void*)down,(void*)out})OK(cudaFree(ptr));
 printf("Independent CUDA harness passed\n");
}
