import torch, sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[1]))
from exllamav3.modules.nova_rows import scatter_ok,weighted_rows

@torch.inference_mode()
def stress():
    torch.manual_seed(71176)
    dev="cuda"
    peak=0
    for b,n in [(2,21),(7,513),(16,1003),(12,1253),(4,4096)]:
        count=torch.randint(n//2,n+1,(b,),dtype=torch.long)
        count[0]=n
        x=torch.empty(n,768,dtype=torch.half,device=dev)
        tok=torch.cat([torch.randperm(n,device=dev)[:k] for k in count]+[torch.tensor([n],device=dev)])
        w=torch.rand(tok.shape,device=dev,dtype=torch.float16)
        w[-1]=0
        meta=torch.zeros(12,b+8,dtype=torch.long,device=dev)[:,1:b+1]
        meta[1]=count.cumsum(0)-count
        meta[2]=count
        d=torch.randn(b,n,768,device=dev)
        out=torch.randn(n+1,768,device=dev)
        target=out.double()
        abs_sum=target.abs()
        upstream=out.clone()
        weighted=(d*0).view(-1,768)
        rows=(torch.arange(n,device=dev)<meta[2,:,None])
        ix=meta[1,:,None]+torch.arange(n,device=dev)
        ix[~rows]=len(tok)-1
        ix=ix.flatten()
        ids=tok[ix]
        weighted.copy_(d.view(-1,768)*w[ix,None].float())
        upstream.index_add_(0,ids,weighted)
        target.index_add_(0,ids,weighted.double())
        abs_sum.index_add_(0,ids,weighted.abs().double())
        assert scatter_ok(x,out,tok,w,meta,b,n)
        weighted_rows(tok,w,meta,d,out,b,n)
        assert torch.equal(upstream[n],out[n])
        for v in (out,upstream):
            err=(v.double()-target).abs()/abs_sum.clamp_min(1e-20)
            r=err.max().item()
            assert r <= b * 2**-23,(b,n,r)
            peak=max(peak,r)
        torch.use_deterministic_algorithms(True)
        assert not scatter_ok(x,out,tok,w,meta,b,n)
        torch.use_deterministic_algorithms(False)
    print("Five randomized repeated-token groups passed, maximum absolute error divided by sum of absolute terms",peak)
if __name__=='__main__':stress()
