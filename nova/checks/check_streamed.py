import torch,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[1]))
from exllamav3.modules.nova_rows import scatter_ok,weighted_rows
dev='cuda'
def check(B,M,repeat,reverse):
 counts=[M-max(0,(i*29)%M) for i in range(B)]
 offsets=[sum(counts[:i]) for i in range(B)]
 valid=sum(counts)
 if reverse:counts.reverse();offsets.reverse()
 n=M if repeat else valid
 meta=torch.zeros((12,B+7),device=dev,dtype=torch.long)[:,3:B+3]
 meta[1]=torch.tensor(offsets,device=dev);meta[2]=torch.tensor(counts,device=dev)
 x=torch.empty(n,768,device=dev,dtype=torch.half)
 tok=torch.cat((torch.randperm(valid,device=dev)%n,torch.tensor([n],device=dev)))
 w=torch.randint(-8,9,(valid+1,),device=dev).half()/16
 y=torch.randint(-4096,4096,(B,M,768),device=dev).float()/2048
 out=torch.randn(n+1,768,device=dev) if not repeat else torch.zeros(n+1,768,device=dev)
 expected=out.clone()
 assert scatter_ok(x,out,tok,w,meta,B,M)
 weighted_rows(tok,w,meta,y,out,B,M)
 for i,(o,c) in enumerate(zip(offsets,counts)):
  expected.index_add_(0,tok[o:o+c],y[i,:c]*w[o:o+c,None].float())
 assert torch.equal(out,expected),(B,M,repeat,reverse,(out-expected).abs().max())
 assert not scatter_ok(x,out[:,:-1],tok,w,meta,B,M)
 assert not scatter_ok(x,out,tok.int(),w,meta,B,M)
 assert not scatter_ok(x,out,tok,w.float(),meta,B,M)
torch.manual_seed(1664)
for B,M in [(1,1),(3,63),(5,130),(16,71),(8,510),(1,16384),(14,925),(16,1024),(8,2011)]:
 for repeat in (True,False):
  for rev in (True,False):check(B,M,repeat,rev)
print('36 groups matched bitwise, including repeated rows with exactly representable sums and strided metadata')
