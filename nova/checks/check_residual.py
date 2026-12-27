import sys,torch,statistics,os
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[1]))
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.nova_residual import update_norm
from exllamav3.modules.wide_nemo import step3
from exllamav3.modules.rmsnorm import RMSNorm
def norm(eps):
 m=RMSNorm(None,'w',eps)
 m.config=type('NemoChonkConfig',(),{})()
 m.weight=torch.randn((3072,),device='cuda',dtype=torch.bfloat16)
 return m
def ref(x,y,w,g,a,m,p,alt,am):
 u,v=step3(x,y,w,g,alt,a)
 return (None if u is None else am.forward(u,p,out_dtype=torch.half),m.forward(v,p,out_dtype=torch.half))
def ms(fn,args,repeat):
 a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
 a.record()
 for i in range(repeat):ret=fn(*args)
 b.record();b.synchronize()
 return a.elapsed_time(b)/repeat
@torch.inference_mode()
def check(n,eps,scale,timeit=False):
 x0=torch.randn((1,n,3,3072),device='cuda')*scale
 y=torch.randn((1,n,3072),device='cuda')
 w,g,a,b=[torch.randn((1,1,3,1),device='cuda')*.25 for _ in range(4)]
 m,am=norm(eps),norm(eps)
 for alt in (b,None):
  z=x0.clone();x=x0.clone()
  args=(y,w,g,a,m,{},alt,am)
  refout=ref(z,*args)
  out=update_norm(x,*args)
  assert out is not None
  for label,r,t in zip(('state','shortcut','post'),(z,*refout),(x,*out)):
   if r is None:assert t is None;continue
   dtype=torch.int16 if r.dtype==torch.half else torch.int32
   if not torch.equal(r.view(dtype),t.view(dtype)):
    raise ValueError((n,eps,scale,label,(r!=t).sum().item(),(r-t).abs().max().item()))
  del out,refout
  if timeit:
   old=[];new=[]
   for j in range(5):
    old.append(ms(ref,(z,*args),8));new.append(ms(update_norm,(x,*args),8))
   print(n,'dual',alt is not None,'median ms',statistics.median(old),statistics.median(new),flush=True)
 print(n,eps,scale,'identical bits',flush=True)
if __name__=='__main__':
 torch.manual_seed(3117)
 for i,n in enumerate([128,129,255,256,257,511,1024,4095,4096,8192,16384,32512,32768]):
  check(n,[1e-6,1e-5][i%2],[1.,0.,.001,200.,.7][i%5],timeit=n in (4096,32512) and '--no-timing' not in sys.argv)
