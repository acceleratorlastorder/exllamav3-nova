"""Exercise the text-copy gate without loading a model."""
from pathlib import Path
from types import SimpleNamespace
import ast,sys,torch

def test(source):
 tree=ast.parse(source.read_text())
 fn,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_nova_continuation']
 env={'torch':torch}
 exec(compile(ast.Module([fn],type_ignores=[]),str(source),'exec'),env)
 call=env[fn.name]
 trace=[]
 class Ids:
  def __init__(self,v): self.t=torch.arange(v).view(1,-1)
  def __len__(self): return self.t.shape[-1]
  def torch(self): return self.t
 seq=SimpleNamespace(input_ids=Ids(100),sequence_ids=Ids(150))
 job=SimpleNamespace(sam=True,embeddings=[],new_tokens=50,sequences=[seq])
 g=SimpleNamespace(active_jobs=[job],hybrid_draft_tokens=15,row_limited=lambda v:v)
 def matcher(ids):
  assert ids is seq.sequence_ids.t
  trace.append(True);return 16,31
 job.suffix_match=matcher
 token=torch.tensor([[31]])
 ans=call(g,token)
 assert ans.tolist()==[list(range(31,46))]
 ans.fill_(0)
 assert seq.input_ids.t[0,31].item()==31
 assert call(g,token+1) is None
 for o,attr,val in [(g,'active_jobs',[]),(g,'active_jobs',[job,job]),(job,'embeddings',[object()]),(job,'sam',None),
                    (job,'new_tokens',14),(g,'row_limited',lambda n:7),(seq,'input_ids',Ids(29))]:
  old=getattr(o,attr)
  setattr(o,attr,val)
  trace.clear()
  assert call(g,token) is None and not trace
  setattr(o,attr,old)
 assert call(g,token.view(1)) is None
 for i,j in [(17,31),(0,0),(0,86),(96,111)]:
  job.suffix_match=lambda t:(i,j)
  assert call(g,torch.tensor([[j]])) is None
 job.suffix_match=lambda t:(70,85)
 assert call(g,torch.tensor([[85]])).tolist()==[list(range(85,100))]
 print('Gate passed input bounds, exact threshold, rejection, independent buffer, multi-row, vision and limited-window checks')
if __name__=='__main__':test(Path(sys.argv[1])/'exllamav3/generator/generator.py')
