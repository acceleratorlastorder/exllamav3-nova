# SM86 specialization of exllamav3/vendor/fla/chunk_o.py and __init__.py.
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# MIT license, see vendor/fla/LICENSE. NemoChonk uses 3 updates per output.
# Preserve every state update but omit the two unobserved queries per token.
import torch
import triton
import triton.language as tl
from ..vendor.fla.op import exp2
from ..vendor.fla import (l2norm_fwd, chunk_local_cumsum, RCP_LN2,
    chunk_gated_delta_rule_fwd_intra, chunk_gated_delta_rule_fwd_h)

@triton.jit(do_not_specialize=['T'])
def _compact_o(Q,K,V,H,G,O,T,scale,BK:tl.constexpr):
    i=tl.program_id(0)
    head=tl.program_id(1)
    # Only expanded rows 2, 5, 8, ... are consumed. For tile i, the
    # first offset is 2 - (i % 3) because 64 mod 3 == 1.
    start=i*64
    col=start+tl.arange(0,64)
    row=start+2-(i%3)+tl.arange(0,32)*3
    valid=(row<T)&(row<start+64)
    vd=tl.arange(0,64)
    a=tl.zeros((32,64),tl.float32)
    o=tl.zeros((32,64),tl.float32)
    for b in range(128//BK):
        d=b*BK+tl.arange(0,BK)
        q=tl.load(Q+((row[:,None]//3)*24+head)*128+d[None,:],mask=valid[:,None],other=0.)
        kt=tl.load(K+(col[None,:]*24+head)*128+d[:,None],mask=col[None,:]<T,other=0.)
        h=tl.load(H+((i*24+head)*128+d[:,None])*64+vd[None,:])
        o+=tl.dot(q,h)
        a+=tl.dot(q,kt)
    gr=tl.load(G+row*24+head,mask=valid,other=0.)
    gc=tl.load(G+col*24+head,mask=col<T,other=0.)
    o=o*exp2(gr)[:,None]
    a=a*exp2(gr[:,None]-gc[None,:])
    a=tl.where((row[:,None]>=col[None,:])&valid[:,None]&(col[None,:]<T),a,0.)
    v=tl.load(V+(col[:,None]*24+head)*64+vd[None,:],mask=col[:,None]<T,other=0.)
    # Match the stock SM86 rounding order in the final multiply-add.
    o=tl.fma(tl.dot(a.to(v.dtype),v),scale,o*scale)
    tl.store(O+((row[:,None]//3)*24+head)*64+vd[None,:],o.to(tl.bfloat16),mask=valid[:,None])

import os
_pack_enabled = os.environ.get("EXL3_NEMO_PACK") == "1"
_pack_seen = False

def unpack(raw):
    global _pack_seen
    if _pack_enabled:
        if not _pack_seen:
            print("Nemo SM86 active | fused QKV layout and normalization", flush=True)
            _pack_seen=True
        return _packed(raw)
    n=raw.shape[1]
    q=raw[:,:,:3072].contiguous().view(1,n,24,128)
    k=raw[:,:,3072:12288].view(1,n,24,3,128).transpose(2,3).contiguous().view(1,3*n,24,128)
    v=raw[:,:,12288:].view(1,n,24,3,64).transpose(2,3).contiguous().view(1,3*n,24,64)
    return q,k,v

_compact_seen = False
def compact(q,k,v,g,beta,state,save_state,step=2048,bk=64,snapshot=None):
    n=q.shape[1]
    out=torch.empty((1,n,24,64),dtype=q.dtype,device=q.device)
    for i in range(0,n,step):
        end=min(i+step,n)
        part=slice(3*i,3*end)
        if _pack_enabled:
            qs=q[:,i:end]
            ks=k[:,part]
        else:
            qs=l2norm_fwd(q[:,i:end],return_rstd=False)[0]
            ks=l2norm_fwd(k[:,part],return_rstd=False)[0]
        gs=chunk_local_cumsum(g[:,part].contiguous(),chunk_size=64,scale=RCP_LN2)
        w,u,_=chunk_gated_delta_rule_fwd_intra(k=ks,v=v[:,part],g=gs,beta=beta[:,part].contiguous(),chunk_size=64)
        # A 256-token page ends on a 64-update tile boundary. Save the
        # unrounded scan row there, or reuse the existing end-of-step state.
        tile=0
        if snapshot is not None and i < snapshot.offset < end:
            tile=(snapshot.offset-i)*3//64
            snapshot.scan=torch.empty((1,24,128,64),dtype=torch.float32,device=q.device)
        h,vn,state=chunk_gated_delta_rule_fwd_h(k=ks,w=w,u=u,g=gs,
            initial_state=state,output_final_state=save_state or end<n,chunk_size=64,
            snapshot=snapshot.scan if tile else None,snapshot_tile=tile)
        if snapshot is not None and snapshot.offset==end:
            snapshot.scan=state
        t=(end-i)*3
        with torch.cuda.device(q.device):
            _compact_o[(triton.cdiv(t,64),24)](qs,ks,vn,h,gs,out[:,i:end],t,
                                         scale=128**-0.5,BK=bk,num_warps=4,num_stages=2)
        del qs,ks,gs,w,u,_,h,vn
    global _compact_seen
    if not _compact_seen:
        print("Nemo SM86 active | Triton recurrent output | three updates per token", flush=True)
        _compact_seen = True
    return out,state if save_state else None

# Gather the three K/V planes in the layout used by the recurrent kernels.
# Normalize all 128-element Q and K rows during the gather. The reduction
# matches the vendor kernel's FP32 sum followed by a single BF16 rounding.
@triton.jit
def _pack_qkv(X,Q,K,V, N, EPS, BT:tl.constexpr):
    p = tl.program_id(0)
    row = p*BT + tl.arange(0,BT)
    t = row // 96
    plane = (row // 24) % 4
    h = row % 24
    isq = plane == 0
    qoff = t*24 + h
    koff = t*72 + (plane-1)*24 + h
    inoff = t*16896 + tl.where(isq,h*128,3072+(h*3+plane-1)*128)
    col=tl.arange(0,128)
    valid = t < N
    x=tl.load(X+inoff[:,None]+col[None,:], mask=valid[:,None],other=0.).to(tl.float32)
    scale=1 / tl.sqrt(tl.sum(x*x,1) + EPS)
    y=(x*scale[:,None]).to(tl.bfloat16)
    tl.store(Q+qoff[:,None]*128+col[None,:],y,mask=(valid & isq)[:,None])
    tl.store(K+koff[:,None]*128+col[None,:],y,mask=(valid & ~isq)[:,None])
    voff = t*16896 + 12288 + (h*3+plane-1)*64
    vc=tl.arange(0,64)
    v=tl.load(X+voff[:,None]+vc[None,:],mask=(valid & ~isq)[:,None],other=0.)
    tl.store(V+koff[:,None]*64+vc[None,:],v,mask=(valid & ~isq)[:,None])

def _packed(raw,bt=32,nw=4):
    n=raw.shape[1]
    q=raw.new_empty((1,n,24,128))
    k=raw.new_empty((1,n*3,24,128))
    v=raw.new_empty((1,n*3,24,64))
    with torch.cuda.device(raw.device):
        _pack_qkv[(triton.cdiv(n*96,bt),)](raw,q,k,v,n,1e-6,bt,num_warps=nw)
    return q,k,v
