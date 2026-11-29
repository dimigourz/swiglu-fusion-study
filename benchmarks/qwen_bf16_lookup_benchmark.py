#!/usr/bin/env python3
"""Lossless BF16 coefficient reuse; CUDA timing with Triton, CPU self-test.
No weight quantization. Different FP accumulation order can change outputs.
"""
import argparse, json, time, statistics
import numpy as np
import torch
import torch.nn.functional as F
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def product_kernel(X, V, T, K:tl.constexpr, R:tl.constexpr, BLOCK:tl.constexpr):
        p = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
        b = tl.program_id(1)
        mask = p < K*R
        x = tl.load(X+b*K+p//R, mask, 0).to(tl.float32)
        v = tl.load(V+p, mask, 0).to(tl.float32)
        tl.store(T+b*K*R+p, x*v, mask)

    @triton.jit
    def sum_kernel(T, I, Y, M:tl.constexpr, K:tl.constexpr, R:tl.constexpr,
                   BK:tl.constexpr, NS:tl.constexpr):
        row = tl.program_id(0)
        s = tl.program_id(1)
        b = tl.program_id(2)
        j = s*BK + tl.arange(0,BK)
        code = tl.load(I+row*K+j, j<K, 0).to(tl.int32)
        idx = tl.abs(code)-1
        p = tl.load(T+b*K*R+j*R+idx, (j<K)&(code!=0), 0.)
        p = tl.where(code<0,-p,p)
        total = tl.sum(p,0)
        tl.store(Y+(b*M+row)*NS+s,total)

class Lookup:
    def __init__(self,w,device):
        assert w.dtype==torch.bfloat16
        self.m,self.k=w.shape
        bits=w.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
        codes=np.empty(bits.shape,dtype=np.int16)
        vals=[]
        for j in range(self.k):
            a=bits[:,j]&np.uint16(0x7fff)
            v,inv=np.unique(a,return_inverse=True)
            if np.any(v>=0x7f80): raise ValueError('nonfinite weights')
            # zero is represented by code 0, nonzero codes are one-based
            nz=v!=0
            ids=np.cumsum(nz)[inv].astype(np.int16)
            ids[a==0]=0
            codes[:,j]=np.where((bits[:,j]&0x8000)!=0,-ids,ids)
            vals.append(v[nz])
        self.r=1 << (max(1,max(map(len,vals)))-1).bit_length()
        table=np.zeros((self.k,self.r),np.uint16)
        for j,v in enumerate(vals): table[j,:len(v)]=v
        self.v=torch.from_numpy(table.view(np.int16)).view(torch.bfloat16).to(device)
        self.i=torch.from_numpy(codes).to(device)
        self.unique=sum(map(len,vals))
        self.device=device
    def torch_apply(self,x,out_dtype=None):
        # Portable correctness reference; chunked to limit temporary memory.
        t=x.float()[:,:,None]*self.v.float()[None,:,:]
        j=torch.arange(self.k,device=x.device)[None,:]
        out=[]
        for c in self.i.split(128,dim=0):
            c=c.long()
            p=t[:,j,(c.abs()-1).clamp_min(0)]
            p=torch.where(c[None,:,:]<0,-p,p)
            p=torch.where(c[None,:,:]==0,0.,p)
            out.append(p.sum(-1))
        y=torch.cat(out,dim=1)
        return y.to(out_dtype or x.dtype)
    def cuda_apply(self,x,out_dtype=None,bk=1024):
        b=x.shape[0]; ns=triton.cdiv(self.k,bk)
        t=torch.empty((b,self.k,self.r),device=x.device,dtype=torch.float32)
        p=torch.empty((b,self.m,ns),device=x.device,dtype=torch.float32)
        product_kernel[(triton.cdiv(self.k*self.r,256),b)](x,self.v,t,self.k,self.r,256)
        sum_kernel[(self.m,ns,b)](t,self.i,p,self.m,self.k,self.r,bk,ns,num_warps=4)
        return p.sum(-1).to(out_dtype or x.dtype)
    def apply(self,x,out_dtype=None):
        if x.is_cuda and triton is not None: return self.cuda_apply(x,out_dtype)
        return self.torch_apply(x,out_dtype)
    def info(self):
        return dict(rows=self.m,cols=self.k,distinct_products=self.unique,
                    padded_products=self.k*self.r,index_bytes=self.i.numel()*2,
                    codebook_bytes=self.v.numel()*2,product_table_bytes=self.k*self.r*4)

def rel(a,b):
    a,b=a.float(),b.float()
    return ((a-b).norm()/b.norm().clamp_min(1e-30)).item()

def benchmark(fn,device,iters):
    for _ in range(5): fn()
    if device.startswith('cuda'):
        torch.cuda.synchronize()
        results=[]
        for _ in range(3):
            a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(iters): fn()
            b.record(); b.synchronize()
            results.append(a.elapsed_time(b)/iters)
        return statistics.median(results)
    start=time.perf_counter()
    for _ in range(iters): fn()
    return (time.perf_counter()-start)*1000/iters

@torch.inference_mode()
def selftest(device):
    torch.manual_seed(7)
    w=torch.randint(-5,6,(31,19)).to(torch.bfloat16)
    x=torch.randint(-3,4,(3,19)).to(device=device,dtype=torch.bfloat16)
    q=Lookup(w,device)
    ref=x.float()@w.to(device).float().T
    got=q.apply(x,torch.float32)
    err=rel(got,ref)
    assert err==0,err
    # Noninteger weights, odd dimensions, zeros and signs.
    w=torch.randn(43,37).to(torch.bfloat16); w[0,0]=0
    x=torch.randn(2,37,device=device).to(torch.bfloat16)
    q=Lookup(w,device)
    ref=x.float()@w.to(device).float().T
    err2=rel(q.apply(x,torch.float32),ref)
    assert err2<2e-6,err2
    print('SELFTEST',json.dumps(dict(device=device,integer_error=err,random_fp32_error=err2)))

@torch.inference_mode()
def run(args):
    from transformers import AutoModelForCausalLM
    dev=args.device
    if dev.startswith('cuda') and triton is None:
        raise RuntimeError('Triton is required for CUDA timing; install compatible triton in your torch environment.')
    torch.backends.cuda.matmul.allow_tf32=False
    selftest(dev)
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16).eval()
    layers=model.model.layers
    ids=list(range(len(layers))) if args.layers=='all' else [0 if s=='first' else len(layers)//2 if s=='mid' else len(layers)-1 if s=='last' else int(s) for s in args.layers.split(',')]
    print('CONFIG',json.dumps(dict(model=args.model,device=dev,gpu=torch.cuda.get_device_name() if dev.startswith('cuda') else None,torch=torch.__version__,triton=getattr(triton,'__version__',None),input='synthetic BF16 Gaussian RMS-normalized; isolated MLP')))
    for li in ids:
        mlp=layers[li].mlp
        u0,g0,d0=(mlp.up_proj.weight.detach(),mlp.gate_proj.weight.detach(),mlp.down_proj.weight.detach())
        assert all(p.bias is None for p in [mlp.up_proj,mlp.gate_proj,mlp.down_proj]),'Expected bias-free MLP'
        m,n=u0.shape
        start=time.perf_counter()
        w0=torch.cat([u0,g0],dim=0)
        lu,ld=Lookup(w0,dev),Lookup(d0,dev)
        u,g,d,w=(t.to(dev) for t in (u0,g0,d0,w0))
        if dev.startswith('cuda'): torch.cuda.synchronize()
        print('OFFLINE',json.dumps(dict(layer=li,seconds=time.perf_counter()-start,UG=lu.info(),D=ld.info())),flush=True)
        for bs in map(int,args.batches.split(',')):
            h=torch.randn(bs,n,device=dev); h=(h/h.square().mean(-1,keepdim=True).sqrt()).bfloat16()
            def native(): return F.linear(F.silu(F.linear(h,g))*F.linear(h,u),d)
            def fused():
                c,a=F.linear(h,w).split(m,dim=-1)
                return F.linear(F.silu(a)*c,d)
            def ug_lookup():
                c,a=lu.apply(h).split(m,dim=-1)
                return F.linear(F.silu(a)*c,d)
            def full_lookup():
                c,a=lu.apply(h).split(m,dim=-1)
                return ld.apply(F.silu(a)*c)
            ref=native(); fusedref=fused()
            methods={'native':native,'fused_UG':fused,'lookup_UG':ug_lookup,'lookup_all':full_lookup}
            times={}
            for name,fn in methods.items():
                out=fn(); ms=benchmark(fn,dev,args.iters); times[name]=ms
                print('TIMING',json.dumps(dict(layer=li,batch=bs,method=name,ms=ms,relative_error_vs_native=rel(out,ref),relative_error_vs_fused=rel(out,fusedref))),flush=True)
            print('SPEEDUP',json.dumps(dict(layer=li,batch=bs,**{k+'_vs_native':times['native']/v for k,v in times.items()},**{k+'_vs_fused':times['fused_UG']/v for k,v in times.items()})),flush=True)
        del lu,ld,u,g,d,w,w0
        if dev.startswith('cuda'): torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--layers',default='0,mid,last')
    p.add_argument('--device',default='cuda')
    p.add_argument('--batches',default='1')
    p.add_argument('--iters',type=int,default=30)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test: selftest(a.device)
    else: run(a)
