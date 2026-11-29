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


if triton is not None:
    @triton.jit
    def compact_products(X,V,O,T,K:tl.constexpr,NVAL:tl.constexpr,BL:tl.constexpr):
        j=tl.program_id(0); b=tl.program_id(1)
        start=tl.load(O+j); end=tl.load(O+j+1)
        q=start+tl.arange(0,BL)
        v=tl.load(V+q,q<end,0).to(tl.float32)
        x=tl.load(X+b*K+j).to(tl.float32)
        tl.store(T+b*NVAL+q,v*x,q<end)

    @triton.jit
    def tiled_gather(T,O,I,HI,Part,M:tl.constexpr,K:tl.constexpr,NVAL:tl.constexpr,
                     BM:tl.constexpr,BK:tl.constexpr,NS:tl.constexpr,PACK:tl.constexpr):
        # Adjacent programs visit the same input-column tile and different output rows.
        rr=tl.program_id(0)*BM+tl.arange(0,BM)
        ss=tl.program_id(1); b=tl.program_id(2)
        jj=ss*BK+tl.arange(0,BK)
        mask=(jj[:,None]<K)&(rr[None,:]<M)
        code=tl.load(I+jj[:,None]*M+rr[None,:],mask,0).to(tl.int32)
        if PACK:
            hi=tl.load(HI+jj[:,None]*((M+1)//2)+rr[None,:]//2,mask,0).to(tl.int32)
            code=code|(((hi>>((rr[None,:]%2)*4))&15)<<8)
            neg=(code&2048)!=0
            idx=code&2047
        else:
            neg=code<0
            idx=tl.abs(code)
        offset=tl.load(O+jj,jj<K,0)
        prod=tl.load(T+b*NVAL+offset[:,None]+idx-1,mask&(idx!=0),0.)
        value=tl.where(neg,-prod,prod)
        acc=tl.sum(value,axis=0)
        tl.store(Part+(b*NS+ss)*M+rr,acc,rr<M)

    @triton.jit
    def finish_gather(Part,Y,M:tl.constexpr,NS:tl.constexpr,BS:tl.constexpr,BR:tl.constexpr):
        rr=tl.program_id(0)*BR+tl.arange(0,BR)
        ss=tl.arange(0,BS); b=tl.program_id(1)
        p=tl.load(Part+(b*NS+ss[:,None])*M+rr[None,:],(ss[:,None]<NS)&(rr[None,:]<M),0.)
        tl.store(Y+b*M+rr,tl.sum(p,axis=0),rr<M)

class CompactLookup:
    def __init__(self,old,device):
        self.m,self.k=old.m,old.k
        v=old.v.cpu().view(torch.int16).numpy().view(np.uint16)
        counts=(v!=0).sum(axis=1).astype(np.int32)
        offsets=np.concatenate([np.zeros(1,np.int32),np.cumsum(counts,dtype=np.int32)])
        vals=np.ascontiguousarray(v[v!=0])
        self.nval=len(vals); self.bl=1 << (max(1,int(counts.max()))-1).bit_length()
        self.v=torch.from_numpy(vals.view(np.int16)).view(torch.bfloat16).to(device)
        self.o=torch.from_numpy(offsets).to(device)
        c=np.ascontiguousarray(old.i.cpu().numpy().T)
        self.i=torch.from_numpy(c).to(device)
        self.lo=self.hi=None
        if counts.max()<=2047:
            code=np.abs(c).astype(np.uint16)|((c<0).astype(np.uint16)<<11)
            lo=np.ascontiguousarray(code&255,dtype=np.uint8)
            upper=np.ascontiguousarray(code>>8,dtype=np.uint8)
            if self.m%2: upper=np.pad(upper,((0,0),(0,1)))
            hi=np.ascontiguousarray(upper[:,::2]|(upper[:,1::2]<<4))
            # Verify lossless packing on every coefficient, not only sampled inputs.
            high=np.empty_like(upper); high[:,::2]=hi&15; high[:,1::2]=hi>>4
            recovered=lo.astype(np.uint16)|(high[:,:self.m].astype(np.uint16)<<8)
            assert np.array_equal(recovered,code)
            self.lo=torch.from_numpy(lo).to(device); self.hi=torch.from_numpy(hi).to(device)
        self.buffers={}
    def info(self):
        return dict(rows=self.m,cols=self.k,distinct_products=self.nval,old_padded_slots=self.k*self.bl,
                    compact_codebook_bytes=self.nval*2,compact_product_bytes=self.nval*4,
                    index16_bytes=self.i.numel()*2,packed12_bytes=None if self.lo is None else self.lo.numel()+self.hi.numel())
    def reference(self,x,packed=False,out_dtype=torch.float32):
        # CPU reference uses the same compact offsets and encoded indices as CUDA.
        if packed:
            assert self.lo is not None
            j=torch.arange(self.m,device=x.device)
            code=self.lo.int()|(((self.hi[:,j//2].int()>>((j%2)*4))&15)<<8)
            idx=code&2047; neg=(code&2048)!=0
        else:
            code=self.i.int(); idx=code.abs(); neg=code<0
        counts=self.o[1:]-self.o[:-1]
        col=torch.repeat_interleave(torch.arange(self.k,device=x.device),counts.long())
        if self.nval==0: return torch.zeros((x.shape[0],self.m),device=x.device,dtype=out_dtype)
        t=x.float()[:,col]*self.v.float()[None,:]
        addr=(self.o[:-1,None]+idx-1).clamp(0,self.nval-1).long()
        p=t[:,addr]; p=torch.where(neg[None,:,:],-p,p); p=torch.where(idx[None,:,:]!=0,p,0.)
        return p.sum(dim=1).to(out_dtype)
    def apply(self,x,bm=64,bk=64,packed=False,out_dtype=None,warps=4):
        assert x.is_contiguous()
        if not x.is_cuda: return self.reference(x,packed,out_dtype or x.dtype)
        if packed and self.lo is None: raise ValueError('12-bit indices unavailable')
        b=x.shape[0]; ns=triton.cdiv(self.k,bk); dtype=out_dtype or x.dtype
        if self.nval==0: return torch.zeros((b,self.m),device=x.device,dtype=dtype)
        key=(b,bk,dtype)
        if key not in self.buffers:
            self.buffers[key]=(torch.empty((b,self.nval),device=x.device,dtype=torch.float32),
                torch.empty((b,ns,self.m),device=x.device,dtype=torch.float32),
                torch.empty((b,self.m),device=x.device,dtype=dtype))
        t,p,y=self.buffers[key]
        compact_products[(self.k,b)](x,self.v,self.o,t,self.k,self.nval,self.bl,num_warps=4)
        tiled_gather[(triton.cdiv(self.m,bm),ns,b)](t,self.o,self.lo if packed else self.i,
            self.hi if packed else self.i,p,self.m,self.k,self.nval,bm,bk,ns,packed,num_warps=warps)
        finish_gather[(triton.cdiv(self.m,32),b)](p,y,self.m,ns,triton.next_power_of_2(ns),32,num_warps=4)
        return y

@torch.inference_mode()
def compact_selftest(device):
    torch.manual_seed(13)
    for integer in (True,False):
        w=(torch.randint(-5,6,(43,37)) if integer else torch.randn(43,37)).bfloat16()
        w[0,0]=0; w[:,3]=0
        x=(torch.randint(-3,4,(3,37)) if integer else torch.randn(3,37)).to(device).bfloat16()
        old=Lookup(w,device); new=CompactLookup(old,device)
        ref=x.float()@w.to(device).float().T
        for pack in (False,True):
            for bm,bk,warps in ((32,32,4),(64,64,4)):
                got=new.apply(x,bm,bk,pack,torch.float32,warps)
                er=rel(got,ref)
                assert er==0 if integer else er<2e-6,er
                print('COMPACT_SELFTEST',json.dumps(dict(device=device,integer=integer,packed=pack,bm=bm,bk=bk,error=er)))

@torch.inference_mode()
def run_optimized(args):
    from transformers import AutoModelForCausalLM
    dev=args.device
    if dev.startswith('cuda') and triton is None: raise RuntimeError('Triton required')
    torch.backends.cuda.matmul.allow_tf32=False
    compact_selftest(dev)
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16).eval()
    layers=model.model.layers
    ids=list(range(len(layers))) if args.layers=='all' else [0 if s=='first' else len(layers)//2 if s=='mid' else len(layers)-1 if s=='last' else int(s) for s in args.layers.split(',')]
    configs=[tuple(map(int,s.split('x'))) for s in args.tiles.split(',')]
    print('CONFIG',json.dumps(dict(model=args.model,device=dev,gpu=torch.cuda.get_device_name() if dev.startswith('cuda') else None,tiles=configs,rounds=args.rounds,input='synthetic BF16, RMS-normalized, isolated MLP')))
    for li in ids:
        mlp=layers[li].mlp
        u0,g0,d0=(mlp.up_proj.weight.detach(),mlp.gate_proj.weight.detach(),mlp.down_proj.weight.detach())
        assert all(p.bias is None for p in (mlp.up_proj,mlp.gate_proj,mlp.down_proj))
        m,n=u0.shape; start=time.perf_counter()
        w0=torch.cat([u0,g0],0); oldug,oldd=Lookup(w0,dev),Lookup(d0,dev)
        ug,dd=CompactLookup(oldug,dev),CompactLookup(oldd,dev)
        u,g,d,w=(t.to(dev) for t in (u0,g0,d0,w0))
        if dev.startswith('cuda'): torch.cuda.synchronize()
        print('OFFLINE',json.dumps(dict(layer=li,seconds=time.perf_counter()-start,UG=ug.info(),D=dd.info())),flush=True)
        for bs in map(int,args.batches.split(',')):
            torch.manual_seed(100+li+bs)
            h=torch.randn(bs,n,device=dev); h=(h/h.square().mean(-1,keepdim=True).sqrt()).bfloat16()
            z=(F.silu(F.linear(h,g))*F.linear(h,u)).contiguous()
            best={}
            for name,q,old,x,weight in [('UG',ug,oldug,h,w),('D',dd,oldd,z,d)]:
                ref=F.linear(x,weight)
                native_ms=benchmark(lambda:F.linear(x,weight),dev,args.tune_iters)
                old_ms=benchmark(lambda:old.apply(x),dev,args.tune_iters)
                print('PROJECTION_BASELINE',json.dumps(dict(layer=li,batch=bs,projection=name,native_ms=native_ms,old_ms=old_ms)),flush=True)
                candidates=[]
                for pack in (False,True):
                    if pack and q.lo is None: continue
                    for bm,bk,warps in configs:
                        fn=lambda:q.apply(x,bm,bk,pack,warps=warps)
                        er=rel(fn(),ref)
                        ms=benchmark(fn,dev,args.tune_iters)
                        print('TUNE',json.dumps(dict(layer=li,batch=bs,projection=name,packed=pack,bm=bm,bk=bk,warps=warps,ms=ms,error=er)),flush=True)
                        if er<=args.max_error: candidates.append((ms,bm,bk,pack,warps))
                if not candidates: raise RuntimeError('No candidate passed accuracy tolerance')
                win=min(candidates); best[name]=win[1:]
                print('BEST',json.dumps(dict(layer=li,batch=bs,projection=name,ms=win[0],bm=win[1],bk=win[2],packed=win[3],warps=win[4],speedup_vs_old=old_ms/win[0],speedup_vs_native=native_ms/win[0])),flush=True)
            def opt(q,x,params):
                bm,bk,pack,warps=params; return q.apply(x,bm,bk,pack,warps=warps)
            def gate(v):
                c,a=v.split(m,dim=-1); return F.silu(a)*c
            def native(): return F.linear(F.silu(F.linear(h,g))*F.linear(h,u),d)
            methods={'native':native,'fused_UG':lambda:F.linear(gate(F.linear(h,w)),d),
                     'old_UG':lambda:F.linear(gate(oldug.apply(h)),d),
                     'old_all':lambda:oldd.apply(gate(oldug.apply(h))),
                     'optimized_UG':lambda:F.linear(gate(opt(ug,h,best['UG'])),d),
                     'optimized_all':lambda:opt(dd,gate(opt(ug,h,best['UG'])),best['D'])}
            ref=native(); errors={k:rel(fn(),ref) for k,fn in methods.items()}
            # Warm all paths, then rotate order between timing rounds to reduce clock bias.
            for fn in methods.values():
                for _ in range(10): fn()
            names=list(methods); records={k:[] for k in names}
            for r in range(args.rounds):
                for k in names[r%len(names):]+names[:r%len(names)]:
                    records[k].append(benchmark(methods[k],dev,args.iters))
            times={k:statistics.median(v) for k,v in records.items()}
            for k in names:
                print('TIMING',json.dumps(dict(layer=li,batch=bs,method=k,ms=times[k],round_ms=records[k],relative_error=errors[k],speedup_vs_native=times['native']/times[k])),flush=True)
            print('SPEEDUP',json.dumps(dict(layer=li,batch=bs,optimized_UG_vs_old=times['old_UG']/times['optimized_UG'],optimized_all_vs_old=times['old_all']/times['optimized_all'],optimized_UG_vs_native=times['native']/times['optimized_UG'],optimized_all_vs_native=times['native']/times['optimized_all'])),flush=True)
        del ug,dd,oldug,oldd,u,g,d,w,w0,methods
        if dev.startswith('cuda'): torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Lossless compact/tiled shared-product benchmark')
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--layers',default='0,mid,last')
    p.add_argument('--device',default='cuda')
    p.add_argument('--batches',default='1')
    p.add_argument('--iters',type=int,default=100)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--tune-iters',type=int,default=20)
    p.add_argument('--tiles',default='32x32x4,64x32x4,128x32x4,64x64x4,128x64x8,64x128x8')
    p.add_argument('--max-error',type=float,default=0.005)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test: compact_selftest(a.device)
    else: run_optimized(a)
