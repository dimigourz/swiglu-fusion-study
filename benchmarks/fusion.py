"""Single-token SwiGLU fusion, unchanged weights; real arithmetic equivalence.
Kernel based on the earlier Vast comparison. Does not assert bitwise output equality.
"""
import torch
import torch.nn.functional as F
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def project(X,G,U,P,N:tl.constexpr,M:tl.constexpr,BN:tl.constexpr,BR:tl.constexpr):
        i=tl.program_id(0)*BR+tl.arange(0,BR)
        k=tl.arange(0,BN)
        h=tl.load(X+k,k<N,other=0).to(tl.float32)
        mask=(i[:,None]<M)&(k[None,:]<N)
        off=i[:,None]*N+k[None,:]
        g=tl.load(G+off,mask,other=0).to(tl.float32)
        u=tl.load(U+off,mask,other=0).to(tl.float32)
        a=tl.sum(g*h[None,:],1).to(P.dtype.element_ty).to(tl.float32)
        c=tl.sum(u*h[None,:],1).to(P.dtype.element_ty).to(tl.float32)
        r=tl.exp(-tl.abs(a))
        s=tl.where(a>=0,1.,r)/(1.+r)
        act=(a*s).to(P.dtype.element_ty).to(tl.float32)
        tl.store(P+i,act*c,i<M)
    @triton.jit
    def down(D,P,Y,N:tl.constexpr,M:tl.constexpr,BM:tl.constexpr,BR:tl.constexpr):
        i=tl.program_id(0)*BR+tl.arange(0,BR)
        k=tl.arange(0,BM)
        p=tl.load(P+k,k<M,other=0).to(tl.float32)
        d=tl.load(D+i[:,None]*M+k[None,:],(i[:,None]<N)&(k[None,:]<M),other=0).to(tl.float32)
        tl.store(Y+i,tl.sum(d*p[None,:],1),i<N)

def reference(x,g,u,d):
    return F.linear(F.silu(F.linear(x,g))*F.linear(x,u),d)

def fused(x,g,u,d):
    """Two GPU kernels; fallback for prefill and other unsupported inputs."""
    n=x.shape[-1]; m=g.shape[0]
    if (triton is None or not x.is_cuda or x.numel()!=n or
        x.dtype not in (torch.bfloat16,torch.float32,torch.float16) or
        any(w.dtype!=x.dtype or not w.is_contiguous() for w in (g,u,d))):
        return reference(x,g,u,d)
    x=x.contiguous(); p=torch.empty(m,device=x.device,dtype=x.dtype); y=torch.empty_like(x)
    project[(triton.cdiv(m,4),)](x,g,u,p,n,m,triton.next_power_of_2(n),4,num_warps=4)
    down[(triton.cdiv(n,2),)](d,p,y,n,m,triton.next_power_of_2(m),2,num_warps=8)
    return y

def fingerprint(tensors):
    import hashlib
    h=hashlib.sha256()
    for t in tensors:
        t=t.detach().cpu().contiguous()
        h.update(str((tuple(t.shape),t.dtype)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
