"""Verify the 17 closed-form SwiGLU representations in README.md.

CPU or CUDA, synthetic full MLPs or frozen pretrained Qwen MLPs.
Tests closed forms, not numerical integration or end-to-end inference.
"""
import argparse
import time
import statistics
import torch
import torch.nn.functional as F

NAMES = [
    "Riccati", "Weighted quadratic", "Affine linear", "Constant forcing",
    "Logarithmic", "Cubic", "Trigonometric", "Conservative quadratic",
    "Square-root hyperbolic", "Autonomous quadratic", "Second-order quadratic",
    "Coupled hyperbolic", "Projected moments", "Partitioned projection",
    "Coupled quadratic", "Commuting exponential", "Block exponential",
]

def reconstruct(i, a, c, t=1.0):
    """Intermediate vector before D; 13 and 14 are projected below."""
    x = t*a
    if i == 1:
        v = a/2*torch.tanh(x/2)
        return c*(a/2+v)
    if i == 2:
        return a*c*torch.sigmoid(x)
    if i == 3:
        r = 1+torch.exp(-x)
        return a*c/r
    if i == 4:
        p = -x
        return a*c/(1+torch.exp(p))
    if i == 5:
        q = F.softplus(-x)
        return a*c*torch.exp(-q)
    if i == 6:
        s = torch.rsqrt(1+torch.exp(-x))
        return a*c*s.square()
    if i == 7:
        theta = 2*torch.atan(torch.exp(x/2))
        return a*c/2*(1-torch.cos(theta))
    if i == 8:
        z = torch.tanh(x/2)
        return a*c/2*(1+z)
    if i == 9:
        u = torch.sinh(x/2)
        return a*c/2*(1+u/torch.sqrt(1+u.square()))
    if i == 10:
        z = a/2*torch.tanh(x/2)
        return c*(a/2+z)
    if i == 11:
        p0 = a.square()/4
        p = p0/torch.cosh(x/2).square()
        return c*(a/2+(p0-p).clamp_min(0).sqrt())
    if i == 12:
        R, S = torch.cosh(x), a*torch.sinh(x)
        return c/2*(a+S/(1+R))
    if i in (13, 14, 15):
        # M_11, partitioned state, and coupled weighted state, respectively.
        return a*c*torch.sigmoid(x)
    if i == 16:
        L = torch.exp(x)*c
        den = c+L
        return torch.where(c != 0, a*c*L/den, 0.)
    if i == 17:
        P, Q = 2*c*torch.cosh(x), 2*c*torch.sinh(x)
        return torch.where(c != 0, a*c/2*(1+Q/(P+2*c)), 0.)
    raise ValueError(i)

def projected(i, a, c, D, t):
    w = reconstruct(i, a, c, t)
    if i == 14:
        n = D.shape[0]
        return D[:, :n] @ w[:n] + D[:, n:] @ w[n:]
    return D @ w

def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def elapsed(fn, device, repeats):
    fn()
    sync(device)
    times = []
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        fn()
        sync(device)
        times.append((time.perf_counter()-start)*1000)
    return statistics.median(times)

def error(y, ref):
    y, ref = y.double(), ref.double()
    return ((y-ref).norm()/ref.norm().clamp_min(1e-300)).item()

def verify(G, U, D, h, repeats):
    device = h.device
    a, c = G@h, U@h
    print("shape", tuple(G.shape), "dtype", h.dtype, "device", device,
          "max_gate", a.abs().max().item())
    baseline = lambda: D@(F.silu(G@h)*(U@h))
    native_ms = elapsed(baseline, device, repeats)
    ref = baseline()
    print("native_ms", native_ms)
    print("id name residual_rel output_rel max_path_rel ms speedup")
    for i, name in enumerate(NAMES, 1):
        fn = lambda: projected(i, G@h, U@h, D, 1.)
        y = fn()
        path = []
        for t in (.25, .5, .75, 1.):
            exact = D@(a*c*torch.sigmoid(t*a))
            path.append(error(projected(i,a,c,D,t), exact))
        ms = elapsed(fn, device, repeats)
        print(f"{i:02d} {name:28s} {error(y,ref):.3e} "
              f"{error(h+y,h+ref):.3e} {max(path):.3e} "
              f"{ms:.5f} {native_ms/ms:.4f}")

def stress(dtype, device):
    # Compare literal formulas against an FP64 stable reference.
    a = torch.linspace(-45.5,45.5,91001,device=device,dtype=dtype)
    c = torch.cos(a)
    c[::97] = 0
    ref = a.double()*c.double()*torch.sigmoid(a.double())
    mask = (a < 0) & (c != 0)
    print("stress: id relative_L2 negative_L2 nonfinite max_negative_pointwise_rel")
    for i in range(1,18):
        out = reconstruct(i,a,c)
        point = ((out[mask].double()-ref[mask])/ref[mask]).abs()
        print(i, f"{error(out,ref):.3e}", f"{error(out[mask],ref[mask]):.3e}",
              int((~torch.isfinite(out)).sum()), f"{point.max().item():.3e}")

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype",choices=["float64","float32","bfloat16"],default="float64")
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--m",type=int,default=512)
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--model",default=None)
    p.add_argument("--layer",type=int,default=0)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    device=torch.device(args.device)
    dtype=getattr(torch,args.dtype)
    if args.model:
        from transformers import AutoModelForCausalLM
        model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=dtype)
        mlp=model.model.layers[args.layer].mlp
        G,U,D=(w.detach().to(device) for w in
               (mlp.gate_proj.weight,mlp.up_proj.weight,mlp.down_proj.weight))
        del mlp,model
    else:
        n,m=args.n,args.m
        G=torch.randn(m,n,device=device,dtype=dtype)/n**.5
        U=torch.randn_like(G)/n**.5
        D=torch.randn(n,m,device=device,dtype=dtype)/m**.5
    h=torch.randn(G.shape[1],device=device,dtype=dtype)
    verify(G,U,D,h,args.repeats)
    stress(dtype,device)
    print("Timing scope: three dense projections and closed-form activation evaluation.")
    print("Forms 13-15 evaluate their closed-form endpoints, not the full auxiliary systems.")

if __name__=="__main__":
    main()
