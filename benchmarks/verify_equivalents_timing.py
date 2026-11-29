import argparse
import time
import statistics
import torch
import torch.nn.functional as F

NAMES = [
    'Riccati', 'Weighted quadratic', 'Affine linear', 'Constant forcing',
    'Logarithmic', 'Cubic', 'Trigonometric', 'Conservative quadratic',
    'Square-root hyperbolic', 'Autonomous quadratic', 'Second-order quadratic',
    'Coupled hyperbolic', 'Projected moments', 'Partitioned projection',
    'Coupled quadratic', 'Commuting exponential', 'Block exponential',
]


def reconstruct(i, a, c, t=1.0):
    x = t * a
    if i == 1:
        v = a / 2 * torch.tanh(x / 2)
        return c * (a / 2 + v)
    if i == 2:
        return a * c * torch.sigmoid(x)
    if i == 3:
        r = 1 + torch.exp(-x)
        return a * c / r
    if i == 4:
        p = -x
        return a * c / (1 + torch.exp(p))
    if i == 5:
        q = F.softplus(-x)
        return a * c * torch.exp(-q)
    if i == 6:
        s = torch.rsqrt(1 + torch.exp(-x))
        return a * c * s.square()
    if i == 7:
        theta = 2 * torch.atan(torch.exp(x / 2))
        return a * c / 2 * (1 - torch.cos(theta))
    if i == 8:
        z = torch.tanh(x / 2)
        return a * c / 2 * (1 + z)
    if i == 9:
        u = torch.sinh(x / 2)
        return a * c / 2 * (1 + u / torch.sqrt(1 + u.square()))
    if i == 10:
        z = a / 2 * torch.tanh(x / 2)
        return c * (a / 2 + z)
    if i == 11:
        p0 = a.square() / 4
        p = p0 / torch.cosh(x / 2).square()
        z = (p0 - p).clamp_min(0).sqrt()
        return c * (a / 2 + z)
    if i == 12:
        R = torch.cosh(x)
        S = a * torch.sinh(x)
        return c / 2 * (a + S / (1 + R))
    if i in (13, 14, 15):
        return a * c * torch.sigmoid(x)
    if i == 16:
        L = torch.exp(x) * c
        return torch.where(c != 0, a * c * L / (c + L), 0.0)
    if i == 17:
        P = 2 * c * torch.cosh(x)
        Q = 2 * c * torch.sinh(x)
        return torch.where(c != 0, a * c / 2 * (1 + Q / (P + 2 * c)), 0.0)
    raise ValueError(i)


def projected(i, a, c, D, t=1.0):
    w = reconstruct(i, a, c, t)
    if i == 14:
        n = D.shape[0]
        return D[:, :n] @ w[:n] + D[:, n:] @ w[n:]
    return D @ w


import random
import csv


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def measure(fn, device, inner):
    # CUDA events time the stream, including any gaps between kernel launches.
    # Wall clock also includes Python dispatch and the final synchronization.
    sync(device)
    if device.type == 'cuda':
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        wall = (time.perf_counter()-wall_start)*1000/inner
        return start.elapsed_time(end)/inner, wall
    start = time.perf_counter()
    for _ in range(inner):
        fn()
    wall = (time.perf_counter()-start)*1000/inner
    return wall, wall


def error(y, ref):
    y, ref = y.double(), ref.double()
    return ((y-ref).norm()/ref.norm().clamp_min(1e-300)).item()


def percentile(xs, q):
    xs = sorted(xs)
    k = (len(xs)-1)*q
    i = int(k)
    return xs[i]+(k-i)*(xs[min(i+1,len(xs)-1)]-xs[i])


def verify(G,U,D,args):
    device = G.device
    rng = random.Random(args.seed)
    n = D.shape[0]
    inputs = [torch.randn(n, device=device, dtype=G.dtype) for _ in range(args.inputs)]
    # Prepack outside measurement; this is extra storage, not weight compression.
    D1,D2 = D[:,:n].contiguous(),D[:,n:].contiguous()
    def native(h):
        return D @ (F.silu(G@h)*(U@h))
    def native_split(h):
        w = F.silu(G@h)*(U@h)
        return D[:,:n]@w[:n]+D[:,n:]@w[n:]
    def native_packed(h):
        w = F.silu(G@h)*(U@h)
        return D1@w[:n]+D2@w[n:]
    def candidate_packed(h):
        w = reconstruct(14,G@h,U@h)
        return D1@w[:n]+D2@w[n:]
    methods = {'00 Native duplicate': native}
    for i,name in enumerate(NAMES,1):
        methods[f'{i:02d} {name}'] = lambda h,i=i: projected(i,G@h,U@h,D,1.)
    methods['18 Native split (views)'] = native_split
    methods['19 Native split (packed)'] = native_packed
    methods['20 Form 14 (packed)'] = candidate_packed
    methods['21 Sigmoid without t*a'] = lambda h: D@((G@h)*(U@h)*torch.sigmoid(G@h))
    # Avoid repeating the gate projection in the optimized sigmoid control.
    def sigmoid_control(h):
        a,c = G@h,U@h
        return D@(a*c*torch.sigmoid(a))
    methods['21 Sigmoid without t*a'] = sigmoid_control
    print('DEVICE', device, torch.cuda.get_device_name(device) if device.type=='cuda' else '')
    print('DTYPE', G.dtype, 'SHAPE', tuple(G.shape), 'INPUTS', len(inputs))
    print('Paired randomized AB/BA benchmark; each block:',args.inner,'calls;',args.repeats,'rounds')
    print('Packed split extra storage bytes:', D1.numel()*D1.element_size()+D2.numel()*D2.element_size())
    print('Warming all methods...',flush=True)
    for h in inputs:
        for _ in range(3):
            for fn in [native,*methods.values()]:
                fn(h)
    sync(device)
    # Measure accuracy separately from timing.
    errors={name:max(error(fn(h),native(h)) for h in inputs) for name,fn in methods.items()}
    rows=[]
    for r in range(args.repeats):
        h=inputs[r%len(inputs)]
        order=list(methods);rng.shuffle(order)
        for name in order:
            f=lambda: native(h)
            g=lambda: methods[name](h)
            if rng.random()<.5:
                base,bwall=measure(f,device,args.inner)
                cand,cwall=measure(g,device,args.inner)
                pair_order='AB'
            else:
                cand,cwall=measure(g,device,args.inner)
                base,bwall=measure(f,device,args.inner)
                pair_order='BA'
            rows.append(dict(round=r,input=r%len(inputs),method=name,order=pair_order,
                             baseline_ms=base,candidate_ms=cand,speedup=base/cand,
                             baseline_wall_ms=bwall,candidate_wall_ms=cwall,
                             wall_speedup=bwall/cwall))
        if (r+1)%5==0 or r+1==args.repeats:
            print(f'Round {r+1}/{args.repeats}',flush=True)
    print('\nPAIRED RESULTS (milliseconds per call; ratios native/candidate)')
    print(f'{"Method":34s} {"Native":>9s} {"Candidate":>10s} {"Speedup":>9s} {"P10":>8s} {"P90":>8s} {"Wall x":>8s} {"Max rel":>11s}')
    for name in methods:
        rr=[r for r in rows if r['method']==name]
        v=[r['speedup'] for r in rr]
        med=lambda key: statistics.median(r[key] for r in rr)
        print(f'{name:34s} {med("baseline_ms"):9.5f} {med("candidate_ms"):10.5f} {statistics.median(v):9.4f} {percentile(v,.1):8.4f} {percentile(v,.9):8.4f} {med("wall_speedup"):8.4f} {errors[name]:11.3e}')
    with open(args.csv,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print('Raw paired measurements:',args.csv)
    print('P10/P90 describe measured variability, not confidence intervals.')
    print('Check native duplicate and identical pairs 01/10, 02/13/15, 03/04 before claiming speedups.')
    print('This benchmark measures repeated eager MLP evaluation, not CUDA graphs or full-model throughput.')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--dtype', choices=['float64', 'float32', 'bfloat16'], default='float32')
    parser.add_argument('--n', type=int, default=1536)
    parser.add_argument('--m', type=int, default=8960)
    parser.add_argument('--repeats', type=int, default=20, help='paired rounds per method')
    parser.add_argument('--inner', type=int, default=10, help='calls per timed block')
    parser.add_argument('--inputs', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--csv', default='paired_timing.csv')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--model', default=None)
    parser.add_argument('--layer', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.model:
        from transformers import AutoModelForCausalLM
        print('Loading:', args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).eval()
        mlp = model.model.layers[args.layer].mlp
        G = mlp.gate_proj.weight.detach().to(device)
        U = mlp.up_proj.weight.detach().to(device)
        D = mlp.down_proj.weight.detach().to(device)
        del mlp, model
    else:
        n, m = args.n, args.m
        G = torch.randn(m, n, device=device, dtype=dtype) / n**0.5
        U = torch.randn(m, n, device=device, dtype=dtype) / n**0.5
        D = torch.randn(n, m, device=device, dtype=dtype) / m**0.5
    if min(args.repeats, args.inner, args.inputs) < 1:
        parser.error('repeats, inner and inputs must be positive')
    verify(G, U, D, args)


if __name__ == '__main__':
    main()
