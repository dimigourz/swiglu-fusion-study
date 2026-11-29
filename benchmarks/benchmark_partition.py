"""Native SwiGLU down-projection partition sweep. No weight changes.
Randomized paired timing, native duplicate control, raw CSV and per-layer rankings.
"""
import argparse, csv, random, statistics, time
import torch
import torch.nn.functional as F


def pct(x, q):
    x = sorted(x); k = (len(x)-1)*q; i = int(k)
    return x[i] + (k-i)*(x[min(i+1,len(x)-1)]-x[i])


def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize(device)


def measure(fn, device, inner):
    sync(device)
    if device.type == 'cuda':
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start = time.perf_counter(); a.record()
        for _ in range(inner): fn()
        b.record(); b.synchronize()
        return a.elapsed_time(b)/inner, (time.perf_counter()-start)*1000/inner
    start=time.perf_counter()
    for _ in range(inner): fn()
    ms=(time.perf_counter()-start)*1000/inner
    return ms,ms


def partitions(m,n):
    candidates = {}
    def add(cuts):
        cuts=tuple(sorted(set(x for x in cuts if 0<x<m)))
        if not cuts or cuts in candidates: return
        bounds=(0,)+cuts+(m,)
        candidates[cuts]='+'.join(str(b-a) for a,b in zip(bounds,bounds[1:]))
    for cut in (256,512,768,1024,1280,n,1792,2048,2560,3072,3584,4096,m//2,5120,6144,7168,m-n,m-1024):
        add([cut])
    for width in (512,1024,1536,2048,3072,4096):
        add(range(width,m,width))
    for k in (3,4,6,8):
        add([m*j//k for j in range(1,k)])
    return candidates


def rel(y,ref):
    y,ref=y.double(),ref.double()
    return ((y-ref).norm()/ref.norm().clamp_min(1e-300)).item()


def sweep(G,U,D,layer,args,writer,fh):
    dev=G.device; m,n=G.shape
    rng=random.Random(args.seed+layer)
    inputs=[torch.randn(n,device=dev,dtype=G.dtype) for _ in range(args.inputs)]
    # Precompute the input to the down projection outside timing for down-only mode.
    ws=[F.silu(G@h)*(U@h) for h in inputs]
    methods={'native_duplicate': None}
    methods.update({name:cuts for cuts,name in partitions(m,n).items()})
    print(f'\nLAYER {layer} | {G.dtype} | n={n} m={m} | {args.scope} | {len(methods)} methods',flush=True)
    def apply(cuts,j):
        w=F.silu(G@inputs[j])*(U@inputs[j]) if args.scope=='mlp' else ws[j]
        if cuts is None: return D@w
        bounds=(0,)+cuts+(m,)
        # Slice inside timed code, as in the previously successful views implementation.
        y=D[:,bounds[0]:bounds[1]]@w[bounds[0]:bounds[1]]
        for a,b in zip(bounds[1:-1],bounds[2:]):
            y=y+D[:,a:b]@w[a:b]
        return y
    refs=[apply(None,j) for j in range(args.inputs)]
    errors={name:max(rel(apply(c,j),refs[j]) for j in range(args.inputs)) for name,c in methods.items()}
    for j in range(args.inputs):
        for _ in range(3):
            for cuts in methods.values(): apply(cuts,j)
    sync(dev)
    results={name:[] for name in methods}
    for r in range(args.repeats):
        j=r%args.inputs; order=list(methods); rng.shuffle(order)
        for name in order:
            cuts=methods[name]
            f=lambda:apply(None,j); g=lambda:apply(cuts,j)
            ab=rng.random()<.5
            if ab: a,aw=measure(f,dev,args.inner); b,bw=measure(g,dev,args.inner)
            else: b,bw=measure(g,dev,args.inner); a,aw=measure(f,dev,args.inner)
            row=dict(layer=layer,dtype=args.dtype,scope=args.scope,round=r,input=j,partition=name,order='AB' if ab else 'BA',native_ms=a,candidate_ms=b,speedup=a/b,native_wall_ms=aw,candidate_wall_ms=bw,wall_speedup=aw/bw,max_relative_error=errors[name])
            results[name].append(row); writer.writerow(row)
        fh.flush()
        if (r+1)%5==0 or r+1==args.repeats: print(f'Round {r+1}/{args.repeats}',flush=True)
    summary=[]
    for name,rows in results.items():
        med=lambda key:statistics.median(row[key] for row in rows)
        speeds=[row['speedup'] for row in rows]
        summary.append((name,med('native_ms'),med('candidate_ms'),med('speedup'),pct(speeds,.1),pct(speeds,.9),med('wall_speedup'),errors[name]))
    print(f'{"Partition widths":36s} {"Native ms":>10s} {"Split ms":>10s} {"Speedup":>9s} {"P10":>8s} {"P90":>8s} {"Wall x":>8s} {"Max rel":>11s}')
    for row in sorted(summary,key=lambda r:-r[3]):
        name,a,b,s,p10,p90,wall,err=row
        print(f'{name:36s} {a:10.5f} {b:10.5f} {s:9.4f} {p10:8.4f} {p90:8.4f} {wall:8.4f} {err:11.3e}')
    return summary


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct',help='use synthetic for random matrices')
    p.add_argument('--layers',type=int,nargs='+',default=[0,14,27])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dtype',choices=['float32','bfloat16','float64'],default='float32')
    p.add_argument('--scope',choices=['mlp','down'],default='mlp')
    p.add_argument('--repeats',type=int,default=20);p.add_argument('--inner',type=int,default=10)
    p.add_argument('--inputs',type=int,default=5);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--n',type=int,default=1536);p.add_argument('--m',type=int,default=8960)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--csv',default='partition_timing.csv')
    args=p.parse_args()
    if min(args.inputs,args.repeats,args.inner,args.n,args.m)<1: p.error('positive counts required')
    torch.manual_seed(args.seed);torch.set_num_threads(args.threads)
    dev=torch.device(args.device);dtype=getattr(torch,args.dtype)
    if dev.type=='cuda': torch.backends.cuda.matmul.allow_tf32=False
    print('DEVICE',dev,torch.cuda.get_device_name(dev) if dev.type=='cuda' else '',flush=True)
    if args.model!='synthetic':
        from transformers import AutoModelForCausalLM
        print('Loading:',args.model,flush=True)
        model=AutoModelForCausalLM.from_pretrained(args.model,dtype=dtype).eval()
    fields='layer dtype scope round input partition order native_ms candidate_ms speedup native_wall_ms candidate_wall_ms wall_speedup max_relative_error'.split()
    all_results=[]
    with open(args.csv,'w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=fields);writer.writeheader()
        for layer in args.layers:
            if args.model=='synthetic':
                G=torch.randn(args.m,args.n,device=dev,dtype=dtype)/args.n**.5
                U=torch.randn_like(G)/args.n**.5;D=torch.randn(args.n,args.m,device=dev,dtype=dtype)/args.m**.5
            else:
                mlp=model.model.layers[layer].mlp
                G,U,D=[x.detach().to(dev) for x in (mlp.gate_proj.weight,mlp.up_proj.weight,mlp.down_proj.weight)]
            all_results.append(sweep(G,U,D,layer,args,writer,fh));del G,U,D
    if len(all_results)>1:
        print('\nCROSS-LAYER RANKING (geometric mean of layer median speedups; worst layer median)')
        import math
        maps=[{r[0]:r for r in rows} for rows in all_results]
        common=set.intersection(*(set(x) for x in maps)); rank=[]
        for name in common:
            rows=[x[name] for x in maps]; ss=[r[3] for r in rows]
            rank.append((math.exp(statistics.mean(math.log(x) for x in ss)),min(ss),max(r[7] for r in rows),name))
        for mean,worst,err,name in sorted(rank,reverse=True): print(f'{name:36s} {mean:8.4f}x worst={worst:.4f}x max_rel={err:.3e}')
    print('CSV:',args.csv)
    print('P10/P90 are variability quantiles, not confidence intervals. Views share weight storage; runtime may use temporary copies. No end-to-end inference claims.')

if __name__=='__main__': main()