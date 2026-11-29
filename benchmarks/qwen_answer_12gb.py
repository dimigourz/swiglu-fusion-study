#!/usr/bin/env python3
"""End-to-end greedy Qwen2 generation benchmark. No weight updates or quantization.
FP32-lowmem: original BF16 MLP storage, FP32 arithmetic and on-demand FP32
projection casts for the reference and prompt prefill. Not a resident FP32 baseline.
Original attention/KV cache, fused single-token MLP decode.
Requires torch, transformers, triton for CUDA. --self-test works on CPU.
"""
import argparse, csv, hashlib, inspect, json, math, statistics, time
from contextlib import contextmanager
import torch
import torch.nn.functional as F
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def gate_fused(X,G,U,W,P,N:tl.constexpr,M:tl.constexpr,EPS:tl.constexpr,BN:tl.constexpr,BR:tl.constexpr):
        i=tl.program_id(0)*BR+tl.arange(0,BR); k=tl.arange(0,BN)
        x=tl.load(X+k,k<N,other=0).to(tl.float32)
        gamma=tl.load(W+k,k<N,other=0).to(tl.float32)
        # Qwen RMSNorm casts normalized input back before multiplying gamma.
        h=(x*tl.rsqrt(tl.sum(x*x,0)/N+EPS)).to(X.dtype.element_ty).to(tl.float32)
        h=(h*gamma).to(X.dtype.element_ty).to(tl.float32)
        off=i[:,None]*N+k[None,:]; mask=(i[:,None]<M)&(k[None,:]<N)
        g=tl.load(G+off,mask,other=0).to(tl.float32); u=tl.load(U+off,mask,other=0).to(tl.float32)
        # Match native materialized activation dtypes, including BF16 rounding.
        a=tl.sum(g*h[None,:],1).to(X.dtype.element_ty).to(tl.float32)
        c=tl.sum(u*h[None,:],1).to(X.dtype.element_ty).to(tl.float32)
        r=tl.exp(-tl.abs(a)); s=tl.where(a>=0,1.,r)/(1.+r)
        act=(a*s).to(X.dtype.element_ty).to(tl.float32)
        tl.store(P+i,act*c,i<M)

    @triton.jit
    def gate_unfused(H,G,U,A,C,N:tl.constexpr,M:tl.constexpr,BN:tl.constexpr,BR:tl.constexpr):
        i=tl.program_id(0)*BR+tl.arange(0,BR); k=tl.arange(0,BN)
        h=tl.load(H+k,k<N,other=0).to(tl.float32)
        off=i[:,None]*N+k[None,:]; mask=(i[:,None]<M)&(k[None,:]<N)
        g=tl.load(G+off,mask,other=0).to(tl.float32); u=tl.load(U+off,mask,other=0).to(tl.float32)
        tl.store(A+i,tl.sum(g*h[None,:],1),i<M); tl.store(C+i,tl.sum(u*h[None,:],1),i<M)

    @triton.jit
    def down(D,P,Y,N:tl.constexpr,M:tl.constexpr,BM:tl.constexpr,BR:tl.constexpr):
        i=tl.program_id(0)*BR+tl.arange(0,BR); k=tl.arange(0,BM)
        p=tl.load(P+k,k<M,other=0).to(tl.float32)
        d=tl.load(D+i[:,None]*M+k[None,:],(i[:,None]<N)&(k[None,:]<M),other=0).to(tl.float32)
        tl.store(Y+i,tl.sum(d*p[None,:],1),i<N)


def fingerprint(named):
    h=hashlib.sha256()
    for name,t in named:
        t=t.detach().cpu().contiguous()
        h.update(str((name,tuple(t.shape),t.dtype)).encode())
        h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()).cast('B'))
    return h.hexdigest()


def source_named(sources):
    for j,group in enumerate(sources):
        for k,w in enumerate(group): yield f'{j}.{k}',w


def source_weights(model):
    src=[]
    for l in model.model.layers:
        p=[l.mlp.gate_proj,l.mlp.up_proj,l.mlp.down_proj]
        if any(v.bias is not None for v in p): raise ValueError('Expected bias-free Qwen2 SwiGLU')
        if any(not v.weight.is_contiguous() for v in p): raise ValueError('Expected contiguous weights')
        src.append(tuple(v.weight.detach() for v in p)+(l.post_attention_layernorm.weight.detach(),))
    return src


def delta(x,source,eps,fused,backend):
    g,u,d,w=source; n=x.shape[-1]; m=g.shape[0]
    if backend=='torch': # only for CPU smoke test; no acceleration claimed
        h=x
        if fused:
            h=(x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+eps)).to(x.dtype)*w.to(x.dtype)
        a=F.linear(h,g.to(x.dtype)); c=F.linear(h,u.to(x.dtype))
        return F.linear(F.silu(a)*c,d.to(x.dtype))
    x=x.contiguous(); p=torch.empty((m,),device=x.device,dtype=x.dtype); out=torch.empty_like(x)
    if fused:
        gate_fused[(triton.cdiv(m,4),)](x,g,u,w,p,n,m,eps,triton.next_power_of_2(n),4,num_warps=4)
    else:
        a=torch.empty_like(p); c=torch.empty_like(p)
        gate_unfused[(triton.cdiv(m,4),)](x,g,u,a,c,n,m,triton.next_power_of_2(n),4,num_warps=4)
        p=F.silu(a)*c
    down[(triton.cdiv(n,2),)](d,p,out,n,m,triton.next_power_of_2(m),2,num_warps=8)
    return out

@contextmanager
def patch(model,sources,method,backend='triton',start=0,depth=None):
    if method=='native': yield; return
    fused=method=='fused'; saved=[]
    layers=model.model.layers
    def active(x): return x.numel()==x.shape[-1] # batch=1, one token
    def make_norm(old):
        def forward(x,*args,**kwargs):
            if active(x): return x
            return old(x,*args,**kwargs)
        return forward
    def make_mlp(old,src,eps):
        def forward(x,*args,**kwargs):
            if not active(x): return old(x,*args,**kwargs)
            return delta(x,src,eps,fused,backend)
        return forward
    try:
        for j in range(start,len(layers) if depth is None else min(start+depth,len(layers))):
            layer=layers[j]; norm=layer.post_attention_layernorm; mlp=layer.mlp
            saved.append((norm,norm.forward,mlp,mlp.forward))
            if fused: norm.forward=make_norm(norm.forward)
            mlp.forward=make_mlp(mlp.forward,sources[j],float(norm.variance_epsilon))
        yield
    finally:
        for norm,nf,mlp,mf in saved: norm.forward=nf; mlp.forward=mf



def canonical_bf16_hash(model):
    return fingerprint((name, p.detach().to(torch.bfloat16)) for name,p in model.named_parameters())

@torch.no_grad()
def prepare_lowmem(model):
    # Keep the actual original MLP matrices, rather than making an extra copy.
    keep={id(p.weight) for l in model.model.layers for p in
          (l.mlp.gate_proj,l.mlp.up_proj,l.mlp.down_proj)}
    for p in model.parameters():
        if id(p) not in keep and p.is_floating_point():
            p.data=p.data.float()
    for mod in model.modules():
        for key,b in mod._buffers.items():
            if b is not None and b.is_floating_point(): mod._buffers[key]=b.float()
    assert all(p.dtype==(torch.bfloat16 if id(p) in keep else torch.float32)
               for p in model.parameters())
    return keep

@contextmanager
def cast_reference_projections(model):
    # Used by the reference at every step and by both alternatives at prefill.
    # Only one projection's temporary FP32 matrix is needed at a time.
    saved=[]
    def make_forward(linear):
        def forward(x):
            if x.dtype!=torch.float32: raise RuntimeError('Expected FP32 activations')
            return F.linear(x,linear.weight.float(),None if linear.bias is None else linear.bias.float())
        return forward
    try:
        for l in model.model.layers:
            for p in (l.mlp.gate_proj,l.mlp.up_proj,l.mlp.down_proj):
                saved.append((p,p.forward)); p.forward=make_forward(p)
        yield
    finally:
        for p,f in saved:p.forward=f


def sync(dev):
    if dev.type=='cuda': torch.cuda.synchronize(dev)

@torch.inference_mode()
def generate(model,ids,max_new,eos,ignore_eos=False,forced=None):
    """Same greedy cached decode loop for all methods. Input already tokenized."""
    dev=ids.device; mask=torch.ones_like(ids); current=ids; cache=None
    emitted=[]; predictions=[]; first=None; sig=inspect.signature(model.forward).parameters
    extra={'logits_to_keep':1} if 'logits_to_keep' in sig else ({'num_logits_to_keep':1} if 'num_logits_to_keep' in sig else {})
    sync(dev); start=time.perf_counter()
    for i in range(max_new if forced is None else len(forced)):
        result=model(input_ids=current,attention_mask=mask,past_key_values=cache,use_cache=True,return_dict=True,**extra)
        cache=result.past_key_values
        if cache is None: raise RuntimeError('KV cache missing')
        pred=int(result.logits[0,-1].argmax().item()); predictions.append(pred)
        chosen=pred if forced is None else forced[i]; emitted.append(chosen)
        if first is None: first=time.perf_counter()
        if forced is None and not ignore_eos and chosen in eos: break
        current=torch.tensor([[chosen]],device=dev,dtype=ids.dtype)
        mask=torch.cat((mask,torch.ones((1,1),device=dev,dtype=mask.dtype)),dim=1)
    sync(dev); end=time.perf_counter(); total=end-start; dec=end-first
    return dict(tokens=emitted,predictions=predictions,total_s=total,ttft_s=first-start,decode_s=dec,
                decode_tps=(len(emitted)-1)/dec if len(emitted)>1 and dec>0 else 0.,total_tps=len(emitted)/total)


def prefix(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:return i
    return min(len(a),len(b))

PROMPTS=[
 'Brenda invests $300 at simple interest equal to three quarters of the original amount per year. How much money does she have after 3 years? Show your calculation.',
 'A train travels 180 km in 2 hours and then 120 km in 3 hours. What is its average speed over the whole journey? Explain briefly.',
 'Explain in simple terms the difference between a neural network and a differential equation. Give one concrete example of each.'
]

@torch.inference_mode()
def run_phase(model,tok,sources,phase,args,rows,answers):
    dev=next(model.parameters()).device
    methods=['native','unfused','fused'] if phase.startswith('fp32') else ['native','fused']
    before=fingerprint(model.named_parameters()); source_before=fingerprint(source_named(sources))
    eos=set(); config=model.generation_config.eos_token_id
    for e in ([config] if isinstance(config,int) else (config or [])): eos.add(e)
    if tok.eos_token_id is not None:eos.add(tok.eos_token_id)
    prompts=args.prompt or PROMPTS
    print(f'PHASE {phase} dtype={next(model.parameters()).dtype} layers={len(model.model.layers)}',flush=True)
    for index,question in enumerate(prompts):
        text=tok.apply_chat_template([{'role':'user','content':question}],tokenize=False,add_generation_prompt=True)
        ids=tok(text,return_tensors='pt',add_special_tokens=False).input_ids.to(dev)
        # Warm up each variant, including first Triton compilation. Not timed.
        for method in methods:
            with patch(model,sources,method,start=args.start,depth=args.depth):
                generate(model,ids,min(3,args.max_new_tokens),eos,True)
        results={m:[] for m in methods}
        for rep in range(args.repeats):
            # Rotate ordering to limit thermal/clock bias.
            order=methods[rep%len(methods):]+methods[:rep%len(methods)]
            for method in order:
                with patch(model,sources,method,start=args.start,depth=args.depth):
                    results[method].append(generate(model,ids,args.max_new_tokens,eos,args.ignore_eos))
        ref=results['native'][0]['tokens']
        print(f'\nQUESTION {index+1}: {question}',flush=True)
        for method in methods:
            rs=results[method]; r=rs[0]; tokens=r['tokens']; answer=tok.decode(tokens,skip_special_tokens=True)
            med=lambda k:statistics.median(z[k] for z in rs)
            speed=statistics.median(b['total_s']/a['total_s'] for b,a in zip(results['native'],rs))
            same=all(z['tokens']==ref for z in rs)
            row=dict(phase=phase,mode='free-greedy',prompt=index+1,method=('cast-reference' if phase=='fp32-lowmem' and method=='native' else method),prompt_tokens=ids.numel(),generated_tokens=len(tokens),
                     total_s=med('total_s'),ttft_s=med('ttft_s'),decode_tps=med('decode_tps'),total_tps=med('total_tps'),
                     paired_total_speedup=speed,identical_to_native=same,prefix_tokens=prefix(ref,tokens),
                     stable_repeats=all(z['tokens']==tokens for z in rs),equal_length_all=all(len(z['tokens'])==len(ref) for z in rs))
            rows.append(row); answers.append(dict(**row,question=question,answer=answer,token_ids=tokens)); print(row,flush=True); print('ANSWER:',answer,flush=True)
        # If answers diverge, optional fixed reference token path separates runtime from changed output length.
        if args.forced and any(z['tokens']!=ref for m in methods for z in results[m]):
            fixed={m:[] for m in methods}
            for rep in range(args.repeats):
                for m in methods[rep%len(methods):]+methods[:rep%len(methods)]:
                    with patch(model,sources,m,start=args.start,depth=args.depth): fixed[m].append(generate(model,ids,len(ref),eos,True,forced=ref))
            for m,rs in fixed.items():
                row=dict(phase=phase,mode='forced-reference-path',prompt=index+1,method=('cast-reference' if phase=='fp32-lowmem' and m=='native' else m),prompt_tokens=ids.numel(),generated_tokens=len(ref),
                         total_s=statistics.median(z['total_s'] for z in rs),ttft_s=statistics.median(z['ttft_s'] for z in rs),
                         decode_tps=statistics.median(z['decode_tps'] for z in rs),total_tps=statistics.median(z['total_tps'] for z in rs),
                         paired_total_speedup=statistics.median(b['total_s']/a['total_s'] for b,a in zip(fixed['native'],rs)),
                         identical_to_native=all(z['predictions']==ref for z in rs),prefix_tokens=prefix(ref,rs[0]['predictions']),
                         stable_repeats=all(z['predictions']==rs[0]['predictions'] for z in rs),equal_length_all=True)
                rows.append(row); print(row,flush=True)
    if fingerprint(model.named_parameters())!=before or fingerprint(source_named(sources))!=source_before: raise RuntimeError('WEIGHT INTEGRITY FAILED')
    print('WEIGHT INTEGRITY PASS:',phase,flush=True)


def self_test():
    from types import SimpleNamespace
    from torch import nn
    class Norm(nn.Module):
        def __init__(self,n): super().__init__(); self.weight=nn.Parameter(torch.randn(n).abs()+.5); self.variance_epsilon=1e-6
        def forward(self,x):return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.variance_epsilon)).to(x.dtype)*self.weight
    class MLP(nn.Module):
        def __init__(self,n,m): super().__init__(); self.gate_proj=nn.Linear(n,m,bias=False); self.up_proj=nn.Linear(n,m,bias=False); self.down_proj=nn.Linear(m,n,bias=False)
        def forward(self,x):return self.down_proj(F.silu(self.gate_proj(x))*self.up_proj(x))
    class Layer(nn.Module):
        def __init__(self):super().__init__(); self.post_attention_layernorm=Norm(8); self.mlp=MLP(8,32)
        def forward(self,x):return x+self.mlp(self.post_attention_layernorm(x))
    class Model(nn.Module):
        def __init__(self):super().__init__(); self.model=nn.Module(); self.model.layers=nn.ModuleList([Layer(),Layer()]); self.emb=nn.Embedding(20,8); self.head=nn.Linear(8,20,bias=False)
        def forward(self,input_ids,attention_mask,past_key_values,use_cache,return_dict,logits_to_keep=1):
            x=self.emb(input_ids)
            for l in self.model.layers:x=l(x)
            return SimpleNamespace(logits=self.head(x),past_key_values=(1,))
    torch.manual_seed(3); model=Model().eval().bfloat16(); src=source_weights(model); sh=fingerprint(source_named(src)); ids=torch.tensor([[1,2,3]])
    for phase in ['bf16','fp32']:
        if phase=='fp32':model.float()
        b=fingerprint(model.named_parameters()); ref=generate(model,ids,8,set(),True)
        for method in ['fused','unfused']:
            with patch(model,src,method,'torch'):
                r=generate(model,ids,8,set(),True); f=generate(model,ids,8,set(),True,forced=ref['tokens'])
            assert r['tokens']==ref['tokens'] and f['predictions']==ref['tokens']
        assert fingerprint(model.named_parameters())==b and fingerprint(source_named(src))==sh
        print('CPU mock cached-loop and weight integrity PASS',phase,ref['tokens'])
    # Same BF16 checkpoint, same FP32 reference, without widened MLP storage.
    full_ref=generate(model,ids,8,set(),True)
    model.bfloat16(); src=source_weights(model); sh=fingerprint(source_named(src)); ch=canonical_bf16_hash(model)
    prepare_lowmem(model)
    assert canonical_bf16_hash(model)==ch
    with cast_reference_projections(model):
        ref=generate(model,ids,8,set(),True)
        assert ref['tokens']==full_ref['tokens']
        for method in ['fused','unfused']:
            with patch(model,src,method,'torch'):
                r=generate(model,ids,8,set(),True)
            assert r['tokens']==ref['tokens']
    assert fingerprint(source_named(src))==sh and canonical_bf16_hash(model)==ch
    print('CPU mock FP32-lowmem token and weight integrity PASS',ref['tokens'])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct');p.add_argument('--device',default='cuda');p.add_argument('--precision',choices=['both','bf16','fp32','fp32-lowmem'],default='both');p.add_argument('--max-new-tokens',type=int,default=96);p.add_argument('--repeats',type=int,default=3);p.add_argument('--prompt',action='append');p.add_argument('--start',type=int,default=0);p.add_argument('--depth',type=int);p.add_argument('--ignore-eos',action='store_true');p.add_argument('--forced',action='store_true',help='also compare identical forced token paths when free answers differ');p.add_argument('--csv',default='qwen_answer_results.csv');p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:self_test();return
    if args.max_new_tokens<2 or args.repeats<1 or args.start<0 or (args.depth is not None and args.depth<1):p.error('invalid counts')
    if not torch.cuda.is_available() or torch.device(args.device).type!='cuda' or triton is None:p.error('CUDA and Triton required for model benchmark')
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    tok=AutoTokenizer.from_pretrained(args.model)
    # Keep original checkpoint dtype; verify BF16 rather than silently downcast.
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype='auto',attn_implementation='sdpa').to(args.device).eval()
    if model.config.model_type!='qwen2':raise ValueError('This benchmark expects Qwen2/Qwen2.5 architecture')
    if args.start>=len(model.model.layers):p.error('start exceeds model depth')
    src=source_weights(model); original_hash=fingerprint(source_named(src))
    if any(t.dtype!=torch.bfloat16 for t in model.parameters()):raise ValueError('Expected original BF16 checkpoint; refusing to downcast or mix precision')
    rows=[]; answers=[]
    print('GPU:',torch.cuda.get_device_name(torch.device(args.device)),'original MLP SHA256:',original_hash,flush=True)
    def save():
        if not rows:return
        with open(args.csv,'w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        with open(args.csv+'.answers.json','w') as f:json.dump(answers,f,indent=2,ensure_ascii=False)
    try:
        if args.precision in ['both','bf16']:run_phase(model,tok,src,'bf16',args,rows,answers);save()
        if args.precision in ['both','fp32']:
            # Source references retain the original BF16 MLP bytes after widening.
            model.float();torch.cuda.empty_cache()
            if fingerprint(source_named(src))!=original_hash:raise RuntimeError('Source weights changed on widening')
            for l,s in zip(model.model.layers,src):
                for w,v in zip((l.mlp.gate_proj.weight,l.mlp.up_proj.weight,l.mlp.down_proj.weight,l.post_attention_layernorm.weight),s):
                    if not torch.equal(w,v.float()):raise RuntimeError('Widening changed weight values')
            run_phase(model,tok,src,'fp32',args,rows,answers);save()
        if args.precision=='fp32-lowmem':
            full_before=canonical_bf16_hash(model)
            prepare_lowmem(model); torch.cuda.empty_cache()
            assert canonical_bf16_hash(model)==full_before
            assert fingerprint(source_named(src))==original_hash
            print('FP32-lowmem: reference uses temporary FP32 casts, NOT a resident FP32 baseline.',flush=True)
            print('Resident parameter GiB:',sum(p.numel()*p.element_size() for p in model.parameters())/2**30,flush=True)
            torch.cuda.reset_peak_memory_stats(torch.device(args.device))
            with cast_reference_projections(model):
                run_phase(model,tok,src,'fp32-lowmem',args,rows,answers)
            print('Peak allocated GiB:',torch.cuda.max_memory_allocated(torch.device(args.device))/2**30,flush=True)
            assert canonical_bf16_hash(model)==full_before
            assert fingerprint(source_named(src))==original_hash
            print('ORIGINAL WEIGHT VALUE AND MLP BYTE INTEGRITY PASS',flush=True);save()
    finally:save()
    print('Saved',args.csv,'and',args.csv+'.answers.json')
if __name__=='__main__':main()
