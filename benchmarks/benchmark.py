import sys
import time
import json
import hashlib
import statistics
import torch
import triton
import triton.language as tl

from types import MethodType
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-3B-Instruct"
MODE = sys.argv[1]
REPEATS = 2
MAX_NEW = 128

QUESTIONS = [
    "300 dollars is invested at 75% simple annual interest for 3 years. Give only the final numerical amount.",
    "A train travels 180 km in 2 hours and 120 km in 3 hours. Give only its average speed."
]

@triton.jit
def gate(X,G,U,W,P,N:tl.constexpr,M:tl.constexpr,
         BN:tl.constexpr,BR:tl.constexpr,
         NORM:tl.constexpr,EPS:tl.constexpr):

    i = tl.program_id(0)*BR + tl.arange(0,BR)
    k = tl.arange(0,BN)

    h = tl.load(X+k,k<N,other=0).to(tl.float32)

    if NORM:
        w = tl.load(W+k,k<N,other=0).to(tl.float32)
        h = (h*tl.rsqrt(tl.sum(h*h,0)/N+EPS))
        h = h.to(tl.bfloat16).to(tl.float32)
        h = (h*w).to(tl.bfloat16).to(tl.float32)

    off = i[:,None]*N+k[None,:]
    mask = (i[:,None]<M)&(k[None,:]<N)

    g = tl.load(G+off,mask,other=0).to(tl.float32)
    u = tl.load(U+off,mask,other=0).to(tl.float32)

    a = tl.sum(g*h[None,:],1)
    c = tl.sum(u*h[None,:],1)

    a = a.to(tl.bfloat16).to(tl.float32)
    c = c.to(tl.bfloat16).to(tl.float32)

    r = tl.exp(-tl.abs(a))
    s = tl.where(a>=0,1.,r)/(1.+r)

    act = (a*s).to(tl.bfloat16).to(tl.float32)

    tl.store(P+i,act*c,i<M)


@triton.jit
def down(D,P,Y,N:tl.constexpr,M:tl.constexpr,
         BM:tl.constexpr,BR:tl.constexpr):

    i = tl.program_id(0)*BR+tl.arange(0,BR)
    k = tl.arange(0,BM)

    p = tl.load(P+k,k<M,other=0).to(tl.float32)

    d = tl.load(
        D+i[:,None]*M+k[None,:],
        (i[:,None]<N)&(k[None,:]<M),
        other=0
    ).to(tl.float32)

    tl.store(Y+i,tl.sum(d*p[None,:],1),i<N)


def flow(x,g,u,d,w=None,eps=0.):

    n = x.shape[-1]
    m = g.shape[0]
    x = x.contiguous()

    p = torch.empty(m,device=x.device,dtype=x.dtype)
    y = torch.empty_like(x)

    gate[(triton.cdiv(m,4),)](
        x,g,u,x if w is None else w,p,
        n,m,triton.next_power_of_2(n),4,
        w is not None,eps,num_warps=4
    )

    down[(triton.cdiv(n,2),)](
        d,p,y,n,m,triton.next_power_of_2(m),
        2,num_warps=8
    )

    return y


def weights(m):

    if hasattr(m,"gate_up_proj"):
        g,u = m.gate_up_proj.weight.chunk(2,dim=0)
    else:
        g = m.gate_proj.weight
        u = m.up_proj.weight

    return g,u,m.down_proj.weight


def fingerprint(tensors):

    h = hashlib.sha256()

    for w in tensors:
        w = w.detach().cpu().contiguous()
        h.update(str((tuple(w.shape),w.dtype)).encode())
        h.update(
            w.reshape(-1).view(torch.uint8).numpy().tobytes()
        )

    return h.hexdigest()


def snapshot(model):

    layers = model.model.layers

    return {
        "all": fingerprint(model.parameters()),
        "mlp": fingerprint(
            w for l in layers for w in weights(l.mlp)
        ),
        "hits": [
            getattr(l.mlp,"_hits",0) for l in layers
        ]
    }


def install(model,hf=False):

    for l in model.model.layers:

        m = l.mlp
        g,u,d = weights(m)

        assert all(
            w.dtype == torch.bfloat16
            and w.is_cuda
            and w.is_contiguous()
            for w in (g,u,d)
        )

        assert g.shape == u.shape
        assert d.shape == (g.shape[1],g.shape[0])

        old = m.forward
        m._hits = 0

        w = l.post_attention_layernorm.weight if hf else None
        eps = float(
            l.post_attention_layernorm.variance_epsilon
        ) if hf else 0.

        if hf:
            norm = l.post_attention_layernorm
            oldnorm = norm.forward

            def newnorm(x,*a,_old=oldnorm,**kw):
                if x.numel() == x.shape[-1]:
                    return x
                return _old(x,*a,**kw)

            norm.forward = newnorm

        def forward(
            self,x,*args,
            _old=old,_g=g,_u=u,_d=d,
            _w=w,_eps=eps,**kwargs
        ):

            if x.numel() != x.shape[-1]:
                return _old(x,*args,**kwargs)

            self._hits += 1

            return flow(x,_g,_u,_d,_w,_eps)

        m.forward = MethodType(forward,m)

    return len(model.model.layers)


def rpc(engine,fn):

    def call(worker):
        return fn(worker.get_model())

    return engine.collective_rpc(call)[0]


def patch_vllm(model):
    return install(model,False)


def main():

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    prompts = [
        tokenizer.apply_chat_template(
            [{"role":"user","content":q}],
            tokenize=True,
            add_generation_prompt=True
        )
        for q in QUESTIONS
    ]

    if MODE == "ours":

        model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa"
        ).eval().cuda()

        before = snapshot(model)
        install(model,True)

        @torch.inference_mode()
        def generate(ids,fixed):

            x = torch.tensor([ids],device="cuda")

            y = model.generate(
                x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=MAX_NEW,
                min_new_tokens=MAX_NEW if fixed else 0,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id
            )

            return y[0,len(ids):].tolist()

        def check():
            return snapshot(model)

    else:

        from vllm import LLM, SamplingParams

        engine = LLM(
            model=MODEL,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=1024,
            max_num_seqs=1,
            max_num_batched_tokens=1024,
            gpu_memory_utilization=0.80,
            enable_prefix_caching=False,
            enforce_eager=(MODE!="vllm-graphs"),
            generation_config="vllm",
            seed=0
        )

        before = rpc(engine,snapshot)

        if MODE == "vllm-ours":
            print("PATCHED LAYERS:",rpc(engine,patch_vllm))

        def generate(ids,fixed):

            params = SamplingParams(
                temperature=0,
                max_tokens=MAX_NEW,
                ignore_eos=fixed,
                detokenize=False
            )

            result = engine.generate(
                [{"prompt_token_ids":ids}],
                params,
                use_tqdm=False
            )

            return list(result[0].outputs[0].token_ids)

        def check():
            return rpc(engine,snapshot)

    print("WARMUP",MODE,flush=True)
    generate(prompts[0],False)

    rows = []

    for j,ids in enumerate(prompts):

        for fixed in (False,True):

            times = []
            outputs = []

            for _ in range(REPEATS):

                torch.cuda.synchronize()

                t = time.perf_counter()

                result = generate(ids,fixed)

                torch.cuda.synchronize()

                times.append(time.perf_counter()-t)
                outputs.append(result)

            row = {
                "method":MODE,
                "question":j+1,
                "mode":"fixed" if fixed else "free",
                "seconds":statistics.median(times),
                "tokens":len(outputs[0]),
                "tps":statistics.median(
                    len(a)/b for a,b in zip(outputs,times)
                ),
                "stable":all(
                    a==outputs[0] for a in outputs
                ),
                "answer":tokenizer.decode(
                    outputs[0],skip_special_tokens=True
                ),
                "ids":outputs[0]
            }

            rows.append(row)

            print(
                {k:v for k,v in row.items() if k!="ids"},
                flush=True
            )

    after = check()

    assert before["all"] == after["all"]
    assert before["mlp"] == after["mlp"]

    if MODE in ("ours","vllm-ours"):
        assert min(after["hits"]) > 0
        print("FUSED KERNEL CALLS:",after["hits"])

    print("WEIGHT INTEGRITY PASS",MODE)

    with open(MODE+".json","w") as f:
        json.dump(
            {"state":after,"rows":rows},
            f,indent=2
        )


if __name__ == "__main__":
    main()
