"""Hugging Face Transformers benchmark of MLP fusion with KV caching and matched precision."""
import argparse, json, statistics, time
from types import MethodType
import torch
from fusion import fused, fingerprint

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--dtype',choices=['bfloat16','float32'],default='bfloat16')
    p.add_argument('--tokens',type=int,default=128); p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args(); torch.manual_seed(0)
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=getattr(torch,a.dtype),attn_implementation='sdpa').eval().cuda()
    tok=AutoTokenizer.from_pretrained(a.model)
    prompts=['Brenda invests $300 at simple interest of 75% annually. How much does she have after 3 years?','A train travels 180 km in 2 hours and 120 km in 3 hours. Find its average speed.','Explain how a neural network differs from a differential equation.']
    orig=[(l.mlp,l.mlp.forward) for l in model.model.layers]
    before=fingerprint(model.parameters())
    def set_mode(mode):
        for m,old in orig:
            if mode=='native': m.forward=old; continue
            def forward(self,x,_old=old):
                if x.numel()!=x.shape[-1]: return _old(x)
                return fused(x,self.gate_proj.weight,self.up_proj.weight,self.down_proj.weight)
            m.forward=MethodType(forward,m)
    @torch.inference_mode()
    def run(ids,n):
        return model.generate(ids,do_sample=False,max_new_tokens=n,min_new_tokens=n,use_cache=True,pad_token_id=tok.eos_token_id)[:,ids.shape[1]:].cpu().tolist()[0]
    rows=[]
    for j,q in enumerate(prompts):
        ids=tok(tok.apply_chat_template([{'role':'user','content':q}],tokenize=False,add_generation_prompt=True),return_tensors='pt').input_ids.cuda()
        out={k:[] for k in ('native','fused')}; times={k:[] for k in out}
        for k in out:
            set_mode(k); run(ids,8)
        for i in range(a.repeats):
            for k in (('native','fused') if i%2==0 else ('fused','native')):
                set_mode(k); torch.cuda.synchronize(); t=time.perf_counter(); r=run(ids,a.tokens); torch.cuda.synchronize()
                times[k].append(time.perf_counter()-t); out[k].append(r)
        base=out['native'][0]; cand=out['fused'][0]
        row=dict(prompt=j+1,native_tps=statistics.median(len(r)/t for r,t in zip(out['native'],times['native'])),fused_tps=statistics.median(len(r)/t for r,t in zip(out['fused'],times['fused'])),identical=base==cand,position_agreement=sum(x==y for x,y in zip(base,cand))/max(len(base),len(cand)),stable=all(all(r==v[0] for r in v) for v in out.values()),times=times)
        row['speedup']=row['fused_tps']/row['native_tps']; rows.append(row); print(json.dumps(row),flush=True)
    set_mode('native'); assert before==fingerprint(model.parameters()),'weights changed'
    print('WEIGHT INTEGRITY PASS')
if __name__=='__main__': main()
