"""Experimental vLLM graph-mode fusion benchmark.
The MLP class is patched before engine initialization and graph capture.
Run native and fused modes in separate processes and compare the JSON outputs.
Compatibility depends on the vLLM version; reproduction of the historical measurements has not been validated.
"""
import os
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
import argparse, json, time, statistics
from pathlib import Path
import torch
from fusion import fused, fingerprint

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['native','fused'])
    p.add_argument('--model',default='Qwen/Qwen2.5-3B-Instruct'); p.add_argument('--tokens',type=int,default=128); p.add_argument('--repeats',type=int,default=5); p.add_argument('--eager',action='store_true'); a=p.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.qwen2 import Qwen2MLP
    original=Qwen2MLP.forward
    if a.mode=='fused':
        def patched(self,x):
            if x.numel()!=x.shape[-1]: return original(self,x)
            g,u=self.gate_up_proj.weight.chunk(2,dim=0); d=self.down_proj.weight
            return fused(x,g,u,d)
        Qwen2MLP.forward=patched
    engine=LLM(model=a.model,dtype='bfloat16',tensor_parallel_size=1,max_model_len=1024,max_num_seqs=1,max_num_batched_tokens=1024,gpu_memory_utilization=.8,enable_prefix_caching=False,enforce_eager=a.eager,seed=0)
    def snapshot(model):
        return fingerprint(model.parameters())
    def get_hash():
        if not hasattr(engine,'apply_model'): raise RuntimeError('The installed vLLM version does not expose apply_model.')
        return engine.apply_model(snapshot)[0]
    before=get_hash(); prompts=['Explain the difference between a neural network and a differential equation.','A train travels 180 km in 2 hours and 120 km in 3 hours. Find its average speed.','Calculate simple interest on $300 at 75% per year for 3 years.']
    params=SamplingParams(temperature=0,max_tokens=a.tokens,ignore_eos=True,detokenize=False)
    rows=[]
    for q in prompts:
        def run(): return list(engine.generate([q],params,use_tqdm=False)[0].outputs[0].token_ids)
        run(); times=[]; outputs=[]
        for _ in range(a.repeats):
            torch.cuda.synchronize(); t=time.perf_counter(); outputs.append(run()); torch.cuda.synchronize(); times.append(time.perf_counter()-t)
        rows.append(dict(prompt=q,token_ids=outputs[0],stable=all(r==outputs[0] for r in outputs),tps=statistics.median(len(r)/t for r,t in zip(outputs,times)),seconds=times))
    after=get_hash(); assert before==after
    data=dict(model=a.model,mode=a.mode,eager=a.eager,gpu=torch.cuda.get_device_name(),weights_sha256=before,rows=rows,graph_replay_verified=False)
    Path(f'{a.mode}.json').write_text(json.dumps(data,indent=2)); print(json.dumps(data,indent=2))
if __name__=='__main__': main()
