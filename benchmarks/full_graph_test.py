import sys
import time
import json
import statistics
import torch
import triton

from benchmark import flow, down, weights, snapshot, rpc
from vllm import LLM, SamplingParams
from vllm.model_executor.models.qwen2 import Qwen2MLP

MODE = sys.argv[1]
MODEL = "Qwen/Qwen2.5-3B-Instruct"
TOKENS = 128
REPEATS = 5

# Install BEFORE vLLM initializes CUDA graphs.

original_forward = Qwen2MLP.forward

def custom_forward(self, x):

    if x.numel() != x.shape[-1]:
        return original_forward(self, x)

    self._hits = getattr(self, "_hits", 0) + 1

    if torch.cuda.is_current_stream_capturing():
        self._capture_hits = (
            getattr(self, "_capture_hits", 0) + 1
        )

    if MODE == "native":
        return original_forward(self, x)

    g, u, d = weights(self)

    if MODE == "ours":
        return flow(x, g, u, d)

    if MODE == "hybrid-B":

        gu, _ = self.gate_up_proj(x)
        p = self.act_fn(gu)

        n = x.shape[-1]
        m = g.shape[0]

        y = torch.empty_like(x)

        down[(triton.cdiv(n, 2),)](
            d, p.contiguous(), y,
            n, m,
            triton.next_power_of_2(m),
            2,
            num_warps=8
        )

        return y

    raise ValueError(MODE)

Qwen2MLP.forward = custom_forward

engine = LLM(
    model=MODEL,
    dtype="bfloat16",
    tensor_parallel_size=1,
    max_model_len=512,
    max_num_seqs=1,
    max_num_batched_tokens=512,
    gpu_memory_utilization=0.60,
    enable_prefix_caching=False,
    enforce_eager=False,
    generation_config="vllm",
    seed=0,
    compilation_config={
        "level": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1],
        "cudagraph_num_of_warmups": 2
    }
)

def inspect_model(model):

    s = snapshot(model)

    s["capture_hits"] = [
        getattr(l.mlp, "_capture_hits", 0)
        for l in model.model.layers
    ]

    return s

before = rpc(engine, inspect_model)

print("MODE:", MODE)
print("CAPTURE HITS:", before["capture_hits"])

assert min(before["capture_hits"]) > 0, \
    "Single-token MLP CUDA graph capture not verified"

tokenizer = engine.get_tokenizer()

ids = tokenizer.apply_chat_template(
    [{
        "role": "user",
        "content": (
            "Calculate the average speed of a train "
            "travelling 180 km in 2 hours and "
            "120 km in 3 hours."
        )
    }],
    tokenize=True,
    add_generation_prompt=True
)

params = SamplingParams(
    temperature=0,
    max_tokens=TOKENS,
    ignore_eos=True,
    detokenize=False
)

def run():

    torch.cuda.synchronize()
    start = time.perf_counter()

    result = engine.generate(
        [{"prompt_token_ids": ids}],
        params,
        use_tqdm=False
    )[0].outputs[0]

    torch.cuda.synchronize()

    return (
        time.perf_counter() - start,
        list(result.token_ids)
    )

print("WARMUP", flush=True)

for _ in range(3):
    run()

warm = rpc(engine, inspect_model)

times = []
outputs = []

for i in range(REPEATS):

    elapsed, tokens = run()

    times.append(elapsed)
    outputs.append(tokens)

    print(
        "RUN", i+1,
        MODE,
        "seconds", round(elapsed, 6),
        "tokens/s", round(len(tokens)/elapsed, 4),
        flush=True
    )

after = rpc(engine, inspect_model)

assert before["all"] == after["all"]
assert before["mlp"] == after["mlp"]

print("WEIGHT INTEGRITY PASS")

extra_calls = [
    b-a for a,b in zip(warm["hits"], after["hits"])
]

print("PYTHON FORWARD CALLS DURING TIMING:", extra_calls)

# Captured graph replay should bypass Python forward.
graph_replay_verified = max(extra_calls) == 0

print("GRAPH REPLAY CHECK:", graph_replay_verified)

median = statistics.median(times)

result = {
    "method": MODE,
    "median_seconds": median,
    "tokens_per_second": TOKENS/median,
    "times": times,
    "tokens": outputs[0],
    "stable": all(t == outputs[0] for t in outputs),
    "mlp_hash": after["mlp"],
    "graph_replay_verified": graph_replay_verified
}

print("\nFINAL RESULT:", result)

with open("full_graph_" + MODE + ".json", "w") as f:
    json.dump(result, f, indent=2)
