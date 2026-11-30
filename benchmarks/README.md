# Benchmarks

## vLLM CUDA graphs

The original Vast.ai benchmark consists of `benchmark.py` (Triton kernels and inspection functions) and `full_graph_test.py` (3B benchmark driver). Activate an environment with CUDA-enabled PyTorch, Triton, Transformers and a compatible vLLM version before running the commands.

```bash
cd benchmarks
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export TOKENIZERS_PARALLELISM=false
for method in native ours hybrid-B; do
    python -u full_graph_test.py "$method"
done
```

## Model scaling: 7B and 14B

```bash
bash benchmarks/run_scaling.sh
```

Run from the repository root. The script generates `scaling_test.py` from the original driver, executes two rounds per model with reversed process order, and records five timed generations of 128 tokens per method in each round. It checks weight hashes and CUDA graph replay and writes logs, JSON measurements and `summary.json` under `benchmarks/scaling_results/`.

Historical configuration: NVIDIA RTX 6000 Ada (48 GB), BF16, single GPU, batch size one, `FULL_DECODE_ONLY` CUDA graphs. The exact historical software versions are unavailable. The recovered scripts have not been rerun after archival.

## Other benchmarks

- `verify_equivalents_timing.py`: paired timing of the seventeen analytical representations.
- `verify_equivalents.py`: numerical equivalence and stability.
- `benchmark_partition.py`: down-projection partitioning.
- `qwen_bf16_lookup_benchmark.py` and `qwen_bf16_lookup_optimized.py`: coefficient reuse and compact storage.
- `qwen_answer_12gb.py`: standalone Transformers generation benchmark.
- `fusion.py`, `standalone.py` and `vllm_graph.py`: alternative fusion implementations; not exact reproductions of the historical runs.
