# SwiGLU fusion and exact coefficient reuse

An experimental study of inference-time operator fusion and lossless coefficient reuse in pretrained Qwen2.5 models. No retraining, pruning or additional weight quantization. Fusion changes evaluation order, so unchanged weights do not guarantee identical floating-point outputs.

## Reported results

| Experiment | Baseline | Candidate | Speedup | Token equality |
|---|---:|---:|---:|---|
| Qwen2.5-3B, vLLM CUDA graphs, BF16, RTX 6000 Ada | 119.921 tok/s | 122.232 tok/s | 1.0193x | 128/128 |
| Qwen2.5-1.5B, standalone BF16, RTX 3500 Ada laptop, prompt 2 | 87.224 tok/s | 94.146 tok/s | 1.0803x | 128/128 |
| Qwen2.5-1.5B, standalone FP32, same laptop, prompt 1 | 51.122 tok/s | 74.377 tok/s | 1.4537x | 128/128 |

Historical results are user-reported measurements, not a new independent reproduction. The standalone throughput includes prefill and generation; both sides use the same precision. The other two standalone BF16 prompts gained 7.95% and 9.93% but diverged after 34 and 1 matching prefix tokens respectively. The FP32 control without fusion reached 70.381 tok/s, so the additional gain over that control was only 5.68%. The historical vLLM graph run reported equal weights and verified graph replay. Its exact original script is not included. Prior vLLM eager runs showed regressions. These small tests do not establish general speedups or accuracy equivalence; token agreement is not correctness.

## Method

For input h, gate G, up U and down D, SwiGLU computes D[(Uh) ⊙ SiLU(Gh)]. The fused implementation joins the gate/up products and activation in one GPU kernel, followed by the down projection. This retains the original weights and does not decrease dense projection MACs. The lookup experiment separately factors W = AB, where B contains distinct absolute coefficients per input column and A stores signed indices. It is exact in real arithmetic but incurs irregular memory access.

See [cost analysis](COST.md) for counts and negative results.

No model weights included. Model access is subject to the original model terms. Repository license intentionally not selected pending the author's decision.
