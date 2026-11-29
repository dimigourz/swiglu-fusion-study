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


## Equivalent SwiGLU representations

Set $a=Gh$, $c=Uh$, and $F(h)=D w$, where all scalar functions and products in $w$ act elementwise. The residual output is $h+F(h)$. The following catalogue consolidates the recovered algebraic endpoints and their equivalent rearrangements. It is not a claim that all seventeen were independently benchmarked or that the original experimental numbering has been recovered.

| # | Representation | Intermediate output $w$ |
|---:|---|---|
| 1 | Native SiLU | $c\odot\operatorname{SiLU}(a)$ |
| 2 | Sigmoid product | $c\odot a\odot\sigma(a)$ |
| 3 | Exponential denominator | $ca/(1+e^{-a})$ |
| 4 | Exponential quotient | $ca e^a/(1+e^a)$ |
| 5 | Sign-stable exponential | $ca\,e^{\min(a,0)}/(1+e^{-|a|})$ |
| 6 | Complement | $ca(1-\sigma(-a))$ |
| 7 | Hyperbolic tangent | $ca[1+\tanh(a/2)]/2$ |
| 8 | Half-angle hyperbolic ratio | $ca[1+\sinh(a/2)/\cosh(a/2)]/2$ |
| 9 | Square-root reconstruction | $ca[1+s/\sqrt{1+s^2}]/2$, $s=\sinh(a/2)$ |
| 10 | Sign-stable square-root reconstruction | $ca(1-v)$ for $a\ge0$, $ca v$ otherwise, $v=[2R(R+|s|)]^{-1}$, $R=\sqrt{1+s^2}$ |
| 11 | Full-angle hyperbolic ratio | $ca[1+\sinh(a)/(1+\cosh(a))]/2$ |
| 12 | Hyperbolic exponential quotient | $ca[\cosh(a)+\sinh(a)]/[1+\cosh(a)+\sinh(a)]$ |
| 13 | Even correction | $ca/2+c(a/2)\tanh(a/2)$ |
| 14 | Split output projection | $F(h)=D_1 w_1+D_2 w_2$, $w=ca\sigma(a)$ and $D=[D_1\;D_2]$ |
| 15 | Weighted hyperbolic quotient | $ca(P+Q)/(2c+P+Q)$ |
| 16 | Weighted hyperbolic ratio | $ca[1+Q/(P+2c)]/2$ |
| 17 | Sign-conditioned weighted quotient | $ca(P+Q)/(2c+P+Q)$ for $a\ge0$; $ca(2c)/(2c+P-Q)$ otherwise |

For 15–17, $P=2c\cosh(a)$ and $Q=2c\sinh(a)$; define $w=0$ when $c=0$. For 14 the expression is for the projected output rather than the intermediate vector. These are identities in real arithmetic, not guarantees of bitwise floating-point agreement. In particular, complement and hyperbolic subtraction can lose the negative tail; even sign-conditioned hyperbolic expressions can overflow. The native and sign-stable exponential evaluations avoid many of these issues.

### Finite approximations investigated separately

- Taylor expansion: $w=c(a/2+a^2/4-a^4/48+a^6/480-17a^8/80640+\cdots)$; the infinite local series converges for $|a|<\pi$. Finite truncation is not exact.
- Hyperbolic polynomial truncation: replace $\sinh$ and/or $\cosh$ in the formulas above by finite Taylor polynomials; optional scaling and repeated squaring approximate the exponential quotient.
- Rational approximation: $w\approx ca P_r(a)/(P_r(a)+P_r(-a))$, where $P_r$ is a suitable Padé numerator for the exponential.
- Finite projected moment closures are approximations unless the exact boundary moments are retained.

No new performance claims are made for these representations. The successful fusion benchmark is a separate execution optimization; algebraic equivalence alone does not imply lower runtime.


See [cost analysis](COST.md) for counts and negative results.

No model weights included. Model access is subject to the original model terms. Repository license intentionally not selected pending the author's decision.
