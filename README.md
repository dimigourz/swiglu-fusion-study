# SwiGLU fusion and exact coefficient reuse

Mathematical reformulations of SwiGLU, inference-time operator fusion and exact coefficient reuse in pretrained Qwen2.5 models. The experiments investigate numerical equivalence, computational cost and inference throughput without retraining, pruning or additional weight quantization.

## Reported results

| Experiment | Baseline | Candidate | Speedup | Token equality |
|---|---:|---:|---:|---|
| Qwen2.5-3B, vLLM CUDA graphs, BF16, RTX 6000 Ada | 119.921 tok/s | 122.232 tok/s | 1.0193x | 128/128 |
| Qwen2.5-1.5B, standalone BF16, RTX 3500 Ada laptop, prompt 2 | 87.224 tok/s | 94.146 tok/s | 1.0803x | 128/128 |
| Qwen2.5-1.5B, standalone FP32, same laptop, prompt 1 | 51.122 tok/s | 74.377 tok/s | 1.4537x | 128/128 |

The results were obtained from experiments on pretrained Qwen2.5 models using the hardware and precision settings specified above. Standalone throughput includes prefill and generation, with matched precision across implementations. Two additional BF16 prompts yielded throughput improvements of 7.95% and 9.93%, with matching token prefixes of 34 and 1 tokens, respectively. In FP32, the unfused control achieved 70.381 tok/s, corresponding to an additional fusion gain of 5.68%. The vLLM CUDA graph experiment verified weight equality and graph replay; its original benchmark script is not included in this repository. Eager-mode experiments showed throughput regressions. The reported speedups and token agreement are specific to the tested configurations.


## Overall computational findings

| Approach | Result | Scope |
|---|---|---|
| CUDA graph fusion | 1.0193x | Qwen2.5-3B BF16; 128 matching generated tokens |
| Standalone fusion | 1.0803x | Qwen2.5-1.5B BF16; one prompt with 128 matching tokens; other prompts diverged |
| Standalone FP32 fusion | 1.4537x versus original baseline; 1.0568x versus unfused control | One prompt, 128 matching tokens |
| Exact coefficient reuse | 4.38x slower than native | Isolated GPU MLPs; arithmetic savings offset by memory/indexing overhead |
| Cross-layer explicit bridges | Increased arithmetic and storage | Residual MLPs, without attention or normalization |
| Seventeen equivalent SwiGLU representations | Real-arithmetic equivalence; floating-point differences | Analytical catalogue and endpoint verification below |
| Finite moment approximations | No acceleration in tested implementations | Polynomial, POD and Krylov diagnostics; not end-to-end inference |


## Method

For input h, gate G, up U and down D, SwiGLU computes D[(Uh) ⊙ SiLU(Gh)]. The fused implementation joins the gate/up products and activation in one GPU kernel, followed by the down projection. This retains the original weights and does not decrease dense projection MACs. The lookup experiment separately factors W = AB, where B contains distinct absolute coefficients per input column and A stores signed indices. It is exact in real arithmetic but incurs irregular memory access.


## Equivalent SwiGLU representations

Let $h\in\mathbb{R}^{n}$ denote the input, with gate and up projections $G,U\in\mathbb{R}^{m\times n}$ and down projection $D\in\mathbb{R}^{n\times m}$.

```math
a=Gh,\qquad c=Uh,\qquad \sigma(x)=\frac{1}{1+e^{-x}}.
```

The original SwiGLU and its residual output are

```math
F(h)=D\left[c\odot\mathrm{SiLU}(a)\right],
\qquad
Y(t)=h+tD\left[\frac{ac}{1+e^{-ta}}\right],
\qquad F(h)=Y(1)-h.
```

The following seventeen formulations use auxiliary closed-form solutions for the full path, with SwiGLU recovered at $t=1$. Products, powers, divisions and scalar functions applied to vectors are componentwise; multiplication by a matrix denotes matrix-vector multiplication. A scalar constant added to a vector is broadcast to every component. Matrix functions in forms 16 and 17 are matrix functions of the diagonal matrix $A$. The underlying derivations are omitted.

Each reconstruction is exact in real arithmetic under the stated conditions. The numbering identifies the formulations presented here. The catalogue is analytical; comprehensive numerical validation of every formulation is not established by the results reported in this repository.

### 1. Quadratic Riccati representation

**Closed-form solution**

```math
v(t)=\frac{a}{2}\tanh\left(\frac{ta}{2}\right).
```

**Full residual solution**

```math
Y(t)=h+tD\left[c\left(\frac{a}{2}+v(t)\right)\right].
```

### 2. Weighted quadratic representation

**Closed-form solution**

```math
w(t)=\frac{ac}{1+e^{-ta}}.
```

**Full residual solution**

```math
Y(t)=h+tDw(t).
```

### 3. Affine linear representation

**Closed-form solution**

```math
r(t)=1+e^{-ta}.
```

**Full residual solution**

```math
Y(t)=h+tD\left[\frac{ac}{r(t)}\right].
```

### 4. Constant forcing representation

**Closed-form solution**

```math
p(t)=-ta.
```

**Full residual solution**

```math
Y(t)=h+tD\left[\frac{ac}{1+e^{p(t)}}\right].
```

### 5. Logarithmic representation

**Closed-form solution**

```math
q(t)=\log\left(1+e^{-ta}\right).
```

**Full residual solution**

```math
Y(t)=h+tD\left[ac\,e^{-q(t)}\right].
```

### 6. Cubic nonlinear representation

**Closed-form solution**

```math
s(t)=\frac{1}{\sqrt{1+e^{-ta}}}.
```

**Full residual solution**

```math
Y(t)=h+tD\left[ac\,s^2(t)\right].
```

### 7. Trigonometric representation

**Closed-form solution**

```math
\theta(t)=2\arctan\left(e^{ta/2}\right).
```

**Full residual solution**

```math
Y(t)=h+\frac{t}{2}D\left[ac\left(1-\cos\theta(t)\right)\right].
```

### 8. Conservative quadratic representation

**Closed-form solution**

```math
\begin{aligned}
x(t)&=\tanh\left(\frac{ta}{2}\right),\\
y(t)&=\frac{1}{\cosh(ta/2)}.
\end{aligned}
```

**Invariant**

```math
x^2(t)+y^2(t)=1.
```

**Full residual solution**

```math
Y(t)=h+\frac{t}{2}D\left[ac(1+x(t))\right].
```

### 9. Square-root hyperbolic representation

**Closed-form solution**

```math
u(t)=\sinh\left(\frac{ta}{2}\right).
```

**Full residual solution**

```math
Y(t)=h+\frac{t}{2}D\left[ac\left(1+
\frac{u(t)}{\sqrt{1+u^2(t)}}\right)\right].
```

### 10. Autonomous quadratic representation

**Closed-form solution**

```math
\begin{aligned}
z(t)&=\frac{a}{2}\tanh\left(\frac{ta}{2}\right),\\
p(t)&=\frac{a^2}{4\cosh^2(ta/2)}.
\end{aligned}
```

**Full residual solution**

```math
Y(t)=h+tD\left[c\left(\frac{a}{2}+z(t)\right)\right].
```

### 11. Second-order quadratic representation

**Closed-form solution**

```math
p_0=\frac{a^2}{4},\qquad
p(t)=\frac{p_0}{\cosh^2(ta/2)}.
```

**Full residual solution**

```math
Y(t)=h+tD\left[c\left(\frac{a}{2}+\sqrt{p_0-p(t)}\right)\right],\qquad t\geq0.
```

The nonnegative square root is used for $t\geq0$. For signed time, the square-root term must be multiplied by $\mathrm{sgn}(t)$. Near $ta=0$, evaluating the difference under the square root can lose precision.

### 12. Coupled hyperbolic representation

**Closed-form solution**

```math
\begin{aligned}
R(t)&=\cosh(ta),\\
S(t)&=a\sinh(ta).
\end{aligned}
```

**Full residual solution**

```math
Y(t)=h+\frac{t}{2}D\left[c\left(a+\frac{S(t)}{1+R(t)}\right)\right].
```

### 13. Projected moment hierarchy

**Closed-form solution**

```math
M_{j,k}(t)=D\left[\frac{ca^j}{(1+e^{-ta})^k}\right],
\qquad 1\leq k\leq j.
```

**Full residual solution**

```math
Y(t)=h+tM_{1,1}(t).
```

A finite closed hierarchy is not generally exact without the appropriate boundary moments.

### 14. Partitioned projection and inverse reconstruction

Define the partition

```math
D=[D_1\quad D_2],\qquad
w(t)=[k(t)^{\mathsf T},\,z(t)^{\mathsf T}]^{\mathsf T},
\qquad X(t)=Dw(t).
```

For an invertible square block $D_1$,

```math
k(t)=D_1^{-1}\left[X(t)-D_2z(t)\right].
```

**Closed-form solution**

```math
\begin{aligned}
w(t)&=\frac{ac}{1+e^{-ta}},\\
X(t)&=D\left[\frac{ac}{1+e^{-ta}}\right],\\
z(t)&=[w(t)]_{\mathrm{tail}}.
\end{aligned}
```

**Full residual solution**

```math
Y(t)=h+tX(t).
```

Numerical reconstruction depends on the conditioning of $D_1$. Components with $c_i=0$ have identically zero intermediate output; no division by zero is required in the closed form.

### 15. Coupled quadratic lifting

**Closed-form solution**

```math
\begin{aligned}
r(t)&=\frac{a}{1+e^{ta}},\\
w(t)&=\frac{ac}{1+e^{-ta}}.
\end{aligned}
```

**Full residual solution**

```math
Y(t)=h+tDw(t).
```

### 16. Commuting matrix exponential

Define

```math
A=\mathrm{diag}(Gh)=\sum_{j=1}^{n}h_j\,\mathrm{diag}(G_{:,j}).
```

The constituent diagonal matrices commute.

**Closed-form solution**

```math
L(t)=e^{tA}c.
```

**Full residual solution**

```math
Y(t)=h+tD\left[ac\frac{L(t)}{c+L(t)}\right].
```

For a component with $c_i=0$, the corresponding intermediate output is defined to be zero.

### 17. Coupled linear block matrix exponential

**Closed-form solution**

```math
\begin{bmatrix}P(t)\\Q(t)\end{bmatrix}
=
\begin{bmatrix}
\cosh(tA)&\sinh(tA)\\
\sinh(tA)&\cosh(tA)
\end{bmatrix}
\begin{bmatrix}2c\\0\end{bmatrix}.
```

Equivalently,

```math
P(t)=2c\cosh(ta),\qquad Q(t)=2c\sinh(ta).
```

**Invariant**

```math
P^2(t)-Q^2(t)=4c^2.
```

**Full residual solution**

```math
Y(t)=h+\frac{t}{2}D\left[
ac\left(1+\frac{Q(t)}{P(t)+2c}\right)
\right].
```

Two alternative reconstructions of the intermediate vector are obtained by setting $P=P(1)$ and $Q=Q(1)$:

```math
w=ac\frac{P+Q}{2c+P+Q}
```

and

```math
w=\begin{cases}
ac\,\dfrac{P+Q}{2c+P+Q},&a\geq0,\\
ac\,\dfrac{2c}{2c+P-Q},&a<0.
\end{cases}
```

For all three reconstructions, zero components of $c$ give zero intermediate output.

### Classification

Here $m$ is the intermediate dimension. The state counts exclude the optional residual output and refer to the corresponding auxiliary systems, not necessarily the number of variables needed to evaluate the closed forms.

| Form | Mathematical structure | State dimension |
|---:|---|---:|
| 1 | Quadratic Riccati | m |
| 2 | Weighted quadratic | m |
| 3 | Affine linear | m |
| 4 | Constant forcing | m |
| 5 | Logarithmic nonlinear | m |
| 6 | Cubic polynomial | m |
| 7 | Trigonometric nonlinear | m |
| 8 | Conservative quadratic | 2m |
| 9 | Linear second-order | 2m |
| 10 | Autonomous quadratic | 2m |
| 11 | Quadratic second-order | 2m |
| 12 | Coupled linear hyperbolic | 2m |
| 13 | Projected moment hierarchy | Infinite |
| 14 | Partitioned projected quadratic | m |
| 15 | Coupled quadratic | 2m |
| 16 | Commuting matrix exponential | m |
| 17 | Block matrix exponential | 2m |



## SwiGLU numerical performance: all 17 formulations

Qwen2.5-1.5B-Instruct, pretrained layer 14, NVIDIA RTX 3500 Ada laptop GPU, FP32, hidden dimension 1536 and intermediate dimension 8960. Complete eager MLP evaluation with unchanged weights. Two randomized paired AB/BA benchmark runs, each with three inputs, 50 rounds and 20 calls per measurement block. Timings, P10/P90 and errors are from the second run; both runs' median paired speedup ratios are shown. P10/P90 describe measured variability, not confidence intervals. Errors are maximum relative MLP output errors across the tested inputs.

| Form | Representation | Native (ms) | Candidate (ms) | FP32 speedup (run 1) | FP32 speedup (run 2) | P10 / P90 (run 2) | Max relative error |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Native duplicate | 0.40776 | 0.40763 | 1.0000x | 0.9999x | 0.9985 / 1.0018 | 0 |
| 1 | Riccati | 0.40776 | 0.42096 | 0.9686x | 0.9685x | 0.9659 / 0.9704 | 1.605e-7 |
| 2 | Weighted quadratic | 0.40760 | 0.41249 | 0.9878x | 0.9880x | 0.9866 / 0.9900 | 1.541e-7 |
| 3 | Affine linear | 0.40781 | 0.41689 | 0.9781x | 0.9784x | 0.9764 / 0.9807 | 1.510e-7 |
| 4 | Constant forcing | 0.40796 | 0.41742 | 0.9775x | 0.9775x | 0.9758 / 0.9790 | 1.510e-7 |
| 5 | Logarithmic | 0.40791 | 0.42038 | 0.9709x | 0.9708x | 0.9688 / 0.9730 | 1.685e-7 |
| 6 | Cubic | 0.40779 | 0.42163 | 0.9679x | 0.9681x | 0.9659 / 0.9705 | 1.805e-7 |
| 7 | Trigonometric | 0.40781 | 0.42685 | 0.9554x | 0.9549x | 0.9534 / 0.9568 | 1.745e-7 |
| 8 | Conservative quadratic | 0.40801 | 0.41917 | 0.9734x | 0.9730x | 0.9716 / 0.9761 | 1.615e-7 |
| 9 | Square-root hyperbolic | 0.40796 | 0.42898 | 0.9515x | 0.9513x | 0.9491 / 0.9540 | 1.659e-7 |
| 10 | Autonomous quadratic | 0.40771 | 0.42145 | 0.9683x | 0.9678x | 0.9662 / 0.9703 | 1.605e-7 |
| 11 | Second-order quadratic | 0.40786 | 0.43372 | 0.9410x | 0.9410x | 0.9391 / 0.9442 | 1.855e-7 |
| 12 | Coupled hyperbolic | 0.40785 | 0.42573 | 0.9592x | 0.9589x | 0.9571 / 0.9612 | 1.634e-7 |
| 13 | Projected moments | 0.40755 | 0.41246 | 0.9880x | 0.9883x | 0.9867 / 0.9898 | 1.541e-7 |
| 14 | Partitioned projection | 0.40746 | 0.35558 | **1.1470x** | **1.1462x** | 1.1424 / 1.1539 | 2.045e-7 |
| 15 | Coupled quadratic | 0.40778 | 0.41259 | 0.9881x | 0.9883x | 0.9867 / 0.9903 | 1.541e-7 |
| 16 | Commuting exponential | 0.40794 | 0.42699 | 0.9551x | 0.9556x | 0.9531 / 0.9579 | 1.683e-7 |
| 17 | Block exponential | 0.40776 | 0.44337 | 0.9200x | 0.9201x | 0.9171 / 0.9241 | 1.732e-7 |

Form 14 achieves 1.1462x–1.1470x speedup in the two runs (14.62%–14.70% higher isolated MLP throughput). The other 16 formulations are slower than native in both runs. Relative output errors range from 1.510e-7 to 2.045e-7 across the seventeen forms on these inputs. Native duplicate timing is approximately 1.0x in both runs. The earlier sequential timings are excluded because they are susceptible to timing drift. These results measure closed-form endpoint evaluation, not auxiliary-system integration or full-model inference. Wide-range activation tests reveal cancellation in some equivalent expressions.

**BF16:** a corresponding complete paired benchmark of all 17 formulations is not available. The separate BF16 fusion results above measure an execution optimization, not the individual analytical representations.

## Reproducing the reported SwiGLU timings

The table above was produced by [verify_equivalents_timing.py](benchmarks/verify_equivalents_timing.py), which measures the complete eager MLP (all three projections) using randomized paired AB/BA comparisons. Install PyTorch with CUDA support and Transformers.

### Pretrained Qwen2.5 weights — reported FP32 configuration

```bash
python benchmarks/verify_equivalents_timing.py \
    --device cuda \
    --dtype float32 \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --layer 14 \
    --repeats 50 \
    --inner 20 \
    --inputs 3 \
    --seed 42 \
    --csv paired_timing.csv
```

Repeat the command with a different CSV filename to retain a second run. The script disables TF32 for the CUDA matmul comparison, warms up all methods, reports median paired speedup, P10/P90, wall-clock speedup and maximum relative output error, and saves the individual timing pairs. The generated hidden inputs are synthetic; the weights are pretrained. Auxiliary controls 18–21 are also printed, but the table reports the native duplicate and the 17 analytical representations only.

### Separate numerical verification and gate-range stress test

[verify_equivalents.py](benchmarks/verify_equivalents.py) is the earlier verification script. It checks the analytical reconstructions, including their numerical behavior on a dense gate grid. Its sequential timings are not the source of the reported performance table.

```bash
python benchmarks/verify_equivalents.py --device cpu --dtype float64
python benchmarks/verify_equivalents.py --device cuda --dtype float32 --n 1536 --m 8960
python benchmarks/verify_equivalents.py --device cuda --dtype float32 --model Qwen/Qwen2.5-1.5B-Instruct --layer 14
```

Both scripts evaluate the closed-form endpoints, not auxiliary-system integration or end-to-end language-model generation.

### Numerical considerations

Mathematical equivalence does not guarantee bitwise floating-point agreement. Hyperbolic expressions can overflow, subtraction can cause cancellation, and inverse reconstruction can be ill-conditioned. These formulations do not necessarily reduce computational cost. The reported fusion benchmark is a separate execution optimization, not a measured acceleration of all seventeen forms.

### Finite approximations investigated separately

- Taylor expansion: $w=c(a/2+a^2/4-a^4/48+a^6/480-17a^8/80640+\cdots)$; the infinite local series converges for $|a|<\pi$. Finite truncation is not exact.
- Hyperbolic polynomial truncation: replace $\sinh$ and/or $\cosh$ in the formulas above by finite Taylor polynomials; optional scaling and repeated squaring approximate the exponential quotient.
- Rational approximation: $w\approx ca P_r(a)/(P_r(a)+P_r(-a))$, where $P_r$ is a suitable Padé numerator for the exponential.
- Finite projected moment closures are approximations unless the exact boundary moments are retained.

The fusion benchmarks evaluate execution-level optimization separately from these analytical representations.


See [exact coefficient reuse](COEFFICIENT_REUSE.md) for the separate arithmetic, storage and performance analysis.

This repository does not distribute model weights. Access to pretrained models is subject to their respective terms.
