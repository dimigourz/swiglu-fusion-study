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

Qwen2.5-1.5B-Instruct, pretrained layer 14, NVIDIA RTX 3500 Ada laptop GPU, FP32, hidden dimension 1536 and intermediate dimension 8960. Complete MLP evaluation with unchanged weights. Two FP32 experiments are reported separately: an initial sequential benchmark (one input, native reference 0.512674 ms), and a subsequent randomized paired benchmark (three inputs, 50 rounds, 20 calls per measurement block). Initial speedups are recomputed from the recorded initial timings; paired speedups are medians of native/candidate timing ratios. Errors are from the paired benchmark and are maximum relative MLP output L2 errors across the tested inputs.

| Form | Representation | Initial FP32 time (ms) | Initial speedup | Paired native (ms) | Paired FP32 time (ms) | Paired speedup | Paired max relative error |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Native duplicate | — | — | 0.40768 | 0.40758 | 1.0000x | 0 |
| 1 | Riccati | 0.521739 | 0.9826x | 0.40770 | 0.42086 | 0.9686x | 1.605e-7 |
| 2 | Weighted quadratic | 0.455103 | **1.1265x** | 0.40771 | 0.41265 | 0.9878x | 1.541e-7 |
| 3 | Affine linear | 0.458986 | **1.1170x** | 0.40761 | 0.41653 | 0.9781x | 1.510e-7 |
| 4 | Constant forcing | 0.460153 | **1.1141x** | 0.40763 | 0.41705 | 0.9775x | 1.510e-7 |
| 5 | Logarithmic | 0.462188 | **1.1092x** | 0.40778 | 0.42015 | 0.9709x | 1.685e-7 |
| 6 | Cubic | 0.462298 | **1.1090x** | 0.40737 | 0.42116 | 0.9679x | 1.805e-7 |
| 7 | Trigonometric | 0.466072 | **1.1000x** | 0.40771 | 0.42675 | 0.9554x | 1.745e-7 |
| 8 | Conservative quadratic | 0.460610 | **1.1130x** | 0.40778 | 0.41892 | 0.9734x | 1.615e-7 |
| 9 | Square-root hyperbolic | 0.469033 | **1.0930x** | 0.40776 | 0.42856 | 0.9515x | 1.659e-7 |
| 10 | Autonomous quadratic | 0.462249 | **1.1091x** | 0.40773 | 0.42116 | 0.9683x | 1.605e-7 |
| 11 | Second-order quadratic | 0.472441 | **1.0852x** | 0.40758 | 0.43302 | 0.9410x | 1.855e-7 |
| 12 | Coupled hyperbolic | 0.466216 | **1.0997x** | 0.40771 | 0.42542 | 0.9592x | 1.634e-7 |
| 13 | Projected moments | 0.455691 | **1.1250x** | 0.40755 | 0.41265 | 0.9880x | 1.541e-7 |
| 14 | Partitioned projection | 0.382685 | **1.3397x** | 0.40750 | 0.35509 | **1.1470x** | 2.045e-7 |
| 15 | Coupled quadratic | 0.417061 | **1.2293x** | 0.40763 | 0.41275 | 0.9881x | 1.541e-7 |
| 16 | Commuting exponential | 0.427712 | **1.1986x** | 0.40775 | 0.42693 | 0.9551x | 1.683e-7 |
| 17 | Block exponential | 0.443149 | **1.1569x** | 0.40765 | 0.44301 | 0.9200x | 1.732e-7 |

In the initial sequential benchmark, 16 of the 17 formulations had apparent speedups, reaching 1.3397x for form 14, 1.2293x for form 15, 1.1986x for form 16 and 1.1569x for form 17. The initial measurements were susceptible to timing drift: even forms 1 and 10, which evaluate the same expression, had different timings. These values are retained as exploratory observations, not confirmed performance gains. The full original terminal log is not archived here; the initial timing column is reconstructed from the recorded experiment timings. The randomized paired experiment provides the stronger controlled comparison. Its native duplicate control has P10/P90 speedup quantiles of 0.9987x/1.0014x. Form 14 has P10/P90 of 1.1411x/1.1523x. In the paired experiment, the remaining 16 formulations are slower than native. These results measure closed-form endpoint evaluation, not auxiliary-system integration or full-model inference. Wide-range activation tests reveal cancellation in some equivalent expressions.

**BF16:** a corresponding complete paired benchmark of all 17 formulations is not available. The separate BF16 fusion results above measure an execution optimization, not the individual analytical representations.

## Verification of the seventeen closed-form representations

The verification script compares the analytical reconstructions with native SwiGLU, reporting relative errors, execution times and numerical stability.

Install PyTorch (and Transformers for pretrained-model tests).

### Synthetic matrices

```bash
python benchmarks/verify_equivalents.py --device cpu --dtype float64
```

### Qwen-sized synthetic matrices

```bash
python benchmarks/verify_equivalents.py --device cuda --dtype float32 --n 1536 --m 8960
```

### Pretrained Qwen2.5 weights

```bash
python benchmarks/verify_equivalents.py --device cuda --dtype float32 --model Qwen/Qwen2.5-1.5B-Instruct --layer 0
```

The benchmark measures complete MLP evaluations, including all three projections. It also evaluates the intermediate reconstruction on a dense gate grid. The projected-moment and partitioned representations are evaluated using their closed forms; this is not a numerical integration benchmark or an end-to-end language-model generation benchmark.


### Numerical considerations

Mathematical equivalence does not guarantee bitwise floating-point agreement. Hyperbolic expressions can overflow, subtraction can cause cancellation, and inverse reconstruction can be ill-conditioned. These formulations do not necessarily reduce computational cost. The reported fusion benchmark is a separate execution optimization, not a measured acceleration of all seventeen forms.

### Finite approximations investigated separately

- Taylor expansion: $w=c(a/2+a^2/4-a^4/48+a^6/480-17a^8/80640+\cdots)$; the infinite local series converges for $|a|<\pi$. Finite truncation is not exact.
- Hyperbolic polynomial truncation: replace $\sinh$ and/or $\cosh$ in the formulas above by finite Taylor polynomials; optional scaling and repeated squaring approximate the exponential quotient.
- Rational approximation: $w\approx ca P_r(a)/(P_r(a)+P_r(-a))$, where $P_r$ is a suitable Padé numerator for the exponential.
- Finite projected moment closures are approximations unless the exact boundary moments are retained.

The fusion benchmarks evaluate execution-level optimization separately from these analytical representations.


See [computational cost analysis](COST.md) for arithmetic, storage and performance comparisons.

This repository does not distribute model weights. Access to pretrained models is subject to their respective terms.
