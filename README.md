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
| Partitioned down-projection | 1.1623x FP32; no BF16 gain | Three isolated pretrained MLP layers |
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



## SwiGLU numerical performance: FP32 and BF16

Qwen2.5-1.5B-Instruct, NVIDIA RTX 3500 Ada laptop GPU, intermediate dimension 8960, hidden dimension 1536. Native SiLU and unchanged pretrained weights. The down-projection is evaluated either as one dense product or as a sum of products over column partitions. Randomized paired timing, 20 rounds, layers 0, 14 and 27; speedups are geometric means of layer median paired ratios.

| Down-projection partition | FP32 speedup | FP32 max relative error | BF16 speedup | BF16 max relative error |
|---|---:|---:|---:|---:|
| Native duplicate | 0.9999x | 0 | 1.0000x | 0 |
| 1280 + 7680 | **1.1623x** | 2.184e-7 | 0.9767x | 3.155e-3 |
| 1024 + 7936 | 1.1602x | 1.644e-7 | 0.9789x | 3.006e-3 |
| 1536 + 7424 | 1.1599x | 1.851e-7 | 0.9778x | 3.119e-3 |
| 1792 + 7168 | 1.1546x | 2.327e-7 | 0.9884x | 3.138e-3 |
| 6144 + 2816 | 1.1098x | 1.871e-7 | **0.9897x** | 2.987e-3 |
| 4480 + 4480 | 0.9755x | 3.317e-7 | 0.9732x | 2.902e-3 |

**FP32:** best partition improves isolated MLP throughput by 16.23% (13.96% latency reduction); layer speedups 1.1649x, 1.1626x and 1.1596x. **BF16:** every tested partition is slower than native; even the best loses 1.03% throughput. Separate partial-output rounding can explain the larger BF16 differences. Hardware kernel selection is a hypothesis, not a profiled conclusion. The views share weight storage; temporary allocations are possible. No full-model speedup is established by this sweep.

```bash
python benchmarks/benchmark_partition.py --dtype float32
python benchmarks/benchmark_partition.py --dtype bfloat16
```

### Closed-form verification in FP32

A separate paired experiment on layer 14 (three inputs, 50 randomized rounds of 20 calls) found native duplicate 1.0000x; form 14 1.1470x with maximum relative error 2.045e-7; native partition views 1.1636x with error 1.891e-7. All other analytical endpoint implementations were slower than native (0.9200x–0.9881x). The 17 forms had maximum relative MLP errors of approximately 1.5e-7–2.05e-7 on these inputs. This is not a BF16 verification of all 17 forms; no corresponding paired BF16 catalogue results are reported. Wide-range activation tests expose cancellation in some equivalent expressions.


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
