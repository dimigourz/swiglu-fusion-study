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

Let $h\in\mathbb{R}^{n}$ denote the input, with gate and up projections $G,U\in\mathbb{R}^{m\times n}$ and down projection $D\in\mathbb{R}^{n\times m}$.

$$
a=Gh,\qquad c=Uh,\qquad \sigma(x)=\frac{1}{1+e^{-x}}.
$$

The original SwiGLU and its residual output are

$$
F(h)=D\left[c\odot\mathrm{SiLU}(a)\right],
\qquad
Y(t)=h+tD\left[\frac{ac}{1+e^{-ta}}\right],
\qquad F(h)=Y(1)-h.
$$

The following seventeen formulations use auxiliary closed-form solutions for the full path, with SwiGLU recovered at $t=1$. Products, powers, divisions and scalar functions applied to vectors are componentwise; multiplication by a matrix denotes matrix-vector multiplication. A scalar constant added to a vector is broadcast to every component. Matrix functions in forms 16 and 17 are matrix functions of the diagonal matrix $A$. The underlying derivations are omitted.

Each reconstruction is exact in real arithmetic under the stated conditions. The numbering follows the later research sequence (rather than the earlier sensitivity-equation sequence). Historical solutions were cross-checked against retrieved conversation excerpts and available verification scripts; not every auxiliary state or historical numerical result could be independently recovered.

### 1. Quadratic Riccati representation

**Closed-form solution**

$$
v(t)=\frac{a}{2}\tanh\left(\frac{ta}{2}\right).
$$

**Full residual solution**

$$
Y(t)=h+tD\left[c\left(\frac{a}{2}+v(t)\right)\right].
$$

### 2. Weighted quadratic representation

**Closed-form solution**

$$
w(t)=\frac{ac}{1+e^{-ta}}.
$$

**Full residual solution**

$$
Y(t)=h+tDw(t).
$$

### 3. Affine linear representation

**Closed-form solution**

$$
r(t)=1+e^{-ta}.
$$

**Full residual solution**

$$
Y(t)=h+tD\left[\frac{ac}{r(t)}\right].
$$

### 4. Constant forcing representation

**Closed-form solution**

$$
p(t)=-ta.
$$

**Full residual solution**

$$
Y(t)=h+tD\left[\frac{ac}{1+e^{p(t)}}\right].
$$

### 5. Logarithmic representation

**Closed-form solution**

$$
q(t)=\log\left(1+e^{-ta}\right).
$$

**Full residual solution**

$$
Y(t)=h+tD\left[ac\,e^{-q(t)}\right].
$$

### 6. Cubic nonlinear representation

**Closed-form solution**

$$
s(t)=\frac{1}{\sqrt{1+e^{-ta}}}.
$$

**Full residual solution**

$$
Y(t)=h+tD\left[ac\,s^2(t)\right].
$$

### 7. Trigonometric representation

**Closed-form solution**

$$
\theta(t)=2\arctan\left(e^{ta/2}\right).
$$

**Full residual solution**

$$
Y(t)=h+\frac{t}{2}D\left[ac\left(1-\cos\theta(t)\right)\right].
$$

### 8. Conservative quadratic representation

**Closed-form solution**

$$
\begin{aligned}
x(t)&=\tanh\left(\frac{ta}{2}\right),\\
y(t)&=\frac{1}{\cosh(ta/2)}.
\end{aligned}
$$

**Invariant**

$$
x^2(t)+y^2(t)=1.
$$

**Full residual solution**

$$
Y(t)=h+\frac{t}{2}D\left[ac(1+x(t))\right].
$$

### 9. Square-root hyperbolic representation

**Closed-form solution**

$$
u(t)=\sinh\left(\frac{ta}{2}\right).
$$

**Full residual solution**

$$
Y(t)=h+\frac{t}{2}D\left[ac\left(1+
\frac{u(t)}{\sqrt{1+u^2(t)}}\right)\right].
$$

### 10. Autonomous quadratic representation

**Closed-form solution**

$$
\begin{aligned}
z(t)&=\frac{a}{2}\tanh\left(\frac{ta}{2}\right),\\
p(t)&=\frac{a^2}{4\cosh^2(ta/2)}.
\end{aligned}
$$

**Full residual solution**

$$
Y(t)=h+tD\left[c\left(\frac{a}{2}+z(t)\right)\right].
$$

### 11. Second-order quadratic representation

**Closed-form solution**

$$
p_0=\frac{a^2}{4},\qquad
p(t)=\frac{p_0}{\cosh^2(ta/2)}.
$$

**Full residual solution**

$$
Y(t)=h+tD\left[c\left(\frac{a}{2}+\sqrt{p_0-p(t)}\right)\right],\qquad t\geq0.
$$

The nonnegative square root is used for $t\geq0$. For signed time, the square-root term must be multiplied by $\mathrm{sgn}(t)$. Near $ta=0$, evaluating the difference under the square root can lose precision.

### 12. Coupled hyperbolic representation

**Closed-form solution**

$$
\begin{aligned}
R(t)&=\cosh(ta),\\
S(t)&=a\sinh(ta).
\end{aligned}
$$

**Full residual solution**

$$
Y(t)=h+\frac{t}{2}D\left[c\left(a+\frac{S(t)}{1+R(t)}\right)\right].
$$

### 13. Projected moment hierarchy

**Closed-form solution**

$$
M_{j,k}(t)=D\left[\frac{ca^j}{(1+e^{-ta})^k}\right],
\qquad 1\leq k\leq j.
$$

**Full residual solution**

$$
Y(t)=h+tM_{1,1}(t).
$$

A finite closed hierarchy is not generally exact without the appropriate boundary moments.

### 14. Partitioned projection and inverse reconstruction

Define the partition

$$
D=[D_1\quad D_2],\qquad
w(t)=\begin{pmatrix}k(t)\\z(t)\end{pmatrix},
\qquad X(t)=Dw(t).
$$

For an invertible square block $D_1$,

$$
k(t)=D_1^{-1}\left[X(t)-D_2z(t)\right].
$$

**Closed-form solution**

$$
\begin{aligned}
w(t)&=\frac{ac}{1+e^{-ta}},\\
X(t)&=D\left[\frac{ac}{1+e^{-ta}}\right],\\
z(t)&=[w(t)]_{\mathrm{tail}}.
\end{aligned}
$$

**Full residual solution**

$$
Y(t)=h+tX(t).
$$

Numerical reconstruction depends on the conditioning of $D_1$. Components with $c_i=0$ have identically zero intermediate output; no division by zero is required in the closed form.

### 15. Coupled quadratic lifting

**Closed-form solution**

$$
\begin{aligned}
r(t)&=\frac{a}{1+e^{ta}},\\
w(t)&=\frac{ac}{1+e^{-ta}}.
\end{aligned}
$$

**Full residual solution**

$$
Y(t)=h+tDw(t).
$$

### 16. Commuting matrix exponential

Define

$$
A=\mathrm{diag}(Gh)=\sum_{j=1}^{n}h_j\,\mathrm{diag}(G_{:,j}).
$$

The constituent diagonal matrices commute.

**Closed-form solution**

$$
L(t)=e^{tA}c.
$$

**Full residual solution**

$$
Y(t)=h+tD\left[ac\frac{L(t)}{c+L(t)}\right].
$$

For a component with $c_i=0$, the corresponding intermediate output is defined to be zero.

### 17. Coupled linear block matrix exponential

**Closed-form solution**

$$
\begin{pmatrix}P(t)\\Q(t)\end{pmatrix}
=
\begin{pmatrix}
\cosh(tA)&\sinh(tA)\\
\sinh(tA)&\cosh(tA)
\end{pmatrix}
\begin{pmatrix}2c\\0\end{pmatrix}.
$$

Equivalently,

$$
P(t)=2c\cosh(ta),\qquad Q(t)=2c\sinh(ta).
$$

**Invariant**

$$
P^2(t)-Q^2(t)=4c^2.
$$

**Full residual solution**

$$
Y(t)=h+\frac{t}{2}D\left[
ac\left(1+\frac{Q(t)}{P(t)+2c}\right)
\right].
$$

Two alternative reconstructions of the intermediate vector are obtained by setting $P=P(1)$ and $Q=Q(1)$:

$$
w=ac\frac{P+Q}{2c+P+Q}
$$

and

$$
w=\begin{cases}
ac\,\dfrac{P+Q}{2c+P+Q},&a\geq0,\\[6pt]
ac\,\dfrac{2c}{2c+P-Q},&a<0.
\end{cases}
$$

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

### Numerical considerations

A fresh CPU FP64 check of the scalar endpoint factors on a gate grid from -45.5 to 45.5, with random signed up-projection factors including zeros, found relative L2 errors below 1.3e-16 for the seventeen principal reconstructions. This checks endpoint algebra only, not integration accuracy, matrix inverse conditioning, historical GPU results, or acceleration. Negative-tail relative errors can be substantially larger than the global norm suggests.

Mathematical equivalence does not guarantee bitwise floating-point agreement. Hyperbolic expressions can overflow, subtraction can cause cancellation, and inverse reconstruction can be ill-conditioned. These formulations do not necessarily reduce computational cost. The reported fusion benchmark is a separate execution optimization, not a measured acceleration of all seventeen forms.

### Finite approximations investigated separately

- Taylor expansion: $w=c(a/2+a^2/4-a^4/48+a^6/480-17a^8/80640+\cdots)$; the infinite local series converges for $|a|<\pi$. Finite truncation is not exact.
- Hyperbolic polynomial truncation: replace $\sinh$ and/or $\cosh$ in the formulas above by finite Taylor polynomials; optional scaling and repeated squaring approximate the exponential quotient.
- Rational approximation: $w\approx ca P_r(a)/(P_r(a)+P_r(-a))$, where $P_r$ is a suitable Padé numerator for the exponential.
- Finite projected moment closures are approximations unless the exact boundary moments are retained.

No new performance claims are made for these representations. The successful fusion benchmark is a separate execution optimization; algebraic equivalence alone does not imply lower runtime.


See [cost analysis](COST.md) for counts and negative results.

No model weights included. Model access is subject to the original model terms. Repository license intentionally not selected pending the author's decision.
