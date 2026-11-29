# Exact coefficient reuse

## Formulation

The residual SwiGLU is

```math
Y=h+D[(Uh)\odot(Gh)\odot\sigma(Gh)].
```

For each input column, a shared dictionary of distinct absolute coefficients of $G$ and $U$ is constructed. The dictionary operator $B$ computes the corresponding products with the input, while $A_G$ and $A_U$ perform signed selections and summations. Applying the same construction independently to $D$ gives the exact factorizations

```math
G=A_GB,\qquad U=A_UB,\qquad D=A_DB_D.
```

Defining $p=Bh$ and substituting gives

```math
\boxed{Y=h+A_DB_D[(A_Up)\odot(A_Gp)\odot\sigma(A_Gp)].}
```

The factors are constructed offline without additional weight quantization. The representation is exact in real arithmetic.

## Arithmetic, storage and timing

Let n=1536, m=8960 for Qwen2.5-1.5B. One SwiGLU has three dense projections, with 3mn=41,287,680 MACs and 6mn=82,575,360 bytes of BF16 weights. Fusion preserves both counts but can reduce kernel launches and intermediate memory transfers. A MAC is not the same as two independently scheduled GPU instructions.

For coefficient reuse, one multiplication is computed per distinct absolute weight per column. Layer 0 gate/up needs 1,785,281 products and down 5,539,021, or 7,324,302 total, an ideal reduction of 82.26% of projection scalar multiplications. The ideal summations still require 41,268,224 additions (excluding nonlinearity and residual). Native scalar projection count is 82,555,904; ideal lookup count is 48,592,526 (1.699x ratio). Sign, gather, indexing, padding and scheduling overhead are excluded; actual GPU instruction counts differ.

| Layer 0 logical storage (decimal MB) | Native | Previous lookup | Compact 16-bit | Compact 12-bit |
|---|---:|---:|---:|---:|
| Dense weights or indices | 82.575 | 82.575 | 82.575 | 61.932 |
| Codebooks | 0 | 24.642 | 14.649 | 14.649 |
| FP32 product tables | 0 | 49.283 | 29.297 | 29.297 |
| Total principal buffers | 82.575 | 156.500 | 126.521 | 105.878 |

Packed permanent weights+codebooks are 76.580 MB (7.26% smaller); actual peak memory also includes offsets, partial sums, activations, allocator state, and any original weights still resident. The above sums both projections' product buffers; not a measured peak. Logical traffic is not physical DRAM traffic. Compact unpacked lookup (fastest observed) averaged 1.119 ms versus 0.255 ms native on three isolated layers, a 4.38x slowdown; previous lookup 1.409 ms. The 12-bit encoding was slower than 16-bit in this test.

Two-layer joint dictionaries reduced the initial product count by about 43.6% compared with separate initial dictionaries, but only for projections on the same input. Explicit bridges W2 D1 add 2m² MACs and 642.25 MB FP32 storage, making the two-layer method slower. Three layers require three bridges; 9mn+6m²=605,552,640 MACs vs 123,863,040 sequential. A common stored dictionary does not imply common online products when layer inputs differ. These bridge experiments isolate residual MLPs, not full transformer blocks with attention and RMSNorm.

The reduction in scalar multiplications did not translate into lower GPU execution time. The measured lookup implementations were slower than native dense projections.
