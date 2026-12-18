# loopvec

`loopvec` analyzes Go source packages and rewrites element-wise loops to use Go's
experimental [simd](https://pkg.go.dev/simd) package for **automatic SIMD
vectorization**. Rewritten code requires `GOEXPERIMENT=simd` (Go 1.28rc1+ or gotip).

Go blog post: https://go.dev/blog/simd-experiment

> NOTE:  SIMD support in Go is experimental, so there are several bugs lurking around, both in the Go compiler/runtime and this tool.
> The bugs that affect loopvec and/or Go are in [BUGS.md](BUGS.md).
> loopvec needs go1.28rc1 or [`gotip`](https://pkg.go.dev/golang.org/dl/gotip); gotip has fixes that rc1 does not.

## What it detects

The tool recognizes these loop shapes and rewrites them to use portable SIMD
operations that lower to **AVX-512/AVX2/NEON** depending on the target CPU:

<details>
<summary>Patterns</summary>

| Pattern | Emitted operation |
|---|---|
| `for i := range dst { dst[i] = a[i] + b[i] }` | element-wise binary op |
| `for i := range dst { dst[i] += src[i] }` | in-place binary op |
| `for i := range dst { dst[i] *= scalar }` | scalar broadcast op |
| `for i := range dst { dst[i] = 7 }`, `dst[i] = math.NaN()`, `math.Inf(1)` | fill (broadcast non-zero literal, `math.NaN`, `math.Inf`) |
| `for i := range dst { dst[i] = src[i] }` | `copy(dst, src)` (no simd needed) |
| `for i, v := range src { dst[i] = v * f }` | two-variable range scalar op |
| `for i := range dst { dst[i] = a[i]*alpha + b[i] }` | `MulAdd` (FMA) |
| `for i := range dst { dst[i] = a[i]*alpha + b[i]*beta }` | `MulAdd` + `Mul` (two-scalar axpy) |
| `for i := range dst { dst[i] = (a[i] - mean) * inv }` | shift and scale (z-score normalization) |
| `for i := range dst { dst[i] += a[i]*alpha }` | in-place `MulAdd` (DAXPY) |
| `for i := range dst { dst[i] = -src[i] }` | `Neg` (unary negation) |
| `for i := range dst { dst[i] = ^src[i] }` | `Not` (unary bitwise NOT) |
| `for i := range a { a[i] /= norm; d[i] -= a[i] }` | several assignments in one vector loop |
| `for i := range a { t := b[i] + c[i]*d[i]; a[i] = t * t }` | temporary held as a vector |
| `for i := range dst { dst[i] = a[i]*b[i] + c[i]*k + (k*m - a[i]) }` | expressions of any depth |
| `for i := range dst { dst[i] = k }` | fill from a variable or constant |
| `for i := range a { sum += a[i] * b[i] }` | integer reduction (`+ * & \| ^ min max`); float sum and product with `-fp-reassoc` |
| `for i := 0; i < len(s); i++ { ... }` | three-clause for (all body shapes above) |
| `for i := len(s) - 1; i >= 0; i-- { ... }` | reverse three-clause for (rewritten to run forward) |
| `for i := 0; i < n; i++ { ... }`, `for i := range n { ... }` | explicit int limit; slices are length-checked first |
| `for i := 0; i < 16; i++ { ... }` | constant limit; a constant trip count under 8 stays scalar (under 4 full vectors for a reduction) |
| `for i := 1; i < len(s)-1; i++ { ... }`, `for i := lo; i < hi; i++ { ... }` | any start and limit that do not change in the loop |
| `for i := range dst { if x[i] < 0 { dst[i] = 0 } else { dst[i] = x[i] } }`, `if c { dst[i] = u } else if d { dst[i] = v } else { dst[i] = w }` | compare, then select (`IfElse`): ReLU, leaky ReLU, ReLU6, hard tanh, clamp, sign, step; also when the branches assign a temporary (`t := x[i]+3; if t < 0 { t = 0 } else if t > 6 { t = 6 }`: hard sigmoid, hard swish, cubic SiLU). Every path must store: an `if` with no `else` that stores (`if x[i] < 0 { x[i] = 0 }`) would need a masked store, which simd does not have |
| `for i := range v.Values { v.Values[i] *= a }`, `dst.f[i] += src.f[i]` | a slice reached through a field (`x.f`, `x.f.g`); the root must not be assigned in the loop, and the field is copied into a local once |
| `for i := range dst { dst[i] = a[i+1] - a[i] }`, `work[j] += a[row*lda+j]` | read at an offset from the index (stencil, row of a 2-D slice); a slice the loop also writes is read only at a constant positive offset (`a[i] = a[i+1] + b[i]`) |

Supported element types: `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`,
`uint32`, `uint64`, `float32`, `float64`.
Slices of named types (`type Values []float64`) work; named element types (`[]Celsius`) do not.

Supported binary operators: `+`, `-`, `*`, `/`, `&`, `|`, `^`, `&^` (and their `op=` forms). `/` requires `float32` or `float64` (no integer division in simd).
Supported unary operators: `-` (negation, all except unsigned integers), `^` (bitwise NOT, all integer types).
Also `math.Abs` and `math.Sqrt` (a `float32` loop writes `float32(math.Sqrt(float64(x)))`), `min` and `max` of integers, and `<<` and `>>` by a constant or an unsigned variable.
`MulAdd`/FMA patterns require `float32` or `float64`.
Note: `*` is not supported for `int64` and `uint64` (no SIMD multiply for 64-bit integers).
Zero fills (`dst[i] = 0`) are left alone: the compiler already turns them into `memclr`,
which is faster than a vector loop.

**Copy loops** become `copy(dst, src)`. The compiler does this for zero fills but
not for copies, and `copy` is 4-10x faster from 64 elements up. Overlapping
operands, and a source shorter than the destination, keep the original loop.

**Overlapping slices.** `dst[i] = a[i] + b[i]` is safe to vectorize when `dst`
and `a` are the exact same slice, but not when they partially overlap (e.g.
`dst = s[1:]`, `a = s[:len(s)-1]`): the scalar loop then carries values
forward one element at a time, while a vector loop reads a whole chunk before
writing any of it. This also applies to the reverse-loop pattern above —
`for i := len(s)-1; i >= 0; i--` is often written specifically because the
slices overlap, and rewriting it to run forward would change the result in
exactly that case. loopvec guards against this: every rewritten loop with
more than one distinct slice operand is wrapped in a runtime check
(`_loopvecOverlap`, comparing address ranges) that falls back to
the original scalar loop whenever the operands' memory overlaps, regardless
of loop direction. It does not tell an exact alias from an offset one, so
`Add(x, x, y)` also takes the scalar loop. For a loop over part of its slices it
compares only the elements the loop touches. A slice that is read ahead of the
index and written (`a[i] = a[i+1] + b[i]`) needs no check: the vector loop loads
the chunk before storing it, as the scalar loop reads the later element first.
Reading what an earlier iteration wrote (`a[i] = a[i-1] + b[i]`) is never
rewritten.

**FMA.** `dst[i] = a[i]*alpha + b[i]` (and the DAXPY/two-scalar-axpy
patterns) lower to a single fused multiply-add instruction, not a separate
multiply and add. The Go spec permits this, but the result can differ from
the scalar loop in the last bit of the float, so scalar and simd builds are
not guaranteed to be bitwise identical for these patterns. This isn't
currently opt-in. An explicit conversion (`float64(a[i])*alpha + b[i]`, which
the spec says forbids fusion) isn't recognized as this pattern in the first
place, so it's never fused — it just doesn't get vectorized.

</details>

## Performance

Synthetic benchmarks from [bench/](bench/) on an AMD Ryzen 9 9950X3D (AVX-512) show **~4.5x faster**
on geomean, ranging from 2.2x to 40x at 4K and 1M elements. At 64 elements the range is 0.8x to 11x:
`MinUint16s` and the float32 sum and dot product are slower than the scalar loop. Both builds run on
one core with go1.27.4 and `GODEBUG=asyncpreemptoff=1` ([golang/go#81847](BUGS.md)).

<details>
<summary>bench.txt</summary>

```
goos: linux
goarch: amd64
pkg: github.com/mauri870/loopvec/bench
cpu: AMD Ryzen 9 9950X3D 16-Core Processor          
                             │ bench_scalar.txt │            bench_simd.txt            │
                             │      sec/op      │    sec/op     vs base                │
AddFloat32s/64                    16.360n ±  6%   7.188n ±  7%  -56.07% (p=0.000 n=10)
AddFloat32s/4096                   945.6n ±  9%   213.1n ±  6%  -77.47% (p=0.000 n=10)
AddFloat32s/1048576               252.17µ ±  5%   98.17µ ±  7%  -61.07% (p=0.000 n=10)
MulFloat32s/64                    15.825n ± 15%   8.088n ±  5%  -48.89% (p=0.000 n=10)
MulFloat32s/4096                   938.4n ± 14%   223.5n ±  2%  -76.18% (p=0.000 n=10)
MulFloat32s/1048576                255.1µ ±  9%   100.7µ ± 10%  -60.51% (p=0.000 n=10)
ScalFloat32s/64                   10.690n ±  6%   4.194n ±  7%  -60.77% (p=0.000 n=10)
ScalFloat32s/4096                  791.6n ±  7%   155.6n ±  8%  -80.34% (p=0.000 n=10)
ScalFloat32s/1048576              209.38µ ±  9%   40.53µ ±  6%  -80.64% (p=0.000 n=10)
MixFloat32s/64                    24.985n ±  7%   7.734n ±  8%  -69.05% (p=0.000 n=10)
MixFloat32s/4096                  1585.0n ±  7%   208.5n ±  6%  -86.85% (p=0.000 n=10)
MixFloat32s/1048576               422.20µ ±  6%   99.21µ ±  9%  -76.50% (p=0.000 n=10)
AxpyFloat32s/64                   15.075n ±  6%   8.197n ±  5%  -45.63% (p=0.000 n=10)
AxpyFloat32s/4096                  920.1n ±  4%   216.5n ±  5%  -76.47% (p=0.000 n=10)
AxpyFloat32s/1048576              250.52µ ±  7%   97.76µ ±  9%  -60.98% (p=0.000 n=10)
NegFloat32s/64                    14.965n ±  8%   5.755n ±  8%  -61.54% (p=0.000 n=10)
NegFloat32s/4096                   810.9n ±  7%   171.8n ±  6%  -78.82% (p=0.000 n=10)
NegFloat32s/1048576               222.80µ ±  9%   65.94µ ±  9%  -70.40% (p=0.000 n=10)
DivFloat32s/64                    30.520n ±  7%   7.842n ±  6%  -74.31% (p=0.000 n=10)
DivFloat32s/4096                  1939.5n ±  7%   222.7n ±  8%  -88.52% (p=0.000 n=10)
DivFloat32s/1048576               515.84µ ±  8%   99.30µ ±  9%  -80.75% (p=0.000 n=10)
DaxpyFloat32s/64                  13.755n ±  8%   5.620n ±  6%  -59.15% (p=0.000 n=10)
DaxpyFloat32s/4096                 810.3n ±  7%   188.4n ±  6%  -76.75% (p=0.000 n=10)
DaxpyFloat32s/1048576             217.75µ ±  6%   71.11µ ± 10%  -67.34% (p=0.000 n=10)
FillFloat32s/64                   12.755n ±  6%   3.389n ±  6%  -73.43% (p=0.000 n=10)
FillFloat32s/4096                  803.9n ±  8%   114.7n ± 10%  -85.74% (p=0.000 n=10)
FillFloat32s/1048576              207.58µ ±  6%   34.09µ ± 10%  -83.58% (p=0.000 n=10)
FillUint8s/64                     13.355n ±  5%   2.407n ±  6%  -81.98% (p=0.000 n=10)
FillUint8s/4096                   810.85n ±  8%   29.01n ±  9%  -96.42% (p=0.000 n=10)
FillUint8s/1048576               204.419µ ±  6%   6.617µ ±  8%  -96.76% (p=0.000 n=10)
ReverseIncFloat32s/64             13.995n ±  4%   5.683n ±  7%  -59.40% (p=0.000 n=10)
ReverseIncFloat32s/4096            837.5n ± 10%   161.2n ±  9%  -80.75% (p=0.000 n=10)
ReverseIncFloat32s/1048576        228.89µ ±  7%   65.15µ ±  9%  -71.54% (p=0.000 n=10)
CopyFloat32s/64                   13.935n ±  3%   3.927n ±  6%  -71.82% (p=0.000 n=10)
CopyFloat32s/4096                 813.45n ±  6%   77.47n ±  7%  -90.48% (p=0.000 n=10)
CopyFloat32s/1048576              209.55µ ±  8%   66.29µ ±  9%  -68.36% (p=0.000 n=10)
AndNotUint64s/64                   25.29n ±  7%   11.27n ±  9%  -55.46% (p=0.000 n=10)
AndNotUint64s/4096                1634.0n ±  7%   431.1n ±  2%  -73.61% (p=0.000 n=10)
AndNotUint64s/1048576              453.8µ ±  9%   202.8µ ±  9%  -55.31% (p=0.000 n=10)
NormalizeFloat32s/64              31.385n ±  7%   8.781n ±  5%  -72.02% (p=0.000 n=10)
NormalizeFloat32s/4096            1972.0n ±  7%   320.2n ±  2%  -83.76% (p=0.000 n=10)
NormalizeFloat32s/1048576         534.30µ ±  9%   88.19µ ±  6%  -83.49% (p=0.000 n=10)
ChainInt32s/64                     31.78n ±  7%   13.86n ±  7%  -56.40% (p=0.000 n=10)
ChainInt32s/4096                  2324.5n ± 14%   333.6n ±  6%  -85.65% (p=0.000 n=10)
ChainInt32s/1048576                670.9µ ±  9%   154.5µ ±  8%  -76.97% (p=0.000 n=10)
WideInt32s/64                      32.55n ±  7%   10.96n ±  6%  -66.32% (p=0.000 n=10)
WideInt32s/4096                   2186.5n ± 34%   366.1n ±  8%  -83.26% (p=0.000 n=10)
WideInt32s/1048576                 763.9µ ±  7%   134.7µ ±  8%  -82.36% (p=0.000 n=10)
SumInt32s/64                      10.790n ±  8%   8.287n ±  8%  -23.19% (p=0.000 n=10)
SumInt32s/4096                     777.4n ±  6%   209.0n ±  6%  -73.12% (p=0.000 n=10)
SumInt32s/1048576                 200.21µ ±  7%   51.07µ ±  9%  -74.49% (p=0.000 n=10)
DotInt32s/64                      15.180n ±  5%   8.825n ±  6%  -41.87% (p=0.000 n=10)
DotInt32s/4096                    1010.5n ±  7%   291.3n ± 14%  -71.17% (p=0.000 n=10)
DotInt32s/1048576                 255.97µ ± 30%   74.98µ ±  6%  -70.71% (p=0.000 n=10)
SumFloat32s/64                     11.62n ±  7%   13.85n ±  7%  +19.10% (p=0.000 n=10)
SumFloat32s/4096                  1511.5n ±  6%   118.8n ±  9%  -92.14% (p=0.000 n=10)
SumFloat32s/1048576               399.81µ ±  7%   29.34µ ±  8%  -92.66% (p=0.000 n=10)
DotFloat32s/64                     12.87n ±  6%   15.22n ±  8%  +18.34% (p=0.000 n=10)
DotFloat32s/4096                  1532.5n ±  7%   197.2n ±  9%  -87.14% (p=0.000 n=10)
DotFloat32s/1048576               402.00µ ±  7%   52.10µ ± 19%  -87.04% (p=0.000 n=10)
DotFloat64s/64                     17.19n ±  7%   13.88n ±  7%  -19.26% (p=0.000 n=10)
DotFloat64s/4096                  1537.0n ±  7%   381.2n ±  6%  -75.20% (p=0.000 n=10)
DotFloat64s/1048576                414.1µ ±  7%   104.1µ ± 23%  -74.85% (p=0.000 n=10)
AbsFloat32s/64                    24.705n ±  6%   5.881n ±  5%  -76.20% (p=0.000 n=10)
AbsFloat32s/4096                  1570.5n ±  6%   189.8n ±  4%  -87.92% (p=0.000 n=10)
AbsFloat32s/1048576               411.09µ ±  8%   66.60µ ± 10%  -83.80% (p=0.000 n=10)
SqrtFloat32s/64                   55.225n ±  6%   5.053n ±  6%  -90.85% (p=0.000 n=10)
SqrtFloat32s/4096                 3483.5n ±  6%   232.4n ±  6%  -93.33% (p=0.000 n=10)
SqrtFloat32s/1048576              931.49µ ±  5%   68.33µ ± 11%  -92.66% (p=0.000 n=10)
ClampInt32s/64                    30.775n ±  7%   5.159n ±  7%  -83.24% (p=0.000 n=10)
ClampInt32s/4096                  1959.0n ±  6%   164.4n ±  9%  -91.61% (p=0.000 n=10)
ClampInt32s/1048576               516.04µ ±  8%   65.66µ ±  9%  -87.28% (p=0.000 n=10)
ShrInt32s/64                      13.835n ±  8%   5.764n ±  8%  -58.34% (p=0.000 n=10)
ShrInt32s/4096                     891.8n ±  7%   167.2n ±  3%  -81.24% (p=0.000 n=10)
ShrInt32s/1048576                 228.79µ ±  7%   66.18µ ± 10%  -71.07% (p=0.000 n=10)
ShlUint32s/64                     13.950n ±  8%   5.106n ±  6%  -63.40% (p=0.000 n=10)
ShlUint32s/4096                    889.5n ±  6%   161.9n ±  8%  -81.80% (p=0.000 n=10)
ShlUint32s/1048576                230.94µ ±  8%   65.72µ ± 10%  -71.54% (p=0.000 n=10)
DiffInt32s/64                     14.000n ±  7%   8.651n ±  4%  -38.21% (p=0.000 n=10)
DiffInt32s/4096                    911.4n ±  6%   357.8n ±  5%  -60.74% (p=0.000 n=10)
DiffInt32s/1048576                239.31µ ±  7%   92.27µ ±  8%  -61.44% (p=0.000 n=10)
SmoothInt32s/64                    24.82n ±  5%   10.15n ±  6%  -59.13% (p=0.000 n=10)
SmoothInt32s/4096                 1904.0n ±  5%   447.2n ± 13%  -76.51% (p=0.000 n=10)
SmoothInt32s/1048576               507.2µ ±  8%   117.5µ ±  9%  -76.83% (p=0.000 n=10)
ShiftInt32s/64                    16.705n ±  6%   5.584n ±  7%  -66.57% (p=0.000 n=10)
ShiftInt32s/4096                  1109.5n ±  7%   194.2n ±  7%  -82.50% (p=0.000 n=10)
ShiftInt32s/1048576               283.55µ ±  8%   66.38µ ± 10%  -76.59% (p=0.000 n=10)
AccumRowInt32s/64                 16.890n ±  8%   7.067n ±  5%  -58.16% (p=0.000 n=10)
AccumRowInt32s/4096               1086.0n ±  7%   269.0n ±  3%  -75.23% (p=0.000 n=10)
AccumRowInt32s/1048576            285.39µ ±  8%   73.56µ ± 11%  -74.22% (p=0.000 n=10)
MinUint16s/64                      26.61n ±  7%   32.74n ±  7%  +23.04% (p=0.000 n=10)
MinUint16s/4096                  2305.00n ±  7%   71.98n ±  5%  -96.88% (p=0.000 n=10)
MinUint16s/1048576                595.83µ ±  7%   14.93µ ±  8%  -97.50% (p=0.000 n=10)
ProductFloat32s/64                15.330n ±  7%   7.438n ±  7%  -51.48% (p=0.000 n=10)
ProductFloat32s/4096              2274.5n ±  7%   116.9n ±  7%  -94.86% (p=0.000 n=10)
ProductFloat32s/1048576           595.70µ ±  7%   34.20µ ±  6%  -94.26% (p=0.000 n=10)
ShiftAddInt32s/64                 13.755n ±  6%   7.872n ±  7%  -42.77% (p=0.000 n=10)
ShiftAddInt32s/4096                904.8n ±  8%   283.5n ±  6%  -68.67% (p=0.000 n=10)
ShiftAddInt32s/1048576            234.78µ ±  6%   79.36µ ± 10%  -66.20% (p=0.000 n=10)
ReadAfterStoreInt32s/64            36.57n ±  4%   21.21n ±  6%  -42.02% (p=0.000 n=10)
ReadAfterStoreInt32s/4096         2601.5n ±  7%   496.7n ±  8%  -80.91% (p=0.000 n=10)
ReadAfterStoreInt32s/1048576       758.2µ ±  9%   145.1µ ± 11%  -80.87% (p=0.000 n=10)
ReLUFloat32s/64                   20.135n ± 12%   5.436n ±  7%  -73.00% (p=0.000 n=10)
ReLUFloat32s/4096                 1231.5n ±  6%   159.0n ±  3%  -87.09% (p=0.000 n=10)
ReLUFloat32s/1048576              338.18µ ±  3%   67.88µ ± 10%  -79.93% (p=0.000 n=10)
LeakyReLUFloat32s/64              23.600n ±  4%   5.529n ±  5%  -76.57% (p=0.000 n=10)
LeakyReLUFloat32s/4096            1510.0n ±  4%   164.2n ±  8%  -89.12% (p=0.000 n=10)
LeakyReLUFloat32s/1048576         397.86µ ±  4%   68.59µ ±  9%  -82.76% (p=0.000 n=10)
ReLU6Float32s/64                  31.585n ±  8%   5.192n ±  4%  -83.56% (p=0.000 n=10)
ReLU6Float32s/4096                1960.5n ±  5%   173.2n ±  3%  -91.17% (p=0.000 n=10)
ReLU6Float32s/1048576             521.98µ ±  6%   68.25µ ±  8%  -86.92% (p=0.000 n=10)
SignFloat32s/64                   29.455n ±  7%   5.848n ±  4%  -80.15% (p=0.000 n=10)
SignFloat32s/4096                 1921.0n ± 13%   179.5n ±  5%  -90.66% (p=0.000 n=10)
SignFloat32s/1048576              425.22µ ± 21%   69.91µ ± 10%  -83.56% (p=0.000 n=10)
FillNaNFloat64s/64                11.465n ±  7%   4.158n ±  4%  -63.74% (p=0.000 n=10)
FillNaNFloat64s/4096               786.3n ±  7%   171.1n ±  5%  -78.24% (p=0.000 n=10)
FillNaNFloat64s/1048576           203.43µ ±  8%   70.46µ ±  8%  -65.36% (p=0.000 n=10)
ScaleFieldFloat32s/64             12.475n ±  7%   3.914n ±  4%  -68.62% (p=0.000 n=10)
ScaleFieldFloat32s/4096            786.8n ±  6%   174.0n ±  5%  -77.89% (p=0.000 n=10)
ScaleFieldFloat32s/1048576        200.46µ ±  8%   43.64µ ±  3%  -78.23% (p=0.000 n=10)
AddFieldFloat32s/64               24.915n ±  6%   7.226n ±  9%  -71.00% (p=0.000 n=10)
AddFieldFloat32s/4096             1608.5n ±  7%   355.4n ±  6%  -77.90% (p=0.000 n=10)
AddFieldFloat32s/1048576          423.35µ ±  7%   91.78µ ±  7%  -78.32% (p=0.000 n=10)
HardSwishFloat32s/64              33.210n ±  7%   7.262n ±  5%  -78.13% (p=0.000 n=10)
HardSwishFloat32s/4096            2147.5n ±  5%   265.7n ±  3%  -87.63% (p=0.000 n=10)
HardSwishFloat32s/1048576         557.83µ ±  7%   73.94µ ± 11%  -86.75% (p=0.000 n=10)
HardSigmoidFloat32s/64            34.925n ±  7%   6.695n ±  7%  -80.83% (p=0.000 n=10)
HardSigmoidFloat32s/4096          2186.0n ±  5%   263.2n ±  6%  -87.96% (p=0.000 n=10)
HardSigmoidFloat32s/1048576       552.68µ ±  4%   72.80µ ±  7%  -86.83% (p=0.000 n=10)
geomean                            2.084µ         461.3n        -77.86%

                             │ bench_scalar.txt │              bench_simd.txt               │
                             │       B/s        │       B/s        vs base                  │
AddFloat32s/64                    43.72Gi ±  6%     99.52Gi ±  7%   +127.61% (p=0.000 n=10)
AddFloat32s/4096                  48.41Gi ±  8%    214.88Gi ±  7%   +343.86% (p=0.000 n=10)
AddFloat32s/1048576               46.47Gi ±  5%    119.39Gi ±  8%   +156.90% (p=0.000 n=10)
MulFloat32s/64                    45.20Gi ± 17%     88.43Gi ±  6%    +95.63% (p=0.000 n=10)
MulFloat32s/4096                  48.79Gi ± 12%    204.82Gi ±  3%   +319.83% (p=0.000 n=10)
MulFloat32s/1048576               45.94Gi ±  9%    116.34Gi ± 11%   +153.25% (p=0.000 n=10)
ScalFloat32s/64                   44.61Gi ±  7%    113.71Gi ±  7%   +154.91% (p=0.000 n=10)
ScalFloat32s/4096                 38.55Gi ±  8%    196.14Gi ±  9%   +408.78% (p=0.000 n=10)
ScalFloat32s/1048576              37.32Gi ± 10%    192.77Gi ±  7%   +416.52% (p=0.000 n=10)
MixFloat32s/64                    28.62Gi ±  7%     92.49Gi ±  9%   +223.11% (p=0.000 n=10)
MixFloat32s/4096                  28.88Gi ±  7%    219.62Gi ±  7%   +660.44% (p=0.000 n=10)
MixFloat32s/1048576               27.76Gi ±  7%    118.12Gi ± 10%   +325.55% (p=0.000 n=10)
AxpyFloat32s/64                   47.46Gi ±  6%     87.26Gi ±  6%    +83.86% (p=0.000 n=10)
AxpyFloat32s/4096                 49.75Gi ±  4%    211.46Gi ±  5%   +325.00% (p=0.000 n=10)
AxpyFloat32s/1048576              46.78Gi ±  7%    119.87Gi ± 10%   +156.24% (p=0.000 n=10)
NegFloat32s/64                    31.87Gi ±  9%     82.86Gi ±  9%   +159.98% (p=0.000 n=10)
NegFloat32s/4096                  37.64Gi ±  8%    177.66Gi ±  7%   +372.02% (p=0.000 n=10)
NegFloat32s/1048576               35.07Gi ± 10%    118.48Gi ± 10%   +237.87% (p=0.000 n=10)
DivFloat32s/64                    23.44Gi ±  7%     91.21Gi ±  6%   +289.20% (p=0.000 n=10)
DivFloat32s/4096                  23.60Gi ±  7%    205.54Gi ±  7%   +770.84% (p=0.000 n=10)
DivFloat32s/1048576               22.72Gi ±  9%    118.01Gi ± 10%   +419.46% (p=0.000 n=10)
DaxpyFloat32s/64                  52.01Gi ±  9%    127.30Gi ±  6%   +144.76% (p=0.000 n=10)
DaxpyFloat32s/4096                56.49Gi ±  8%    243.04Gi ±  6%   +330.22% (p=0.000 n=10)
DaxpyFloat32s/1048576             53.82Gi ±  6%    164.80Gi ± 11%   +206.20% (p=0.000 n=10)
FillFloat32s/64                   18.69Gi ±  6%     70.34Gi ±  7%   +276.30% (p=0.000 n=10)
FillFloat32s/4096                 18.98Gi ±  9%    133.13Gi ±  9%   +601.43% (p=0.000 n=10)
FillFloat32s/1048576              18.82Gi ±  6%    114.59Gi ± 12%   +508.92% (p=0.000 n=10)
FillUint8s/64                     4.462Gi ±  6%    24.761Gi ±  6%   +454.89% (p=0.000 n=10)
FillUint8s/4096                   4.705Gi ±  9%   131.498Gi ±  8%  +2695.08% (p=0.000 n=10)
FillUint8s/1048576                4.777Gi ±  7%   147.591Gi ±  8%  +2989.42% (p=0.000 n=10)
ReverseIncFloat32s/64             34.07Gi ±  4%     83.93Gi ±  8%   +146.32% (p=0.000 n=10)
ReverseIncFloat32s/4096           36.44Gi ±  9%    189.26Gi ± 10%   +419.33% (p=0.000 n=10)
ReverseIncFloat32s/1048576        34.13Gi ±  7%    119.91Gi ± 10%   +251.32% (p=0.000 n=10)
CopyFloat32s/64                   34.23Gi ±  3%    121.44Gi ±  7%   +254.83% (p=0.000 n=10)
CopyFloat32s/4096                 37.52Gi ±  6%    393.96Gi ±  8%   +949.99% (p=0.000 n=10)
CopyFloat32s/1048576              37.29Gi ±  7%    117.85Gi ± 10%   +216.07% (p=0.000 n=10)
AndNotUint64s/64                  56.57Gi ±  8%    126.94Gi ± 10%   +124.39% (p=0.000 n=10)
AndNotUint64s/4096                56.04Gi ±  7%    212.35Gi ±  2%   +278.94% (p=0.000 n=10)
AndNotUint64s/1048576             51.64Gi ± 10%    115.56Gi ±  9%   +123.78% (p=0.000 n=10)
NormalizeFloat32s/64              30.39Gi ±  8%    108.61Gi ±  5%   +257.40% (p=0.000 n=10)
NormalizeFloat32s/4096            30.95Gi ±  8%    190.63Gi ±  2%   +515.88% (p=0.000 n=10)
NormalizeFloat32s/1048576         29.24Gi ± 10%    177.20Gi ±  7%   +505.95% (p=0.000 n=10)
ChainInt32s/64                    45.02Gi ±  7%    103.23Gi ±  7%   +129.29% (p=0.000 n=10)
ChainInt32s/4096                  39.43Gi ± 16%    274.49Gi ±  6%   +596.16% (p=0.000 n=10)
ChainInt32s/1048576               34.93Gi ± 10%    151.66Gi ±  9%   +334.14% (p=0.000 n=10)
WideInt32s/64                     29.30Gi ±  7%     86.94Gi ±  6%   +196.76% (p=0.000 n=10)
WideInt32s/4096                   27.97Gi ± 25%    166.74Gi ±  8%   +496.12% (p=0.000 n=10)
WideInt32s/1048576                20.45Gi ±  8%    115.98Gi ±  9%   +467.05% (p=0.000 n=10)
SumInt32s/64                      22.11Gi ±  8%     28.77Gi ±  8%    +30.15% (p=0.000 n=10)
SumInt32s/4096                    19.63Gi ±  7%     73.01Gi ±  6%   +271.98% (p=0.000 n=10)
SumInt32s/1048576                 19.51Gi ±  7%     76.49Gi ± 10%   +292.02% (p=0.000 n=10)
DotInt32s/64                      31.41Gi ±  5%     54.04Gi ±  7%    +72.06% (p=0.000 n=10)
DotInt32s/4096                    30.20Gi ±  8%    104.78Gi ± 17%   +246.92% (p=0.000 n=10)
DotInt32s/1048576                 30.52Gi ± 23%    104.20Gi ±  6%   +241.40% (p=0.000 n=10)
SumFloat32s/64                    20.51Gi ±  8%     17.22Gi ±  7%    -16.06% (p=0.000 n=10)
SumFloat32s/4096                  10.09Gi ±  7%    128.41Gi ± 10%  +1172.07% (p=0.000 n=10)
SumFloat32s/1048576               9.770Gi ±  8%   133.117Gi ±  8%  +1262.46% (p=0.000 n=10)
DotFloat32s/64                    37.05Gi ±  7%     31.32Gi ±  8%    -15.48% (p=0.000 n=10)
DotFloat32s/4096                  19.91Gi ±  8%    154.79Gi ±  9%   +677.46% (p=0.000 n=10)
DotFloat32s/1048576               19.43Gi ±  8%    150.05Gi ± 16%   +672.09% (p=0.000 n=10)
DotFloat64s/64                    55.49Gi ±  8%     68.74Gi ±  8%    +23.89% (p=0.000 n=10)
DotFloat64s/4096                  39.71Gi ±  7%    160.11Gi ±  7%   +303.23% (p=0.000 n=10)
DotFloat64s/1048576               37.73Gi ±  8%    150.03Gi ± 18%   +297.64% (p=0.000 n=10)
AbsFloat32s/64                    19.30Gi ±  7%     81.09Gi ±  6%   +320.10% (p=0.000 n=10)
AbsFloat32s/4096                  19.43Gi ±  7%    160.81Gi ±  5%   +727.49% (p=0.000 n=10)
AbsFloat32s/1048576               19.00Gi ±  8%    117.30Gi ± 11%   +517.24% (p=0.000 n=10)
SqrtFloat32s/64                   8.635Gi ±  6%    94.376Gi ±  6%   +992.98% (p=0.000 n=10)
SqrtFloat32s/4096                 8.761Gi ±  7%   131.351Gi ±  6%  +1399.24% (p=0.000 n=10)
SqrtFloat32s/1048576              8.387Gi ±  6%   114.337Gi ± 12%  +1263.21% (p=0.000 n=10)
ClampInt32s/64                    15.49Gi ±  7%     92.42Gi ±  8%   +496.50% (p=0.000 n=10)
ClampInt32s/4096                  15.58Gi ±  7%    185.68Gi ± 10%  +1091.91% (p=0.000 n=10)
ClampInt32s/1048576               15.14Gi ±  9%    118.99Gi ± 10%   +685.94% (p=0.000 n=10)
ShrInt32s/64                      34.47Gi ±  8%     82.74Gi ±  9%   +140.00% (p=0.000 n=10)
ShrInt32s/4096                    34.22Gi ±  8%    182.50Gi ±  3%   +433.25% (p=0.000 n=10)
ShrInt32s/1048576                 34.15Gi ±  8%    118.05Gi ± 12%   +245.70% (p=0.000 n=10)
ShlUint32s/64                     34.18Gi ±  9%     93.40Gi ±  6%   +173.28% (p=0.000 n=10)
ShlUint32s/4096                   34.31Gi ±  6%    188.52Gi ±  8%   +449.42% (p=0.000 n=10)
ShlUint32s/1048576                33.83Gi ±  9%    118.88Gi ± 11%   +251.40% (p=0.000 n=10)
DiffInt32s/64                     34.07Gi ±  8%     55.12Gi ±  5%    +61.79% (p=0.000 n=10)
DiffInt32s/4096                   33.49Gi ±  7%     85.28Gi ±  6%   +154.68% (p=0.000 n=10)
DiffInt32s/1048576                32.65Gi ±  8%     84.67Gi ±  9%   +159.35% (p=0.000 n=10)
SmoothInt32s/64                   19.21Gi ±  5%     46.98Gi ±  7%   +144.60% (p=0.000 n=10)
SmoothInt32s/4096                 16.03Gi ±  4%     68.24Gi ± 12%   +325.77% (p=0.000 n=10)
SmoothInt32s/1048576              15.40Gi ±  7%     66.49Gi ± 10%   +331.62% (p=0.000 n=10)
ShiftInt32s/64                    28.55Gi ±  7%     85.40Gi ±  7%   +199.11% (p=0.000 n=10)
ShiftInt32s/4096                  27.51Gi ±  8%    157.21Gi ±  8%   +471.41% (p=0.000 n=10)
ShiftInt32s/1048576               27.55Gi ±  9%    117.70Gi ± 11%   +327.19% (p=0.000 n=10)
AccumRowInt32s/64                 42.35Gi ±  8%    101.22Gi ±  5%   +139.02% (p=0.000 n=10)
AccumRowInt32s/4096               42.15Gi ±  7%    170.19Gi ±  3%   +303.78% (p=0.000 n=10)
AccumRowInt32s/1048576            41.06Gi ±  8%    159.31Gi ± 12%   +287.97% (p=0.000 n=10)
MinUint16s/64                     4.481Gi ±  8%     3.641Gi ±  7%    -18.73% (p=0.000 n=10)
MinUint16s/4096                   3.310Gi ±  7%   105.986Gi ±  4%  +3101.59% (p=0.000 n=10)
MinUint16s/1048576                3.278Gi ±  8%   130.917Gi ±  9%  +3893.82% (p=0.000 n=10)
ProductFloat32s/64                15.55Gi ±  7%     32.06Gi ±  7%   +106.10% (p=0.000 n=10)
ProductFloat32s/4096              6.709Gi ±  7%   130.546Gi ±  7%  +1845.74% (p=0.000 n=10)
ProductFloat32s/1048576           6.557Gi ±  7%   114.213Gi ±  6%  +1641.74% (p=0.000 n=10)
ShiftAddInt32s/64                 52.00Gi ±  7%     90.86Gi ±  7%    +74.74% (p=0.000 n=10)
ShiftAddInt32s/4096               50.60Gi ±  9%    161.46Gi ±  7%   +219.11% (p=0.000 n=10)
ShiftAddInt32s/1048576            49.91Gi ±  7%    147.67Gi ± 11%   +195.84% (p=0.000 n=10)
ReadAfterStoreInt32s/64           19.56Gi ±  4%     33.74Gi ±  6%    +72.50% (p=0.000 n=10)
ReadAfterStoreInt32s/4096         17.60Gi ±  7%     92.15Gi ±  8%   +423.63% (p=0.000 n=10)
ReadAfterStoreInt32s/1048576      15.46Gi ± 10%     80.79Gi ± 13%   +422.41% (p=0.000 n=10)
ReLUFloat32s/64                   23.68Gi ± 13%     87.71Gi ±  7%   +270.35% (p=0.000 n=10)
ReLUFloat32s/4096                 24.79Gi ±  6%    192.00Gi ±  3%   +674.62% (p=0.000 n=10)
ReLUFloat32s/1048576              23.10Gi ±  3%    115.09Gi ± 11%   +398.19% (p=0.000 n=10)
LeakyReLUFloat32s/64              20.20Gi ±  4%     86.24Gi ±  5%   +326.85% (p=0.000 n=10)
LeakyReLUFloat32s/4096            20.21Gi ±  4%    185.78Gi ±  9%   +819.09% (p=0.000 n=10)
LeakyReLUFloat32s/1048576         19.64Gi ±  3%    113.91Gi ± 10%   +480.12% (p=0.000 n=10)
ReLU6Float32s/64                  15.10Gi ±  9%     91.84Gi ±  4%   +508.34% (p=0.000 n=10)
ReLU6Float32s/4096                15.57Gi ±  5%    176.19Gi ±  4%  +1031.78% (p=0.000 n=10)
ReLU6Float32s/1048576             14.97Gi ±  7%    114.47Gi ±  8%   +664.80% (p=0.000 n=10)
SignFloat32s/64                   16.19Gi ±  8%     81.55Gi ±  4%   +403.74% (p=0.000 n=10)
SignFloat32s/4096                 15.89Gi ± 16%    169.99Gi ±  5%   +970.06% (p=0.000 n=10)
SignFloat32s/1048576              18.43Gi ± 18%    111.75Gi ± 12%   +506.28% (p=0.000 n=10)
FillNaNFloat64s/64                41.60Gi ±  7%    114.69Gi ±  4%   +175.70% (p=0.000 n=10)
FillNaNFloat64s/4096              38.82Gi ±  8%    178.34Gi ±  5%   +359.46% (p=0.000 n=10)
FillNaNFloat64s/1048576           38.40Gi ±  9%    110.89Gi ±  9%   +188.75% (p=0.000 n=10)
ScaleFieldFloat32s/64             38.23Gi ±  7%    121.81Gi ±  4%   +218.66% (p=0.000 n=10)
ScaleFieldFloat32s/4096           38.79Gi ±  7%    175.45Gi ±  5%   +352.29% (p=0.000 n=10)
ScaleFieldFloat32s/1048576        38.97Gi ±  9%    179.01Gi ±  3%   +359.32% (p=0.000 n=10)
AddFieldFloat32s/64               28.71Gi ±  7%     98.99Gi ±  9%   +244.83% (p=0.000 n=10)
AddFieldFloat32s/4096             28.46Gi ±  7%    128.80Gi ±  7%   +352.63% (p=0.000 n=10)
AddFieldFloat32s/1048576          27.68Gi ±  7%    127.69Gi ±  7%   +361.28% (p=0.000 n=10)
HardSwishFloat32s/64              14.36Gi ±  7%     65.66Gi ±  5%   +357.35% (p=0.000 n=10)
HardSwishFloat32s/4096            14.21Gi ±  6%    114.89Gi ±  3%   +708.47% (p=0.000 n=10)
HardSwishFloat32s/1048576         14.01Gi ±  8%    105.66Gi ± 13%   +654.43% (p=0.000 n=10)
HardSigmoidFloat32s/64            13.65Gi ±  8%     71.22Gi ±  8%   +421.66% (p=0.000 n=10)
HardSigmoidFloat32s/4096          13.96Gi ±  6%    115.93Gi ±  7%   +730.49% (p=0.000 n=10)
HardSigmoidFloat32s/1048576       14.14Gi ±  4%    107.31Gi ±  8%   +659.12% (p=0.000 n=10)
geomean                           24.41Gi           110.3Gi         +351.73%
```
</details>

Filling a byte slice with a non-zero value (`FillUint8s`, 1M elements) is about 30x
faster.

Activation functions written as plain `if`/`else` loops (ReLU, leaky ReLU, ReLU6, sign;
`float32`, 4K to 1M elements) run 5 to 11x faster.

Running `loopvec -methods` on [gorgonia/tensor](https://github.com/gorgonia/tensor)
detects 414 vectorizable loops. The result is **~2.4x faster**
on an AMD Ryzen 9 9950X3D (AVX-512), geomean over all rows. The rewritten kernels are
2.5 to 14x faster at 4K and 1M elements and 0.9 to 6.2x at 64.

<details>
<summary>bench.txt</summary>

```
                    │    scalar    │                 simd                 │
                    │    sec/op    │    sec/op     vs base                │
AddVSF32/64           12.865n ± 1%   4.372n ± 22%  -66.02% (p=0.000 n=10)
AddVSF32/4096          744.0n ± 1%   146.0n ±  1%  -80.38% (p=0.000 n=10)
AddVSF32/1048576      198.07µ ± 1%   36.63µ ±  2%  -81.51% (p=0.000 n=10)
MulVSF32/64            7.882n ± 2%   4.647n ±  5%  -41.04% (p=0.000 n=10)
MulVSF32/4096          727.0n ± 1%   148.8n ±  1%  -79.53% (p=0.000 n=10)
MulVSF32/1048576      184.43µ ± 1%   36.73µ ±  1%  -80.08% (p=0.000 n=10)
AddVSF64/64           13.280n ± 2%   6.908n ±  1%  -47.98% (p=0.000 n=10)
AddVSF64/4096          757.8n ± 1%   285.8n ±  3%  -62.28% (p=0.000 n=10)
AddVSF64/1048576      205.96µ ± 2%   73.23µ ±  1%  -64.45% (p=0.000 n=10)
MulVSF64/64            7.842n ± 2%   7.217n ±  1%   -7.96% (p=0.000 n=10)
MulVSF64/4096          726.4n ± 1%   285.6n ±  2%  -60.69% (p=0.000 n=10)
MulVSF64/1048576      184.69µ ± 1%   73.33µ ±  2%  -60.29% (p=0.000 n=10)
AddSVF32/64           12.830n ± 0%   4.640n ±  1%  -63.83% (p=0.000 n=10)
AddSVF32/4096          742.8n ± 1%   147.5n ±  2%  -80.14% (p=0.000 n=10)
AddSVF32/1048576      198.95µ ± 1%   36.73µ ±  1%  -81.54% (p=0.000 n=10)
MinVSF32/64            12.91n ± 2%   12.99n ±  2%        ~ (p=0.753 n=10)
MinVSF32/4096          784.9n ± 2%   780.0n ±  1%        ~ (p=0.853 n=10)
MinVSF32/1048576       202.0µ ± 1%   201.3µ ±  1%        ~ (p=0.436 n=10)
VecAddI32/64          12.450n ± 1%   6.770n ±  2%  -45.62% (p=0.000 n=10)
VecAddI32/4096         751.4n ± 2%   200.9n ±  2%  -73.27% (p=0.000 n=10)
VecAddI32/1048576     201.59µ ± 2%   64.96µ ±  1%  -67.77% (p=0.000 n=10)
VecMulI32/64          14.935n ± 2%   7.300n ±  3%  -51.12% (p=0.000 n=10)
VecMulI32/4096         950.7n ± 2%   199.0n ±  2%  -79.07% (p=0.000 n=10)
VecMulI32/1048576     248.18µ ± 3%   65.07µ ±  0%  -73.78% (p=0.000 n=10)
VecAddF32/64           13.21n ± 1%   13.26n ±  1%        ~ (p=0.060 n=10)
VecAddF32/4096         742.3n ± 4%   741.1n ±  0%        ~ (p=0.446 n=10)
VecAddF32/1048576      199.9µ ± 1%   200.5µ ±  1%        ~ (p=0.853 n=10)
VecDivF32/64           28.73n ± 1%   28.71n ±  1%        ~ (p=0.956 n=10)
VecDivF32/4096         1.853µ ± 0%   1.851µ ±  0%        ~ (p=0.127 n=10)
VecDivF32/1048576      729.1µ ± 1%   711.5µ ±  3%   -2.41% (p=0.007 n=10)
VecMaxF32/64           13.52n ± 6%   13.64n ±  3%        ~ (p=0.897 n=10)
VecMaxF32/4096         753.9n ± 0%   754.9n ±  2%        ~ (p=0.343 n=10)
VecMaxF32/1048576      202.1µ ± 2%   207.3µ ±  5%        ~ (p=0.105 n=10)
NegF32/64             12.840n ± 1%   4.362n ±  1%  -66.03% (p=0.000 n=10)
NegF32/4096            742.9n ± 1%   150.3n ±  2%  -79.77% (p=0.000 n=10)
NegF32/1048576        198.56µ ± 1%   37.21µ ±  1%  -81.26% (p=0.000 n=10)
AbsF32/64              13.80n ± 0%   13.82n ±  0%        ~ (p=0.751 n=10)
AbsF32/4096            879.6n ± 0%   880.5n ±  0%        ~ (p=0.813 n=10)
AbsF32/1048576         228.0µ ± 1%   228.1µ ±  1%        ~ (p=0.971 n=10)
SqrtF32/64             58.56n ± 1%   58.63n ±  0%        ~ (p=0.781 n=10)
SqrtF32/4096           3.553µ ± 1%   3.559µ ±  5%        ~ (p=0.739 n=10)
SqrtF32/1048576        882.2µ ± 0%   883.2µ ±  1%        ~ (p=0.353 n=10)
InvF32/64             28.250n ± 0%   4.534n ±  6%  -83.95% (p=0.000 n=10)
InvF32/4096           1802.0n ± 1%   129.5n ±  3%  -92.81% (p=0.000 n=10)
InvF32/1048576        463.01µ ± 0%   33.34µ ±  2%  -92.80% (p=0.000 n=10)
SquareF32/64          13.215n ± 1%   4.397n ±  1%  -66.72% (p=0.000 n=10)
SquareF32/4096         749.8n ± 0%   131.9n ±  2%  -82.41% (p=0.000 n=10)
SquareF32/1048576     190.79µ ± 2%   33.16µ ±  1%  -82.62% (p=0.000 n=10)
ClampF32/64            35.91n ± 0%   36.14n ±  1%   +0.64% (p=0.027 n=10)
ClampF32/4096          2.216µ ± 1%   2.223µ ±  1%        ~ (p=0.224 n=10)
ClampF32/1048576       569.0µ ± 1%   572.1µ ±  1%        ~ (p=0.123 n=10)
GtSameF32/64          30.515n ± 1%   6.191n ±  4%  -79.71% (p=0.000 n=10)
GtSameF32/4096        1490.5n ± 1%   177.3n ±  1%  -88.10% (p=0.000 n=10)
GtSameF32/1048576     422.06µ ± 4%   65.39µ ±  0%  -84.51% (p=0.000 n=10)
EqSameF32/64          21.260n ± 5%   6.152n ±  1%  -71.06% (p=0.000 n=10)
EqSameF32/4096        1141.5n ± 5%   176.1n ±  1%  -84.57% (p=0.000 n=10)
EqSameF32/1048576     302.15µ ± 3%   65.22µ ±  1%  -78.41% (p=0.000 n=10)
SumI32/64             10.275n ± 1%   7.957n ±  2%  -22.56% (p=0.000 n=10)
SumI32/4096            729.5n ± 0%   120.7n ±  3%  -83.45% (p=0.000 n=10)
SumI32/1048576        188.06µ ± 0%   31.49µ ±  1%  -83.25% (p=0.000 n=10)
SliceMaxI32/64         25.85n ± 1%   26.10n ±  0%   +0.97% (p=0.006 n=10)
SliceMaxI32/4096       2.156µ ± 1%   2.157µ ±  0%        ~ (p=0.896 n=10)
SliceMaxI32/1048576    555.3µ ± 1%   555.6µ ±  1%        ~ (p=0.971 n=10)
SumF32/64              11.28n ± 1%   13.02n ±  0%  +15.47% (p=0.000 n=10)
SumF32/4096           1414.0n ± 1%   111.5n ±  4%  -92.11% (p=0.000 n=10)
SumF32/1048576        369.57µ ± 1%   31.53µ ±  1%  -91.47% (p=0.000 n=10)
geomean                1.693µ        696.2n        -58.88%
```
</details>

Running `loopvec -methods -split` on [gonum](https://github.com/gonum/gonum)
rewrites 159 loops, or 220 with `-fp-reassoc`.

## Installation

```sh
go install github.com/mauri870/loopvec@latest
```

## Usage

### Standalone

```sh
loopvec ./...             # print rewritten source to stdout
loopvec -d ./...          # show unified diff (like gofmt -d)
loopvec -split ./...      # recommended: write file_simd.go + guard original
loopvec -w ./...          # overwrite files in place (requires version control)
loopvec -json ./...       # print one JSON line per candidate loop; see below
```

### Coverage reporting: `-json`

`-json` prints one JSON line per loop detected with context about vectorizer decisions

```sh
$ loopvec -json ./mypkg/
{"file":"/path/to/mypkg/ops.go","line":4,"func":"AddFloat32s","vectorized":true}
{"file":"/path/to/mypkg/ops.go","line":10,"func":"Stride","vectorized":false,"reason":"loop start is not 0 (or len(s)-1 when counting down)","stage":"lower"}
```

Loops with an `if` in the body or several statements are listed too. `stage` is
`lower` (the shape of the loop), `plan` (no simd method for that type), or
`analysis` (a method, skipped without `-methods`; a function named `init` or `_`, or
with a variadic parameter).

### As a `go tool` (Go 1.24+)

Add `loopvec` as a tool dependency in your module:

```sh
go get -tool github.com/mauri870/loopvec@latest
```

Then invoke it without installing globally:

```sh
go tool loopvec -d ./...
go tool loopvec -split ./mypkg/...
```

## Workflow

`-split` is the recommended mode. It writes the vectorized code to
`ops_simd.go` (with `//go:build goexperiment.simd`) and adds
`//go:build !goexperiment.simd` to the original `ops.go`. Both files stay in
your repository: the scalar version builds by default, and the simd version
builds when `GOEXPERIMENT=simd` is set.

```sh
# 1. Preview changes
go tool loopvec -d ./mypkg/...

# 2. Apply: creates ops_simd.go and guards ops.go
go tool loopvec -split ./mypkg/...

# 3. Verify correctness and benchmark
go test ./mypkg/...
GOEXPERIMENT=simd go test -bench=. ./mypkg/
```

## Whole-program mode: `-toolexec`

`loopvec-toolexec` is an experimental `go build -toolexec` wrapper that vectorizes
loops while the go command compiles a build, dependencies and standard library
included, without touching any source file. See [toolexec.md](toolexec.md).

## Requirements

- Go 1.28rc1 or later, or gotip
- `GOEXPERIMENT=simd` at build time for the rewritten code

## Known Limitations

**Stores on some paths only.** A loop like this is not vectorized:

```go
for i := range a {
	if b < a[i] {
		a[i] = b
	}
}
```

It needs a store that writes only the selected lanes, and the `simd` package has none.
Writing the other elements back unchanged is not an option: the Go memory model does not
let a compiler add writes, and the loop would fault on read-only memory it never wrote to.
Clang does not write them back either. It uses masked stores on AVX2 and AVX-512, and
stores one lane at a time on SSE2. Storing on every path makes the loop vectorizable:

```go
for i, v := range a {
	if b < v {
		a[i] = b
	} else {
		a[i] = v
	}
}
```

## Testing

The testing suite is built on top of [rsc.io/script](https://pkg.go.dev/rsc.io/script) with test scripts in `testdata/*.txt`,
the same approach used by [`go` command tests](https://github.com/golang/go/tree/f2d76b7/src/cmd/go/testdata/script).

```sh
make test
```

[tsvc/](tsvc/) is a Go port of the [TSVC_2](https://github.com/UoB-HPC/TSVC_2)
vectorizer kernel suite. It checks the scalar and SIMD builds and records which
kernels loopvec vectorizes. See [tsvc/README.md](tsvc/README.md).
