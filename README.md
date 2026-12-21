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
| `for _, v := range a { if v > m { m = v } }` | integer min or max written as an `if`, the same as `m = max(m, v)` |
| `for i, v := range s { if v == x { return i } }`, `if a[i] != b[i] { return false }` | early-exit search; see below |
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

**Search loops**, whose body is only `if`s that `return` or `break`, are not
run in vectors. A vector loop skips the chunks where no element meets a
condition, and the original statements run from the first chunk that has one. It
may therefore read up to a vector past the exit, within the slice, which the race
detector does not see but another goroutine writing there would make a race.
Slices shorter than 64 elements run the original loop. On a Ryzen 9 9950X3D, a
byte search over 1024 elements with no match goes from 199 ns to 9 ns, while one
that matches at index 5 goes from 1 ns to 3.6 ns.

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

Synthetic benchmarks from [bench/](bench/) on an AMD Ryzen 9 9950X3D (AVX-512) show **~4.8x faster**
on geomean, ranging from 2.2x to 30x at 4K and 1M elements. At 64 elements the range is 0.8x to 12x:
`MinUint16s` is slower than the scalar loop. Both builds use go1.28rc1 and run on one core.

<details>
<summary>bench.txt</summary>

```
goos: linux
goarch: amd64
pkg: github.com/mauri870/loopvec/bench
cpu: AMD Ryzen 9 9950X3D 16-Core Processor          
                             │     scalar     │                 simd                 │
                             │     sec/op     │    sec/op     vs base                │
AddFloat32s/64                  12.765n ±  1%   6.241n ±  1%  -51.10% (p=0.000 n=10)
AddFloat32s/4096                 813.1n ±  1%   197.1n ±  1%  -75.76% (p=0.000 n=10)
AddFloat32s/1048576             216.42µ ±  2%   90.22µ ±  1%  -58.31% (p=0.000 n=10)
MulFloat32s/64                  12.695n ±  5%   7.324n ±  3%  -42.31% (p=0.000 n=10)
MulFloat32s/4096                 808.2n ±  1%   215.6n ± 16%  -73.32% (p=0.000 n=10)
MulFloat32s/1048576             217.52µ ±  2%   89.02µ ±  1%  -59.08% (p=0.000 n=10)
ScalFloat32s/64                  9.937n ±  1%   3.666n ±  1%  -63.11% (p=0.000 n=10)
ScalFloat32s/4096                731.9n ±  0%   146.8n ±  2%  -79.95% (p=0.000 n=10)
ScalFloat32s/1048576            193.45µ ±  3%   37.58µ ±  2%  -80.57% (p=0.000 n=10)
MixFloat32s/64                  23.375n ±  1%   6.688n ±  2%  -71.39% (p=0.000 n=10)
MixFloat32s/4096                1470.0n ±  0%   198.4n ±  1%  -86.50% (p=0.000 n=10)
MixFloat32s/1048576             383.86µ ±  2%   89.99µ ±  2%  -76.56% (p=0.000 n=10)
AxpyFloat32s/64                 13.840n ± 21%   7.312n ±  2%  -47.17% (p=0.000 n=10)
AxpyFloat32s/4096                866.8n ± 13%   214.0n ±  4%  -75.31% (p=0.000 n=10)
AxpyFloat32s/1048576            232.53µ ±  7%   90.00µ ±  9%  -61.30% (p=0.000 n=10)
NegFloat32s/64                  14.570n ±  6%   5.209n ±  3%  -64.25% (p=0.000 n=10)
NegFloat32s/4096                 826.5n ± 11%   187.8n ±  3%  -77.29% (p=0.000 n=10)
NegFloat32s/1048576             210.62µ ± 10%   60.95µ ±  2%  -71.06% (p=0.000 n=10)
DivFloat32s/64                  28.360n ±  0%   7.397n ±  2%  -73.92% (p=0.000 n=10)
DivFloat32s/4096                1806.5n ±  0%   220.8n ±  8%  -87.77% (p=0.000 n=10)
DivFloat32s/1048576             475.60µ ±  1%   90.36µ ±  1%  -81.00% (p=0.000 n=10)
DaxpyFloat32s/64                12.615n ±  1%   5.288n ±  2%  -58.08% (p=0.000 n=10)
DaxpyFloat32s/4096               747.5n ±  1%   176.8n ±  2%  -76.35% (p=0.000 n=10)
DaxpyFloat32s/1048576           200.87µ ±  4%   64.15µ ±  2%  -68.06% (p=0.000 n=10)
FillFloat32s/64                 11.775n ±  1%   2.897n ±  5%  -75.39% (p=0.000 n=10)
FillFloat32s/4096                739.5n ±  1%   128.2n ± 15%  -82.67% (p=0.000 n=10)
FillFloat32s/1048576            187.91µ ±  1%   30.90µ ±  1%  -83.56% (p=0.000 n=10)
FillUint8s/64                   12.345n ±  5%   2.035n ±  1%  -83.52% (p=0.000 n=10)
FillUint8s/4096                 737.75n ±  2%   26.50n ± 25%  -96.41% (p=0.000 n=10)
FillUint8s/1048576             186.360µ ±  2%   6.139µ ±  6%  -96.71% (p=0.000 n=10)
ReverseIncFloat32s/64           12.615n ±  4%   4.821n ±  2%  -61.78% (p=0.000 n=10)
ReverseIncFloat32s/4096          770.7n ± 10%   147.4n ±  4%  -80.87% (p=0.000 n=10)
ReverseIncFloat32s/1048576      207.63µ ±  5%   59.69µ ±  1%  -71.25% (p=0.000 n=10)
CopyFloat32s/64                 13.470n ±  4%   3.831n ±  1%  -71.56% (p=0.000 n=10)
CopyFloat32s/4096               760.30n ±  3%   74.76n ±  3%  -90.17% (p=0.000 n=10)
CopyFloat32s/1048576            188.41µ ±  2%   60.72µ ±  2%  -67.77% (p=0.000 n=10)
AndNotUint64s/64                 23.43n ±  0%   10.52n ±  1%  -55.11% (p=0.000 n=10)
AndNotUint64s/4096              1522.0n ±  0%   389.0n ±  5%  -74.44% (p=0.000 n=10)
AndNotUint64s/1048576            409.6µ ±  0%   184.4µ ±  3%  -54.97% (p=0.000 n=10)
NormalizeFloat32s/64            28.750n ±  0%   6.440n ±  1%  -77.60% (p=0.000 n=10)
NormalizeFloat32s/4096          1825.5n ±  0%   230.9n ±  2%  -87.35% (p=0.000 n=10)
NormalizeFloat32s/1048576       486.41µ ±  3%   70.19µ ±  2%  -85.57% (p=0.000 n=10)
ChainInt32s/64                   30.25n ±  4%   14.14n ±  1%  -53.25% (p=0.000 n=10)
ChainInt32s/4096                1896.5n ± 18%   322.4n ±  5%  -83.00% (p=0.000 n=10)
ChainInt32s/1048576              604.8µ ±  3%   143.0µ ±  2%  -76.36% (p=0.000 n=10)
WideInt32s/64                    45.76n ±  0%   10.59n ±  1%  -76.86% (p=0.000 n=10)
WideInt32s/4096                 2888.5n ±  0%   341.6n ±  1%  -88.18% (p=0.000 n=10)
WideInt32s/1048576               757.2µ ±  0%   123.9µ ±  2%  -83.63% (p=0.000 n=10)
SumInt32s/64                    12.370n ±  2%   4.314n ±  1%  -65.13% (p=0.000 n=10)
SumInt32s/4096                   739.7n ±  5%   107.5n ±  4%  -85.47% (p=0.000 n=10)
SumInt32s/1048576               185.98µ ±  1%   26.43µ ± 18%  -85.79% (p=0.000 n=10)
DotInt32s/64                    13.955n ±  0%   5.504n ±  2%  -60.56% (p=0.000 n=10)
DotInt32s/4096                   917.7n ±  0%   209.2n ± 22%  -77.20% (p=0.000 n=10)
DotInt32s/1048576               236.73µ ± 28%   60.21µ ± 27%  -74.57% (p=0.000 n=10)
SumFloat32s/64                  10.635n ±  0%   5.399n ±  1%  -49.24% (p=0.000 n=10)
SumFloat32s/4096                1413.0n ±  0%   103.4n ±  2%  -92.69% (p=0.000 n=10)
SumFloat32s/1048576             368.96µ ±  0%   31.25µ ± 18%  -91.53% (p=0.000 n=10)
DotFloat32s/64                  15.950n ±  1%   7.641n ± 10%  -52.10% (p=0.000 n=10)
DotFloat32s/4096                1435.0n ±  0%   186.4n ±  3%  -87.01% (p=0.000 n=10)
DotFloat32s/1048576             373.03µ ±  1%   61.09µ ± 20%  -83.62% (p=0.000 n=10)
DotFloat64s/64                  11.915n ±  0%   8.655n ±  0%  -27.36% (p=0.000 n=10)
DotFloat64s/4096                1423.0n ±  0%   369.2n ±  1%  -74.06% (p=0.000 n=10)
DotFloat64s/1048576              377.6µ ±  0%   124.6µ ± 20%  -67.00% (p=0.000 n=10)
AbsFloat32s/64                  26.310n ±  2%   4.913n ±  3%  -81.33% (p=0.000 n=10)
AbsFloat32s/4096                1509.0n ±  2%   157.0n ±  1%  -89.60% (p=0.000 n=10)
AbsFloat32s/1048576             385.86µ ±  2%   60.19µ ±  1%  -84.40% (p=0.000 n=10)
SqrtFloat32s/64                 50.880n ±  0%   4.344n ±  2%  -91.46% (p=0.000 n=10)
SqrtFloat32s/4096               3229.0n ±  0%   215.6n ±  2%  -93.32% (p=0.000 n=10)
SqrtFloat32s/1048576            843.65µ ±  1%   61.07µ ±  1%  -92.76% (p=0.000 n=10)
ClampInt32s/64                  28.630n ±  0%   5.168n ±  1%  -81.95% (p=0.000 n=10)
ClampInt32s/4096                1833.0n ±  1%   157.8n ±  4%  -91.39% (p=0.000 n=10)
ClampInt32s/1048576             472.05µ ±  2%   59.21µ ±  1%  -87.46% (p=0.000 n=10)
ShrInt32s/64                    12.950n ± 17%   4.805n ±  1%  -62.90% (p=0.000 n=10)
ShrInt32s/4096                   845.0n ±  4%   149.0n ±  1%  -82.37% (p=0.000 n=10)
ShrInt32s/1048576               215.26µ ±  2%   58.97µ ±  2%  -72.61% (p=0.000 n=10)
ShlUint32s/64                   13.015n ±  5%   5.070n ±  2%  -61.05% (p=0.000 n=10)
ShlUint32s/4096                  842.0n ±  1%   166.7n ± 16%  -80.20% (p=0.000 n=10)
ShlUint32s/1048576              214.61µ ±  1%   59.04µ ±  2%  -72.49% (p=0.000 n=10)
DiffInt32s/64                   15.070n ± 18%   7.542n ±  1%  -49.95% (p=0.000 n=10)
DiffInt32s/4096                  945.6n ± 12%   314.6n ± 10%  -66.74% (p=0.000 n=10)
DiffInt32s/1048576              251.53µ ±  8%   72.06µ ±  2%  -71.35% (p=0.000 n=10)
SmoothInt32s/64                 21.945n ±  1%   9.989n ±  0%  -54.48% (p=0.000 n=10)
SmoothInt32s/4096               1825.0n ±  4%   420.4n ± 43%  -76.97% (p=0.000 n=10)
SmoothInt32s/1048576             494.9µ ±  7%   109.1µ ±  2%  -77.95% (p=0.000 n=10)
ShiftInt32s/64                  15.420n ±  1%   5.574n ±  1%  -63.86% (p=0.000 n=10)
ShiftInt32s/4096                1035.0n ±  1%   179.8n ±  1%  -82.63% (p=0.000 n=10)
ShiftInt32s/1048576             250.88µ ±  1%   59.77µ ±  0%  -76.18% (p=0.000 n=10)
AccumRowInt32s/64               15.655n ±  5%   6.131n ±  1%  -60.83% (p=0.000 n=10)
AccumRowInt32s/4096             1061.5n ± 10%   284.2n ±  0%  -73.23% (p=0.000 n=10)
AccumRowInt32s/1048576          270.13µ ±  6%   71.87µ ±  3%  -73.39% (p=0.000 n=10)
MinUint16s/64                    24.53n ±  0%   30.52n ±  0%  +24.42% (p=0.000 n=10)
MinUint16s/4096                2147.00n ±  0%   95.09n ±  1%  -95.57% (p=0.000 n=10)
MinUint16s/1048576              553.02µ ±  0%   23.23µ ±  1%  -95.80% (p=0.000 n=10)
ProductFloat32s/64              21.230n ±  1%   6.331n ±  2%  -70.18% (p=0.000 n=10)
ProductFloat32s/4096            2131.0n ±  0%   105.0n ±  0%  -95.07% (p=0.000 n=10)
ProductFloat32s/1048576         553.08µ ±  0%   31.44µ ±  1%  -94.31% (p=0.000 n=10)
ShiftAddInt32s/64               14.385n ± 29%   7.314n ±  1%  -49.16% (p=0.000 n=10)
ShiftAddInt32s/4096              893.7n ±  7%   256.3n ±  1%  -71.32% (p=0.000 n=10)
ShiftAddInt32s/1048576          219.68µ ±  3%   72.09µ ±  3%  -67.18% (p=0.000 n=10)
ReadAfterStoreInt32s/64          32.06n ±  1%   18.11n ±  1%  -43.53% (p=0.000 n=10)
ReadAfterStoreInt32s/4096       2465.0n ±  4%   466.7n ±  3%  -81.07% (p=0.000 n=10)
ReadAfterStoreInt32s/1048576     672.0µ ±  4%   124.6µ ±  3%  -81.46% (p=0.000 n=10)
ReLUFloat32s/64                 23.065n ±  3%   4.416n ±  0%  -80.85% (p=0.000 n=10)
ReLUFloat32s/4096               1472.0n ±  3%   147.0n ±  1%  -90.01% (p=0.000 n=10)
ReLUFloat32s/1048576            368.33µ ±  4%   61.85µ ±  2%  -83.21% (p=0.000 n=10)
LeakyReLUFloat32s/64            23.040n ±  3%   4.841n ±  1%  -78.99% (p=0.000 n=10)
LeakyReLUFloat32s/4096          1502.5n ±  4%   159.7n ±  1%  -89.37% (p=0.000 n=10)
LeakyReLUFloat32s/1048576       390.52µ ±  2%   61.82µ ±  2%  -84.17% (p=0.000 n=10)
ReLU6Float32s/64                30.860n ±  2%   4.690n ±  2%  -84.80% (p=0.000 n=10)
ReLU6Float32s/4096              1964.0n ±  2%   148.9n ±  1%  -92.42% (p=0.000 n=10)
ReLU6Float32s/1048576           506.39µ ±  1%   61.15µ ±  2%  -87.92% (p=0.000 n=10)
SignFloat32s/64                 23.135n ±  6%   5.084n ±  1%  -78.02% (p=0.000 n=10)
SignFloat32s/4096               1519.5n ±  6%   173.3n ±  1%  -88.59% (p=0.000 n=10)
SignFloat32s/1048576            392.47µ ±  3%   63.14µ ±  2%  -83.91% (p=0.000 n=10)
FillNaNFloat64s/64              11.740n ±  0%   3.930n ±  4%  -66.52% (p=0.000 n=10)
FillNaNFloat64s/4096             739.4n ±  1%   165.8n ±  8%  -77.58% (p=0.000 n=10)
FillNaNFloat64s/1048576         187.67µ ±  4%   63.05µ ±  3%  -66.41% (p=0.000 n=10)
ScaleFieldFloat32s/64           12.500n ±  8%   4.043n ±  2%  -67.66% (p=0.000 n=10)
ScaleFieldFloat32s/4096          735.6n ±  1%   179.8n ±  5%  -75.56% (p=0.000 n=10)
ScaleFieldFloat32s/1048576      184.54µ ±  3%   41.94µ ±  4%  -77.28% (p=0.000 n=10)
AddFieldFloat32s/64             25.470n ±  6%   6.175n ±  1%  -75.75% (p=0.000 n=10)
AddFieldFloat32s/4096           1494.5n ±  7%   242.6n ±  3%  -83.77% (p=0.000 n=10)
AddFieldFloat32s/1048576        396.40µ ±  4%   64.87µ ±  2%  -83.64% (p=0.000 n=10)
HardSwishFloat32s/64            29.795n ±  2%   5.552n ±  1%  -81.37% (p=0.000 n=10)
HardSwishFloat32s/4096          1905.0n ±  2%   198.7n ±  1%  -89.57% (p=0.000 n=10)
HardSwishFloat32s/1048576       487.39µ ±  2%   65.56µ ±  1%  -86.55% (p=0.000 n=10)
HardSigmoidFloat32s/64          28.845n ±  0%   5.293n ±  0%  -81.65% (p=0.000 n=10)
HardSigmoidFloat32s/4096        1834.0n ±  0%   207.1n ±  0%  -88.71% (p=0.000 n=10)
HardSigmoidFloat32s/1048576     479.19µ ±  1%   65.36µ ±  2%  -86.36% (p=0.000 n=10)
geomean                          1.962µ         409.1n        -79.15%

                             │    scalar     │                   simd                    │
                             │      B/s      │       B/s        vs base                  │
AddFloat32s/64                 56.04Gi ±  1%    114.59Gi ±  1%   +104.49% (p=0.000 n=10)
AddFloat32s/4096               56.29Gi ±  1%    232.21Gi ±  1%   +312.50% (p=0.000 n=10)
AddFloat32s/1048576            54.15Gi ±  2%    129.89Gi ±  1%   +139.87% (p=0.000 n=10)
MulFloat32s/64                 56.34Gi ±  5%     97.66Gi ±  3%    +73.33% (p=0.000 n=10)
MulFloat32s/4096               56.64Gi ±  1%    212.26Gi ± 14%   +274.75% (p=0.000 n=10)
MulFloat32s/1048576            53.87Gi ±  2%    131.64Gi ±  1%   +144.35% (p=0.000 n=10)
ScalFloat32s/64                47.98Gi ±  1%    130.06Gi ±  1%   +171.06% (p=0.000 n=10)
ScalFloat32s/4096              41.70Gi ±  0%    207.96Gi ±  2%   +398.76% (p=0.000 n=10)
ScalFloat32s/1048576           40.39Gi ±  3%    207.87Gi ±  2%   +414.72% (p=0.000 n=10)
MixFloat32s/64                 30.60Gi ±  1%    106.96Gi ±  2%   +249.50% (p=0.000 n=10)
MixFloat32s/4096               31.14Gi ±  0%    230.73Gi ±  1%   +640.93% (p=0.000 n=10)
MixFloat32s/1048576            30.53Gi ±  2%    130.23Gi ±  2%   +326.56% (p=0.000 n=10)
AxpyFloat32s/64                51.69Gi ± 17%     97.83Gi ±  2%    +89.25% (p=0.000 n=10)
AxpyFloat32s/4096              52.81Gi ± 11%    213.88Gi ±  4%   +305.01% (p=0.000 n=10)
AxpyFloat32s/1048576           50.40Gi ±  7%    130.21Gi ±  8%   +158.38% (p=0.000 n=10)
NegFloat32s/64                 32.72Gi ±  7%     91.54Gi ±  3%   +179.75% (p=0.000 n=10)
NegFloat32s/4096               36.93Gi ± 10%    162.53Gi ±  3%   +340.16% (p=0.000 n=10)
NegFloat32s/1048576            37.11Gi ±  9%    128.18Gi ±  2%   +245.42% (p=0.000 n=10)
DivFloat32s/64                 25.22Gi ±  0%     96.69Gi ±  2%   +283.38% (p=0.000 n=10)
DivFloat32s/4096               25.34Gi ±  0%    207.26Gi ±  8%   +717.76% (p=0.000 n=10)
DivFloat32s/1048576            24.64Gi ±  1%    129.69Gi ±  1%   +426.33% (p=0.000 n=10)
DaxpyFloat32s/64               56.68Gi ±  1%    135.26Gi ±  2%   +138.62% (p=0.000 n=10)
DaxpyFloat32s/4096             61.24Gi ±  1%    258.92Gi ±  2%   +322.78% (p=0.000 n=10)
DaxpyFloat32s/1048576          58.35Gi ±  4%    182.68Gi ±  2%   +213.09% (p=0.000 n=10)
FillFloat32s/64                20.25Gi ±  1%     82.28Gi ±  5%   +306.26% (p=0.000 n=10)
FillFloat32s/4096              20.63Gi ±  1%    119.11Gi ± 17%   +477.26% (p=0.000 n=10)
FillFloat32s/1048576           20.79Gi ±  1%    126.43Gi ±  1%   +508.16% (p=0.000 n=10)
FillUint8s/64                  4.827Gi ±  5%    29.294Gi ±  1%   +506.84% (p=0.000 n=10)
FillUint8s/4096                5.171Gi ±  2%   143.929Gi ± 20%  +2683.49% (p=0.000 n=10)
FillUint8s/1048576             5.240Gi ±  2%   159.084Gi ±  6%  +2935.82% (p=0.000 n=10)
ReverseIncFloat32s/64          37.81Gi ±  3%     98.89Gi ±  2%   +161.55% (p=0.000 n=10)
ReverseIncFloat32s/4096        39.60Gi ±  9%    207.02Gi ±  3%   +422.76% (p=0.000 n=10)
ReverseIncFloat32s/1048576     37.64Gi ±  5%    130.89Gi ±  1%   +247.77% (p=0.000 n=10)
CopyFloat32s/64                35.40Gi ±  4%    124.48Gi ±  1%   +251.62% (p=0.000 n=10)
CopyFloat32s/4096              40.14Gi ±  3%    408.20Gi ±  3%   +916.96% (p=0.000 n=10)
CopyFloat32s/1048576           41.46Gi ±  2%    128.66Gi ±  2%   +210.28% (p=0.000 n=10)
AndNotUint64s/64               61.07Gi ±  1%    135.99Gi ±  2%   +122.68% (p=0.000 n=10)
AndNotUint64s/4096             60.15Gi ±  0%    235.32Gi ±  4%   +291.24% (p=0.000 n=10)
AndNotUint64s/1048576          57.23Gi ±  0%    127.10Gi ±  3%   +122.10% (p=0.000 n=10)
NormalizeFloat32s/64           33.17Gi ±  0%    148.08Gi ±  1%   +346.42% (p=0.000 n=10)
NormalizeFloat32s/4096         33.43Gi ±  0%    264.36Gi ±  2%   +690.69% (p=0.000 n=10)
NormalizeFloat32s/1048576      32.12Gi ±  3%    222.61Gi ±  2%   +592.98% (p=0.000 n=10)
ChainInt32s/64                 47.28Gi ±  4%    101.14Gi ±  1%   +113.91% (p=0.000 n=10)
ChainInt32s/4096               48.27Gi ± 15%    283.96Gi ±  5%   +488.24% (p=0.000 n=10)
ChainInt32s/1048576            38.75Gi ±  3%    163.89Gi ±  2%   +322.93% (p=0.000 n=10)
WideInt32s/64                  20.84Gi ±  0%     90.06Gi ±  1%   +332.15% (p=0.000 n=10)
WideInt32s/4096                21.13Gi ±  0%    178.70Gi ±  1%   +745.80% (p=0.000 n=10)
WideInt32s/1048576             20.64Gi ±  0%    126.10Gi ±  2%   +511.05% (p=0.000 n=10)
SumInt32s/64                   19.27Gi ±  2%     55.27Gi ±  1%   +186.85% (p=0.000 n=10)
SumInt32s/4096                 20.63Gi ±  5%    141.99Gi ±  4%   +588.32% (p=0.000 n=10)
SumInt32s/1048576              21.00Gi ±  1%    148.13Gi ± 15%   +605.28% (p=0.000 n=10)
DotInt32s/64                   34.17Gi ±  0%     86.64Gi ±  2%   +153.54% (p=0.000 n=10)
DotInt32s/4096                 33.25Gi ±  0%    145.91Gi ± 18%   +338.76% (p=0.000 n=10)
DotInt32s/1048576              33.00Gi ± 22%    129.75Gi ± 36%   +293.17% (p=0.000 n=10)
SumFloat32s/64                 22.42Gi ±  0%     44.17Gi ±  1%    +96.96% (p=0.000 n=10)
SumFloat32s/4096               10.80Gi ±  0%    147.64Gi ±  2%  +1267.51% (p=0.000 n=10)
SumFloat32s/1048576            10.59Gi ±  0%    125.00Gi ± 22%  +1080.66% (p=0.000 n=10)
DotFloat32s/64                 29.90Gi ±  1%     62.41Gi ±  9%   +108.72% (p=0.000 n=10)
DotFloat32s/4096               21.26Gi ±  0%    163.71Gi ±  3%   +669.87% (p=0.000 n=10)
DotFloat32s/1048576            20.94Gi ±  1%    127.88Gi ± 24%   +510.62% (p=0.000 n=10)
DotFloat64s/64                 80.04Gi ±  0%    110.19Gi ±  0%    +37.68% (p=0.000 n=10)
DotFloat64s/4096               42.88Gi ±  0%    165.36Gi ±  1%   +285.60% (p=0.000 n=10)
DotFloat64s/1048576            41.39Gi ±  0%    125.39Gi ± 25%   +202.99% (p=0.000 n=10)
AbsFloat32s/64                 18.12Gi ±  2%     97.06Gi ±  2%   +435.61% (p=0.000 n=10)
AbsFloat32s/4096               20.23Gi ±  2%    194.38Gi ±  1%   +861.00% (p=0.000 n=10)
AbsFloat32s/1048576            20.25Gi ±  2%    129.81Gi ±  1%   +541.12% (p=0.000 n=10)
SqrtFloat32s/64                9.372Gi ±  0%   109.766Gi ±  2%  +1071.18% (p=0.000 n=10)
SqrtFloat32s/4096              9.450Gi ±  0%   141.533Gi ±  2%  +1397.74% (p=0.000 n=10)
SqrtFloat32s/1048576           9.261Gi ±  1%   127.931Gi ±  1%  +1281.46% (p=0.000 n=10)
ClampInt32s/64                 16.66Gi ±  0%     92.27Gi ±  1%   +453.97% (p=0.000 n=10)
ClampInt32s/4096               16.65Gi ±  1%    193.36Gi ±  5%  +1061.25% (p=0.000 n=10)
ClampInt32s/1048576            16.55Gi ±  2%    131.94Gi ±  1%   +697.21% (p=0.000 n=10)
ShrInt32s/64                   36.82Gi ± 14%     99.24Gi ±  1%   +169.52% (p=0.000 n=10)
ShrInt32s/4096                 36.12Gi ±  4%    204.87Gi ±  1%   +467.27% (p=0.000 n=10)
ShrInt32s/1048576              36.29Gi ±  2%    132.49Gi ±  2%   +265.05% (p=0.000 n=10)
ShlUint32s/64                  36.64Gi ±  4%     94.06Gi ±  2%   +156.76% (p=0.000 n=10)
ShlUint32s/4096                36.25Gi ±  1%    183.05Gi ± 14%   +405.02% (p=0.000 n=10)
ShlUint32s/1048576             36.40Gi ±  1%    132.33Gi ±  2%   +263.52% (p=0.000 n=10)
DiffInt32s/64                  31.67Gi ± 15%     63.23Gi ±  1%    +99.62% (p=0.000 n=10)
DiffInt32s/4096                32.27Gi ± 11%     97.81Gi ± 10%   +203.08% (p=0.000 n=10)
DiffInt32s/1048576             31.06Gi ±  7%    108.41Gi ±  2%   +249.03% (p=0.000 n=10)
SmoothInt32s/64                21.73Gi ±  1%     47.74Gi ±  0%   +119.70% (p=0.000 n=10)
SmoothInt32s/4096              16.72Gi ±  4%     72.61Gi ± 30%   +334.13% (p=0.000 n=10)
SmoothInt32s/1048576           15.79Gi ±  7%     71.60Gi ±  2%   +353.56% (p=0.000 n=10)
ShiftInt32s/64                 30.93Gi ±  1%     85.55Gi ±  1%   +176.60% (p=0.000 n=10)
ShiftInt32s/4096               29.49Gi ±  1%    169.72Gi ±  1%   +475.60% (p=0.000 n=10)
ShiftInt32s/1048576            31.14Gi ±  1%    130.72Gi ±  0%   +319.76% (p=0.000 n=10)
AccumRowInt32s/64              45.68Gi ±  5%    116.65Gi ±  1%   +155.34% (p=0.000 n=10)
AccumRowInt32s/4096            43.12Gi ±  9%    161.10Gi ±  0%   +273.63% (p=0.000 n=10)
AccumRowInt32s/1048576         43.38Gi ±  5%    163.05Gi ±  3%   +275.85% (p=0.000 n=10)
MinUint16s/64                  4.860Gi ±  0%     3.906Gi ±  0%    -19.64% (p=0.000 n=10)
MinUint16s/4096                3.553Gi ±  0%    80.241Gi ±  1%  +2158.46% (p=0.000 n=10)
MinUint16s/1048576             3.532Gi ±  0%    84.072Gi ±  1%  +2280.46% (p=0.000 n=10)
ProductFloat32s/64             11.23Gi ±  1%     37.66Gi ±  2%   +235.33% (p=0.000 n=10)
ProductFloat32s/4096           7.160Gi ±  0%   145.311Gi ±  0%  +1929.35% (p=0.000 n=10)
ProductFloat32s/1048576        7.063Gi ±  0%   124.232Gi ±  1%  +1658.99% (p=0.000 n=10)
ShiftAddInt32s/64              49.76Gi ± 22%     97.79Gi ±  1%    +96.52% (p=0.000 n=10)
ShiftAddInt32s/4096            51.23Gi ±  7%    178.59Gi ±  1%   +248.61% (p=0.000 n=10)
ShiftAddInt32s/1048576         53.34Gi ±  3%    162.55Gi ±  3%   +204.71% (p=0.000 n=10)
ReadAfterStoreInt32s/64        22.31Gi ±  1%     39.50Gi ±  1%    +77.04% (p=0.000 n=10)
ReadAfterStoreInt32s/4096      18.59Gi ±  4%     98.09Gi ±  3%   +427.64% (p=0.000 n=10)
ReadAfterStoreInt32s/1048576   17.44Gi ±  4%     94.07Gi ±  3%   +439.44% (p=0.000 n=10)
ReLUFloat32s/64                20.67Gi ±  3%    107.98Gi ±  0%   +422.32% (p=0.000 n=10)
ReLUFloat32s/4096              20.74Gi ±  3%    207.63Gi ±  1%   +901.25% (p=0.000 n=10)
ReLUFloat32s/1048576           21.21Gi ±  4%    126.31Gi ±  2%   +495.46% (p=0.000 n=10)
LeakyReLUFloat32s/64           20.69Gi ±  3%     98.50Gi ±  1%   +376.04% (p=0.000 n=10)
LeakyReLUFloat32s/4096         20.31Gi ±  5%    191.11Gi ±  1%   +840.73% (p=0.000 n=10)
LeakyReLUFloat32s/1048576      20.01Gi ±  2%    126.38Gi ±  2%   +531.72% (p=0.000 n=10)
ReLU6Float32s/64               15.45Gi ±  2%    101.67Gi ±  2%   +558.02% (p=0.000 n=10)
ReLU6Float32s/4096             15.54Gi ±  2%    204.94Gi ±  1%  +1218.67% (p=0.000 n=10)
ReLU6Float32s/1048576          15.43Gi ±  1%    127.77Gi ±  2%   +728.15% (p=0.000 n=10)
SignFloat32s/64                20.61Gi ±  5%     93.79Gi ±  1%   +355.04% (p=0.000 n=10)
SignFloat32s/4096              20.08Gi ±  6%    176.05Gi ±  1%   +776.85% (p=0.000 n=10)
SignFloat32s/1048576           19.91Gi ±  3%    123.73Gi ±  2%   +521.58% (p=0.000 n=10)
FillNaNFloat64s/64             40.62Gi ±  0%    121.33Gi ±  4%   +198.70% (p=0.000 n=10)
FillNaNFloat64s/4096           41.27Gi ±  1%    184.08Gi ±  7%   +346.03% (p=0.000 n=10)
FillNaNFloat64s/1048576        41.63Gi ±  4%    123.92Gi ±  3%   +197.68% (p=0.000 n=10)
ScaleFieldFloat32s/64          38.15Gi ±  7%    117.95Gi ±  2%   +209.20% (p=0.000 n=10)
ScaleFieldFloat32s/4096        41.49Gi ±  1%    169.76Gi ±  5%   +309.20% (p=0.000 n=10)
ScaleFieldFloat32s/1048576     42.33Gi ±  3%    186.30Gi ±  4%   +340.05% (p=0.000 n=10)
AddFieldFloat32s/64            28.08Gi ±  6%    115.82Gi ±  1%   +312.43% (p=0.000 n=10)
AddFieldFloat32s/4096          30.63Gi ±  7%    188.68Gi ±  3%   +516.01% (p=0.000 n=10)
AddFieldFloat32s/1048576       29.56Gi ±  4%    180.65Gi ±  2%   +511.04% (p=0.000 n=10)
HardSwishFloat32s/64           16.00Gi ±  2%     85.88Gi ±  1%   +436.67% (p=0.000 n=10)
HardSwishFloat32s/4096         16.02Gi ±  2%    153.57Gi ±  1%   +858.75% (p=0.000 n=10)
HardSwishFloat32s/1048576      16.03Gi ±  2%    119.17Gi ±  1%   +643.48% (p=0.000 n=10)
HardSigmoidFloat32s/64         16.53Gi ±  0%     90.09Gi ±  0%   +444.96% (p=0.000 n=10)
HardSigmoidFloat32s/4096       16.64Gi ±  0%    147.35Gi ±  0%   +785.45% (p=0.000 n=10)
HardSigmoidFloat32s/1048576    16.30Gi ±  1%    119.54Gi ±  2%   +633.18% (p=0.000 n=10)
geomean                        25.93Gi           124.3Gi         +379.55%
```
</details>

Filling a byte slice with a non-zero value (`FillUint8s`, 1M elements) is about 30x
faster.

Activation functions written as plain `if`/`else` loops (ReLU, leaky ReLU, ReLU6, sign;
`float32`, 4K to 1M elements) run 6 to 13x faster.

Running `loopvec` on [gorgonia/tensor](https://github.com/gorgonia/tensor)
detects 426 vectorizable loops. The result is **~2.5x faster**
on an AMD Ryzen 9 9950X3D (AVX-512), geomean over all rows. The rewritten kernels are
2.7 to 14x faster at 4K and 1M elements and 1.3 to 6.7x at 64.

<details>
<summary>bench.txt</summary>

```
                    │    scalar     │                 simd                 │
                    │    sec/op     │    sec/op     vs base                │
AddVSF32/64           12.865n ±  2%   3.984n ±  2%  -69.03% (p=0.000 n=10)
AddVSF32/4096          751.1n ±  0%   127.4n ±  2%  -83.03% (p=0.000 n=10)
AddVSF32/1048576      195.34µ ±  1%   32.77µ ±  2%  -83.22% (p=0.000 n=10)
MulVSF32/64            7.284n ±  1%   4.202n ±  4%  -42.31% (p=0.000 n=10)
MulVSF32/4096          724.4n ±  0%   130.8n ±  3%  -81.95% (p=0.000 n=10)
MulVSF32/1048576      184.12µ ±  0%   32.82µ ±  1%  -82.18% (p=0.000 n=10)
AddVSF64/64           12.780n ±  0%   5.966n ±  4%  -53.31% (p=0.000 n=10)
AddVSF64/4096          742.4n ±  1%   247.9n ±  4%  -66.60% (p=0.000 n=10)
AddVSF64/1048576      202.49µ ±  0%   66.80µ ±  2%  -67.01% (p=0.000 n=10)
MulVSF64/64            7.291n ±  1%   5.649n ±  3%  -22.52% (p=0.000 n=10)
MulVSF64/4096          724.8n ±  1%   246.2n ±  2%  -66.04% (p=0.000 n=10)
MulVSF64/1048576      184.10µ ±  0%   66.98µ ±  3%  -63.62% (p=0.000 n=10)
AddSVF32/64           12.835n ±  1%   4.201n ±  8%  -67.27% (p=0.000 n=10)
AddSVF32/4096          750.9n ±  0%   128.3n ±  2%  -82.91% (p=0.000 n=10)
AddSVF32/1048576      195.54µ ±  2%   32.68µ ±  1%  -83.29% (p=0.000 n=10)
MinVSF32/64            23.44n ±  1%   23.65n ±  1%   +0.92% (p=0.005 n=10)
MinVSF32/4096          1.467µ ±  0%   1.471µ ±  0%        ~ (p=0.065 n=10)
MinVSF32/1048576       373.8µ ±  0%   375.5µ ±  0%   +0.45% (p=0.029 n=10)
VecAddI32/64          12.855n ±  1%   6.797n ±  3%  -47.13% (p=0.000 n=10)
VecAddI32/4096         759.2n ±  0%   242.2n ±  1%  -68.09% (p=0.000 n=10)
VecAddI32/1048576     202.16µ ±  1%   64.84µ ±  2%  -67.93% (p=0.000 n=10)
VecMulI32/64          14.755n ±  0%   6.841n ±  4%  -53.63% (p=0.000 n=10)
VecMulI32/4096         942.2n ±  0%   244.1n ±  2%  -74.09% (p=0.000 n=10)
VecMulI32/1048576     247.47µ ±  0%   64.74µ ±  2%  -73.84% (p=0.000 n=10)
VecAddF32/64           13.28n ±  1%   13.29n ±  1%        ~ (p=0.565 n=10)
VecAddF32/4096         747.1n ±  0%   749.0n ±  0%        ~ (p=0.101 n=10)
VecAddF32/1048576      198.7µ ±  5%   199.8µ ±  1%        ~ (p=0.315 n=10)
VecDivF32/64           28.61n ±  2%   28.65n ±  1%   +0.14% (p=0.017 n=10)
VecDivF32/4096         1.842µ ±  0%   1.846µ ±  0%        ~ (p=0.071 n=10)
VecDivF32/1048576      729.4µ ±  2%   712.6µ ±  3%        ~ (p=0.853 n=10)
VecMaxF32/64           13.62n ±  1%   13.27n ± 17%        ~ (p=0.118 n=10)
VecMaxF32/4096         758.3n ±  1%   750.6n ±  1%        ~ (p=0.128 n=10)
VecMaxF32/1048576      203.0µ ±  3%   200.0µ ±  2%        ~ (p=0.353 n=10)
NegF32/64             12.870n ±  4%   4.009n ±  4%  -68.85% (p=0.000 n=10)
NegF32/4096            751.6n ±  3%   147.8n ±  2%  -80.34% (p=0.000 n=10)
NegF32/1048576        196.05µ ±  1%   36.93µ ±  1%  -81.16% (p=0.000 n=10)
AbsF32/64              13.77n ±  1%   13.83n ±  1%        ~ (p=0.434 n=10)
AbsF32/4096            887.9n ±  2%   885.9n ±  1%        ~ (p=0.493 n=10)
AbsF32/1048576         227.1µ ±  1%   227.6µ ±  0%        ~ (p=0.315 n=10)
SqrtF32/64             58.72n ±  1%   58.82n ±  1%        ~ (p=0.810 n=10)
SqrtF32/4096           3.552µ ±  0%   3.560µ ±  4%        ~ (p=0.382 n=10)
SqrtF32/1048576        884.0µ ±  1%   885.1µ ±  0%        ~ (p=0.393 n=10)
InvF32/64             28.265n ±  0%   4.200n ±  2%  -85.14% (p=0.000 n=10)
InvF32/4096           1800.0n ±  0%   128.8n ±  3%  -92.84% (p=0.000 n=10)
InvF32/1048576        462.71µ ±  0%   32.84µ ±  1%  -92.90% (p=0.000 n=10)
SquareF32/64          10.015n ±  2%   3.930n ±  7%  -60.75% (p=0.000 n=10)
SquareF32/4096         736.1n ±  1%   127.1n ±  4%  -82.74% (p=0.000 n=10)
SquareF32/1048576     188.14µ ±  2%   32.07µ ±  1%  -82.96% (p=0.000 n=10)
ClampF32/64            36.80n ±  5%   36.93n ±  5%        ~ (p=0.739 n=10)
ClampF32/4096          2.260µ ±  7%   2.222µ ±  3%        ~ (p=0.256 n=10)
ClampF32/1048576       582.3µ ±  3%   582.0µ ±  3%        ~ (p=0.971 n=10)
GtSameF32/64          24.180n ±  1%   5.599n ±  2%  -76.85% (p=0.000 n=10)
GtSameF32/4096        1476.0n ±  1%   175.3n ±  2%  -88.12% (p=0.000 n=10)
GtSameF32/1048576     423.06µ ±  2%   65.42µ ±  1%  -84.54% (p=0.000 n=10)
EqSameF32/64          20.150n ± 11%   6.000n ±  0%  -70.23% (p=0.000 n=10)
EqSameF32/4096        1200.0n ±  6%   199.2n ±  1%  -83.40% (p=0.000 n=10)
EqSameF32/1048576     305.86µ ±  3%   65.32µ ±  1%  -78.64% (p=0.000 n=10)
SumI32/64             10.195n ±  2%   4.737n ±  1%  -53.54% (p=0.000 n=10)
SumI32/4096            727.0n ±  1%   110.0n ±  4%  -84.87% (p=0.000 n=10)
SumI32/1048576        186.53µ ±  0%   30.93µ ±  1%  -83.42% (p=0.000 n=10)
SliceMaxI32/64         28.06n ±  1%   28.23n ±  0%   +0.61% (p=0.004 n=10)
SliceMaxI32/4096       2.155µ ±  0%   2.159µ ±  0%   +0.21% (p=0.003 n=10)
SliceMaxI32/1048576    554.1µ ±  0%   553.8µ ±  0%        ~ (p=0.684 n=10)
SumF32/64             11.070n ±  2%   5.718n ±  1%  -48.35% (p=0.000 n=10)
SumF32/4096           1412.5n ±  0%   107.8n ±  1%  -92.36% (p=0.000 n=10)
SumF32/1048576        368.89µ ±  0%   31.10µ ±  0%  -91.57% (p=0.000 n=10)
geomean                1.724µ         680.0n        -60.56%
```
</details>

Running `loopvec -split` on [gonum](https://github.com/gonum/gonum)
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
{"file":"/path/to/mypkg/ops.go","line":10,"func":"Stride","vectorized":false,"reason":"loop step is not i++ (or i-- when counting down)","stage":"lower"}
```

Loops with an `if` in the body or several statements are listed too. `stage` is
`lower` (the shape of the loop), `plan` (no simd method for that type), or
`analysis` (a function named `init`, or a name the rewritten code relies on).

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
