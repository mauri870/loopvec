# tsvc

`tsvc` ports the [TSVC_2](https://github.com/UoB-HPC/TSVC_2) vectorizer suite from C to Go.
It exists primarily to test [loopvec](..), it gives a coverage score and a
correctness gate (scalar vs SIMD build) and a benchmark set that is standardized.

Names follow TSVC_2: the kernels, their arguments (`a`, `aa`, `x`, `s1`), and their
comments. The Go adaptations are `range` loops, a repetition count (`Reps`) instead
of the timing loop, and a float64 checksum.

## Kernel inventory

Upstream `tsvc.c` has 151 kernels. 93 are ported: those a vectorizer can plausibly
vectorize, plus `s114`. Each has an expectation:

- `vectorize`: a vectorizer can do it, so leaving it alone is a gap in loopvec.
- `decline`: a dependence, or a shape loopvec avoids. Vectorizing it fails the test.
- `skip`: something else does it better, such as `copy`.

A kernel is `vectorize` if GCC 16.2 or clang vectorizes its loop at `-O3` with
upstream's flags (GCC also at AVX2, and both with `-ffast-math` for float
reductions), or TSVC's own comment says it can be, and it needs no gather, scatter,
call, early exit or `sinf`/`cosf`. GCC vectorizes 71 of the 151, clang 64, either 83.
Everything else is `decline`, which means "not planned", not "unsafe".

Each kernel's comment notes where it differs from upstream. Two differences apply
widely: a kernel with no `initialise_arrays` branch (`setupBaseline`) runs on the
values TSVC_2's `init` sets, where upstream runs it on the previous kernel's
leftovers; and a kernel that returns a value, such as a reduction, is checked by that
value. Exactness is `bits` (hash and sum identical), `fused` (the relative error a
fused multiply-add introduces), or `reassoc` (the error of regrouping a sum, bounded
by `n*2^-24`, for the kernels that vectorize only with `-fp-reassoc`).

| Kernel | Section | What it tests | Exactness | Expect | Vectorized |
| --- | --- | --- | --- | --- | --- |
| s000 | linear dependence testing | no dependence - vectorizable | bits | vectorize | yes |
| s111 | linear dependence testing | no dependence - vectorizable | bits | vectorize | no |
| s1111 | no dependence - vectorizable | jump in data access | fused | vectorize | no |
| s112 | linear dependence testing | loop reversal | bits | vectorize | no |
| s1112 | linear dependence testing | loop reversal | bits | vectorize | yes |
| s113 | linear dependence testing | a(i)=a(1) but no actual dependence cycle | bits | vectorize | no |
| s1113 | linear dependence testing | one iteration dependency on a(LEN_1D/2) but still vectorizable | bits | vectorize | no |
| s114 | linear dependence testing | transpose vectorization; Jump in data access - not vectorizable | bits | decline | no |
| s115 | linear dependence testing | triangular saxpy loop | fused | vectorize | no |
| s1115 | linear dependence testing | triangular saxpy loop | fused | vectorize | no |
| s118 | linear dependence testing | potential dot product recursion | fused | vectorize | no |
| s119 | linear dependence testing | no dependence - vectorizable | bits | vectorize | no |
| s1119 | linear dependence testing | no dependence - vectorizable | bits | vectorize | no |
| s121 | induction variable recognition | loop with possible ambiguity because of scalar store | bits | vectorize | no |
| s122 | induction variable recognition | variable lower and upper bound, and stride; reverse data access and jump in data access | bits | vectorize | no |
| s124 | induction variable recognition | induction variable under both sides of if (same value) | fused | vectorize | no |
| s125 | induction variable recognition | induction variable in two loops; collapsing possible | fused | vectorize | no |
| s127 | induction variable recognition | induction variable with multiple increments | fused | vectorize | no |
| s128 | induction variables | coupled induction variables; jump in data access | bits | vectorize | no |
| s131 | global data flow analysis | forward substitution | bits | vectorize | no |
| s132 | global data flow analysis | loop with multiple dimension ambiguous subscripts | fused | vectorize | no |
| s141 | nonlinear dependence testing | walk a row in a symmetric packed array; element a(i,j) for (int j>i) stored in location j*(j-1)/2+i | bits | vectorize | no |
| s162 | control flow | deriving assertions | fused | vectorize | no |
| s171 | symbolics | symbolic dependence tests | bits | vectorize | no |
| s172 | symbolics | vectorizable if n3 .ne. 0 | bits | vectorize | no |
| s173 | symbolics | expression in loop bounds and subscripts | bits | vectorize | no |
| s174 | symbolics | loop with subscript that may seem ambiguous | bits | vectorize | no |
| s175 | symbolics | symbolic dependence tests | bits | vectorize | no |
| s176 | symbolics | convolution | fused | vectorize | no |
| s211 | statement reordering | statement reordering allows vectorization | fused | vectorize | no |
| s1221 | run-time symbolic resolution |  | bits | vectorize | no |
| s222 | loop distribution | partial loop vectorizatio recurrence in middle | fused | vectorize | no |
| s231 | loop interchange | loop with data dependency | bits | vectorize | no |
| s2233 | loop interchange | interchanging with one of two inner loops | bits | vectorize | no |
| s235 | loop interchanging | imperfectly nested loops | fused | vectorize | no |
| s241 | node splitting | preloading necessary to allow vectorization | fused | vectorize | yes |
| s243 | node splitting | false dependence cycle breaking | fused | vectorize | yes |
| s2244 | node splitting | cycle with ture and anti dependency | bits | vectorize | no |
| s251 | scalar and array expansion | scalar expansion | fused | vectorize | yes |
| s1251 | scalar and array expansion | scalar expansion | fused | vectorize | yes |
| s3251 | scalar and array expansion | scalar expansion | fused | vectorize | no |
| s252 | scalar and array expansion | loop with ambiguous scalar temporary | bits | vectorize | no |
| s254 | scalar and array expansion | carry around variable | bits | vectorize | no |
| s255 | scalar and array expansion | carry around variables, 2 levels | bits | vectorize | no |
| s257 | scalar and array expansion | array expansion | bits | vectorize | no |
| s271 | control flow | loop with singularity handling | fused | vectorize | no |
| s273 | control flow | simple loop with dependent conditional | fused | vectorize | no |
| s2275 | loop distribution is needed to be able to interchange |  | fused | vectorize | no |
| s276 | control flow | if test using loop index | fused | vectorize | no |
| s1279 | control flow | vector if/gotos | fused | vectorize | no |
| s2711 | control flow | semantic if removal | fused | vectorize | no |
| s2712 | control flow | if to elemental min | fused | vectorize | no |
| s1281 | crossing thresholds | index set splitting; reverse data access | fused | vectorize | yes |
| s291 | loop peeling | wrap around variable, 1 level | bits | vectorize | no |
| s293 | loop peeling | a(i)=a(0) with actual dependence cycle, loop is vectorizable | bits | vectorize | no |
| s2101 | diagonals | main diagonal calculation; jump in data access | fused | vectorize | no |
| s2102 | diagonals | identity matrix, best results vectorize both inner and outer loops | bits | vectorize | no |
| s311 | reductions | sum reduction | reassoc | vectorize | yes |
| s312 | reductions | product reduction | reassoc | vectorize | yes |
| s313 | reductions | dot product | reassoc | vectorize | yes |
| s314 | reductions | if to max reduction | bits | vectorize | no |
| s315 | reductions | if to max with index reductio 1 dimension | bits | vectorize | no |
| s316 | reductions | if to min reduction | bits | vectorize | no |
| s317 | reductions | product reductio vectorize with; 1. scalar expansion of factor, and product reduction; 2. closed form solution: q = factor**n | fused | vectorize | no |
| s319 | reductions | coupled reductions | fused | vectorize | no |
| s3111 | reductions | conditional sum reduction | fused | vectorize | no |
| s3113 | reductions | maximum of absolute value | bits | vectorize | no |
| s331 | search loops | if to last-1 | bits | vectorize | no |
| s351 | loop rerolling | unrolled saxpy | fused | vectorize | no |
| s1351 | induction pointer recognition |  | bits | vectorize | no |
| s352 | loop rerolling | unrolled dot product | fused | vectorize | no |
| s421 | storage classes and equivalencing | equivalence- no overlap | bits | vectorize | yes |
| s1421 | storage classes and equivalencing | equivalence- no overlap | bits | vectorize | yes |
| s422 | storage classes and equivalencing | common and equivalence statement; anti-dependence, threshold of 4 | bits | vectorize | yes |
| s423 | storage classes and equivalencing | common and equivalenced variables - with anti-dependence; do this again here | bits | vectorize | no |
| s424 | storage classes and equivalencing | common and equivalenced variables - overlap; vectorizeable in strips of 64 or less; do this again here | bits | vectorize | no |
| s431 | parameters | parameter statement | bits | vectorize | no |
| s441 | non-logical if's | arithmetic if | fused | vectorize | no |
| s443 | non-logical if's | arithmetic if | fused | vectorize | no |
| s452 | intrinsic functions | seq function | fused | vectorize | no |
| s453 | induction varibale recognition |  | fused | vectorize | no |
| s4117 | indirect addressing | seq function | fused | vectorize | no |
| va | control loops | vector assignment | bits | vectorize | yes |
| vif | control loops | vector if | bits | vectorize | no |
| vpv | control loops | vector plus vector | bits | vectorize | yes |
| vtv | control loops | vector times vector | bits | vectorize | yes |
| vpvtv | control loops | vector plus vector times vector | fused | vectorize | yes |
| vpvts | control loops | vector plus vector times scalar | fused | vectorize | yes |
| vpvpv | control loops | vector plus vector plus vector | bits | vectorize | yes |
| vtvtv | control loops | vector times vector times vector | bits | vectorize | yes |
| vsumr | control loops | vector sum reduction | reassoc | vectorize | yes |
| vdotr | control loops | vector dot product reduction | reassoc | vectorize | yes |
| vbor | control loops | basic operations rates, isolate arithmetic from memory traffic; all combinations of three, 59 flops for 6 loads and 1 store. | fused | vectorize | no |

### Not ported

The other 58 kernels are not ported:

- no compiler vectorizes it and TSVC does not claim it (31): `s116` `s126` `s1161` `s212` `s1213` `s221` `s232` `s1232` `s233` `s242` `s244` `s1244` `s2251` `s253` `s256` `s258` `s261` `s272` `s274` `s275` `s2710` `s281` `s292` `s2111` `s31111` `s3110` `s13110` `s3112` `s321` `s322` `s323`
- gather (6): `s353` `s4112` `s4114` `s4115` `s4116` `vag`
- goto (5): `s161` `s277` `s278` `s279` `s318`
- not vectorizable per TSVC (4): `s123` `s341` `s342` `s343`
- call (3): `s151` `s471` `s4121`
- early exit (3): `s332` `s481` `s482`
- scatter (2): `s491` `vas`
- call per element (1): `s152`
- computed goto (1): `s442`
- sinf and cosf (1): `s451`
- gather and scatter (1): `s4113`

Porting them would only test that loopvec leaves them alone.

To see what loopvec does to the kernels:

```sh
go run . -d ./tsvc/
```

## Coverage

A bare count would mislead, because some kernels should not be vectorized: a
loop with a real dependence between iterations is correct to leave alone.
`testdata/coverage.txt` records one line per kernel, built from `loopvec -json`
(see the root README's "Coverage reporting" section for the JSON format), with
the expectation copied from the kernel's directive so the file reads on its own:

```
# loopvec TSVC coverage: vectorized 22, gaps 70, declined 1, skipped 0 (of 93)
s000	vectorize	yes
s111	vectorize	no	loop step is not i++ (or i-- when counting down)
...
```

A gap is a kernel expected to be vectorized that is not; declined and skipped
kernels left alone are correct.

`TestCoverage` (part of `make tsvc-test` / `make test`) rebuilds `loopvec`
fresh, runs `-json` against this package, and compares the result against
`testdata/coverage.txt`. A kernel that stops vectorizing is a build failure (a
regression). A kernel that starts vectorizing is *also* a build failure, with a
message pointing at the command below, so an improvement gets recorded on
purpose rather than silently drifting:

```sh
make tsvc-coverage-update
```

A kernel expected to be declined or skipped that becomes vectorized fails the
test even under that command: it is a bug, not an improvement. If the new
behavior is intended, change the kernel's `expect` in `kernels.go` first.

Kept separate from `make tsvc-update` (which only regenerates the golden
checksums) on purpose: a coverage change should be reviewed and committed
deliberately, not folded into routine golden regeneration.

## Correctness

Each kernel has a deterministic `Setup`, runs `Reps` times, and its checksum
is checked against a golden produced by the scalar build:

```sh
make tsvc-test
```

This also checks the SIMD build against the same golden, via
`GOEXPERIMENT=simd` and `-toolexec=loopvec-toolexec`.

Goldens live in `testdata/golden_<GOARCH>.json`, one per architecture.

Check the arm64 golden without arm64 hardware, via `qemu-aarch64-static`:

```sh
make tsvc-test-qemu-arm64
```

After a deliberate change to a kernel or its setup, regenerate both goldens:

```sh
make tsvc-update
```

## Benchmarks

```sh
make tsvc-bench
```

Baseline on AMD Ryzen 9 9950X3D (AVX-512), scalar vs. SIMD, for all 93 kernels:

```
goos: linux
goarch: amd64
pkg: github.com/mauri870/loopvec/tsvc
cpu: AMD Ryzen 9 9950X3D 16-Core Processor          
              │     scalar     │                 simd                  │
              │     sec/op     │    sec/op      vs base                │
Kernels/s000      5.981µ ±  2%    1.016µ ±  3%  -83.01% (p=0.000 n=10)
Kernels/s111      3.466µ ±  4%    5.780µ ±  1%  +66.78% (p=0.000 n=10)
Kernels/s1111     8.875µ ±  1%    8.666µ ±  1%   -2.36% (p=0.001 n=10)
Kernels/s112      6.010µ ±  1%    5.974µ ±  4%        ~ (p=0.700 n=10)
Kernels/s1112     5.950µ ±  1%    1.100µ ±  2%  -81.52% (p=0.000 n=10)
Kernels/s113      6.292µ ±  7%    6.744µ ±  6%   +7.18% (p=0.009 n=10)
Kernels/s1113     6.140µ ± 11%    6.118µ ± 10%        ~ (p=0.353 n=10)
Kernels/s114      20.11µ ±  5%    19.52µ ±  1%   -2.96% (p=0.000 n=10)
Kernels/s115      12.92µ ±  2%    11.97µ ±  2%   -7.38% (p=0.000 n=10)
Kernels/s1115     42.77µ ±  1%    48.88µ ±  0%  +14.26% (p=0.000 n=10)
Kernels/s118      69.34µ ±  0%    69.22µ ±  0%        ~ (p=0.143 n=10)
Kernels/s119      32.70µ ±  2%    31.82µ ±  1%   -2.71% (p=0.000 n=10)
Kernels/s1119     33.76µ ±  2%    32.30µ ±  0%   -4.34% (p=0.000 n=10)
Kernels/s121      5.987µ ±  2%    5.961µ ±  1%        ~ (p=0.239 n=10)
Kernels/s122      10.49µ ±  6%    17.05µ ±  6%  +62.47% (p=0.000 n=10)
Kernels/s124      15.79µ ±  2%    15.30µ ±  1%   -3.09% (p=0.001 n=10)
Kernels/s125      43.83µ ±  5%    48.50µ ±  0%  +10.65% (p=0.000 n=10)
Kernels/s127      11.53µ ±  1%    10.12µ ±  1%  -12.20% (p=0.000 n=10)
Kernels/s128      5.322µ ±  3%    5.438µ ±  3%   +2.19% (p=0.043 n=10)
Kernels/s131      6.006µ ±  1%    6.035µ ± 19%        ~ (p=0.838 n=10)
Kernels/s132      141.8n ±  9%    121.7n ±  1%  -14.21% (p=0.000 n=10)
Kernels/s141      18.66µ ±  1%    18.63µ ±  1%        ~ (p=0.393 n=10)
Kernels/s162     11.548µ ±  1%    8.977µ ±  1%  -22.26% (p=0.000 n=10)
Kernels/s171      8.555µ ±  6%   11.476µ ±  0%  +34.15% (p=0.000 n=10)
Kernels/s172     11.471µ ±  1%    9.493µ ±  1%  -17.24% (p=0.000 n=10)
Kernels/s173      3.701µ ±  3%    5.733µ ±  1%  +54.91% (p=0.000 n=10)
Kernels/s174      5.771µ ±  1%    3.928µ ±  9%  -31.93% (p=0.000 n=10)
Kernels/s175      6.788µ ±  1%    7.628µ ±  5%  +12.37% (p=0.000 n=10)
Kernels/s176      74.20m ±  2%    92.56m ±  1%  +24.74% (p=0.000 n=10)
Kernels/s211      20.94µ ±  1%    20.80µ ±  1%        ~ (p=0.247 n=10)
Kernels/s1221     17.03µ ±  0%    17.03µ ±  0%        ~ (p=0.618 n=10)
Kernels/s222      67.63µ ±  0%    67.52µ ±  0%        ~ (p=0.393 n=10)
Kernels/s231      363.2µ ±  0%    363.1µ ±  1%        ~ (p=0.353 n=10)
Kernels/s2233     411.8µ ±  1%    412.1µ ±  1%        ~ (p=0.796 n=10)
Kernels/s235      352.1µ ±  6%    350.3µ ±  3%        ~ (p=0.393 n=10)
Kernels/s241     14.856µ ±  1%    3.592µ ±  1%  -75.82% (p=0.000 n=10)
Kernels/s243     23.654µ ±  2%    5.674µ ±  2%  -76.01% (p=0.000 n=10)
Kernels/s2244     12.70µ ±  6%    12.95µ ±  4%        ~ (p=0.481 n=10)
Kernels/s251     11.238µ ± 16%    2.134µ ±  5%  -81.01% (p=0.000 n=10)
Kernels/s1251    15.635µ ±  3%    3.259µ ±  1%  -79.16% (p=0.000 n=10)
Kernels/s3251     23.06µ ±  3%    23.30µ ±  3%        ~ (p=0.190 n=10)
Kernels/s252     11.478µ ±  0%    7.247µ ±  1%  -36.86% (p=0.000 n=10)
Kernels/s254      9.034µ ±  2%    9.220µ ±  6%        ~ (p=0.089 n=10)
Kernels/s255      9.056µ ±  5%   11.475µ ±  1%  +26.71% (p=0.000 n=10)
Kernels/s257      182.5µ ±  4%    186.6µ ±  4%        ~ (p=0.190 n=10)
Kernels/s271      16.81µ ±  2%    11.49µ ±  3%  -31.61% (p=0.000 n=10)
Kernels/s273      21.46µ ±  3%    21.59µ ±  3%        ~ (p=0.739 n=10)
Kernels/s2275     248.2µ ±  1%    248.9µ ±  2%        ~ (p=0.853 n=10)
Kernels/s276      10.79µ ± 12%    13.19µ ±  4%  +22.16% (p=0.000 n=10)
Kernels/s1279     5.785µ ±  1%    5.938µ ±  1%   +2.64% (p=0.007 n=10)
Kernels/s2711     17.17µ ±  1%    11.78µ ±  2%  -31.40% (p=0.000 n=10)
Kernels/s2712     15.29µ ± 12%    11.62µ ±  1%  -24.00% (p=0.000 n=10)
Kernels/s1281    19.709µ ±  2%    2.832µ ±  3%  -85.63% (p=0.000 n=10)
Kernels/s291      9.817µ ±  2%   11.641µ ±  1%  +18.58% (p=0.000 n=10)
Kernels/s293      5.719µ ±  0%    5.714µ ±  1%        ~ (p=1.000 n=10)
Kernels/s2101     353.2n ±  4%    364.6n ±  3%   +3.21% (p=0.015 n=10)
Kernels/s2102     142.9µ ± 27%    143.8µ ±  4%        ~ (p=0.165 n=10)
Kernels/s311    11199.0n ±  0%    792.8n ±  1%  -92.92% (p=0.000 n=10)
Kernels/s312    16787.5n ±  0%    790.7n ±  2%  -95.29% (p=0.000 n=10)
Kernels/s313     11.252µ ±  0%    1.456µ ±  1%  -87.06% (p=0.000 n=10)
Kernels/s314      7.650µ ±  1%    7.688µ ±  2%        ~ (p=0.075 n=10)
Kernels/s315      12.87µ ±  1%    11.49µ ±  2%  -10.70% (p=0.000 n=10)
Kernels/s316      5.823µ ±  1%    5.780µ ±  1%   -0.74% (p=0.019 n=10)
Kernels/s317      9.700µ ±  0%    9.696µ ±  0%        ~ (p=0.288 n=10)
Kernels/s319      22.62µ ±  0%    22.65µ ±  0%        ~ (p=0.240 n=10)
Kernels/s3111     12.23µ ±  0%    12.26µ ±  1%        ~ (p=0.159 n=10)
Kernels/s3113     13.49µ ±  1%    13.52µ ±  2%        ~ (p=0.342 n=10)
Kernels/s331      7.135µ ±  5%    7.126µ ±  1%        ~ (p=0.362 n=10)
Kernels/s351      6.190µ ±  1%    6.210µ ±  1%        ~ (p=0.448 n=10)
Kernels/s1351     28.67µ ±  1%    28.54µ ±  1%        ~ (p=0.089 n=10)
Kernels/s352      11.28µ ±  0%    11.27µ ±  0%        ~ (p=0.342 n=10)
Kernels/s421      6.022µ ±  3%   11.402µ ±  1%  +89.34% (p=0.000 n=10)
Kernels/s1421    3347.0n ±  3%    752.7n ±  1%  -77.51% (p=0.000 n=10)
Kernels/s422      9.472µ ±  2%    9.506µ ±  1%        ~ (p=0.393 n=10)
Kernels/s423      8.622µ ±  1%    8.980µ ±  3%   +4.16% (p=0.000 n=10)
Kernels/s424      9.179µ ±  2%    8.631µ ±  1%   -5.97% (p=0.000 n=10)
Kernels/s431      5.955µ ±  1%    6.139µ ±  5%   +3.09% (p=0.003 n=10)
Kernels/s441      17.29µ ±  2%    16.58µ ±  4%   -4.13% (p=0.001 n=10)
Kernels/s443      13.23µ ±  6%    11.61µ ±  1%  -12.30% (p=0.000 n=10)
Kernels/s452      11.49µ ±  1%    11.73µ ±  3%   +2.06% (p=0.000 n=10)
Kernels/s453      11.46µ ±  1%    11.45µ ±  1%        ~ (p=0.256 n=10)
Kernels/s4117     11.45µ ±  8%    10.90µ ±  2%        ~ (p=0.247 n=10)
Kernels/va       5809.0n ±  3%    987.5n ±  0%  -83.00% (p=0.000 n=10)
Kernels/vif       8.982µ ±  3%    9.019µ ±  2%        ~ (p=0.912 n=10)
Kernels/vpv       5.968µ ±  2%    1.470µ ±  3%  -75.37% (p=0.000 n=10)
Kernels/vtv       5.956µ ±  2%    1.462µ ±  1%  -75.45% (p=0.000 n=10)
Kernels/vpvtv     9.791µ ±  4%    1.896µ ±  8%  -80.64% (p=0.000 n=10)
Kernels/vpvts     7.353µ ± 10%    1.292µ ±  2%  -82.43% (p=0.000 n=10)
Kernels/vpvpv    10.129µ ±  5%    1.855µ ±  1%  -81.69% (p=0.000 n=10)
Kernels/vtvtv     9.006µ ±  1%    1.958µ ±  5%  -78.26% (p=0.000 n=10)
Kernels/vsumr   11240.5n ±  0%    805.1n ±  7%  -92.84% (p=0.000 n=10)
Kernels/vdotr    11.269µ ±  0%    1.452µ ±  1%  -87.12% (p=0.000 n=10)
Kernels/vbor      762.9n ±  1%    768.6n ±  0%   +0.75% (p=0.011 n=10)
geomean           13.43µ          9.125µ        -32.07%

              │    scalar     │                   simd                    │
              │      B/s      │       B/s        vs base                  │
Kernels/s000    39.87Gi ±  2%    234.68Gi ±  3%   +488.66% (p=0.000 n=10)
Kernels/s111    68.79Gi ±  4%     41.25Gi ±  1%    -40.04% (p=0.000 n=10)
Kernels/s1111   53.73Gi ±  1%     55.03Gi ±  1%     +2.42% (p=0.002 n=10)
Kernels/s112    39.67Gi ±  1%     39.91Gi ±  4%          ~ (p=0.684 n=10)
Kernels/s1112   40.07Gi ±  1%    216.93Gi ±  2%   +441.40% (p=0.000 n=10)
Kernels/s113    37.89Gi ±  6%     35.38Gi ±  6%     -6.63% (p=0.009 n=10)
Kernels/s1113   38.83Gi ± 10%     38.97Gi ±  9%          ~ (p=0.353 n=10)
Kernels/s114    24.28Gi ±  5%     25.02Gi ±  1%     +3.04% (p=0.000 n=10)
Kernels/s115    28.12Gi ±  2%     30.36Gi ±  2%     +7.96% (p=0.000 n=10)
Kernels/s1115   17.12Gi ±  1%     14.99Gi ±  0%    -12.48% (p=0.000 n=10)
Kernels/s118    5.240Gi ±  0%     5.249Gi ±  0%          ~ (p=0.143 n=10)
Kernels/s119    14.93Gi ±  2%     15.35Gi ±  1%     +2.79% (p=0.000 n=10)
Kernels/s1119   14.46Gi ±  2%     15.12Gi ±  0%     +4.54% (p=0.000 n=10)
Kernels/s121    39.83Gi ±  2%     40.00Gi ±  1%          ~ (p=0.247 n=10)
Kernels/s122    22.72Gi ±  5%     13.98Gi ±  6%    -38.45% (p=0.000 n=10)
Kernels/s124    37.75Gi ±  2%     38.96Gi ±  1%     +3.18% (p=0.001 n=10)
Kernels/s125    22.28Gi ±  5%     20.13Gi ±  0%     -9.63% (p=0.000 n=10)
Kernels/s127    51.72Gi ±  1%     58.90Gi ±  1%    +13.90% (p=0.000 n=10)
Kernels/s128    89.61Gi ±  3%     87.69Gi ±  3%     -2.14% (p=0.043 n=10)
Kernels/s131    39.70Gi ±  1%     39.50Gi ± 16%          ~ (p=0.853 n=10)
Kernels/s132    3.322Ti ± 10%     3.873Ti ±  1%    +16.58% (p=0.000 n=10)
Kernels/s141    26.17Gi ±  1%     26.21Gi ±  1%          ~ (p=0.393 n=10)
Kernels/s162    30.97Gi ±  1%     39.84Gi ±  1%    +28.64% (p=0.000 n=10)
Kernels/s171    27.87Gi ±  6%     20.78Gi ±  0%    -25.46% (p=0.000 n=10)
Kernels/s172    20.79Gi ±  1%     25.12Gi ±  1%    +20.84% (p=0.000 n=10)
Kernels/s173    64.42Gi ±  3%     41.59Gi ±  1%    -35.44% (p=0.000 n=10)
Kernels/s174    41.32Gi ±  1%     60.72Gi ±  8%    +46.96% (p=0.000 n=10)
Kernels/s175    35.12Gi ±  1%     31.26Gi ±  4%    -11.01% (p=0.000 n=10)
Kernels/s176    4.935Mi ±  2%     3.958Mi ±  1%    -19.81% (p=0.000 n=10)
Kernels/s211    28.47Gi ±  1%     28.66Gi ±  1%          ~ (p=0.247 n=10)
Kernels/s1221   14.00Gi ±  0%     14.00Gi ±  0%          ~ (p=0.617 n=10)
Kernels/s222    7.051Gi ±  0%     7.063Gi ±  0%          ~ (p=0.393 n=10)
Kernels/s231    1.344Gi ±  0%     1.345Gi ±  1%          ~ (p=0.353 n=10)
Kernels/s2233   1.779Gi ±  1%     1.777Gi ±  1%          ~ (p=0.796 n=10)
Kernels/s235    2.403Gi ±  6%     2.415Gi ±  3%          ~ (p=0.393 n=10)
Kernels/s241    32.10Gi ±  1%    132.76Gi ±  1%   +313.62% (p=0.000 n=10)
Kernels/s243    25.20Gi ±  2%    105.05Gi ±  2%   +316.87% (p=0.000 n=10)
Kernels/s2244   37.55Gi ±  6%     36.83Gi ±  4%          ~ (p=0.481 n=10)
Kernels/s251    42.44Gi ± 14%    223.47Gi ±  5%   +426.59% (p=0.000 n=10)
Kernels/s1251   38.12Gi ±  3%    182.93Gi ±  1%   +379.81% (p=0.000 n=10)
Kernels/s3251   25.85Gi ±  4%     25.58Gi ±  3%          ~ (p=0.190 n=10)
Kernels/s252    31.16Gi ±  0%     49.35Gi ±  1%    +58.38% (p=0.000 n=10)
Kernels/s254    26.39Gi ±  2%     25.86Gi ±  6%          ~ (p=0.089 n=10)
Kernels/s255    26.33Gi ±  4%     20.78Gi ±  1%    -21.08% (p=0.000 n=10)
Kernels/s257    3.328Gi ±  4%     3.256Gi ±  4%          ~ (p=0.190 n=10)
Kernels/s271    21.28Gi ±  2%     31.12Gi ±  3%    +46.22% (p=0.000 n=10)
Kernels/s273    27.78Gi ±  3%     27.61Gi ±  3%          ~ (p=0.739 n=10)
Kernels/s2275   4.872Gi ±  1%     4.859Gi ±  2%          ~ (p=0.853 n=10)
Kernels/s276    44.18Gi ± 11%     36.17Gi ±  4%    -18.14% (p=0.000 n=10)
Kernels/s1279   103.0Gi ±  1%     100.4Gi ±  1%     -2.57% (p=0.007 n=10)
Kernels/s2711   20.83Gi ±  1%     30.37Gi ±  2%    +45.78% (p=0.000 n=10)
Kernels/s2712   23.40Gi ± 11%     30.77Gi ±  1%    +31.52% (p=0.000 n=10)
Kernels/s1281   30.24Gi ±  2%    210.46Gi ±  3%   +595.92% (p=0.000 n=10)
Kernels/s291    24.29Gi ±  2%     20.48Gi ±  1%    -15.67% (p=0.000 n=10)
Kernels/s293    20.84Gi ±  0%     20.86Gi ±  1%          ~ (p=0.971 n=10)
Kernels/s2101   2.025Ti ±  4%     1.962Ti ±  3%     -3.11% (p=0.015 n=10)
Kernels/s2102   1.709Gi ± 36%     1.697Gi ±  4%          ~ (p=0.165 n=10)
Kernels/s311    10.64Gi ±  0%    150.38Gi ±  1%  +1312.74% (p=0.000 n=10)
Kernels/s312    7.101Gi ±  0%   150.769Gi ±  2%  +2023.23% (p=0.000 n=10)
Kernels/s313    21.19Gi ±  0%    163.72Gi ±  1%   +672.65% (p=0.000 n=10)
Kernels/s314    15.58Gi ±  1%     15.51Gi ±  2%          ~ (p=0.075 n=10)
Kernels/s315    9.264Gi ±  1%    10.375Gi ±  2%    +11.99% (p=0.000 n=10)
Kernels/s316    20.47Gi ±  1%     20.63Gi ±  1%     +0.75% (p=0.019 n=10)
Kernels/s319    26.35Gi ±  0%     26.32Gi ±  0%          ~ (p=0.247 n=10)
Kernels/s3111   9.748Gi ±  0%     9.720Gi ±  1%          ~ (p=0.165 n=10)
Kernels/s3113   8.840Gi ±  1%     8.815Gi ±  2%          ~ (p=0.353 n=10)
Kernels/s331    16.71Gi ±  5%     16.73Gi ±  1%          ~ (p=0.353 n=10)
Kernels/s351    57.77Gi ±  1%     57.59Gi ±  1%          ~ (p=0.481 n=10)
Kernels/s1351   12.47Gi ±  1%     12.53Gi ±  1%          ~ (p=0.089 n=10)
Kernels/s352    21.13Gi ±  0%     21.15Gi ±  0%          ~ (p=0.353 n=10)
Kernels/s421    60.34Gi ±  3%     31.87Gi ±  1%    -47.19% (p=0.000 n=10)
Kernels/s1421   71.23Gi ±  3%    316.76Gi ±  1%   +344.69% (p=0.000 n=10)
Kernels/s422    38.36Gi ±  2%     38.22Gi ±  1%          ~ (p=0.393 n=10)
Kernels/s423    42.14Gi ±  1%     40.46Gi ±  3%     -3.99% (p=0.000 n=10)
Kernels/s424    39.59Gi ±  2%     42.10Gi ±  1%     +6.33% (p=0.000 n=10)
Kernels/s431    40.04Gi ±  1%     38.84Gi ±  4%     -2.98% (p=0.003 n=10)
Kernels/s441    27.57Gi ±  2%     28.76Gi ±  4%     +4.31% (p=0.001 n=10)
Kernels/s443    36.03Gi ±  7%     41.09Gi ±  1%    +14.02% (p=0.000 n=10)
Kernels/s452    31.12Gi ±  1%     30.49Gi ±  3%     -2.02% (p=0.000 n=10)
Kernels/s453    20.81Gi ±  1%     20.82Gi ±  1%          ~ (p=0.247 n=10)
Kernels/s4117   41.64Gi ±  9%     43.74Gi ±  2%          ~ (p=0.247 n=10)
Kernels/va      41.04Gi ±  3%    241.42Gi ±  0%   +488.22% (p=0.000 n=10)
Kernels/vif     26.55Gi ±  3%     26.44Gi ±  2%          ~ (p=0.912 n=10)
Kernels/vpv     39.95Gi ±  2%    162.19Gi ±  3%   +305.98% (p=0.000 n=10)
Kernels/vtv     40.03Gi ±  2%    163.07Gi ±  1%   +307.39% (p=0.000 n=10)
Kernels/vpvtv   36.53Gi ±  4%    188.66Gi ±  7%   +416.49% (p=0.000 n=10)
Kernels/vpvts   32.44Gi ±  9%    184.55Gi ±  2%   +468.87% (p=0.000 n=10)
Kernels/vpvpv   35.31Gi ±  6%    192.83Gi ±  1%   +446.12% (p=0.000 n=10)
Kernels/vtvtv   39.71Gi ±  1%    182.71Gi ±  5%   +360.11% (p=0.000 n=10)
Kernels/vsumr   10.61Gi ±  0%    148.07Gi ±  7%  +1296.18% (p=0.000 n=10)
Kernels/vdotr   21.16Gi ±  0%    164.22Gi ±  1%   +676.14% (p=0.000 n=10)
Kernels/vbor    1.228Ti ±  1%     1.219Ti ±  0%     -0.74% (p=0.011 n=10)
geomean         24.74Gi           36.57Gi          +47.82%
```

These numbers are from go1.28rc1 on one core, scalar and SIMD runs interleaved, 10 of each.

Of the 22 kernels loopvec rewrites, 20 (s000, s1112, s241, s243, s251, s1251, s1281, s311,
s312, s313, s1421, va, vpv, vtv, vpvtv, vpvts, vpvpv, vtvtv, vsumr, vdotr) are 75-95% faster.
s421 is rewritten but 89% slower, and the cause is not known. s422 is rewritten and runs at
scalar speed. The other 71 are unchanged source and average 1.00x, though single kernels land
anywhere from 1.7x slower to 1.6x faster, most likely from code placement. `vbor` touches only
256 of the 32000 elements of each array, so its bytes-per-second figure is not meaningful.

## Generated code

`Kernels`, the table driving the tests, is generated from the
`//tsvc:kernel` directive on each kernel in `kernels.go`:

```sh
go generate ./tsvc/...
```

This regenerates `zz_registry.go` (from `internal/tsvcgen`) and
`category_string.go` (from `stringer`). Never edit either by hand.

## License

The kernels, their setup, and their checksums are ports of TSVC_2 source
under the University of Illinois/NCSA license; see [LICENSE-TSVC](LICENSE-TSVC).
