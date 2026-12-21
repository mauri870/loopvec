# Upstream bugs

loopvec rewrites code to use `GOEXPERIMENT=simd`, which is new, so most of what it hits
is in the Go toolchain. This file lists the Go issues that affect loopvec. "tip" means
gotip, "rc1" is go1.28rc1, the oldest toolchain loopvec supports and the one it is tested
against.

| Issue | Status | Affects | loopvec's answer |
|---|---|---|---|
| [#80146](https://github.com/golang/go/issues/80146) `prove` misses facts that hold on every path into a block | open | the scalar loop that ends a reduction keeps its bounds checks, so short reductions are slower | none; the loop is correct, only slower on short input |
| [#80835](https://github.com/golang/go/issues/80835) legacy SSE encodings in functions using simd cause AVX-SSE transition penalties | open | scalar float code that follows a rewritten loop in the same function | none; the portable `simd` package has no `ClearAVXUpperBits` |
| [#81846](https://github.com/golang/go/issues/81846) `Float32s.Neg` rebuilds its sign constant every iteration | open | speed of negation loops | none; the loop is correct, only slower than it should be |
| [#82002](https://github.com/golang/go/issues/82002) `Min` and `Max` on floats differ from Go's for NaN and -0 | open | float `min`/`max` | not rewritten (`float min and max differ from Go's ...`) |
| [#84077](https://github.com/golang/go/issues/84077) two `init` functions that use simd declare `init@simd0` twice | closed, fixed on tip (CL 874281), fails on rc1 | loops in `init` | not rewritten, see `init_no_rewrite.txt` |

## #80146: bounds checks in reduction tails

A reduction ends with `for i := _i; i < len(a); i++`, for the elements left after the vector
loop. The compiler does not know there that `_i` is not negative, on tip, and
checks every `a[i]`. The issue proposes to rework the `prove` pass and describes the same
kinds of miss; that this case is one of them is loopvec's reading. Comparing as `uint`
removes the check and saves about 1 to 5 ns on most sums and dot products of fewer than 64
elements, but those can still be slower than the scalar loop, so loopvec does not do it.

## #80835: legacy SSE after vector code

The compiler emits legacy (non-VEX) SSE encodings for most scalar float code, and on many
CPUs that code pays a penalty while the upper halves of the vector registers are dirty.
Since go1.28rc1 it emits `VZEROUPPER` before calls and returns in functions that use vectors
wider than 128 bits (CL 869767 and 869768), so a rewritten loop no longer slows its callers
or the functions it calls. Nothing clears the state between a vector loop and scalar code
that follows it in the same function, and loopvec writes the vector loop in place.

Measured on an AMD Ryzen 9 9950X3D, on go1.28rc1 and on tip `215c4c3e56` (2026-12-21),
with a 64-element `float64` fill that loopvec rewrote and a sum of squares over 1440
elements that it did not:

| | time |
|---|---|
| sum alone | 501 ns |
| fill in one function, sum in another | 507 ns |
| fill and sum in the same function | 1304 ns |
| same function, with `archsimd.ClearAVXUpperBits()` after the fill | 502 ns |

How much it costs depends on the scalar code: a min scan in place of the sum took 528 ns
after the fill and 505 ns in the scalar build. `ClearAVXUpperBits` is in `simd/archsimd`
(amd64), not in the portable `simd`, so loopvec has no portable way to clear the state.
When comparing a function before and after a rewrite, benchmark the whole function, not the
loop.

## #81846: `Neg` rebuilds a constant

The sign-bit mask for `Float32s.Neg` is materialized inside the loop on every iteration
instead of once before it. Negation loops are correct but slower than a hoisted constant
would make them.

## #82002: float `Min` and `Max`

On amd64 `Float32s.Min` and `Max` are the hardware instruction, which returns the second
operand for a NaN and does not order -0 below +0. Go's `min` and `max` propagate the NaN
and order the zeros, and arm64 matches Go. loopvec does not rewrite float `min`/`max`
because the result would depend on the machine.

## Not a bug: vet and the language version of `simd`

`go vet` (which `go test` runs) reports `simd.LoadFloat32sPart requires go1.28 or later`
for a rewritten file in a module whose go directive is older than 1.28. `go build` accepts
the same code. Raise the directive, or pass `-vet=off` to `go test`.

## Not a bug: the compiler's export data is private

On a toolchain that has [#79427](https://github.com/golang/go/issues/79427) ("decouple
export data formats used by compiler and x/tools"), the archives the go command hands the
compiler are in a compiler-private format, and the standard library's importer refuses to
read it (`binary export format "p" is unsupported (compiler private)`). That is intended:
there is no supported way to read the compiler's own format. `loopvec-toolexec` used to
type-check from those archives, so on such a toolchain it kept every source and rewrote
nothing.

It now notices the private format and reads the export data `go list -export` writes for
tools instead (one lookup per package, shared through the build's work directory). The
compiler still needs its own archives for `simd`, which `go list -export` no longer
returns; the wrapper gets them by running that command with `TESTGO_EXPORT_ARCHIVE=1`, a
switch in the go command meant for its own tests. If a toolchain drops it, the lookup
fails and the package is compiled as it was, so a build never fails because of it.
Turning the `golistexportnewformat` experiment off does not work instead: it changes the
object header and the compiler rejects the archives.

## #84077: clones of init declared twice

The clone of a function is named after it, with `@simd0` added. A package can have any
number of functions named `init` or `_`, so two rewritten loops in them gave
`init@simd0 redeclared in this block`. Tip is fixed for both, `init` by CL 874281, which
is not in rc1. On rc1 `init` still fails and `_` does not, so loopvec does
not rewrite loops in `init`. A loop there runs once, so little is lost. Once the minimum toolchain has the fix, remove the
rule (`skipReason`) and `init_no_rewrite.txt`.
