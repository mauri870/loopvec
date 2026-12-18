# Upstream bugs

loopvec rewrites code to use `GOEXPERIMENT=simd`, which is new, so most of what it hits
is in the Go toolchain. This file lists the Go issues that affect loopvec. "tip" means
gotip, "rc1" is go1.28rc1, the oldest toolchain loopvec supports and the one it is tested
against.

| Issue | Status | Affects | loopvec's answer |
|---|---|---|---|
| [#80146](https://github.com/golang/go/issues/80146) `prove` misses facts that hold on every path into a block | open | the scalar loop that ends a reduction keeps its bounds checks, so short reductions are slower | none; the loop is correct, only slower on short input |
| [#80835](https://github.com/golang/go/issues/80835) legacy SSE encodings in functions using simd cause AVX-SSE transition penalties | open, fix pending (CLs 825145, 825146, in tip) | speed of any scalar float code that runs after a rewritten loop, in the same function or another | none yet; the portable `simd` package has no `ClearAVXUpperBits` |
| [#81845](https://github.com/golang/go/issues/81845) calls left unresolved when inlined into a package initializer | closed as a duplicate of [#80689](https://github.com/golang/go/issues/80689), which is fixed in rc1 | loops in package-level `var x = func() {...}()` | not rewritten (the generated initializer fails to link), see `package_initializer_no_rewrite.txt` and `toolexec_package_initializer.txt` |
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

The compiler emits legacy (non-VEX) SSE encodings for scalar float code and never a
`VZEROUPPER`, so scalar code that runs while the upper halves of the vector registers are
dirty pays a penalty. The issue reports it for legacy instructions inside functions that use
the intrinsics, and the pending CLs use VEX encodings in functions where AVX is present.
loopvec meets a broader case that those CLs do not obviously cover: a rewritten loop leaves
the state dirty, and the scalar float code that follows, in the same function or in a
function that calls it, has no AVX in it to key on.

Measured on an AMD Ryzen 9 9950X3D with a vector loop followed by a scalar min/max scan,
pinned to one core with `GODEBUG=asyncpreemptoff=1`: the pair costs 1.5x (go1.27.1) to 2.4x
(tip, which already has the two VEX CLs) what its parts cost, at 256 and 512 bits, and
exactly the sum of the parts once `archsimd.ClearAVXUpperBits()` runs between them. The
vector loop itself was 7.6x faster than the scalar one, so a function that is mostly the
vector loop still wins and one that is mostly scalar float code around it can lose. Only
`simd/archsimd` (amd64) has `ClearAVXUpperBits`, not the portable `simd`, so loopvec has no
portable way to clear the state. When comparing a function before and after a rewrite,
benchmark the whole function, not the loop. This is separate from
[#81847](https://github.com/golang/go/issues/81847), fixed in go1.28: it reproduces with
async preemption off. It is unchanged on tip `2f2558f561` (2026-11-26): the scalar `Scan`
after a 64-element vector fill still takes 1.46 us against 0.55 us alone at `GOAMD64=v1`
(1.42 against 0.53 at `v3`), and 0.55 us with `ClearAVXUpperBits()` after the fill.

Two more things from loopvec's runs, also on the 9950X3D. `GOAMD64=v3` does not remove the
penalty: the compiler still emits legacy SSE for scalar float code, except where it fuses a
multiply-add into a VEX `VFMADD231SD`. And `ClearAVXUpperBits()` costs nothing measurable
after a loop that stays in vectors (4096 `float32` adds, 255.3 against 254.0 ns). On real
code, one rewritten `work[i] = 1` fill in gonum's `Dlantb` made the scalar loops after it 7x
slower (420 to 2917 us), and the clear brought it back to 409 us.

Others have measured Intel in the issue thread: Skylake-X pays 2x to 3x on scalar code after
an AVX-512 kernel, and on Sapphire Rapids and Granite Rapids a kernel that reloads with
legacy SSE loses about 15 points of peak until the clear is added. The same thread reports
`ClearAVXUpperBits()` at the return of every short leaf function costing about 0.8 ns per
call, so inserting it unconditionally is not free. loopvec does not emit it yet; it is
amd64-only and would need an arch-tagged helper.

## #81845 and #80689: simd in a package initializer

A simd call that the compiler inlines into a package-level variable initializer leaves the
link unresolved. The Go team tracked it as
[#80689](https://github.com/golang/go/issues/80689), fixed on tip by `01ec31ee83` ("handle
simd-dependent package-var initializers") and `53e6890653` (init order). loopvec still leaves
loops in initializers alone. rc1 has both commits, so that can change.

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
