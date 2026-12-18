# Upstream bugs

loopvec rewrites code to use `GOEXPERIMENT=simd`, which is new, so most of what it hits
is in the Go toolchain. This file lists the Go issues that affect loopvec. "tip" means
gotip, "1.27.4" is the release toolchain loopvec is tested against.

| Issue | Status | Affects | loopvec's answer |
|---|---|---|---|
| [#80146](https://github.com/golang/go/issues/80146) `prove` misses facts that hold on every path into a block | open | the scalar loop that ends a reduction keeps its bounds checks, so short reductions are slower | none; the loop is correct, only slower on short input |
| [#80657](https://github.com/golang/go/issues/80657) simd in a method: internal compiler error | closed, fixed on tip (CL 839405), still crashes on 1.27.4 | `-methods` | methods are skipped unless `-methods` is passed |
| [#80835](https://github.com/golang/go/issues/80835) legacy SSE encodings in functions using simd cause AVX-SSE transition penalties | open, fix pending (CLs 825145, 825146, in tip) | speed of any scalar float code that runs after a rewritten loop, in the same function or another | none yet; the portable `simd` package has no `ClearAVXUpperBits` |
| [#81844](https://github.com/golang/go/issues/81844) blank identifier parameters rejected | fixed on tip (CL 841145) | every rewrite of a function with a `_` parameter | the generated file renames them `_p0`, `_p1`, ... |
| [#81845](https://github.com/golang/go/issues/81845) calls left unresolved when inlined into a package initializer | closed as a duplicate of [#80689](https://github.com/golang/go/issues/80689), which is fixed on tip; still fails on 1.27.4 | loops in package-level `var x = func() {...}()` | not rewritten (the generated initializer fails to link), see `package_initializer_no_rewrite.txt` and `toolexec_package_initializer.txt` |
| [#81846](https://github.com/golang/go/issues/81846) `Float32s.Neg` rebuilds its sign constant every iteration | open | speed of negation loops | none; the loop is correct, only slower than it should be |
| [#81847](https://github.com/golang/go/issues/81847) `GOEXPERIMENT=simd` alone slows async preemption on AVX-512 | closed, fixed on tip (re-landed as 29d9d6662b), still reproduces on 1.27.4 | any benchmark comparing a scalar and a simd build | benchmark with `GODEBUG=asyncpreemptoff=1` on 1.27.4 |
| [#82001](https://github.com/golang/go/issues/82001) emulated `Load{Float64,Int64,Uint64}sPart` return `len(s)` | open | generated loops under `GODEBUG=simd=0` | none; the loops use the count `Load*Part` returns, as the package documents |
| [#82002](https://github.com/golang/go/issues/82002) `Min` and `Max` on floats differ from Go's for NaN and -0 | open | float `min`/`max` | not rewritten (`float min and max differ from Go's ...`) |
| [#82744](https://github.com/golang/go/issues/82744) `AndNot` fused into `VPTERNLOG` swaps its operands | closed, fixed on tip (CL 862026), wrong on 1.27.4 | results of `&^` together with another bitwise operation on signed integers, at 512 bits | not rewritten (`the compiler miscompiles these bitwise operations ...`) |
| [#82745](https://github.com/golang/go/issues/82745) `VPTERNLOG` with a memory operand does not assemble | closed, fixed on tip (CL 865181), fails on 1.27.4 | reductions with several bitwise operations on signed integers | not rewritten, same reason |
| [#81880](https://github.com/golang/go/issues/81880) the dispatcher drops `...` when it forwards a variadic parameter | closed, fixed on tip, fails on 1.27.4 | loops in functions with a variadic parameter | not rewritten, see `variadic_no_rewrite.txt` |
| [#84077](https://github.com/golang/go/issues/84077) two `init` functions that use simd declare `init@simd0` twice | closed, fixed on tip (CL 874281), fails on 1.27.4 and go1.28rc1 | loops in `init` and `_` | not rewritten, see `init_no_rewrite.txt` |

## #80146: bounds checks in reduction tails

A reduction ends with `for i := _i; i < len(a); i++`, for the elements left after the vector
loop. The compiler does not know there that `_i` is not negative, on 1.27.4 and tip, and
checks every `a[i]`. The issue proposes to rework the `prove` pass and describes the same
kinds of miss; that this case is one of them is loopvec's reading. Comparing as `uint`
removes the check and saves about 1 to 5 ns on most sums and dot products of fewer than 64
elements, but those can still be slower than the scalar loop, so loopvec does not do it.

## #80657: simd in a method

A function with a receiver that contains simd code failed to compile with
`internal compiler error: missing Types entry`. loopvec does not rewrite loops in methods
by default; `-methods` turns it on. The fix is on tip. On 1.27.4 the crash is still there,
and `flag_methods_ice.txt` pins it, so that test starts failing when the pinned toolchain
gets the fix. Reported by someone else; the fix is [CL 839405](https://go.dev/cl/839405).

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
benchmark the whole function, not the loop. This is separate from #81847: it reproduces with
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

## #81844: blank identifier parameters

`func f(_ int, v []float32)` with simd code in the body was rejected by the compiler with
`cannot use _ as value or type`. loopvec renames blank parameters in the generated simd
file. Once the minimum toolchain has [CL 841145](https://go.dev/cl/841145) the renaming
can be removed.

## #81845 and #80689: simd in a package initializer

A simd call that the compiler inlines into a package-level variable initializer leaves the
link unresolved. The Go team tracked it as
[#80689](https://github.com/golang/go/issues/80689), fixed on tip by `01ec31ee83` ("handle
simd-dependent package-var initializers") and `53e6890653` (init order). loopvec still leaves
loops in initializers alone, since 1.27.4 has neither; that can change once the minimum
toolchain has them.

## #81846: `Neg` rebuilds a constant

The sign-bit mask for `Float32s.Neg` is materialized inside the loop on every iteration
instead of once before it. Negation loops are correct but slower than a hoisted constant
would make them.

## #81847: the preemption tax

`GOEXPERIMENT=simd` changes `runtime.asyncPreempt` to save the whole vector register file
on AVX-512 machines, even in a binary with no simd code. Loops loopvec does not rewrite
become several times slower and much noisier. Set `GODEBUG=asyncpreemptoff=1` when
comparing a scalar and a simd build; otherwise the rows that were not rewritten look like
regressions.

Tip saves only the vector registers in use since `29d9d6662b` (CL 866025, re-landed after
a first version was reverted). On tip `2f2558f561` (2026-11-26) a scalar `Scan` loop in a
binary built with `GOEXPERIMENT=simd` takes 531 to 540 ns, against 530 to 554 ns with
`GODEBUG=asyncpreemptoff=1`; before the fix it took 1.3 to 1.4 us. The setting is still
needed with 1.27.4.

## #82001: emulated partial loads

With `GODEBUG=simd=0` the emulated `Load{Float64,Int64,Uint64}sPart` return `len(s)`
instead of the number of elements loaded. loopvec's loops advance by that count (the loop
shape the `simd` package documents), so in that mode a copy of ten `float64`s produces
`[1 2 0 0 0 0 0 0 0 0]` instead of the input. The hardware-backed mode gives the right
answer.

## #82002: float `Min` and `Max`

On amd64 `Float32s.Min` and `Max` are the hardware instruction, which returns the second
operand for a NaN and does not order -0 below +0. Go's `min` and `max` propagate the NaN
and order the zeros, and arm64 matches Go. loopvec does not rewrite float `min`/`max`
because the result would depend on the machine.

## #82744 and #82745: fused bitwise operations

At 512 bits the compiler fuses two bitwise operations on a signed element type into one
`VPTERNLOG`. `(a &^ b) ^ c` then computes `(b &^ a) ^ c`, without a diagnostic, also when a
temporary holds the first result. If the fused instruction reads its operand from memory, as
in `x ^= a[i] ^ b[i]` with full loads, it does not assemble and the build fails.
loopvec does not rewrite a loop over signed integers that has several bitwise operations
and either an `&^` or a fold among them. Unsigned integers are not fused. See
`ternary_logic_no_rewrite.txt`; the check can be removed once the minimum toolchain has both
fixes.

## Not a bug: vet and the language version of `simd`

On tip, `go vet` (which `go test` runs) reports `simd.LoadFloat32sPart requires go1.28 or
later (file is go1.27)` for a rewritten file in a module whose go directive is older than
1.28. `go build` accepts the same code. Raise the directive, or pass `-vet=off` to `go test`.
`readme_workflow.txt` does the latter on tip. 1.27.4 does not have the check.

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

## #81880: variadic parameters

The simd clone of a function takes the variadic parameter as a slice, and the dispatcher
the compiler writes forwarded it without the `...`: `cannot use opts (variable of type
[]string) as string value in argument to Scale@simd0`. loopvec does not rewrite loops in
a function with a variadic parameter. The fix is on tip; once the minimum toolchain has
it, remove the rule (`skipReason`) and `variadic_no_rewrite.txt`.

## #84077: clones of init and _ declared twice

The clone of a function is named after it, with `@simd0` added. A package can have any
number of functions named `init` or `_`, so two rewritten loops in them gave
`init@simd0 redeclared in this block`. Tip is fixed for both, `init` by CL 874281, which
is not in go1.28rc1. On 1.27.4 both fail, so loopvec does not rewrite loops in these functions. A loop in
`init` runs once, so little is lost. Once the minimum toolchain has the fix, remove the
rule (`skipReason`) and `init_no_rewrite.txt`.
