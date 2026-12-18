// Package rewrite rewrites loops identified by the analysis package to use simd.
package rewrite

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/build/constraint"
	"go/format"
	"go/parser"
	"go/token"
	"go/types"
	"sort"
	"strconv"
	"strings"

	"golang.org/x/tools/go/ast/astutil"

	"github.com/mauri870/loopvec/internal/analysis"
	"github.com/mauri870/loopvec/internal/loopir"
)

// Result holds the rewritten file source.
type Result struct {
	Src      []byte
	Rewrites int
	// DefinesHelper is set when Src defines _loopvecOverlap. A package may define
	// it only once, so the caller passes this on to the files after this one.
	DefinesHelper bool
}

// Options controls how File rewrites a source file.
type Options struct {
	// AllowMethods enables rewriting of loops inside methods; see
	// analysis.Analyze for the caveat.
	AllowMethods bool
	// FloatReassoc allows regrouping a floating-point sum or product, which can
	// change the result in the last bits; see loopir.Options.
	FloatReassoc bool
	// HelperDefined says an earlier file of the same package already defines
	// _loopvecOverlap, so this file uses it and does not define it again.
	HelperDefined bool
	// Compiler is set when the source is rewritten inside the build itself
	// (-toolexec). The go command has already selected the file for the current
	// build, so its build constraints are not consulted and no
	// //go:build goexperiment.simd constraint is added.
	Compiler bool
}

// File rewrites all vectorizable loops in src, returning the modified source.
// fset and file must correspond to the parsed src. info must have type
// information populated for the file.
func File(fset *token.FileSet, file *ast.File, info *types.Info, src []byte, opts Options) (Result, error) {
	if !opts.Compiler && HasBuildConstraint(file) {
		return Result{Src: src}, nil
	}
	plans := analysis.Analyze(file, info, analysis.Options{AllowMethods: opts.AllowMethods, FloatReassoc: opts.FloatReassoc})
	if len(plans) == 0 {
		return Result{Src: src}, nil
	}

	tf := fset.File(file.Pos())

	// Collect replacements: map from loop node position to replacement text.
	type replacement struct {
		start token.Pos
		end   token.Pos
		text  string
	}
	var replacements []replacement
	var extraStmts []struct {
		pos  token.Pos
		text string
	}
	needsOverlapHelper := false
	needsSimd := false
	// rewritten holds the functions given a rewritten loop, by their index
	// among the file's function declarations. Rewriting changes only loop
	// bodies and appends the overlap helper, so the indexes stay valid.
	rewritten := map[int]bool{}

	for _, plan := range plans {
		stmtNode := plan.Loop.Node

		repl, pre, err := generateReplacement(plan, fset, len(replacements))
		if err != nil {
			continue
		}
		needsSimd = needsSimd || !plan.Copy

		// The vector code is only right for some inputs. Which, the program decides
		// when it runs, and it runs the loop as it was written for the others.
		origStart, origEnd := tf.Offset(stmtNode.Pos()), tf.Offset(stmtNode.End())
		repl = version(plan, string(src[origStart:origEnd]), repl)
		needsOverlapHelper = needsOverlapHelper || len(plan.Overlaps) > 0
		if usesGoto(file, stmtNode) && pre != "" {
			// A goto may not jump over a variable declaration in its block.
			repl, pre = "{\n"+pre+"\n"+repl+"\n}", ""
		}

		replacements = append(replacements, replacement{
			start: stmtNode.Pos(),
			end:   stmtNode.End(),
			text:  repl,
		})
		for i, fd := range funcDecls(file) {
			if fd.Pos() <= stmtNode.Pos() && stmtNode.End() <= fd.End() {
				rewritten[i] = true
			}
		}
		if pre != "" {
			extraStmts = append(extraStmts, struct {
				pos  token.Pos
				text string
			}{stmtNode.Pos(), pre})
		}
	}

	if len(replacements) == 0 {
		return Result{Src: src}, nil
	}

	// Sort replacements in reverse order so positions stay valid.
	sort.Slice(replacements, func(i, j int) bool {
		return replacements[i].start > replacements[j].start
	})
	sort.Slice(extraStmts, func(i, j int) bool {
		return extraStmts[i].pos > extraStmts[j].pos
	})

	// Apply text replacements to src.
	result := make([]byte, len(src))
	copy(result, src)

	extraIdx := 0
	for _, r := range replacements {
		startOff := tf.Offset(r.start)
		endOff := tf.Offset(r.end)

		// Insert any pre-statements (like broadcast variable declarations) before the loop.
		var preText strings.Builder
		for extraIdx < len(extraStmts) && extraStmts[extraIdx].pos == r.start {
			preText.WriteString(extraStmts[extraIdx].text + "\n")
			extraIdx++
		}

		replacement := preText.String() + r.text
		result = append(result[:startOff], append([]byte(replacement), result[endOff:]...)...)
	}

	// Add simd import if not present. A file whose loops all became copy calls
	// does not use it.
	var err error
	if needsSimd {
		result, err = ensureImport(result, "simd")
		if err != nil {
			return Result{}, err
		}
	}

	definesHelper := needsOverlapHelper && !opts.HelperDefined
	if definesHelper {
		result, err = ensureImport(result, "unsafe")
		if err != nil {
			return Result{}, err
		}
		result = ensureOverlapHelper(result)
	}

	// Add build tag if not present.
	if !opts.Compiler {
		result = ensureBuildTag(result, "goexperiment.simd")
	}

	// Format the result.
	formatted, err := format.Source(result)
	if err != nil {
		return Result{}, fmt.Errorf("format error: %w\nsource:\n%s", err, result)
	}

	// Rename blank identifier parameters to avoid a GOEXPERIMENT=simd
	// compiler bug where _ params in simd-using functions produce
	// "cannot use _ as value or type".
	formatted = fixBlankParams(fset, formatted, rewritten)

	return Result{Src: formatted, Rewrites: len(replacements), DefinesHelper: definesHelper}, nil
}

// HasBuildConstraint reports whether file carries a //go:build or // +build
// line before its package clause. Such files are left untouched.
func HasBuildConstraint(file *ast.File) bool {
	for _, group := range file.Comments {
		if group.Pos() >= file.Package {
			break
		}
		for _, comment := range group.List {
			if constraint.IsGoBuild(comment.Text) || constraint.IsPlusBuild(comment.Text) {
				return true
			}
		}
	}
	return false
}

// version makes the replacement of a loop out of its vector code and its original
// source: the vector code runs if every condition it relies on holds, and the
// original loop otherwise. A panic therefore happens where, and after what, it does
// in the original loop. The vector code first copies the slices the loop reaches
// through a selector into locals.
func version(plan *loopir.Plan, original, vector string) string {
	if len(plan.Hoists) > 0 {
		names := make([]string, len(plan.Hoists))
		srcs := make([]string, len(plan.Hoists))
		for i, h := range plan.Hoists {
			names[i], srcs[i] = h.Name, h.Src
		}
		vector = strings.Join(names, ", ") + " := " + strings.Join(srcs, ", ") + "\n" + vector
	}
	conds := conditions(plan)
	switch {
	case len(conds) > 0:
		return "if " + strings.Join(conds, " && ") + " {\n" + vector + "\n} else {\n" + original + "\n}"
	case len(plan.Hoists) > 0:
		return "{\n" + vector + "\n}"
	}
	return vector
}

// conditions lists what has to hold for the vector code to do what the original loop
// does: no pointer it reaches a slice through is nil, no stored slice shares memory with
// another slice of the loop, the loop runs forward over indexes that are not negative,
// and every slice is long enough for every index it is used at. None can panic when
// those before it hold. Only the arguments of the overlap checks can overflow, and then
// one of the conditions after them does not hold.
//
// The overlap checks are calls. After a call in an && chain the compiler keeps the
// outcome in a variable, and no longer knows what the conditions before it say. The
// vector loop needs the lengths to go without bounds checks, so they come last.
//
// The range also covers a limit that is one more than the loop's own last index
// (i <= n-1). If n-1 wraps around, n is the smallest int, and the original loop runs.
func conditions(plan *loopir.Plan) []string {
	var conds []string
	// Evaluating the limit already goes through the pointers of its own slice.
	checked := map[string]bool{}
	if plan.TripRef != nil {
		for _, pointer := range plan.TripRef.Pointers {
			checked[pointer] = true
		}
	}
	for _, access := range plan.Checked {
		for _, pointer := range access.Ref.Pointers {
			if !checked[pointer] {
				checked[pointer] = true
				conds = append(conds, pointer+" != nil")
			}
		}
	}
	// Two slices that share memory at an offset make the scalar loop carry values
	// from one iteration to a later one. LLVM, GCC and HotSpot's C2 also compare
	// address ranges before a loop they cannot prove free of that.
	for _, pair := range plan.Overlaps {
		args := pair[0].Text() + ", " + pair[1].Text()
		if plan.Bound != "" || plan.Start != "0" {
			// The loop runs over part of the slices: compare what it touches.
			aLo, aHi := window(plan, pair[0])
			bLo, bHi := window(plan, pair[1])
			args = strings.Join([]string{args, aLo, aHi, bLo, bHi}, ", ")
		}
		conds = append(conds, "!_loopvecOverlap("+args+")")
	}
	_, err := strconv.ParseInt(plan.Start, 10, 64)
	literalStart := err == nil
	if !literalStart {
		conds = append(conds, operand(plan.Start)+" >= 0")
	}
	if !plan.NonEmpty && (plan.Start != "0" || plan.TripRef == nil) {
		conds = append(conds, plan.Limit+" > "+plan.Start)
	}
	for _, access := range plan.Checked {
		length := "len(" + access.Ref.Text() + ")"
		if access.Off == "" {
			if plan.TripRef == nil || access.Ref.Obj != plan.TripRef.Obj {
				conds = append(conds, plan.Limit+" <= "+length)
			}
			continue
		}
		switch off, err := strconv.ParseInt(access.Off, 10, 64); {
		case err != nil:
			lowest := "0"
			if plan.Start != "0" {
				lowest = "-" + operand(plan.Start)
			}
			conds = append(conds, access.Off+" >= "+lowest, access.Off+" <= "+length+"-"+operand(plan.Limit))
		case off > 0:
			conds = append(conds, plan.Limit+" <= "+length+"-"+access.Off)
		default:
			// A literal start below the distance was rejected.
			if !literalStart {
				conds = append(conds, operand(plan.Start)+" >= "+access.Off[1:])
			}
			conds = append(conds, operand(plan.Limit)+access.Off+" <= "+length)
		}
	}
	return conds
}

// usesGoto reports whether the function declaration of file around node has a goto.
func usesGoto(file *ast.File, node ast.Node) bool {
	found := false
	for _, fd := range funcDecls(file) {
		if fd.Pos() > node.Pos() || node.End() > fd.End() {
			continue
		}
		ast.Inspect(fd, func(n ast.Node) bool {
			if branch, ok := n.(*ast.BranchStmt); ok && branch.Tok == token.GOTO {
				found = true
			}
			return !found
		})
	}
	return found
}

// window is the range of indexes of ref the loop touches, as source text: from
// the first iteration plus the lowest offset it is accessed at to the limit plus
// the highest. A loop over part of a slice then does not conflict with another
// slice that overlaps only the rest of it.
func window(plan *loopir.Plan, ref *loopir.Ref) (lo, hi string) {
	lowest, highest := 0, 0
	var variable []string
	for _, access := range plan.Checked {
		if access.Ref.Obj != ref.Obj || access.Off == "" {
			continue
		}
		if v, err := strconv.Atoi(access.Off); err == nil {
			lowest, highest = min(lowest, v), max(highest, v)
		} else {
			variable = append(variable, access.Off)
		}
	}
	if len(variable) == 0 {
		return addOffset(plan.Start, offsetText(lowest)), addOffset(plan.Limit, offsetText(highest))
	}
	lowArgs := strings.Join(append([]string{strconv.Itoa(lowest)}, variable...), ", ")
	highArgs := strings.Join(append([]string{strconv.Itoa(highest)}, variable...), ", ")
	return addOffset(plan.Start, "min("+lowArgs+")"), addOffset(plan.Limit, "max("+highArgs+")")
}

// offsetText is v as an offset for addOffset, "" for zero.
func offsetText(v int) string {
	if v == 0 {
		return ""
	}
	return strconv.Itoa(v)
}

// overlapHelperSrc is _loopvecOverlap's source, appended once per rewritten
// file that needs it.
const overlapHelperSrc = `
func _loopvecOverlap[T any](a, b []T, window ...int) bool {
	aLo, aHi, bLo, bHi := 0, len(a), 0, len(b)
	if len(window) == 4 {
		aLo, aHi, bLo, bHi = window[0], window[1], window[2], window[3]
	}
	if aLo >= aHi || bLo >= bHi {
		return false
	}
	size := unsafe.Sizeof(a[0])
	aBase := uintptr(unsafe.Pointer(unsafe.SliceData(a)))
	bBase := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	aStart, aEnd := aBase+uintptr(aLo)*size, aBase+uintptr(aHi)*size
	bStart, bEnd := bBase+uintptr(bLo)*size, bBase+uintptr(bHi)*size
	return aStart < bEnd && bStart < aEnd
}
`

// ensureOverlapHelper appends _loopvecOverlap's definition to src if not
// already present.
func ensureOverlapHelper(src []byte) []byte {
	if bytes.Contains(src, []byte("func _loopvecOverlap")) {
		return src
	}
	return append(src, []byte(overlapHelperSrc)...)
}

// fixBlankParams renames blank identifier (_) function parameters in src to
// _p0, _p1, … to work around a GOEXPERIMENT=simd compiler bug
// (golang/go#81844, fixed in go1.28rc1, so this can be removed):
// blank params in functions that contain simd code cause the SIMD lowering
// pass to emit "cannot use _ as value or type". Only the functions loopvec
// rewrote, given by their funcDecls index in rewritten, are renamed: they
// mention no name that begins with an underscore, so the new names cannot
// capture anything, while in another function a _p0 parameter could hide a
// package-level _p0.
func fixBlankParams(fset *token.FileSet, src []byte, rewritten map[int]bool) []byte {
	file, err := parser.ParseFile(fset, "", src, parser.ParseComments)
	if err != nil {
		return src
	}

	counter := 0
	changed := false
	for i, fd := range funcDecls(file) {
		if fd.Type.Params == nil || !rewritten[i] {
			continue
		}
		for _, field := range fd.Type.Params.List {
			for _, name := range field.Names {
				if name.Name == "_" {
					name.Name = fmt.Sprintf("_p%d", counter)
					counter++
					changed = true
				}
			}
		}
	}

	if !changed {
		return src
	}

	var buf bytes.Buffer
	if err := format.Node(&buf, fset, file); err != nil {
		return src
	}
	return buf.Bytes()
}

// funcDecls returns the function declarations of file in source order.
func funcDecls(file *ast.File) []*ast.FuncDecl {
	var fds []*ast.FuncDecl
	for _, decl := range file.Decls {
		if fd, ok := decl.(*ast.FuncDecl); ok {
			fds = append(fds, fd)
		}
	}
	return fds
}

// ensureImport adds an import of path to the source if not already present.
func ensureImport(src []byte, path string) ([]byte, error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "", src, parser.ParseComments)
	if err != nil {
		return nil, err
	}
	astutil.AddImport(fset, file, path)
	var buf bytes.Buffer
	if err := format.Node(&buf, fset, file); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// ensureBuildTag adds //go:build goexperiment.simd to the file if not already present.
func ensureBuildTag(src []byte, tag string) []byte {
	s := string(src)
	constraint := "//go:build " + tag
	if strings.Contains(s, constraint) {
		return src
	}
	// Insert after the package declaration line.
	idx := strings.Index(s, "package ")
	if idx < 0 {
		return src
	}
	// Find end of that line.
	nl := strings.Index(s[idx:], "\n")
	if nl < 0 {
		return src
	}
	insertAt := idx + nl + 1
	return []byte(s[:insertAt] + "\n" + constraint + "\n" + s[insertAt:])
}
