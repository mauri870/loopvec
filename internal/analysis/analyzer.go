// Package analysis detects loops that can be vectorized using the simd package.
package analysis

import (
	"go/ast"
	"go/types"
	"slices"

	"github.com/mauri870/loopvec/internal/loopir"
)

// Options controls what Analyze and AnalyzeExplain accept.
type Options struct {
	// AllowMethods enables loops inside methods; see Analyze.
	AllowMethods bool
	// FloatReassoc allows regrouping a floating-point sum or product; see
	// loopir.Options.
	FloatReassoc bool
}

// Plan returns the planning options o implies.
func (o Options) Plan() loopir.Options {
	return loopir.Options{FloatReassoc: o.FloatReassoc}
}

// Analyze walks a file's AST and returns a plan for every vectorizable loop.
//
// Only loops inside function bodies are considered. A loop in a package-level
// variable initializer, such as var t = func() []byte { ... }(), runs as part
// of the compiler-generated package initializer, where the simd operations are
// not resolved and the program fails to link.
//
// Loops in a function named init or _, and in a function with a variadic
// parameter, are skipped too (see skipReason).
//
// When allowMethods is false, loops inside methods (functions with a receiver)
// are skipped because GOEXPERIMENT=simd has a compiler bug with method bodies
// in simd-tagged files (https://github.com/golang/go/issues/80657).
// Pass allowMethods=true only when using a toolchain that has the fix
// (Go 1.28+ / gotip with CL 839405).
func Analyze(file *ast.File, info *types.Info, opts Options) []*loopir.Plan {
	var plans []*loopir.Plan
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Body == nil || skipReason(fn, opts) != "" {
			continue
		}
		results := loopir.NamedResults(fn, info)
		reserved := loopir.UsesReservedNames(fn)
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			if stmt, ok := n.(ast.Stmt); ok {
				if plan, _ := analyzeLoop(stmt, info, info.Scopes[file], results, reserved, opts.Plan()); plan != nil {
					plans = append(plans, plan)
				}
			}
			return true
		})
	}
	return plans
}

// skipReason returns why no loop in fn is considered, or "" when they are.
func skipReason(fn *ast.FuncDecl, opts Options) loopir.Reason {
	switch {
	case fn.Recv != nil && !opts.AllowMethods:
		return loopir.ReasonMethodSkipped
	case fn.Recv == nil && (fn.Name.Name == "init" || fn.Name.Name == "_"):
		return loopir.ReasonInitSkipped
	case fn.Type.Params != nil && slices.ContainsFunc(fn.Type.Params.List, func(f *ast.Field) bool {
		_, ok := f.Type.(*ast.Ellipsis)
		return ok
	}):
		return loopir.ReasonVariadicSkipped
	}
	return ""
}

// analyzeLoop lowers stmt, which must be a for or range statement, and plans
// it. It returns the reason when the loop is not vectorizable. reserved is set
// when the enclosing function uses a name that begins with an underscore (see
// loopir.UsesReservedNames); file is the scope of the file stmt is in.
func analyzeLoop(stmt ast.Stmt, info *types.Info, file *types.Scope, results map[types.Object]bool, reserved bool, plan loopir.Options) (*loopir.Plan, loopir.Reason) {
	switch stmt.(type) {
	case *ast.RangeStmt, *ast.ForStmt:
	default:
		return nil, ""
	}
	loop, reason := loopir.Lower(stmt, info, results)
	if reason != "" {
		return nil, reason
	}
	p, reason := loopir.NewPlan(loop, plan)
	if p == nil {
		return nil, reason
	}
	// The names are checked last, so that a loop that cannot be vectorized
	// anyway keeps the reason that matters.
	if reserved {
		return nil, loopir.ReasonReservedName
	}
	var scope *types.Scope
	if file != nil {
		scope = file.Innermost(stmt.Pos())
	}
	// Only the scalar loop that finishes a reduction declares the loop's variables
	// again; the code for any other loop does not.
	if loopir.ShadowsEmittedName(scope, stmt.Pos()) || p.Full && loopir.HeaderShadowsName(stmt) {
		return nil, loopir.ReasonShadowedName
	}
	return p, reason
}
