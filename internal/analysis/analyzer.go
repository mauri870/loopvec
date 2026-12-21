// Package analysis detects loops that can be vectorized using the simd package.
package analysis

import (
	"go/ast"
	"go/types"

	"github.com/mauri870/loopvec/internal/loopir"
)

// Options controls what Analyze and AnalyzeExplain accept.
type Options struct {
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
// Only loops inside function declarations are considered. A loop in a
// package-level variable initializer, such as var t = func() []byte { ... }(),
// runs once at program start and is left alone.
//
// Loops in a function named init are skipped too (see skipReason).
func Analyze(file *ast.File, info *types.Info, opts Options) []*loopir.Plan {
	var plans []*loopir.Plan
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Body == nil || skipReason(fn) != "" {
			continue
		}
		results := loopir.NamedResults(fn, info)
		reserved := loopir.UsesReservedNames(fn)
		labeled := labeledStmts(fn)
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			if stmt, ok := n.(ast.Stmt); ok {
				if plan, _ := analyzeLoop(stmt, info, info.Scopes[file], results, reserved, labeled[stmt], opts.Plan()); plan != nil {
					plans = append(plans, plan)
				}
			}
			return true
		})
	}
	return plans
}

// skipReason returns why no loop in fn is considered, or "" when they are.
func skipReason(fn *ast.FuncDecl) loopir.Reason {
	if fn.Recv == nil && fn.Name.Name == "init" {
		return loopir.ReasonInitSkipped
	}
	return ""
}

// labeledStmts returns the statements of fn that carry a label.
func labeledStmts(fn *ast.FuncDecl) map[ast.Stmt]bool {
	labeled := map[ast.Stmt]bool{}
	ast.Inspect(fn, func(n ast.Node) bool {
		if l, ok := n.(*ast.LabeledStmt); ok {
			labeled[l.Stmt] = true
		}
		return true
	})
	return labeled
}

// analyzeLoop lowers stmt, which must be a for or range statement, and plans
// it. It returns the reason when the loop is not vectorizable. reserved is set
// when the enclosing function uses a name that begins with an underscore (see
// loopir.UsesReservedNames); labeled when stmt has a label; file is the scope of
// the file stmt is in.
func analyzeLoop(stmt ast.Stmt, info *types.Info, file *types.Scope, results map[types.Object]bool, reserved, labeled bool, plan loopir.Options) (*loopir.Plan, loopir.Reason) {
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
	if p.Search && labeled {
		return nil, loopir.ReasonLabeledSearch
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
	// Only the scalar loop that finishes a reduction or a search declares the loop's
	// variables again; the code for any other loop does not.
	if loopir.ShadowsEmittedName(scope, stmt.Pos(), p.UsesMinMax()) || (p.Full || p.Search) && loopir.HeaderShadowsName(stmt) {
		return nil, loopir.ReasonShadowedName
	}
	return p, reason
}
