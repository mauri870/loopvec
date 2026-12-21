package analysis

import (
	"go/ast"
	"go/token"
	"go/types"

	"github.com/mauri870/loopvec/internal/loopir"
)

// Candidate is one loop that analysis.Analyze accepts, or that comes close
// enough for the reason it does not to be worth reporting. Loops Analyze accepts
// have Vectorized set; Reason explains every other one.
type Candidate struct {
	File       string
	Line       int
	Func       string
	Vectorized bool
	Reason     loopir.Reason
}

// AnalyzeExplain walks file like Analyze, but reports every candidate loop —
// not just the ones that got vectorized — with a reason when one didn't.
// A loop is a candidate when its body has an indexed assignment (see
// hasIndexedAssignment), or when lowering accepts it whatever its body looks
// like: a fold of a range value (sum += v) or of a temporary has none. Every
// loop Analyze accepts is therefore reported.
func AnalyzeExplain(fset *token.FileSet, file *ast.File, info *types.Info, opts Options) []Candidate {
	var out []Candidate
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Body == nil {
			continue
		}
		skip := skipReason(fn)
		results := loopir.NamedResults(fn, info)
		reserved := loopir.UsesReservedNames(fn)
		labeled := labeledStmts(fn)
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			var body *ast.BlockStmt
			switch stmt := n.(type) {
			case *ast.RangeStmt:
				body = stmt.Body
			case *ast.ForStmt:
				body = stmt.Body
			default:
				return true
			}
			plan, reason := analyzeLoop(n.(ast.Stmt), info, info.Scopes[file], results, reserved, labeled[n.(ast.Stmt)], opts.Plan())
			lowered := plan != nil || reason.Stage() != "lower"
			if !lowered && !hasIndexedAssignment(body) {
				return true
			}
			pos := fset.Position(n.Pos())
			c := Candidate{File: pos.Filename, Line: pos.Line, Func: fn.Name.Name}

			if skip != "" {
				c.Reason = skip
				out = append(out, c)
				return true
			}

			c.Vectorized = plan != nil
			c.Reason = reason
			out = append(out, c)
			return true
		})
	}
	return out
}

// hasIndexedAssignment reports whether body assigns to a slice-indexed
// expression somewhere outside a nested loop or function literal, or updates a
// variable from one (sum += a[i]), the minimum for a loop that lowering rejects
// to be reported as a candidate. A body that is more than one assignment, or
// wraps it in an if, is still a candidate: AnalyzeExplain says why it is not
// vectorized. A nested loop is a candidate of its own, so the search does not
// enter it. It doesn't check that the index matches the loop variable -- that's
// exactly the kind of rejection AnalyzeExplain reports a reason for.
func hasIndexedAssignment(body *ast.BlockStmt) bool {
	found := false
	ast.Inspect(body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.ForStmt, *ast.RangeStmt, *ast.FuncLit:
			return false
		case *ast.AssignStmt:
			for _, lhs := range n.Lhs {
				if _, ok := ast.Unparen(lhs).(*ast.IndexExpr); ok {
					found = true
				}
			}
			if _, ok := n.Lhs[0].(*ast.Ident); ok && n.Tok != token.DEFINE {
				for _, rhs := range n.Rhs {
					ast.Inspect(rhs, func(n ast.Node) bool {
						if _, ok := n.(*ast.IndexExpr); ok {
							found = true
						}
						return !found
					})
				}
			}
		}
		return !found
	})
	return found
}
