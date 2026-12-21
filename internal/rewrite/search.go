package rewrite

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/format"
	"go/token"
	"go/types"
	"strings"

	"github.com/mauri870/loopvec/internal/loopir"
)

// minSearch is the fewest elements a search must cover to use the vector code.
// Most searches are over short inputs, where the call and the dispatch on the
// vector width cost more than they save.
const minSearch = 64

// generateSearch returns the code for a search loop, and the function it calls.
// The function skips whole vectors in which no lane meets a condition and returns
// the index it stopped at; the original body runs from there.
//
// The function is separate so that only it is compiled once per vector width: a
// function with simd code dispatches on every call, even one that the length
// check sends to the original loop.
func generateSearch(plan *loopir.Plan, fset *token.FileSet, file *ast.File, src []byte) (loop, helper string, err error) {
	e := &emitter{plan: plan, loads: map[*loopir.Load]string{}, broadcasts: map[*loopir.Invariant]string{}}
	name := searchName(fset, file, plan.Loop.Node)

	var params, args, broadcasts, loads []string
	slices := map[types.Object]string{}
	for _, stmt := range plan.Stmts {
		for _, leaf := range loopir.Leaves(stmt.Root) {
			load, ok := leaf.(*loopir.Load)
			if !ok {
				continue
			}
			vector, seen := slices[load.Ref.Obj]
			if !seen {
				vector = fmt.Sprintf("_v%d", len(slices)+1)
				slices[load.Ref.Obj] = vector
				param := fmt.Sprintf("_s%d", len(slices))
				params = append(params, fmt.Sprintf("%s []%s", param, load.Ref.Elem))
				args = append(args, load.Ref.Name)
				loads = append(loads, fmt.Sprintf("%s := simd.Load%s(%s[_i:])", vector, plan.SimdType, param))
			}
			e.loads[load] = vector
		}
	}
	// The same expression twice is passed once.
	declared := map[string]string{}
	for _, inv := range invariants(plan) {
		var text bytes.Buffer
		if err := format.Node(&text, fset, inv.Expr); err != nil {
			return "", "", err
		}
		vector, seen := declared[text.String()]
		if !seen {
			vector = fmt.Sprintf("_vc%d", len(declared)+1)
			declared[text.String()] = vector
			param := fmt.Sprintf("_c%d", len(declared))
			params = append(params, param+" "+elemName(plan))
			args = append(args, text.String())
			broadcasts = append(broadcasts, fmt.Sprintf("%s := simd.Broadcast%s(%s)", vector, plan.SimdType, param))
		}
		e.broadcasts[inv] = vector
	}

	var mask string
	for _, stmt := range plan.Stmts {
		if mask == "" {
			mask = e.expr(stmt.Root)
		} else {
			mask += ".Or(" + e.expr(stmt.Root) + ")"
		}
	}

	var h strings.Builder
	fmt.Fprintf(&h, "\nfunc %s(%s, _n int) (_i int) {\n", name, strings.Join(params, ", "))
	for _, line := range broadcasts {
		h.WriteString(line + "\n")
	}
	fmt.Fprintf(&h, "_lanes := simd.Broadcast%s(0).Len()\n", plan.SimdType)
	h.WriteString("for ; _i+_lanes <= _n; _i += _lanes {\n")
	for _, line := range loads {
		h.WriteString(line + "\n")
	}
	fmt.Fprintf(&h, "if %s.Any() {\nbreak\n}\n}\nreturn _i\n}\n", mask)

	// The index continues where the function stopped. The unsigned comparison
	// spares the loop a bounds check the compiler could not otherwise remove,
	// not knowing that the start is not negative.
	index, value, ref, block := searchHeader(plan)
	args = append(args, plan.Limit)
	var b strings.Builder
	fmt.Fprintf(&b, "for %[1]s := %[2]s(%[3]s); uint(%[1]s) < uint(%[4]s); %[1]s++ {\n",
		index, name, strings.Join(args, ", "), plan.Limit)
	if value != "" {
		fmt.Fprintf(&b, "%s := %s[%s]\n", value, ref, index)
	}
	// The body is copied as written, comments included.
	b.Write(bytes.Trim(src[fset.Position(block.Lbrace).Offset+1:fset.Position(block.Rbrace).Offset], "\n"))
	b.WriteString("\n}")
	return b.String(), h.String(), nil
}

// searchHeader takes apart the loop of a search: the name of its index, the name
// of its range value variable and the slice that ranges over when it has one, and
// its body.
func searchHeader(plan *loopir.Plan) (index, value, ref string, block *ast.BlockStmt) {
	index = plan.Loop.Ind.Var.Name()
	switch s := plan.Loop.Node.(type) {
	case *ast.RangeStmt:
		block = s.Body
		if id, ok := s.Value.(*ast.Ident); ok && id.Name != "_" {
			value, ref = id.Name, types.ExprString(s.X)
		}
	case *ast.ForStmt:
		block = s.Body
	}
	if index == "_" {
		index = "_k"
	}
	return index, value, ref, block
}

// elemName is the element type of the plan's vectors: Uint8s holds uint8.
func elemName(plan *loopir.Plan) string {
	return strings.ToLower(strings.TrimSuffix(plan.SimdType, "s"))
}

// searchName names the function of the search loop at node after the function it
// is in and its position there, which no other file of the package shares.
func searchName(fset *token.FileSet, file *ast.File, node ast.Node) string {
	var name strings.Builder
	name.WriteString("_loopvecSearch")
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Pos() > node.Pos() || node.End() > fn.End() {
			continue
		}
		if fn.Recv != nil && len(fn.Recv.List) == 1 {
			recv := fn.Recv.List[0].Type
			if star, ok := recv.(*ast.StarExpr); ok {
				recv = star.X
			}
			switch r := recv.(type) {
			case *ast.IndexExpr:
				recv = r.X
			case *ast.IndexListExpr:
				recv = r.X
			}
			name.WriteString("_" + types.ExprString(recv))
		}
		name.WriteString("_" + fn.Name.Name)
	}
	pos := fset.Position(node.Pos())
	return fmt.Sprintf("%s_%d_%d", name.String(), pos.Line, pos.Column)
}
