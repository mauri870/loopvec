package loopir

import (
	"fmt"
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"math"
	"strconv"
	"strings"
)

// Lower canonicalizes a for or range statement into a Loop. When the loop is
// not one loopvec understands, it returns the reason.
//
// Accepted headers:
//
//	for i := range s              for i, v := range s
//	for i := range n              for i := 0; i < n; i++
//	for i := 0; i < len(s); i++   for i := len(s) - 1; i >= 0; i--
//
// where n is an int variable or a positive integer constant. The body must be
// a sequence of assignments to dst[i], each with a right-hand side built from
// same-index slice reads, loop-invariant scalars, and the operators simd
// provides.
//
// results holds the named result variables of the enclosing functions (see
// NamedResults): a bare return reads them, so a temporary cannot be one.
func Lower(stmt ast.Stmt, info *types.Info, results map[types.Object]bool) (*Loop, Reason) {
	l := &lowerer{info: info, node: stmt, results: results}
	switch s := stmt.(type) {
	case *ast.RangeStmt:
		l.assigned = l.assignedIn(s.Body)
		return l.rangeLoop(s)
	case *ast.ForStmt:
		l.assigned = l.assignedIn(s.Body)
		return l.forLoop(s)
	}
	return nil, ReasonNotCountedLoop
}

type lowerer struct {
	info *types.Info
	// node is the loop being lowered, and results the named result variables of
	// the functions around it.
	node    ast.Stmt
	results map[types.Object]bool
	// assigned holds the local variables the body assigns. They change during
	// the loop, so none of them is loop-invariant.
	assigned map[types.Object]bool
	// temps maps a local to its temporary, once the Let that defines it is
	// lowered.
	temps map[types.Object]*Temp
	// reduced holds the accumulators of the reductions lowered so far.
	reduced map[types.Object]bool
	// iv is the loop index variable.
	iv types.Object
	// valueVar is the range value variable and valueRef the slice it ranges over;
	// valueVar is nil when the loop has no value variable.
	valueVar types.Object
	valueRef *Ref
	// fields gives each slice reached through a selector one object per source
	// text, so two mentions of x.f are the same slice.
	fields map[fieldKey]*types.Var
	// names records which slice each hoisted name stands for, so that a.b_c and
	// a_b.c do not share one.
	names map[string]fieldKey
}

type fieldKey struct {
	base types.Object
	path string
}

func (l *lowerer) rangeLoop(s *ast.RangeStmt) (*Loop, Reason) {
	key, ok := s.Key.(*ast.Ident)
	if !ok || s.Tok != token.DEFINE {
		return nil, ReasonUnsupportedRange
	}
	l.iv = l.info.Defs[key]
	if l.iv == nil {
		return nil, ReasonUnsupportedRange
	}
	var valueIdent *ast.Ident
	if s.Value != nil {
		valueIdent, ok = s.Value.(*ast.Ident)
		if !ok {
			return nil, ReasonUnsupportedRange
		}
		if valueIdent.Name == "_" {
			valueIdent = nil
		}
	}

	// A slice identifier ranges over its elements; anything else must be an
	// integer limit (for i := range n).
	if ref, ok := l.sliceRef(s.X); ok {
		if valueIdent != nil {
			l.valueVar = l.info.Defs[valueIdent]
			l.valueRef = ref
		}
		return l.body(s, s.Body, Trip{Start: "0", StartConst: true, Limit: "len(" + ref.Text() + ")", Slice: ref}, 1)
	}
	if s.Value != nil {
		return nil, ReasonUnsupportedRange
	}
	limit, ok := l.bound(s.X)
	if !ok {
		return nil, ReasonUnsupportedBound
	}
	from := bound{text: "0", isConst: true}
	if reason := rangeReason(from, limit); reason != "" {
		return nil, reason
	}
	return l.body(s, s.Body, l.trip(from, limit), 1)
}

// forLoop handles a counted loop that moves by one: for i := start; i < limit; i++
// (or <=), and for i := start; i >= limit; i-- (or >), where start and limit are
// integer expressions that do not change while the loop runs.
//
// Every slice is read or written at exactly index i, so different iterations
// never touch the same element: where the loop starts, where it stops, and which
// way it counts cannot change the result. The rewritten loop always runs forward
// over the same indexes.
//
// The comparison picks the direction, and the start, step, and limit are then
// checked in that order, so the reason names the first part that is wrong.
func (l *lowerer) forLoop(s *ast.ForStmt) (*Loop, Reason) {
	if s.Init == nil || s.Cond == nil || s.Post == nil {
		return nil, ReasonNotCountedLoop
	}
	init, ok := s.Init.(*ast.AssignStmt)
	if !ok || init.Tok != token.DEFINE || len(init.Lhs) != 1 || len(init.Rhs) != 1 {
		return nil, ReasonNotCountedLoop
	}
	key, ok := init.Lhs[0].(*ast.Ident)
	if !ok {
		return nil, ReasonNotCountedLoop
	}
	l.iv = l.info.Defs[key]
	if l.iv == nil {
		return nil, ReasonNotCountedLoop
	}
	cond, ok := s.Cond.(*ast.BinaryExpr)
	if !ok {
		return nil, ReasonUnsupportedCondition
	}
	if x, ok := cond.X.(*ast.Ident); !ok || l.info.Uses[x] != l.iv {
		return nil, ReasonUnsupportedCondition
	}

	switch cond.Op {
	case token.LSS, token.LEQ:
		return l.forward(s, init.Rhs[0], cond.Y, cond.Op == token.LEQ)
	case token.GEQ, token.GTR:
		return l.reverse(s, init.Rhs[0], cond.Y, cond.Op == token.GTR)
	}
	return nil, ReasonUnsupportedCondition
}

// forward handles for i := start; i < limit; i++ and i <= limit.
func (l *lowerer) forward(s *ast.ForStmt, start, limit ast.Expr, inclusive bool) (*Loop, Reason) {
	from, ok := l.bound(start)
	if !ok {
		return nil, ReasonUnsupportedStart
	}
	if !l.step(s.Post, token.INC) {
		return nil, ReasonUnsupportedStep
	}
	var to bound
	if inclusive {
		to, ok = l.plusOne(limit)
	} else {
		to, ok = l.bound(limit)
	}
	if !ok {
		return nil, ReasonUnsupportedBound
	}
	if reason := rangeReason(from, to); reason != "" {
		return nil, reason
	}
	return l.body(s, s.Body, l.trip(from, to), 1)
}

// rangeReason rejects a constant start or limit the emitted code could not
// contain: a negative start, which always panics, and a limit of zero or less,
// which never runs and would put a negative constant index in the length check.
func rangeReason(from, to bound) Reason {
	if from.isConst && from.value < 0 {
		return ReasonUnsupportedStart
	}
	if to.isConst && to.value <= 0 {
		return ReasonUnsupportedBound
	}
	return ""
}

// reverse handles for i := high; i >= low; i-- and i > low. The loop runs the
// indexes low..high, so as a forward loop it starts at low and stops before
// high+1.
func (l *lowerer) reverse(s *ast.ForStmt, start, limit ast.Expr, strict bool) (*Loop, Reason) {
	to, ok := l.plusOne(start)
	if !ok {
		return nil, ReasonUnsupportedStart
	}
	if !l.step(s.Post, token.DEC) {
		return nil, ReasonUnsupportedStep
	}
	var from bound
	if strict {
		// i > low is i >= low+1, which is only known not to overflow for a constant.
		low, isConst := l.constant(limit)
		if !isConst || low == math.MaxInt64 {
			return nil, ReasonUnsupportedBound
		}
		from = bound{text: spell(limit, low, 1), value: low + 1, isConst: true}
	} else if from, ok = l.bound(limit); !ok {
		return nil, ReasonUnsupportedBound
	}
	if reason := rangeReason(from, to); reason != "" {
		return nil, reason
	}
	return l.body(s, s.Body, l.trip(from, to), -1)
}

// step reports whether post is i++ (tok INC) or i-- (tok DEC) on the loop
// index.
func (l *lowerer) step(post ast.Stmt, tok token.Token) bool {
	incDec, ok := post.(*ast.IncDecStmt)
	if !ok || incDec.Tok != tok {
		return false
	}
	ident, ok := incDec.X.(*ast.Ident)
	return ok && l.info.Uses[ident] == l.iv
}

// lenOf matches the builtin call len(s) where s is a slice identifier that the
// loop body does not assign.
func (l *lowerer) lenOf(call *ast.CallExpr) (*Ref, bool) {
	fn, ok := call.Fun.(*ast.Ident)
	if !ok || len(call.Args) != 1 {
		return nil, false
	}
	if _, builtin := l.info.Uses[fn].(*types.Builtin); !builtin || fn.Name != "len" {
		return nil, false
	}
	ref, ok := l.sliceRef(call.Args[0])
	if !ok {
		return nil, false
	}
	if arg, isIdent := call.Args[0].(*ast.Ident); isIdent && l.assigned[l.info.Uses[arg]] {
		return nil, false
	}
	return ref, true
}

// bound is a loop-invariant integer expression: its source text, and its value
// when it is a constant.
type bound struct {
	text    string
	value   int64
	isConst bool
	// slice is set when the expression is exactly len(slice).
	slice *Ref
}

// trip states a loop that runs from to to (exclusive) as a Trip.
func (l *lowerer) trip(from, to bound) Trip {
	return Trip{
		Start:      from.text,
		Limit:      to.text,
		StartConst: from.isConst,
		LimitConst: to.isConst,
		StartValue: from.value,
		LimitValue: to.value,
		Slice:      to.slice,
		NonEmpty:   from.isConst && to.isConst && from.value < to.value,
	}
}

// bound accepts a start or limit that is the same value every time the loop
// would evaluate it and cannot panic: a constant, a variable of type int that the
// body does not assign, len of a slice, and sums, differences, and products of
// those, and a quotient by a non-zero constant.
func (l *lowerer) bound(e ast.Expr) (bound, bool) {
	if !l.pureInt(e) {
		return bound{}, false
	}
	b := bound{text: types.ExprString(e)}
	b.value, b.isConst = l.constant(e)
	if b.isConst {
		b.text = spell(e, b.value, 0)
	}
	if call, ok := ast.Unparen(e).(*ast.CallExpr); ok {
		b.slice, _ = l.lenOf(call)
	}
	return b, true
}

// plusOne is bound for e+1, which a <= limit and a loop that counts down from e
// need. It is only accepted where adding one cannot overflow: a constant below the
// largest int, or something minus a positive constant.
func (l *lowerer) plusOne(e ast.Expr) (bound, bool) {
	v, isConst := l.constant(e)
	if isConst && v == math.MaxInt64 {
		return bound{}, false
	}
	// x - k + 1 is x - (k-1); with k == 1 that is x itself. A constant that names
	// another is written this way too, so width - 1 + 1 is width. One written with
	// literals alone is spelled as its value.
	if sub, ok := ast.Unparen(e).(*ast.BinaryExpr); ok && sub.Op == token.SUB && !literal(e) {
		if k, kConst := l.constant(sub.Y); kConst && k >= 1 {
			if x, ok := l.bound(sub.X); ok {
				if k == 1 {
					return x, true
				}
				return bound{text: x.text + " - " + strconv.FormatInt(k-1, 10), value: v + 1, isConst: isConst}, true
			}
		}
	}
	if isConst {
		return bound{text: spell(e, v, 1), value: v + 1, isConst: true}, true
	}
	return bound{}, false
}

// spell is the source text of the constant e, whose value is value, plus delta. A
// constant written with literals alone (16, 1 - 1) is spelled as its value. One
// that names a constant keeps the name, since the emitted file is compiled for
// every build and the name can stand for another value in another one (a file for
// each GOARCH).
func spell(e ast.Expr, value, delta int64) string {
	if literal(e) {
		return strconv.FormatInt(value+delta, 10)
	}
	// Every integer operator binds at least as tightly as +, and operators that bind
	// as tightly group from the left, so the sum needs no parentheses.
	text := types.ExprString(e)
	if delta != 0 {
		text += " + " + strconv.FormatInt(delta, 10)
	}
	return text
}

// literal reports whether e is written with literals and operators alone, no names.
func literal(e ast.Expr) bool {
	found := false
	ast.Inspect(e, func(n ast.Node) bool {
		if _, ok := n.(*ast.Ident); ok {
			found = true
		}
		return !found
	})
	return !found
}

// constant returns the value of e when it is an integer constant that fits an int64.
func (l *lowerer) constant(e ast.Expr) (int64, bool) {
	tv, ok := l.info.Types[e]
	if !ok || tv.Value == nil {
		return 0, false
	}
	v, exact := constant.Int64Val(constant.ToInt(tv.Value))
	return v, exact
}

// pureInt reports whether e is an integer expression of type int that is the same
// value on every evaluation and cannot panic.
func (l *lowerer) pureInt(e ast.Expr) bool {
	e = ast.Unparen(e)
	tv, ok := l.info.Types[e]
	if !ok || !isIntType(tv.Type) {
		return false
	}
	if tv.Value != nil {
		return true
	}
	switch e := e.(type) {
	case *ast.Ident:
		obj, ok := l.info.Uses[e].(*types.Var)
		return ok && obj != l.iv && obj != l.valueVar && !l.assigned[obj]
	case *ast.CallExpr:
		_, ok := l.lenOf(e)
		return ok
	case *ast.UnaryExpr:
		return e.Op == token.SUB && l.pureInt(e.X)
	case *ast.BinaryExpr:
		switch e.Op {
		case token.ADD, token.SUB, token.MUL:
			return l.pureInt(e.X) && l.pureInt(e.Y)
		case token.QUO:
			// A constant divisor other than zero cannot panic.
			v, isConst := l.constant(e.Y)
			return isConst && v != 0 && l.pureInt(e.X)
		}
	}
	return false
}

// isIntType reports whether t is int, or the type of an untyped integer constant.
func isIntType(t types.Type) bool {
	basic, ok := t.(*types.Basic)
	return ok && (basic.Kind() == types.Int || basic.Kind() == types.UntypedInt)
}

// NamedResults returns the named result variables of fn and of every function
// literal inside it.
func NamedResults(fn *ast.FuncDecl, info *types.Info) map[types.Object]bool {
	results := map[types.Object]bool{}
	ast.Inspect(fn, func(n ast.Node) bool {
		if typ, ok := n.(*ast.FuncType); ok && typ.Results != nil {
			for _, field := range typ.Results.List {
				for _, name := range field.Names {
					if obj := info.Defs[name]; obj != nil {
						results[obj] = true
					}
				}
			}
		}
		return true
	})
	return results
}

// assignedIn returns the variables the assignments of block write, those inside an
// if included. They change while the loop runs, so none of them is loop-invariant:
// not a start, a limit, or an operand.
func (l *lowerer) assignedIn(block *ast.BlockStmt) map[types.Object]bool {
	assigned := map[types.Object]bool{}
	ast.Inspect(block, func(n ast.Node) bool {
		assign, ok := n.(*ast.AssignStmt)
		if !ok {
			return true
		}
		for _, lhs := range assign.Lhs {
			if id, ok := ast.Unparen(lhs).(*ast.Ident); ok {
				if obj := l.info.Defs[id]; obj != nil {
					assigned[obj] = true
				} else if obj := l.info.Uses[id]; obj != nil {
					assigned[obj] = true
				}
			}
		}
		return true
	})
	return assigned
}

// body lowers the loop body, a sequence of assignments.
func (l *lowerer) body(node ast.Stmt, block *ast.BlockStmt, trip Trip, step int64) (*Loop, Reason) {
	if len(block.List) == 0 {
		return nil, ReasonUnsupportedBody
	}
	l.temps = map[types.Object]*Temp{}
	l.reduced = map[types.Object]bool{}
	if loop, ok := l.search(node, block, trip, step); ok {
		return loop, ""
	}

	body := make([]Stmt, 0, len(block.List))
	for _, stmt := range block.List {
		if ifStmt, ok := stmt.(*ast.IfStmt); ok {
			reduce, isReduce, reason := l.ifReduce(ifStmt)
			if reason != "" {
				return nil, reason
			}
			if isReduce {
				body = append(body, reduce)
				continue
			}
			lowered, reason := l.ifStmt(ifStmt)
			if reason != "" {
				return nil, reason
			}
			body = append(body, lowered)
			continue
		}
		assign, ok := stmt.(*ast.AssignStmt)
		if !ok || len(assign.Lhs) != 1 || len(assign.Rhs) != 1 {
			return nil, ReasonUnsupportedBody
		}
		if id, ok := ast.Unparen(assign.Lhs[0]).(*ast.Ident); ok {
			reduce, isReduce, reason := l.reduce(assign, id)
			if reason != "" {
				return nil, reason
			}
			if isReduce {
				body = append(body, reduce)
				continue
			}
			let, reason := l.let(assign, id)
			if reason != "" {
				return nil, reason
			}
			body = append(body, let)
			continue
		}
		store, reason := l.store(assign)
		if reason != "" {
			return nil, reason
		}
		body = append(body, store)
	}

	for _, stmt := range body {
		switch stmt := stmt.(type) {
		case Store:
			switch v := stmt.Val.(type) {
			case *Load:
				// dst[i] = src[i] is a copy, emitted as the copy builtin. Copying a
				// slice onto itself does nothing; at an offset it shifts the elements,
				// which copy does correctly where the ranges overlap.
				if v.Ref.Obj == stmt.Dst.Obj && v.Off == "" {
					return nil, ReasonUnsupportedOperand
				}
			case *Invariant:
				// A loop that only zeroes is left to memclr; among other statements
				// the zero is one more broadcast store.
				if len(body) == 1 && l.isZero(v.Expr) {
					return nil, ReasonZeroFillSkipped
				}
			}
			if SimdType(stmt.Dst.Elem) == "" {
				return nil, ReasonUnsupportedType
			}
		case Let:
			if stmt.Temp.Uses == 0 {
				return nil, ReasonUnsupportedBody
			}
		}
	}

	// The range value variable holds the element as it was when the iteration
	// began, but the vector loop reloads the slice after an earlier store to it.
	for k, stmt := range body {
		for _, leaf := range Leaves(stmtValue(stmt)) {
			load, ok := leaf.(*Load)
			if !ok || !load.FromRange {
				continue
			}
			for _, earlier := range body[:k] {
				if store, ok := earlier.(Store); ok && store.Dst.Obj == load.Ref.Obj {
					return nil, ReasonUnsupportedOperand
				}
			}
		}
	}

	// A slice that is both stored and read at an offset is a dependence between
	// iterations: iteration i reads the element iteration i+d writes. The vector
	// loop runs a whole chunk of iterations statement by statement, so it keeps the
	// scalar result only when the read is of a later iteration's element (d > 0, in a
	// forward loop): that iteration has not run yet, so the scalar loop reads the
	// value from before the loop, and the emitted loop loads it before any store of
	// the chunk. A read of an earlier iteration's element (d < 0) is a recurrence,
	// and a distance that is not a constant, or a loop that counts down, has no
	// order loopvec can check.
	//
	// A constant offset that puts an index below zero makes the scalar loop panic
	// when it runs. Start is the lowest index the loop visits, whichever way it
	// counts, so a constant start puts the lowest index read at Start+off, and a
	// constant limit puts the highest at Limit-1+off. Such a loop is left alone,
	// since the vector loop would index or slice at that negative constant, which
	// does not compile. Start is never negative and Limit never below one (see
	// rangeReason), so only a negative offset can do this, and it is at least
	// -maxOffset, so negating it cannot overflow. A positive offset that pushes a
	// constant start or limit past the largest int would not compile either, as the
	// emitted code adds them.
	stored := map[types.Object]bool{}
	for _, stmt := range body {
		if store, ok := stmt.(Store); ok {
			stored[store.Dst.Obj] = true
		}
	}
	for _, stmt := range body {
		for _, leaf := range Leaves(stmtValue(stmt)) {
			load, ok := leaf.(*Load)
			if !ok || load.Off == "" {
				continue
			}
			distance, err := strconv.ParseInt(load.Off, 10, 64)
			if stored[load.Ref.Obj] {
				switch {
				case err != nil || step != 1:
					return nil, ReasonOffsetOfStored
				case distance < 0:
					return nil, ReasonCarriedDependence
				}
			}
			if err == nil && distance < 0 &&
				(trip.StartConst && trip.StartValue < -distance || trip.LimitConst && trip.LimitValue <= -distance) {
				return nil, ReasonNegativeIndex
			}
			if err == nil && distance > 0 {
				switch {
				case trip.StartConst && trip.StartValue > math.MaxInt64-distance:
					return nil, ReasonUnsupportedStart
				case trip.LimitConst && trip.LimitValue > math.MaxInt64-distance:
					return nil, ReasonUnsupportedBound
				}
			}
		}
	}

	loop := &Loop{
		Node: node,
		Ind:  Induction{Var: l.iv, Step: step, Trip: trip},
		Body: body,
	}
	for _, stmt := range body {
		for _, leaf := range Leaves(stmtValue(stmt)) {
			if load, ok := leaf.(*Load); ok && load.FromRange {
				loop.ValueVar, loop.ValueRef = l.valueVar, l.valueRef
			}
		}
	}
	return loop, ""
}

// search lowers a loop over the whole of a slice whose body is only ifs that
// leave it, such as
//
//	for i, v := range s {
//		if v == x {
//			return i
//		}
//	}
//
// The vector code never runs a body. It skips whole vectors in which no lane meets
// any condition, and the original statements carry on from there, so the exit, the
// iteration it happens in and what it does are the scalar loop's. A skipped
// iteration does nothing in the scalar loop either: there is no else, and a
// condition has no side effect and cannot panic once the slices are known to be
// long enough.
//
// ok is false for any other loop, which is then lowered as usual and reports the
// reason it would have.
func (l *lowerer) search(node ast.Stmt, block *ast.BlockStmt, trip Trip, step int64) (*Loop, bool) {
	if step != 1 || trip.Slice == nil || trip.Start != "0" {
		return nil, false
	}
	body := make([]Stmt, 0, len(block.List))
	for _, stmt := range block.List {
		s, ok := stmt.(*ast.IfStmt)
		if !ok || s.Init != nil || s.Else != nil || !leavesLoop(s.Body) {
			return nil, false
		}
		cond, reason := l.cond(s.Cond)
		if reason != "" || !searchable(cond) {
			return nil, false
		}
		body = append(body, Exit{Cond: cond})
	}
	loop := &Loop{Node: node, Ind: Induction{Var: l.iv, Step: step, Trip: trip}, Body: body}
	return loop, true
}

// leavesLoop reports whether every run of block ends by leaving the loop around
// it: it ends in a return or a break, and nothing in it continues the loop or
// jumps elsewhere. It must also declare no label, since the rewrite copies it.
func leavesLoop(block *ast.BlockStmt) bool {
	if len(block.List) == 0 {
		return false
	}
	switch last := block.List[len(block.List)-1].(type) {
	case *ast.ReturnStmt:
	case *ast.BranchStmt:
		if last.Tok != token.BREAK {
			return false
		}
	default:
		return false
	}
	ok := true
	ast.Inspect(block, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.FuncLit:
			return false
		case *ast.BranchStmt:
			ok = ok && n.Tok == token.BREAK
		case *ast.LabeledStmt:
			ok = false
		}
		return ok
	})
	return ok
}

// searchable reports whether v can be computed in a function of its own that is
// given the slices and the invariants: every load is at the loop index, and there
// is no shift, whose count is a variable of the loop's function.
func searchable(v Value) bool {
	switch v := v.(type) {
	case *Load:
		return v.Off == ""
	case *Shift:
		return false
	}
	for _, child := range Children(v) {
		if !searchable(child) {
			return false
		}
	}
	return true
}

// stmtValue is the expression a statement computes.
func stmtValue(stmt Stmt) Value {
	switch stmt := stmt.(type) {
	case Store:
		return stmt.Val
	case Let:
		return stmt.Val
	case Reduce:
		return stmt.Val
	case Exit:
		return stmt.Cond
	}
	return nil
}

// reduce lowers a fold into a local declared before the loop: acc op= x,
// acc = acc op x (or x op acc), or acc = min(acc, x) and max, for the
// associative and commutative operators. isReduce is false when the assignment
// is not a fold into such a local, and it may then be a temporary.
//
// The accumulator is not read anywhere else in the loop, so the vector loop
// may fold the elements in any grouping and combine the parts afterwards. That
// is exact for integers, whose operations wrap identically, so a floating-point
// accumulator is left to the plan stage to reject.
func (l *lowerer) reduce(assign *ast.AssignStmt, id *ast.Ident) (r Reduce, isReduce bool, reason Reason) {
	if assign.Tok == token.DEFINE {
		return Reduce{}, false, ""
	}
	v, ok := l.outerLocal(id)
	if !ok {
		return Reduce{}, false, ""
	}

	var op Op
	var operand ast.Expr
	switch {
	case assign.Tok != token.ASSIGN:
		op, ok = binaryOp(assign.Tok)
		if !ok || !op.Commutative() {
			return Reduce{}, false, ReasonUnsupportedReduction
		}
		operand = assign.Rhs[0]
	default:
		op, operand, ok = l.fold(assign.Rhs[0], v)
		if !ok {
			return Reduce{}, false, ""
		}
	}

	if l.temps[v] != nil {
		return Reduce{}, false, ReasonUnsupportedBody
	}
	return l.accumulate(v, op, operand)
}

// outerLocal is the variable id names when it is a local declared before the
// loop, which is what a reduction can fold into.
func (l *lowerer) outerLocal(id *ast.Ident) (*types.Var, bool) {
	v, ok := l.info.Uses[id].(*types.Var)
	if !ok || v.IsField() || v.Pos() >= l.node.Pos() || v.Pkg() == nil || v.Parent() == v.Pkg().Scope() {
		return nil, false
	}
	return v, true
}

// accumulate is the Reduce that folds operand into v with op.
func (l *lowerer) accumulate(v *types.Var, op Op, operand ast.Expr) (Reduce, bool, Reason) {
	if l.reduced[v] {
		return Reduce{}, false, ReasonUnsupportedBody
	}
	if SimdType(v.Type()) == "" {
		return Reduce{}, false, ReasonUnsupportedType
	}
	val, reason := l.value(operand)
	if reason != "" {
		return Reduce{}, false, reason
	}
	l.reduced[v] = true
	return Reduce{Acc: v, Op: op, Val: val}, true, ""
}

// ifReduce lowers a minimum or maximum written as an if, such as
// if x > m { m = x }, to the same Reduce as m = max(m, x). The comparison may be
// <, <=, > or >=, with m on either side, and x is the same expression in the
// condition and in the assignment. isReduce is false for any other if, and for one
// that updates a temporary (t = x; if t < lo { t = lo }), which is a select.
//
// For integers the two forms give the same result. Floats differ, on NaN and -0,
// and are left to the plan stage to reject along with min and max.
func (l *lowerer) ifReduce(s *ast.IfStmt) (r Reduce, isReduce bool, reason Reason) {
	if s.Init != nil || s.Else != nil || len(s.Body.List) != 1 {
		return Reduce{}, false, ""
	}
	assign, ok := s.Body.List[0].(*ast.AssignStmt)
	if !ok || assign.Tok != token.ASSIGN || len(assign.Lhs) != 1 || len(assign.Rhs) != 1 {
		return Reduce{}, false, ""
	}
	id, ok := ast.Unparen(assign.Lhs[0]).(*ast.Ident)
	if !ok {
		return Reduce{}, false, ""
	}
	v, ok := l.outerLocal(id)
	if !ok || l.temps[v] != nil {
		return Reduce{}, false, ""
	}
	cond, ok := ast.Unparen(s.Cond).(*ast.BinaryExpr)
	if !ok {
		return Reduce{}, false, ""
	}
	// greater is set when the condition holds for a left side above the right one.
	var greater bool
	switch cond.Op {
	case token.GTR, token.GEQ:
		greater = true
	case token.LSS, token.LEQ:
	default:
		return Reduce{}, false, ""
	}
	isAcc := func(e ast.Expr) bool {
		id, ok := ast.Unparen(e).(*ast.Ident)
		return ok && l.info.Uses[id] == v
	}
	var operand ast.Expr
	switch {
	case isAcc(cond.Y):
		operand = cond.X
	case isAcc(cond.X):
		operand, greater = cond.Y, !greater
	default:
		return Reduce{}, false, ""
	}
	if types.ExprString(ast.Unparen(operand)) != types.ExprString(ast.Unparen(assign.Rhs[0])) {
		return Reduce{}, false, ""
	}
	op := OpMin
	if greater {
		op = OpMax
	}
	return l.accumulate(v, op, assign.Rhs[0])
}

// fold matches acc op x, x op acc, min(acc, x), and max(acc, x) for a
// commutative operator, returning the operator and x.
func (l *lowerer) fold(rhs ast.Expr, acc *types.Var) (Op, ast.Expr, bool) {
	isAcc := func(e ast.Expr) bool {
		id, ok := ast.Unparen(e).(*ast.Ident)
		return ok && l.info.Uses[id] == acc
	}
	switch e := ast.Unparen(rhs).(type) {
	case *ast.BinaryExpr:
		op, ok := binaryOp(e.Op)
		if !ok || !op.Commutative() {
			return 0, nil, false
		}
		if isAcc(e.X) {
			return op, e.Y, true
		}
		if isAcc(e.Y) {
			return op, e.X, true
		}
	case *ast.CallExpr:
		fn, ok := e.Fun.(*ast.Ident)
		if !ok || len(e.Args) != 2 {
			return 0, nil, false
		}
		if _, builtin := l.info.Uses[fn].(*types.Builtin); !builtin {
			return 0, nil, false
		}
		var op Op
		switch fn.Name {
		case "min":
			op = OpMin
		case "max":
			op = OpMax
		default:
			return 0, nil, false
		}
		if isAcc(e.Args[0]) {
			return op, e.Args[1], true
		}
		if isAcc(e.Args[1]) {
			return op, e.Args[0], true
		}
	}
	return 0, nil, false
}

// let lowers x := value, or x = value for a local declared before the loop. The
// temporary is written before it is read in every iteration, so no iteration sees
// another's value, and a local declared outside the loop is accepted only when
// nothing outside the loop uses it, so the value it would hold afterwards is
// never observed.
func (l *lowerer) let(assign *ast.AssignStmt, id *ast.Ident) (Let, Reason) {
	var obj types.Object
	switch assign.Tok {
	case token.DEFINE:
		obj = l.info.Defs[id]
	case token.ASSIGN:
		obj = l.info.Uses[id]
	default:
		return Let{}, ReasonUnsupportedBody
	}
	v, ok := obj.(*types.Var)
	if !ok || obj == l.iv || obj == l.valueVar || l.temps[obj] != nil || l.reduced[obj] {
		return Let{}, ReasonUnsupportedBody
	}
	if assign.Tok == token.ASSIGN && !l.deadOutsideLoop(v) {
		return Let{}, ReasonLiveTemp
	}
	val, reason := l.value(assign.Rhs[0])
	if reason != "" {
		return Let{}, reason
	}
	temp := &Temp{Var: v, Name: id.Name}
	l.temps[obj] = temp
	return Let{Temp: temp, Val: val}, ""
}

// deadOutsideLoop reports whether v, declared before the loop, is a local that
// nothing outside the loop reads or writes, and that is not a result the function
// returns.
func (l *lowerer) deadOutsideLoop(v *types.Var) bool {
	if v.IsField() || l.results[v] || v.Pos() >= l.node.Pos() {
		return false
	}
	if v.Pkg() == nil || v.Parent() == v.Pkg().Scope() {
		return false
	}
	for id, obj := range l.info.Uses {
		if obj == v && (id.Pos() < l.node.Pos() || id.Pos() >= l.node.End()) {
			return false
		}
	}
	return true
}

// store lowers one assignment to dst[i].
func (l *lowerer) store(assign *ast.AssignStmt) (Store, Reason) {
	var op Op
	switch assign.Tok {
	case token.ASSIGN, token.SHL_ASSIGN, token.SHR_ASSIGN:
	case token.DEFINE:
		return Store{}, ReasonUnsupportedBody
	default:
		var ok bool
		if op, ok = binaryOp(assign.Tok); !ok {
			return Store{}, ReasonUnsupportedOperand
		}
	}
	dst, ok := l.index(assign.Lhs[0])
	if !ok {
		return Store{}, ReasonUnsupportedDestination
	}

	var val Value
	var reason Reason
	switch assign.Tok {
	case token.ASSIGN:
		val, reason = l.value(assign.Rhs[0])
	case token.SHL_ASSIGN, token.SHR_ASSIGN:
		// dst[i] <<= count is dst[i] = dst[i] << count.
		shift := token.SHL
		if assign.Tok == token.SHR_ASSIGN {
			shift = token.SHR
		}
		val, reason = l.shiftOf(shift, &Load{Ref: dst}, assign.Rhs[0])
	default:
		// dst[i] op= rhs is dst[i] = dst[i] op rhs.
		var rhs Value
		if rhs, reason = l.value(assign.Rhs[0]); reason == "" {
			val = &Binary{Op: op, X: &Load{Ref: dst}, Y: rhs}
		}
	}
	if reason != "" {
		return Store{}, reason
	}
	return Store{Dst: dst, Val: val}, ""
}

// loadKey identifies the element a load reads: the range value variable reads the
// same element as the slice at the loop index.
type loadKey struct {
	obj types.Object
	off string
}

func loadKeys(v Value) map[loadKey]bool {
	keys := map[loadKey]bool{}
	for _, leaf := range Leaves(v) {
		if load, ok := leaf.(*Load); ok {
			keys[loadKey{load.Ref.Obj, load.Off}] = true
		}
	}
	return keys
}

// ifStmt lowers an if statement: a Let when its branches assign a temporary, a
// Store when they store an element.
func (l *lowerer) ifStmt(s *ast.IfStmt) (Stmt, Reason) {
	// A select has one assignment per branch. Say so before looking at the
	// condition, which may read a variable a longer body assigns.
	if len(s.Body.List) != 1 {
		return nil, ReasonUnsupportedIf
	}
	if assign, ok := s.Body.List[0].(*ast.AssignStmt); ok && len(assign.Lhs) == 1 {
		if _, isIdent := ast.Unparen(assign.Lhs[0]).(*ast.Ident); isIdent {
			let, reason := l.ifLet(s)
			if reason != "" {
				return nil, reason
			}
			return let, ""
		}
	}
	store, reason := l.ifStore(s)
	if reason != "" {
		return nil, reason
	}
	return store, ""
}

// ifLet lowers an if/else if/else chain whose branches each assign the same
// temporary, t = value. The temporary after the chain is a new version of it: the
// select of each branch's value, where a path that assigns nothing keeps the version
// before. Both branches are computed for every lane, so as for a store, a slice read
// in a branch or in a nested condition must also be read by the first condition.
func (l *lowerer) ifLet(s *ast.IfStmt) (Let, Reason) {
	obj, id, val, reason := l.letChain(s)
	if reason != "" {
		return Let{}, reason
	}
	sel := val.(*Select)
	known := loadKeys(sel.Cond)
	for _, leaf := range Leaves(sel) {
		if load, ok := leaf.(*Load); ok && !known[loadKey{load.Ref.Obj, load.Off}] {
			return Let{}, ReasonConditionalLoad
		}
	}
	temp := &Temp{Var: obj.(*types.Var), Name: id.Name}
	l.temps[obj] = temp
	return Let{Temp: temp, Val: val}, ""
}

// letChain lowers one if of a chain and what follows its else.
func (l *lowerer) letChain(s *ast.IfStmt) (types.Object, *ast.Ident, Value, Reason) {
	if s.Init != nil {
		return nil, nil, nil, ReasonUnsupportedIf
	}
	cond, reason := l.cond(s.Cond)
	if reason != "" {
		return nil, nil, nil, reason
	}
	obj, id, then, reason := l.tempBranch(s.Body)
	if reason != "" {
		return nil, nil, nil, reason
	}
	var other Value
	switch e := s.Else.(type) {
	case nil:
		prev := l.temps[obj]
		prev.Uses++
		other = &Use{Temp: prev}
	case *ast.BlockStmt:
		otherObj, _, val, reason := l.tempBranch(e)
		if reason != "" {
			return nil, nil, nil, reason
		}
		if otherObj != obj {
			return nil, nil, nil, ReasonUnsupportedIf
		}
		other = val
	case *ast.IfStmt:
		otherObj, _, val, reason := l.letChain(e)
		if reason != "" {
			return nil, nil, nil, reason
		}
		if otherObj != obj {
			return nil, nil, nil, ReasonUnsupportedIf
		}
		other = val
	}
	return obj, id, &Select{Cond: cond, Then: then, Else: other}, ""
}

// tempBranch lowers the body of an if that assigns a temporary: t = value, where
// t is a temporary an earlier statement of the body defined.
func (l *lowerer) tempBranch(block *ast.BlockStmt) (types.Object, *ast.Ident, Value, Reason) {
	if len(block.List) != 1 {
		return nil, nil, nil, ReasonUnsupportedIf
	}
	assign, ok := block.List[0].(*ast.AssignStmt)
	if !ok || assign.Tok != token.ASSIGN || len(assign.Lhs) != 1 || len(assign.Rhs) != 1 {
		return nil, nil, nil, ReasonUnsupportedIf
	}
	id, ok := ast.Unparen(assign.Lhs[0]).(*ast.Ident)
	if !ok {
		return nil, nil, nil, ReasonUnsupportedIf
	}
	obj := l.info.Uses[id]
	if obj == nil || l.temps[obj] == nil {
		return nil, nil, nil, ReasonUnsupportedIf
	}
	val, reason := l.value(assign.Rhs[0])
	if reason != "" {
		return nil, nil, nil, reason
	}
	return obj, id, val, ""
}

// ifStore lowers an if statement whose branches each store to the same element
// into one Store of a Select. Both branches are evaluated for every lane, so
// every slice they or a nested condition read must be one the first condition
// reads (or the destination, which the loop stores either way): otherwise the
// vector loop would read, and bounds check, a slice the scalar loop never reaches.
func (l *lowerer) ifStore(s *ast.IfStmt) (Store, Reason) {
	store, reason := l.ifChain(s)
	if reason != "" {
		return Store{}, reason
	}
	sel := store.Val.(*Select)
	known := loadKeys(sel.Cond)
	known[loadKey{store.Dst.Obj, ""}] = true
	for _, leaf := range Leaves(sel) {
		if load, ok := leaf.(*Load); ok && !known[loadKey{load.Ref.Obj, load.Off}] {
			return Store{}, ReasonConditionalLoad
		}
	}
	return store, ""
}

// ifChain lowers if/else if/else, each branch a single assignment to dst[i].
func (l *lowerer) ifChain(s *ast.IfStmt) (Store, Reason) {
	if s.Init != nil {
		return Store{}, ReasonUnsupportedIf
	}
	cond, reason := l.cond(s.Cond)
	if reason != "" {
		return Store{}, reason
	}
	then, reason := l.branch(s.Body)
	if reason != "" {
		return Store{}, reason
	}
	var other Value
	switch e := s.Else.(type) {
	case nil:
		// No else: the element keeps its value, and the vector loop would have to
		// store it back, a write the scalar loop does not make.
		return Store{}, ReasonConditionalStore
	case *ast.BlockStmt:
		store, reason := l.branch(e)
		if reason != "" {
			return Store{}, reason
		}
		if store.Dst.Obj != then.Dst.Obj {
			return Store{}, ReasonUnsupportedIf
		}
		other = store.Val
	case *ast.IfStmt:
		store, reason := l.ifChain(e)
		if reason != "" {
			return Store{}, reason
		}
		if store.Dst.Obj != then.Dst.Obj {
			return Store{}, ReasonUnsupportedIf
		}
		other = store.Val
	}
	return Store{Dst: then.Dst, Val: &Select{Cond: cond, Then: then.Val, Else: other}}, ""
}

// branch lowers the body of an if: one assignment to an element.
func (l *lowerer) branch(block *ast.BlockStmt) (Store, Reason) {
	if len(block.List) != 1 {
		return Store{}, ReasonUnsupportedIf
	}
	assign, ok := block.List[0].(*ast.AssignStmt)
	if !ok || len(assign.Lhs) != 1 || len(assign.Rhs) != 1 {
		return Store{}, ReasonUnsupportedIf
	}
	if _, isIdent := ast.Unparen(assign.Lhs[0]).(*ast.Ident); isIdent {
		return Store{}, ReasonUnsupportedIf
	}
	return l.store(assign)
}

// cond lowers a condition: comparisons of loop values joined by && and ||.
func (l *lowerer) cond(expr ast.Expr) (Value, Reason) {
	e, ok := ast.Unparen(expr).(*ast.BinaryExpr)
	if !ok {
		return nil, ReasonUnsupportedIf
	}
	if e.Op == token.LAND || e.Op == token.LOR {
		x, reason := l.cond(e.X)
		if reason != "" {
			return nil, reason
		}
		y, reason := l.cond(e.Y)
		if reason != "" {
			return nil, reason
		}
		// && and || skip the right side when the left decides, so it must read
		// nothing the left does not.
		known := loadKeys(x)
		for key := range loadKeys(y) {
			if !known[key] {
				return nil, ReasonConditionalLoad
			}
		}
		op := OpMaskAnd
		if e.Op == token.LOR {
			op = OpMaskOr
		}
		return &Logic{Op: op, X: x, Y: y}, ""
	}
	var op Op
	switch e.Op {
	case token.EQL:
		op = OpEq
	case token.NEQ:
		op = OpNe
	case token.LSS:
		op = OpLt
	case token.LEQ:
		op = OpLe
	case token.GTR:
		op = OpGt
	case token.GEQ:
		op = OpGe
	default:
		return nil, ReasonUnsupportedIf
	}
	x, reason := l.value(e.X)
	if reason != "" {
		return nil, reason
	}
	y, reason := l.value(e.Y)
	if reason != "" {
		return nil, reason
	}
	// A comparison of two broadcasts has no vector type to take.
	_, xInvariant := x.(*Invariant)
	_, yInvariant := y.(*Invariant)
	if xInvariant && yInvariant {
		return nil, ReasonUnsupportedIf
	}
	return &Compare{Op: op, X: x, Y: y}, ""
}

// value lowers an expression evaluated once per iteration.
func (l *lowerer) value(expr ast.Expr) (Value, Reason) {
	expr = ast.Unparen(expr)
	if load, ok := l.load(expr); ok {
		return load, ""
	}
	if ident, ok := expr.(*ast.Ident); ok {
		if temp := l.temps[l.info.Uses[ident]]; temp != nil {
			temp.Uses++
			return &Use{Temp: temp}, ""
		}
	}
	if l.invariant(expr) {
		return &Invariant{Expr: expr}, ""
	}
	switch e := expr.(type) {
	case *ast.CallExpr:
		return l.call(e)
	case *ast.BinaryExpr:
		if e.Op == token.SHL || e.Op == token.SHR {
			return l.shift(e.Op, e.X, e.Y)
		}
		op, ok := binaryOp(e.Op)
		if !ok {
			return nil, ReasonUnsupportedOperand
		}
		x, reason := l.value(e.X)
		if reason != "" {
			return nil, reason
		}
		y, reason := l.value(e.Y)
		if reason != "" {
			return nil, reason
		}
		return &Binary{Op: op, X: x, Y: y}, ""
	case *ast.UnaryExpr:
		var op Op
		switch e.Op {
		case token.SUB:
			op = OpNeg
		case token.XOR:
			op = OpNot
		default:
			return nil, ReasonUnsupportedOperand
		}
		x, reason := l.value(e.X)
		if reason != "" {
			return nil, reason
		}
		return &Unary{Op: op, X: x}, ""
	}
	return nil, ReasonUnsupportedOperand
}

// call lowers min, max, and the math functions simd has a method for: Abs, Sqrt,
// Min, and Max. Go has no float32 versions, so they are written
// float32(math.Abs(float64(x))); that is Abs on float32 vectors too, since Abs
// is exact and Sqrt through float64 rounds to the same float32 as the hardware
// (a float64 has more than twice the bits of a float32 significand), and Min and
// Max only choose an operand. Any other call is not rewritten: it may have side
// effects, and an invariant is evaluated before the loop even when it does not
// run.
func (l *lowerer) call(call *ast.CallExpr) (Value, Reason) {
	if fun, ok := l.info.Types[call.Fun]; ok && fun.IsType() {
		// float32(math.F(float64(x), ...))
		if len(call.Args) == 1 && isKind(fun.Type, types.Float32) {
			if inner, ok := ast.Unparen(call.Args[0]).(*ast.CallExpr); ok {
				if op, arity, ok := l.mathFunc(inner); ok {
					return l.operation(op, arity, inner.Args, true)
				}
			}
		}
		return nil, ReasonUnsupportedOperand
	}
	if op, arity, ok := l.mathFunc(call); ok {
		return l.operation(op, arity, call.Args, false)
	}
	if fn, ok := call.Fun.(*ast.Ident); ok && len(call.Args) >= 2 {
		if _, builtin := l.info.Uses[fn].(*types.Builtin); builtin && (fn.Name == "min" || fn.Name == "max") {
			op := OpMin
			if fn.Name == "max" {
				op = OpMax
			}
			return l.operation(op, len(call.Args), call.Args, false)
		}
	}
	return nil, ReasonUnsupportedOperand
}

// mathFunc matches math.Abs, math.Sqrt, math.Min, and math.Max, returning the
// operation and its number of arguments.
func (l *lowerer) mathFunc(call *ast.CallExpr) (op Op, arity int, ok bool) {
	sel, isSel := call.Fun.(*ast.SelectorExpr)
	if !isSel {
		return 0, 0, false
	}
	fn, isFunc := l.info.Uses[sel.Sel].(*types.Func)
	if !isFunc || fn.Pkg() == nil || fn.Pkg().Path() != "math" {
		return 0, 0, false
	}
	switch fn.Name() {
	case "Abs":
		return OpAbs, 1, true
	case "Sqrt":
		return OpSqrt, 1, true
	case "Min":
		return OpMin, 2, true
	case "Max":
		return OpMax, 2, true
	}
	return 0, 0, false
}

// operation lowers op applied to args. With narrow, each argument must be
// float64(x) for a float32 x, and x is what is lowered. More than two arguments
// of min or max fold from the left.
func (l *lowerer) operation(op Op, arity int, args []ast.Expr, narrow bool) (Value, Reason) {
	if len(args) != arity {
		return nil, ReasonUnsupportedOperand
	}
	values := make([]Value, len(args))
	for i, arg := range args {
		arg = ast.Unparen(arg)
		if narrow {
			conv, ok := arg.(*ast.CallExpr)
			if !ok || len(conv.Args) != 1 {
				return nil, ReasonUnsupportedOperand
			}
			fun, ok := l.info.Types[conv.Fun]
			inner := ast.Unparen(conv.Args[0])
			if !ok || !fun.IsType() || !isKind(fun.Type, types.Float64) || !isKind(l.info.Types[inner].Type, types.Float32) {
				return nil, ReasonUnsupportedOperand
			}
			arg = inner
		}
		value, reason := l.value(arg)
		if reason != "" {
			return nil, reason
		}
		values[i] = value
	}
	if len(values) == 1 {
		return &Unary{Op: op, X: values[0]}, ""
	}
	result := values[0]
	for _, next := range values[1:] {
		result = &Binary{Op: op, X: result, Y: next}
	}
	return result, ""
}

// shift lowers x << count and x >> count.
func (l *lowerer) shift(tok token.Token, x, count ast.Expr) (Value, Reason) {
	value, reason := l.value(x)
	if reason != "" {
		return nil, reason
	}
	return l.shiftOf(tok, value, count)
}

// shiftOf shifts an already lowered value. The count must be a non-negative
// constant or a variable of an unsigned type: a negative signed count makes Go
// panic, and evaluating it before the loop would not.
func (l *lowerer) shiftOf(tok token.Token, x Value, count ast.Expr) (Value, Reason) {
	count = ast.Unparen(count)
	ok := false
	if tv, isConst := l.info.Types[count]; isConst && tv.Value != nil {
		_, ok = constant.Uint64Val(tv.Value)
	} else if ident, isIdent := count.(*ast.Ident); isIdent {
		if obj, isVar := l.info.Uses[ident].(*types.Var); isVar && obj != l.iv && obj != l.valueVar && !l.assigned[obj] {
			basic, isBasic := obj.Type().Underlying().(*types.Basic)
			ok = isBasic && basic.Info()&types.IsUnsigned != 0
		}
	}
	if !ok {
		return nil, ReasonUnsupportedOperand
	}
	op := OpShl
	if tok == token.SHR {
		op = OpShr
	}
	return &Shift{Op: op, X: x, Count: count}, ""
}

// isKind reports whether t is the predeclared type of the given kind.
func isKind(t types.Type, kind types.BasicKind) bool {
	basic, ok := t.(*types.Basic)
	return ok && basic.Kind() == kind
}

// load matches src[i], or the range value variable, which is the same read.
func (l *lowerer) load(expr ast.Expr) (*Load, bool) {
	if ident, ok := expr.(*ast.Ident); ok {
		if l.valueVar != nil && l.info.Uses[ident] == l.valueVar {
			return &Load{Ref: l.valueRef, FromRange: true}, true
		}
		return nil, false
	}
	ref, off, ok := l.indexAt(expr)
	if !ok {
		return nil, false
	}
	return &Load{Ref: ref, Off: off}, true
}

// index matches slice[i] where slice is an identifier and i the loop index.
func (l *lowerer) index(expr ast.Expr) (*Ref, bool) {
	ref, off, ok := l.indexAt(expr)
	return ref, ok && off == ""
}

// maxOffset bounds a constant offset, so that adding it to a limit cannot
// overflow.
const maxOffset = 1 << 31

// indexAt matches slice[i], slice[i+e], slice[e+i], and slice[i-e], where slice is
// an identifier, i the loop index, and e an integer expression that is the same on
// every iteration. off is the offset as source text, "" for zero.
func (l *lowerer) indexAt(expr ast.Expr) (ref *Ref, off string, ok bool) {
	index, isIndex := ast.Unparen(expr).(*ast.IndexExpr)
	if !isIndex {
		return nil, "", false
	}
	ref, isSlice := l.sliceRef(index.X)
	if !isSlice {
		return nil, "", false
	}
	if l.isIndex(index.Index) {
		return ref, "", true
	}
	sum, isBinary := ast.Unparen(index.Index).(*ast.BinaryExpr)
	if !isBinary {
		return nil, "", false
	}
	var offset ast.Expr
	negate := false
	switch {
	case sum.Op == token.ADD && l.isIndex(sum.X):
		offset = sum.Y
	case sum.Op == token.ADD && l.isIndex(sum.Y):
		offset = sum.X
	case sum.Op == token.SUB && l.isIndex(sum.X):
		offset, negate = sum.Y, true
	default:
		return nil, "", false
	}
	if !l.pureInt(offset) {
		return nil, "", false
	}
	if v, isConst := l.constant(offset); isConst {
		if v < -maxOffset || v > maxOffset {
			return nil, "", false
		}
		if negate {
			v = -v
		}
		if v != 0 {
			off = strconv.FormatInt(v, 10)
		}
		return ref, off, true
	}
	off = types.ExprString(offset)
	if negate {
		off = "-(" + off + ")"
	}
	return ref, off, true
}

// isIndex reports whether e is the loop index.
func (l *lowerer) isIndex(e ast.Expr) bool {
	id, ok := ast.Unparen(e).(*ast.Ident)
	return ok && l.info.Uses[id] == l.iv
}

// invariant reports whether expr has the same value on every iteration and is
// safe to evaluate before the loop, where it runs even if the loop does not:
// a variable, a constant, a conversion or negation of one, or a sum, difference,
// product, or bitwise combination of two. Anything that can panic or has side
// effects, such as a call, an element read, or an integer division, is not.
func (l *lowerer) invariant(expr ast.Expr) bool {
	if tv, ok := l.info.Types[expr]; ok && tv.Value != nil {
		return true
	}
	switch e := expr.(type) {
	case *ast.ParenExpr:
		return l.invariant(e.X)
	case *ast.Ident:
		obj, ok := l.info.Uses[e].(*types.Var)
		if !ok || obj == l.iv || obj == l.valueVar || l.assigned[obj] {
			return false
		}
		_, basic := obj.Type().Underlying().(*types.Basic)
		return basic
	case *ast.UnaryExpr:
		switch e.Op {
		case token.ADD, token.SUB, token.XOR:
			return l.invariant(e.X)
		}
	case *ast.BinaryExpr:
		switch e.Op {
		case token.ADD, token.SUB, token.MUL, token.AND, token.OR, token.XOR, token.AND_NOT:
			return l.invariant(e.X) && l.invariant(e.Y)
		}
	case *ast.CallExpr:
		if l.pureMathCall(e) {
			return true
		}
		fun, ok := l.info.Types[e.Fun]
		if !ok || !fun.IsType() || len(e.Args) != 1 {
			return false
		}
		_, basic := fun.Type.Underlying().(*types.Basic)
		return basic && l.invariant(e.Args[0])
	}
	return false
}

// pureMathCall matches the few functions of package math that build a special value
// from invariant arguments: NaN, Inf, Float32frombits and Float64frombits. They have no
// side effects and cannot panic, so evaluating one once before the loop, even when the
// loop does not run, changes nothing.
func (l *lowerer) pureMathCall(call *ast.CallExpr) bool {
	sel, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	fn, ok := l.info.Uses[sel.Sel].(*types.Func)
	if !ok || fn.Pkg() == nil || fn.Pkg().Path() != "math" {
		return false
	}
	var arity int
	switch fn.Name() {
	case "NaN":
	case "Inf", "Float32frombits", "Float64frombits":
		arity = 1
	default:
		return false
	}
	if len(call.Args) != arity {
		return false
	}
	for _, arg := range call.Args {
		if !l.invariant(arg) {
			return false
		}
	}
	return true
}

// isZero reports whether expr is a numeric constant equal to zero.
func (l *lowerer) isZero(expr ast.Expr) bool {
	tv, ok := l.info.Types[expr]
	if !ok || tv.Value == nil {
		return false
	}
	switch tv.Value.Kind() {
	case constant.Int, constant.Float:
		return constant.Sign(tv.Value) == 0
	}
	return false
}

// isSlice reports whether ident is a slice.
func (l *lowerer) isSlice(ident *ast.Ident) bool {
	tv, ok := l.info.Types[ident]
	if !ok {
		return false
	}
	_, ok = tv.Type.Underlying().(*types.Slice)
	return ok
}

// ref returns the Ref for a slice identifier.
// sliceRef matches a slice variable, or a chain of field selections ending in one
// (x.f, x.f.g) whose root is a variable the body does not assign. The body holds only
// element stores and local assignments, with no call, so nothing in it changes the
// slice header a field holds and the field is the same slice on every iteration.
func (l *lowerer) sliceRef(expr ast.Expr) (*Ref, bool) {
	switch e := expr.(type) {
	case *ast.Ident:
		if !l.isSlice(e) {
			return nil, false
		}
		return l.ref(e), true
	case *ast.SelectorExpr:
		return l.fieldRef(e)
	}
	return nil, false
}

func (l *lowerer) fieldRef(sel *ast.SelectorExpr) (*Ref, bool) {
	tv, ok := l.info.Types[sel]
	if !ok {
		return nil, false
	}
	slice, ok := tv.Type.Underlying().(*types.Slice)
	if !ok {
		return nil, false
	}
	var root ast.Expr = sel
	var pointers []string
	for {
		step, isSel := root.(*ast.SelectorExpr)
		if !isSel {
			break
		}
		selection := l.info.Selections[step]
		if selection == nil || selection.Kind() != types.FieldVal {
			return nil, false
		}
		recv := selection.Recv()
		if _, ok := recv.Underlying().(*types.Pointer); ok {
			pointers = append([]string{types.ExprString(step.X)}, pointers...)
		}
		if embedsPointer(recv, selection.Index()) {
			return nil, false
		}
		root = step.X
	}
	base, ok := root.(*ast.Ident)
	if !ok {
		return nil, false
	}
	obj, ok := l.info.Uses[base].(*types.Var)
	if !ok || obj == l.iv || obj == l.valueVar || l.assigned[obj] {
		return nil, false
	}
	path := types.ExprString(sel)
	if l.fields == nil {
		l.fields = map[fieldKey]*types.Var{}
	}
	key := fieldKey{obj, path}
	v := l.fields[key]
	if v == nil {
		v = types.NewVar(token.NoPos, nil, path, tv.Type)
		l.fields[key] = v
	}
	if l.names == nil {
		l.names = map[string]fieldKey{}
	}
	name := "_s" + strings.ReplaceAll(path, ".", "_")
	for n := 2; ; n++ {
		if have, taken := l.names[name]; !taken || have == key {
			break
		}
		name = fmt.Sprintf("_s%d_%s", n, strings.ReplaceAll(path, ".", "_"))
	}
	l.names[name] = key
	return &Ref{Name: name, Src: path, Pointers: pointers, Obj: v, Elem: slice.Elem()}, true
}

// embedsPointer reports whether the field index selects from t is promoted through an
// embedded pointer, which the source does not name and may be nil.
func embedsPointer(t types.Type, index []int) bool {
	for _, i := range index[:len(index)-1] {
		if pointer, ok := t.Underlying().(*types.Pointer); ok {
			t = pointer.Elem()
		}
		t = t.Underlying().(*types.Struct).Field(i).Type()
		if _, ok := t.Underlying().(*types.Pointer); ok {
			return true
		}
	}
	return false
}

func (l *lowerer) ref(ident *ast.Ident) *Ref {
	obj := l.info.Uses[ident]
	if obj == nil {
		obj = l.info.Defs[ident]
	}
	slice := l.info.Types[ident].Type.Underlying().(*types.Slice)
	return &Ref{Name: ident.Name, Obj: obj, Elem: slice.Elem()}
}

// binaryOp maps a binary or op-assign token to an Op.
func binaryOp(tok token.Token) (Op, bool) {
	switch tok {
	case token.ADD, token.ADD_ASSIGN:
		return OpAdd, true
	case token.SUB, token.SUB_ASSIGN:
		return OpSub, true
	case token.MUL, token.MUL_ASSIGN:
		return OpMul, true
	case token.AND, token.AND_ASSIGN:
		return OpAnd, true
	case token.OR, token.OR_ASSIGN:
		return OpOr, true
	case token.XOR, token.XOR_ASSIGN:
		return OpXor, true
	case token.QUO, token.QUO_ASSIGN:
		return OpDiv, true
	case token.AND_NOT, token.AND_NOT_ASSIGN:
		return OpAndNot, true
	}
	return 0, false
}
