// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the “License”);
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an “AS IS” BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! Closure desugaring (#267 Phase 1) — the byte-identity-safe, monomorphic form.
//!
//! A `|caps; params| -> R { body }` closure is rewritten, BEFORE IR emit, into
//! ordinary constructs that already round-trip through the mic@3 codec — a
//! synthesized env `struct`, a top-level `fn`, and a `struct`-literal — so there
//! is NO wire-format change and NO `MIC3_VERSION` bump (the same principle as the
//! `for`/`match` desugars). Determinism comes for free: only fns/structs/calls
//! reach `emit_mic3`, and every synthesized name/field is keyed by `span.start()`
//! in SOURCE ORDER (never a hashmap walk), so the emitted bytes are deterministic
//! and cross-substrate identical.
//!
//! # Phase 1 support boundary (fail-closed outside it)
//! - EXACTLY one capture and one param (multi-arity is Phase 2, rejected here);
//! - capture-by-value **i64** (the env field type is fixed to `i64`);
//! - a closure **bound** via `let f = <closure>` at fn-statement position;
//! - **applied** by a DIRECT call `f(args)` in the same fn scope, monomorphized to
//!   a direct call `__cl_{span}(env, args)` — no fn-pointer, no dispatch (#268).
//!
//! A closure body / enclosing statement of ANY node kind is handled: the capture
//! and closure-call rewriters walk an EXHAUSTIVE child-visitor (`node_children_mut`,
//! no `_ => {}`), so a captured ident or a direct `f(x)` inside a `match`/`while`/
//! `Try`/… position is rewritten too (never silently left to resolve to a global).
//!
//! Any other FORM (multi-arity, a closure passed as an argument, returned, stored,
//! or a param that shadows a capture) is REJECTED fail-closed with an E2600
//! diagnostic; and the `lower_expr` terminal arm panics on any `Closure` that still
//! slips through, so an unsupported form can never become a silent miscompile.
//!
//! Deferred to a later slice: the `apply(f, x)`-style indirection (specializing a
//! separate closure-taking fn), multi-/non-i64 captures, and the self-host
//! `main.mind` mirror. `main.mind` has zero closures, so the keystone stays
//! byte-identical.
//! // deferred: apply()-indirection + non-i64/multi capture + self-host mirror —
//! // upgrade path: RFC #267 Phase 2/3 (monomorphize a closure-param fn per env
//! // type; thread the capture DType through instead of assuming i64).

use crate::ast::{
    Field, FnDefData, Literal, Module, Node, Param, Pattern, Span, StructLitField, TypeAnn,
};
use crate::diagnostics::{Diagnostic, Span as DiagSpan};

#[path = "node_children.rs"]
mod node_children;
use node_children::extend_children_ref;
mod calls;
use calls::{Captured, Written, capture_name_span, rewrite_closure_calls, written_names};
pub(crate) use node_children::{node_children_mut, node_children_ref, parts_mut};

mod capture_types;
use capture_types::Declared;

#[path = "closure_rebind.rs"]
mod closure_rebind;
pub(crate) use closure_rebind::{one_report, only_rebinds};

/// Desugar every supported closure in `module` in place, appending the
/// synthesized env structs + closure fns as new top-level items. Returns any
/// fail-closed diagnostics (an unsupported closure form). A module with no
/// closure is left byte-identical (early no-op — no clone, no allocation).
pub fn desugar_closures(module: &mut Module, source: &str, file: Option<&str>) -> Vec<Diagnostic> {
    if find_closure_span(&module.items).is_none() {
        return Vec::new();
    }
    let mut synthesized: Vec<Node> = Vec::new();
    let mut diags: Vec<Diagnostic> = Vec::new();
    let written = written_names(&module.spelling);
    let declared = Declared::of(module);
    for item in module.items.iter_mut() {
        if let Node::FnDef(fd, _) = item {
            // Clone the (always-annotated) params once so the body can be
            // mutated while their declared types seed the capture-type scope
            // map — avoids a Box disjoint-field split-borrow. Cold desugar path.
            let fn_params = fd.params.clone();
            // A closure body is part of its function: the mark goes with it.
            let marks = fd.attrs.iter().filter(|a| a.marks_deterministic());
            let marks: Vec<_> = marks.cloned().collect();
            desugar_fn_body(
                &mut fd.body,
                &fn_params,
                &marks,
                &mut synthesized,
                &mut diags,
                (&written, &declared),
                (source, file),
            );
        }
    }
    // Append synthesized items in encounter (span) order — deterministic, and
    // existing item positions are untouched. Fns resolve globally (one link
    // unit), so definition order does not affect calls.
    module.items.extend(synthesized);
    // Fail-closed backstop: any `Closure` node that survived is an unsupported
    // Phase-1 form. Reject fail-loud rather than let it reach lowering (which
    // would panic) — a clean diagnostic is better UX.
    for item in &module.items {
        if let Some(sp) = find_closure_span(std::slice::from_ref(item)) {
            diags.push(unsupported_diag(source, file, sp));
        }
    }
    diags
}

/// Desugar the closure bindings + direct closure-calls in one fn body.
fn desugar_fn_body(
    body: &mut [Node],
    fn_params: &[Param],
    marks: &[crate::ast::Attribute],
    synthesized: &mut Vec<Node>,
    diags: &mut Vec<Diagnostic>,
    (written, declared): (&Written, &Declared),
    (source, file): (&str, Option<&str>),
) {
    // let-name -> synthesized `__cl_{span}` fn name, in source order.
    let mut closure_fns: std::collections::BTreeMap<String, String> =
        std::collections::BTreeMap::new();
    let mut rebinds = closure_rebind::Rebinds::default();
    // name -> declared type, for the BUG7 capture-type reject (corr2). Seeded
    // with the fn's (always-annotated) params and grown at each preceding
    // annotated non-closure `let`. A closure can never capture its own binding,
    // so a captured name is always already in `scope` when its closure is built.
    let mut scope: std::collections::HashMap<String, TypeAnn> = fn_params
        .iter()
        .map(|p| (p.name.clone(), p.ty.clone()))
        .collect();
    let mut types = scope.clone();
    for stmt in body.iter_mut() {
        // `let f = |caps; params| ...` — the sole Phase-1 binding shape.
        let mut is_closure_let = false;
        if let Node::Let {
            name, ann, value, ..
        } = stmt
        {
            if let Node::Closure(..) = value.as_ref() {
                let field = |name: &str| declared.field(&types, name);
                match build_closure_items(
                    value,
                    &scope,
                    field,
                    marks,
                    synthesized,
                    written,
                    (source, file),
                ) {
                    Ok((fn_name, struct_lit)) => {
                        rebinds.closure_bound(name);
                        closure_fns.insert(name.clone(), fn_name);
                        // Write through the existing box (reuses the allocation).
                        **value = struct_lit;
                    }
                    Err(d) => diags.push(d),
                }
                is_closure_let = true;
            } else if let Some(ty) = ann {
                // A non-closure annotated `let`: record its declared type so a
                // LATER closure capturing this name can be checked (BUG7).
                scope.insert(name.clone(), ty.clone());
            }
        }
        if is_closure_let {
            continue;
        }
        declared.bind(&mut types, stmt);
        if let Some((name, sp)) = rebinds.first_call(stmt, &closure_fns, written) {
            diags.push(closure_rebind::rebind_diag(source, file, &name, sp));
        }
        // Every other statement: monomorphize any direct call `f(args)` whose
        // callee is a closure-local into `__cl_{span}(f, args)`.
        rewrite_closure_calls(stmt, &closure_fns, written);
    }
}

/// True for capture types that do NOT round-trip through the Phase-1 i64 env
/// slot: `u64`/`usize` can set bit 63 (arithmetic-vs-logical shift and
/// signed-vs-unsigned compare/div/rem diverge), and `f32`/`f64` are
/// bit-reinterpreted. Every other scalar (bool, i8..i64, u8..u32) sext/zext's
/// into i64 exactly, so those captures are correct and MUST NOT be rejected.
/// `u64` and `usize` ride as `TypeAnn::Named` (there is no `ScalarU64` variant),
/// hence the string match.
fn capture_ty_diverges_from_i64(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarF32 | TypeAnn::ScalarF64 => true,
        TypeAnn::Named(n) => matches!(n.as_str(), "u64" | "usize" | "f32" | "f64"),
        _ => false,
    }
}

/// Build the env `struct` + `__cl_{span}` fn for one closure, push both to
/// `synthesized`, and return `(fn_name, env_struct_literal)` — the literal that
/// replaces the closure expression at its `let` binding.
// `Diagnostic` is large by value, but this is a cold fail-closed error path
// (one allocation only when a closure is rejected), so boxing it is not worth
// the churn at every `?`.
#[allow(clippy::result_large_err)]
fn build_closure_items(
    closure: &Node,
    scope: &std::collections::HashMap<String, TypeAnn>,
    field: impl Fn(&str) -> TypeAnn,
    marks: &[crate::ast::Attribute],
    synthesized: &mut Vec<Node>,
    written: &Written,
    (source, file): (&str, Option<&str>),
) -> Result<(String, Node), Diagnostic> {
    let (captures, params, ret_type, cbody, span) = match closure {
        Node::Closure(data, span) => (
            &data.captures,
            &data.params,
            &data.ret_type,
            &data.body,
            *span,
        ),
        _ => unreachable!("build_closure_items called on non-closure"),
    };
    // Phase-1 support boundary — EXACTLY one capture and one param. Multi-capture
    // / multi-param is Phase 2; accepting it here would (a) exceed the tested
    // contract and (b) rely on the i64-only env-field assumption for more slots.
    // Fail closed (E2600) rather than silently compile an untested shape.
    if captures.len() != 1 || params.len() != 1 {
        return Err(unsupported_diag(source, file, span));
    }
    // BUG7 (corr2, net-verified): the Phase-1 env field is fixed i64. A captured
    // value whose declared type occupies that slot DIFFERENTLY than i64 — u64 /
    // usize (bit 63 makes shift arith-vs-logical and compare/div/rem signed-vs-
    // unsigned diverge) or f32/f64 (bit reinterpretation) — is silently
    // miscomputed (e.g. `let k:u64=u64::MAX; |k;x|{k>>63}` yields -1 not 1). Reject
    // fail-closed (E2600) rather than fake-support it. bool / i8..i64 / u8..u32
    // sext/zext into the i64 slot faithfully (a <=32-bit unsigned value never sets
    // bit 63), so they are NOT rejected. Deferred hole: an UNANNOTATED capture has
    // no `scope` entry (type unprovable at this pre-typecheck desugar stage) and
    // stays accepted — see the i64-field note below. upgrade path (Phase 2): typed
    // capture syntax + a per-slot env DType.
    if let Some(ty) = scope.get(captures[0].as_str()) {
        if capture_ty_diverges_from_i64(ty) {
            return Err(unsupported_diag(source, file, span));
        }
    }

    let s = span.start();
    let env_type = format!("__clenv_{s}");
    let fn_name = format!("__cl_{s}");
    // Unbindable env value-param name (`;`-free but span-keyed + `self` marker,
    // matching the `__for_i_{span}` / `__match_scrut_{span}` synthesized-name
    // convention a user ident cannot collide with in practice).
    let env_param = format!("__clenv_self_{s}");

    // Adversarial soundness: a param that shadows a capture makes the in-body
    // name ambiguous (which one does `k` mean?) — reject fail-closed.
    for p in params {
        if captures.iter().any(|c| c == &p.name) {
            return Err(unsupported_diag(source, file, span));
        }
    }

    // Env struct fields = captures in SOURCE ORDER. An integer has the type of its name, as far
    // as the text says it (`capture_types`); every other field has 64 bits.
    // deferred: a name without a type whose value is a field, an element or the result of a
    // method, because no type is known before the type check. upgrade path (Phase 2): admit
    // `|k: T; ...|`, or give the field its type behind the type check.
    let fields: Vec<Field> = captures
        .iter()
        .map(|c| Field {
            is_pub: false,
            name: c.clone(),
            ty: field(c),
            span,
        })
        .collect();
    let struct_def = Node::StructDef {
        is_pub: false,
        name: env_type.clone(),
        fields,
        attrs: Vec::new(),
        span,
    };

    // Fn params: env first, then the closure's own params.
    let mut fn_params: Vec<Param> = Vec::with_capacity(params.len() + 1);
    fn_params.push(Param {
        name: env_param.clone(),
        ty: TypeAnn::Named(env_type.clone()),
        span,
    });
    fn_params.extend(params.iter().cloned());

    // Fn body: closure body with each captured name rewritten to
    // `env.<capture>` (a FieldAccess), and the trailing value wrapped in an
    // explicit `Return`.
    let capture_set = Captured::new(captures, written);
    let mut fn_body: Vec<Node> = cbody.clone();
    // The closure body opens a fresh lexical scope in which the captures are
    // free references; the shadow set starts empty.
    let shadowed = std::collections::BTreeSet::<String>::new();
    rewrite_seq(&mut fn_body, &capture_set, &env_param, &shadowed);
    wrap_last_in_return(&mut fn_body, span);

    let fn_def = Node::FnDef(
        Box::new(FnDefData {
            is_pub: false,
            is_test: false,
            name: fn_name.clone(),
            type_params: Vec::new(),
            params: fn_params,
            ret_type: ret_type.clone(),
            body: fn_body,
            reap_threshold: None,
            attrs: marks.to_vec(),
        }),
        span,
    );

    synthesized.push(struct_def);
    synthesized.push(fn_def);

    // The env struct literal that replaces the closure at its binding site:
    // `__clenv_{s} { cap: cap, ... }` — each field reads the captured variable
    // from the enclosing scope by name.
    // The read has the span of the name in the capture list, not of the closure.
    let at = capture_name_span(source, span);
    let lit_fields: Vec<StructLitField> = captures
        .iter()
        .map(|c| StructLitField {
            name: c.clone(),
            value: Node::Lit(Literal::Ident(c.clone()), at),
            span,
        })
        .collect();
    let struct_lit = Node::StructLit {
        name: env_type,
        fields: lit_fields,
        span,
    };
    Ok((fn_name, struct_lit))
}

/// Rewrite a statement SEQUENCE, threading the lexical shadow set left-to-right:
/// once a `let`/`let (…)` in the sequence (re)binds a name that is also a
/// capture, that name is SHADOWED for every subsequent statement — a later
/// reference is the fresh local, not the captured outer value, so it must not be
/// rewritten to `env.<capture>`. The binding's VALUE is still rewritten in the
/// pre-binding scope (it can legitimately reference the outer capture), which is
/// why each statement is rewritten BEFORE its own binding is recorded.
fn rewrite_seq(
    stmts: &mut [Node],
    captures: &Captured,
    env_param: &str,
    shadowed: &std::collections::BTreeSet<String>,
) {
    let mut shadowed = shadowed.clone();
    for stmt in stmts.iter_mut() {
        rewrite_captures(stmt, captures, env_param, &shadowed);
        match stmt {
            Node::Let { name, .. } if captures.contains(name.as_str()) => {
                shadowed.insert(name.clone());
            }
            Node::LetTuple { names, .. } => {
                for n in names.iter() {
                    if captures.contains(n.as_str()) {
                        shadowed.insert(n.clone());
                    }
                }
            }
            _ => {}
        }
    }
}

/// Collect the names a `match` pattern BINDS that are also captures, into `out`.
/// Only these shadow a capture inside the arm's guard + body. `Wildcard` and
/// `Literal` bind nothing; every other kind's sub-patterns are walked.
fn collect_pattern_binds(
    pattern: &Pattern,
    captures: &Captured,
    out: &mut std::collections::BTreeSet<String>,
) {
    match pattern {
        Pattern::Ident(name) => {
            if captures.contains(name.as_str()) {
                out.insert(name.clone());
            }
        }
        Pattern::Wildcard | Pattern::Literal(_) => {}
        Pattern::EnumVariant { args, .. } => {
            for a in args {
                collect_pattern_binds(a, captures, out);
            }
        }
        Pattern::Tuple(subs) => {
            for a in subs {
                collect_pattern_binds(a, captures, out);
            }
        }
        Pattern::EnumStruct { fields, .. } => {
            for (_, p) in fields {
                collect_pattern_binds(p, captures, out);
            }
        }
    }
}

/// Rewrite every FREE reference `Node::Lit(Ident(name))` where `name` is a
/// capture into `env_param.name` (a FieldAccess), recursing through expression
/// positions. `shadowed` names an inner binder that has re-bound a capture in
/// the current lexical scope: such a name is NOT a free reference to the
/// captured outer value and is left untouched (the load-bearing fix — an inner
/// `let`/match-pattern binding of a capture name previously mis-rewrote to the
/// captured value, a silent miscompile). Does NOT descend into a nested
/// `Closure`/`FnDef` (they open a different scope; a surviving `Closure` is
/// caught by the fail-closed scan / lowering panic).
fn rewrite_captures(
    node: &mut Node,
    captures: &Captured,
    env_param: &str,
    shadowed: &std::collections::BTreeSet<String>,
) {
    // Replace a bare captured ident with `env.field` — unless an inner binder
    // has shadowed that name in the current scope.
    if let Node::Lit(Literal::Ident(name), sp) = node {
        if captures.reads(name, *sp) && !shadowed.contains(name.as_str()) {
            let field = name.clone();
            let span = *sp;
            *node = Node::FieldAccess {
                receiver: Box::new(Node::Lit(Literal::Ident(env_param.to_string()), span)),
                field,
                span,
            };
        }
        return;
    }

    // Scope-introducing / statement-sequence nodes: apply lexical shadowing
    // EXPLICITLY. The flat `node_children_mut` walk is scope-blind, so these
    // must be handled here (and must NOT also fall through to it — every arm
    // returns).
    match node {
        Node::Block { stmts, .. } => {
            rewrite_seq(stmts, captures, env_param, shadowed);
            return;
        }
        Node::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            rewrite_captures(cond, captures, env_param, shadowed);
            rewrite_seq(then_branch, captures, env_param, shadowed);
            if let Some(eb) = else_branch {
                rewrite_seq(eb, captures, env_param, shadowed);
            }
            return;
        }
        Node::For {
            var,
            start,
            end,
            body,
            ..
        } => {
            // The induction var is bound only in the body, not in start/end.
            rewrite_captures(start, captures, env_param, shadowed);
            rewrite_captures(end, captures, env_param, shadowed);
            let mut inner = shadowed.clone();
            if captures.contains(var.as_str()) {
                inner.insert(var.clone());
            }
            rewrite_seq(body, captures, env_param, &inner);
            return;
        }
        Node::ForEach {
            var,
            collection,
            body,
            ..
        } => {
            rewrite_captures(collection, captures, env_param, shadowed);
            let mut inner = shadowed.clone();
            if captures.contains(var.as_str()) {
                inner.insert(var.clone());
            }
            rewrite_seq(body, captures, env_param, &inner);
            return;
        }
        Node::Match {
            scrutinee, arms, ..
        } => {
            rewrite_captures(scrutinee, captures, env_param, shadowed);
            for arm in arms.iter_mut() {
                // Pattern bindings shadow the capture inside this arm's guard
                // and body only.
                let mut inner = shadowed.clone();
                collect_pattern_binds(&arm.pattern, captures, &mut inner);
                if let Some(g) = &mut arm.guard {
                    rewrite_captures(g, captures, env_param, &inner);
                }
                rewrite_captures(&mut arm.body, captures, env_param, &inner);
            }
            return;
        }
        #[cfg(feature = "std-surface")]
        Node::While { cond, body, .. } => {
            rewrite_captures(cond, captures, env_param, shadowed);
            rewrite_seq(body, captures, env_param, shadowed);
            return;
        }
        #[cfg(feature = "std-surface")]
        Node::Region { body, .. } => {
            rewrite_seq(body, captures, env_param, shadowed);
            return;
        }
        _ => {}
    }

    // Everything else (plain expressions, and the VALUE of a `Let`/`LetTuple`,
    // which is evaluated in the pre-binding scope): recurse with the SAME shadow
    // set. The onward shadowing of a `let` onto its SIBLINGS is `rewrite_seq`'s
    // job, not this flat walk's.
    for child in node_children_mut(node) {
        rewrite_captures(child, captures, env_param, shadowed);
    }
}

/// Wrap the final statement of a body in an explicit `Return` unless it already
/// is one (or the body is empty). MIND fns require an explicit return value;
/// this keeps the synthesized closure fn's semantics identical to the closure
/// body's trailing expression.
fn wrap_last_in_return(body: &mut Vec<Node>, span: Span) {
    let Some(last) = body.pop() else {
        return;
    };
    match last {
        Node::Return { .. } => body.push(last),
        other => body.push(Node::Return {
            value: Some(Box::new(other)),
            span,
        }),
    }
}

/// Return the span of the FIRST `Closure` node found anywhere under `roots`
/// (pre-order, roots in order), or `None` — the module-level no-op fast path
/// and, per item, the fail-closed survivor scan. Walks both the shared child set
/// and the bodies that set omits (FnDef bodies), so a survivor in any position
/// is detected. One explicit worklist serves the whole walk: children are pushed
/// in reverse so they pop in source order, a FnDef body above its walk set.
fn find_closure_span(roots: &[Node]) -> Option<Span> {
    let mut stack: Vec<&Node> = Vec::with_capacity(roots.len() + 16);
    stack.extend(roots.iter().rev());
    while let Some(node) = stack.pop() {
        let body: &[Node] = match node {
            Node::Closure(_, span) => return Some(*span),
            Node::FnDef(fd, _) => &fd.body,
            _ => &[],
        };
        let mark = stack.len();
        extend_children_ref(node, &mut stack);
        stack[mark..].reverse();
        stack.extend(body.iter().rev());
    }
    None
}

/// Fail-closed diagnostic for an unsupported Phase-1 closure form.
fn unsupported_diag(source: &str, file: Option<&str>, span: Span) -> Diagnostic {
    let dspan = DiagSpan::from_offsets(source, span.start(), span.end(), file);
    Diagnostic::error(
        "closure",
        "E2600",
        "unsupported closure form (#267 Phase 1)",
    )
    .with_span(dspan)
    .with_help(
        "Phase 1 supports a single-param closure that captures i64 values, bound \
         via `let f = |caps; x: i64| -> R { body }` and applied by a DIRECT call \
         `f(args)` in the same fn scope. Passing a closure as an argument, \
         returning it, capturing a non-i64, or a param shadowing a capture is not \
         yet supported.",
    )
}
