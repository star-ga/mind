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

//! RFC 0005 P0f Step 2 — side-table that resolves the struct-type of
//! every `FieldAccess` receiver in a module, so lowering can emit the
//! correct `__mind_load_i64` even for receivers that aren't a plain
//! `Ident` (`a.b.c`, `foo().x`, struct-typed parameters).
//!
//! A light pass that runs once per module before the lowering. It tracks only the names of the
//! records, so it is O(n) over the AST.
//!
//! Gated under `feature = "std-surface"` by its `mod` declaration in
//! `src/eval/mod.rs` — non-feature builds construct
//! the empty map for free and never enter this module.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::ast::{Module, Node, Span};
use crate::scope_map::ScopeMap;

mod binders;
mod inference;
pub(crate) mod release_0108;
use super::callees::Callees;
pub(super) use super::traits::calls::pattern_names;
use inference::{infer_struct, unwrap_to_named, update_binding};

/// The structs that a module can name: its own ones, and those of the program, which the registry
/// has for all files. A list of them for each file would grow with the square of the program.
struct Records(BTreeSet<String>);

impl Records {
    fn contains(&self, name: &str) -> bool {
        self.0.contains(name) || of_program(name)
    }
}

/// Is `name` a struct of the registry, with its `crate.` or without?
#[cfg(feature = "std-surface")]
fn of_program(name: &str) -> bool {
    crate::ir::with_global_enums(|g| {
        let has = |key: &str| g.structs.contains_key(key) || g.qualified_structs.contains_key(key);
        has(name) || (!g.qualified_structs.is_empty() && has(&format!("crate.{name}")))
    })
}

#[cfg(not(feature = "std-surface"))]
fn of_program(_name: &str) -> bool {
    false
}

/// Maps `(struct_name, field_name)` → the **struct-type name of that
/// field**, for every struct field whose declared type names a known
/// struct. Built once from the module's `StructDef` nodes. Empty for any
/// field that is scalar / slice-of-scalar / not a struct.
///
/// This is what lets [`infer_struct`] chain through a nested
/// `FieldAccess` receiver: given `o.inner` where `o: Outer`, we look up
/// `(Outer, inner)` and learn the receiver resolves to `Inner`, so the
/// outer `.v` can then resolve. `BTreeMap` keeps construction
/// deterministic for byte-identity (the map is lookup-only at
/// resolution time, but we keep the deterministic container regardless).
type FieldTypes = BTreeMap<(String, String), String>;

/// The side-table produced by [`build_field_access_types`]. Maps each
/// `FieldAccess` node's span to the **struct-type name of its receiver**
/// — *not* the type of the field itself. Lowering uses the receiver-side
/// name to look up `ir.struct_defs[T]` and compute the field's 8-byte
/// offset. A `for .. in` and a match arm whose name is bound to a struct have
/// an entry at their own span (`record_binder`), a range `for` an empty one.
pub type FieldAccessTypes = HashMap<Span, String>;

/// Walk a module and build the side-table.
///
/// Resolution rules (Step 2 scope, per internal review 2026-05-18):
///
/// - (1) **Chained access** `a.b.c`: `a`'s struct gives `b`'s type; that
///   type gives `c`'s offset. Implemented as recursive descent — every
///   level of nesting records its own entry in the table.
/// - (2) **Function return** `foo().x`: the declared return type of the callee
///   in the module's one table (`Callees`).
/// - (3) **Returned fixed-array element** `foo()[i].x`: only an exact declared
///   `TypeAnn::Array` whose element is a known struct, so the physical
///   i64/tensor carrier cannot authorize a field read.
/// - (4) **Struct parameter** `fn read(c: Cfg) { c.max }`: when we
///   descend into a fn body, the per-fn binding map seeds with the
///   parameter list (any `Param` whose `ty` is `Named(T)` for a known
///   `StructDef` gets `param_name → T`).
///
/// - (5) **Nested struct-typed field** `a.b.c` where field `b` is itself
///   a struct: the per-field type table (built from `StructDef.fields[i].ty`)
///   lets `infer_struct` chain `a → S`, `(S, b) → Inner`, so `.c`
///   resolves against `Inner`. Both reads (`o.inner.v`) and writes
///   (`o.inner.v = x`) light up — the lowering re-lowers the inner
///   `FieldAccess` receiver to its base address and adds the field offset.
///
/// Out of scope (intentionally — Step 3 / generics):
/// - Generic / type-parameterised struct fields. Scalar fields stay
///   i64-shaped (heap-record ABI Option C, P0e); the table only records
///   fields whose declared type names a concrete known struct.
pub fn build_field_access_types(module: &Module) -> FieldAccessTypes {
    table(module, None, false)
}

/// The same table for the lowering, which can know only what release 0.10.8 knew.
pub(crate) fn lowering_types(module: &Module) -> FieldAccessTypes {
    table(module, None, release_0108::is_on())
}

/// The same table. For `call_arity`, `more` names the enums, which count as records there.
pub(crate) fn receiver_types(module: &Module, more: Option<Vec<String>>) -> FieldAccessTypes {
    table(module, more, false)
}

/// The same table, or the one of release 0.10.8 (`before`).
fn table(module: &Module, more: Option<Vec<String>>, before: bool) -> FieldAccessTypes {
    let mut types = FieldAccessTypes::new();

    // First pass — collect known struct names and per-field struct types
    // (for nested-access chaining).
    let written = more.is_some();
    let mut struct_defs = Records(more.into_iter().flatten().collect());
    let mut field_types: FieldTypes = FieldTypes::new();
    let aliases = super::type_aliases::LocalTypeAliases::new(&module.items);
    let mut returns = Callees::of_module(module, &aliases);
    (returns.written, returns.before) = (written, before);
    // The description of each type alias, for the binders.
    for item in &module.items {
        if let Node::TypeAlias { name, target, .. } = item {
            let target = aliases.resolve(target);
            if let Some(desc) = binders::type_desc(&target, &field_types) {
                field_types.insert((binders::ALIAS.to_string(), name.clone()), desc);
            }
        }
    }
    for item in &module.items {
        if let Node::StructDef { name, fields, .. } = item {
            struct_defs.0.insert(name.clone());
            // Record `(struct, field) → inner-struct-name` for every
            // field whose declared type names a struct (peeling
            // `&T` / `&mut T` / `[T]` / `&[T]`). The "is this a real
            // struct?" filter runs in the second pass below, after
            // all struct names are known, since a field's struct may be declared textually later.
            for f in fields {
                let ty = if before {
                    f.ty.clone()
                } else {
                    aliases.resolve(&f.ty)
                };
                if let Some(t) = unwrap_to_named(&ty) {
                    field_types.insert((name.clone(), f.name.clone()), t.to_string());
                }
                if let Some(desc) = binders::field_desc(&ty, &field_types) {
                    let key = (name.clone(), binders::field_desc_key(&f.name));
                    field_types.insert(key, desc);
                }
            }
        }
    }
    // Cross-module field types: a consumer module that declares no struct reads a sibling's
    // (`p: &Point`, `p.y`). The offsets are already in `ir.struct_defs`; [`Records`] knows that the
    // names are structs. The registry is empty outside a project, and a module's own `StructDef`
    // wins on a name collision. The side table serves the field read, the accessor method and the
    // field write of `lower.rs` alike.
    #[cfg(feature = "std-surface")]
    crate::ir::with_global_enums(|g| {
        // Seed cross-module `(struct, field) -> inner-struct-name` so a CHAINED
        // read `a.b.c` on sibling structs resolves: `infer_struct` walks
        // `a -> S`, `(S, b) -> Inner`, then `.c` resolves against `Inner`. The
        // retain below drops any whose inner name isn't a real struct.
        for (sname, (fnames, ftypes)) in g.structs.iter().chain(&g.qualified_structs) {
            for owner in std::iter::once(sname.as_str()).chain(sname.strip_prefix("crate.")) {
                for (fname, fty) in fnames.iter().zip(ftypes) {
                    if let Some(desc) = binders::field_desc(fty, &field_types) {
                        let key = (owner.to_string(), binders::field_desc_key(fname));
                        field_types.entry(key).or_insert(desc);
                    }
                    if let Some(t) = unwrap_to_named(fty) {
                        field_types
                            .entry((owner.to_string(), fname.clone()))
                            .or_insert_with(|| t.to_string());
                    }
                }
            }
        }
    });

    // Keep only field types that name a real struct — scalar
    // fields and slices-of-scalar drop out, so `infer_struct`'s
    // FieldAccess arm only ever returns a known struct name. The description of
    // a collection, map or tuple field stays when it leads to one.
    field_types.retain(|_, t| binders::leads_to_struct(t, &struct_defs));

    // Second pass — walk every expression, tracking var→struct bindings.
    let mut var_to_struct: ScopeMap<String> = ScopeMap::default();
    for item in &module.items {
        match item {
            Node::Let {
                name, ann, value, ..
            }
            | Node::Const {
                name,
                ty: ann,
                value,
                ..
            } => {
                walk_expr(
                    value,
                    &var_to_struct,
                    &returns,
                    &struct_defs,
                    &field_types,
                    &mut types,
                );
                update_binding(
                    name,
                    ann.as_ref(),
                    Some(value),
                    &struct_defs,
                    &returns,
                    &field_types,
                    &mut var_to_struct,
                );
            }
            Node::Assign { name, value, .. } => {
                walk_expr(
                    value,
                    &var_to_struct,
                    &returns,
                    &struct_defs,
                    &field_types,
                    &mut types,
                );
                if let Some(t) = infer_struct(value, &var_to_struct, &returns, &field_types) {
                    if struct_defs.contains(&t) {
                        var_to_struct.insert(name.clone(), t);
                    }
                }
            }
            Node::FnDef(fd, _) => {
                let (params, body) = (&fd.params, &fd.body);
                // Seed fn scope with module-level bindings, then add params.
                let mut fn_vars = var_to_struct.clone();
                for p in params {
                    update_binding(
                        &p.name,
                        Some(&p.ty),
                        None,
                        &struct_defs,
                        &returns,
                        &field_types,
                        &mut fn_vars,
                    );
                }
                for stmt in body {
                    walk_stmt(
                        stmt,
                        &mut fn_vars,
                        &returns,
                        &struct_defs,
                        &field_types,
                        &mut types,
                    );
                }
            }
            // Items that are themselves expressions used for their side
            // effect (rare at module scope, but the catch-all in lower.rs
            // does invoke lower_expr on them).
            other => walk_expr(
                other,
                &var_to_struct,
                &returns,
                &struct_defs,
                &field_types,
                &mut types,
            ),
        }
    }

    types
}

/// Record at the span of a `for .. in` or of a match arm the struct that its
/// name is bound to, for the rewrite of collection mutations.
fn record_binder(
    span: Span,
    name: &str,
    vars: &ScopeMap<String>,
    struct_defs: &Records,
    types: &mut FieldAccessTypes,
) {
    if let Some(owner) = vars.get(name) {
        if struct_defs.contains(owner) {
            types.insert(span, owner.clone());
        }
    }
}

/// Walk a function-body statement, mutating `fn_vars` for inner Let/Assign.
fn walk_stmt(
    stmt: &Node,
    fn_vars: &mut ScopeMap<String>,
    returns: &Callees,
    struct_defs: &Records,
    field_types: &FieldTypes,
    types: &mut FieldAccessTypes,
) {
    match stmt {
        Node::Let {
            name, ann, value, ..
        } => {
            walk_expr(value, fn_vars, returns, struct_defs, field_types, types);
            update_binding(
                name,
                ann.as_ref(),
                Some(value),
                struct_defs,
                returns,
                field_types,
                fn_vars,
            );
        }
        Node::Assign { name, value, .. } => {
            walk_expr(value, fn_vars, returns, struct_defs, field_types, types);
            let kept = binders::facts_of_assignment(name, value, fn_vars, returns, field_types);
            update_binding(
                name,
                None,
                Some(value),
                struct_defs,
                returns,
                field_types,
                fn_vars,
            );
            binders::install(name, kept, fn_vars);
        }
        Node::LetTuple { names, value, .. } => {
            walk_expr(value, fn_vars, returns, struct_defs, field_types, types);
            binders::bind_tuple(names, value, struct_defs, returns, field_types, fn_vars);
        }
        Node::Return { value: Some(v), .. } => {
            walk_expr(v, fn_vars, returns, struct_defs, field_types, types);
        }
        other => walk_expr(other, fn_vars, returns, struct_defs, field_types, types),
    }
}

/// Walk an expression, recording every `FieldAccess` whose receiver
/// resolves to a known struct type.
fn walk_expr(
    expr: &Node,
    vars: &ScopeMap<String>,
    returns: &Callees,
    struct_defs: &Records,
    field_types: &FieldTypes,
    types: &mut FieldAccessTypes,
) {
    match expr {
        Node::FieldAccess { receiver, span, .. } => {
            // Recurse first so nested FieldAccess entries get recorded
            // before we look up the outer one.
            walk_expr(receiver, vars, returns, struct_defs, field_types, types);
            if let Some(t) = infer_struct(receiver, vars, returns, field_types) {
                if struct_defs.contains(&t) {
                    types.insert(*span, t);
                }
            }
        }
        Node::MethodCall {
            receiver,
            args,
            span,
            ..
        } => {
            walk_expr(receiver, vars, returns, struct_defs, field_types, types);
            for a in args {
                walk_expr(a, vars, returns, struct_defs, field_types, types);
            }
            // The receiver's struct type stands at the call's own span too: the lowering
            // resolves an accessor without arguments (`s.len()`) to the load of `s.len`.
            if let Some(t) = infer_struct(receiver, vars, returns, field_types) {
                if struct_defs.contains(&t) {
                    types.insert(*span, t);
                }
            }
        }
        Node::Block { stmts, .. } => {
            // Inner Let/Assign in a block can shadow — use a snapshot.
            let mut local = vars.clone();
            for stmt in stmts {
                walk_stmt(stmt, &mut local, returns, struct_defs, field_types, types);
            }
        }
        Node::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            walk_expr(cond, vars, returns, struct_defs, field_types, types);
            let mut local = vars.clone();
            for stmt in then_branch {
                walk_stmt(stmt, &mut local, returns, struct_defs, field_types, types);
            }
            if let Some(else_b) = else_branch {
                let mut local = vars.clone();
                for stmt in else_b {
                    walk_stmt(stmt, &mut local, returns, struct_defs, field_types, types);
                }
            }
        }
        // RFC 0005 P0g — `receiver.field = value`. Two records are needed
        // for a nested write (`o.inner.v = x`):
        //   * walking the receiver records the inner `o.inner` FieldAccess
        //     span, so the write arm's `lower_expr(receiver, …)` resolves
        //     `o.inner` to the inner record's base address; and
        //   * the FieldAssign's *own* span must map to the receiver's
        //     struct type (`Inner`), since the write arm's Step-2 looks up
        //     `receiver_types[FieldAssign.span]` to index the field being
        //     stored. This mirrors how a FieldAccess read keys its own
        //     span on the receiver's struct name.
        // The RHS is walked too for any field accesses it contains.
        #[cfg(feature = "std-surface")]
        Node::FieldAssign {
            receiver,
            span,
            value,
            ..
        } => {
            walk_expr(receiver, vars, returns, struct_defs, field_types, types);
            if let Some(t) = infer_struct(receiver, vars, returns, field_types) {
                if struct_defs.contains(&t) {
                    types.insert(*span, t);
                }
            }
            walk_expr(value, vars, returns, struct_defs, field_types, types);
        }
        // RFC 0010 Phase J-A: region body — same walk as Block.
        #[cfg(feature = "std-surface")]
        Node::Region { body, .. } => {
            let mut local = vars.clone();
            for stmt in body {
                walk_stmt(stmt, &mut local, returns, struct_defs, field_types, types);
            }
        }
        // A `while` loop body is a scope, like a Block/If branch.
        Node::While { cond, body, .. } => {
            walk_expr(cond, vars, returns, struct_defs, field_types, types);
            let mut local = vars.clone();
            for stmt in body {
                walk_stmt(stmt, &mut local, returns, struct_defs, field_types, types);
            }
        }
        // A `for x in coll` body is likewise a scope. The loop name is a new
        // binding of an element of the collection, for one pass of the loop.
        Node::ForEach {
            var,
            collection,
            body,
            span,
        } => {
            walk_expr(collection, vars, returns, struct_defs, field_types, types);
            let mut local = vars.clone();
            let element = binders::element_of(collection, vars, returns, field_types);
            binders::bind(var, element.as_deref(), struct_defs, &mut local);
            record_binder(*span, var, &local, struct_defs, types);
            for stmt in body {
                walk_stmt(stmt, &mut local, returns, struct_defs, field_types, types);
            }
        }
        // A counted `for` body has the same lexical scope as `while` and
        // `for-each`. Preserve the existing receiver metadata for field
        // accesses in the body; otherwise lowering can only see the loop
        // node and a fixed-array field write may evade its capability gate.
        // The bounds read the outer names; the loop name is a number.
        Node::For {
            var,
            start,
            end,
            body,
            span,
            ..
        } => {
            walk_expr(start, vars, returns, struct_defs, field_types, types);
            walk_expr(end, vars, returns, struct_defs, field_types, types);
            let mut local = vars.clone();
            binders::bind(var, None, struct_defs, &mut local);
            // A number: the name of no struct and of no collection.
            types.insert(*span, String::new());
            for stmt in body {
                walk_stmt(stmt, &mut local, returns, struct_defs, field_types, types);
            }
        }
        // Each arm is a scope: its pattern names shadow the outer ones. A bare
        // name binds the whole scrutinee and takes its type; the type of a
        // payload is not tracked here.
        Node::Match {
            scrutinee, arms, ..
        } => {
            walk_expr(scrutinee, vars, returns, struct_defs, field_types, types);
            for arm in arms {
                let mut local = vars.clone();
                let whole = matches!(arm.pattern, crate::ast::Pattern::Ident(_));
                let value = whole.then_some(scrutinee.as_ref());
                for name in pattern_names(&arm.pattern) {
                    update_binding(
                        name,
                        None,
                        value,
                        struct_defs,
                        returns,
                        field_types,
                        &mut local,
                    );
                }
                if let crate::ast::Pattern::Ident(name) = &arm.pattern {
                    record_binder(arm.span, name, &local, struct_defs, types);
                }
                for node in arm.guard.iter().chain([&arm.body]) {
                    walk_stmt(node, &mut local, returns, struct_defs, field_types, types);
                }
            }
        }
        // Every other node is no scope: its children are walked in place, so an
        // operand of a new node kind cannot be skipped.
        other => {
            for child in super::closures::node_children_ref(other) {
                walk_expr(child, vars, returns, struct_defs, field_types, types);
            }
        }
    }
}
