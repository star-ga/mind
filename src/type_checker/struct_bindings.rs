// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Preserve known struct identity separately from the loose scalar/tensor ABI.

use super::{
    ClassCtx, LET_CLASS_MISMATCH_CODE, Pretty, SCALAR_INTO_STRUCT_CODE, ScalarClass, class_noun,
    confident_scalar_class, diag_from_span, intra_lookup_fn, resolve::closure_names,
    scalar_class_of_ann,
};
use crate::ast::{Field, Literal, Node, TypeAnn};
use std::collections::BTreeMap;

/// Whether `node` is a whole number that the source `src` writes, also negated or in parentheses.
/// In a float place it is that float. The words `true` and `false` are no numbers.
fn whole_literal(node: &Node, src: &str) -> bool {
    match node {
        Node::Lit(Literal::Int(_), span) => {
            let text = src.get(span.start()..span.end()).unwrap_or_default();
            !matches!(text.trim(), "true" | "false")
        }
        Node::Neg { operand: inner, .. } | Node::Paren(inner, _) => whole_literal(inner, src),
        _ => false,
    }
}

/// Whether a value of the class `found` cannot stand in a place of the class `place`. A whole
/// number that the source writes is the float of a float place.
pub(super) fn clash(place: ScalarClass, found: ScalarClass, value: &Node, src: &str) -> bool {
    place != found && !(place == ScalarClass::Float && whole_literal(value, src))
}

/// Whether `value` is surely an integer, and no whole number that the source writes.
pub(super) fn int_value(value: &Node, ctx: &ClassCtx, src: &str) -> bool {
    confident_scalar_class(value, ctx) == Some(ScalarClass::Int) && !whole_literal(value, src)
}

/// The structs of a file, each with the class of its scalar fields.
pub(super) type StructFields = BTreeMap<String, Vec<(String, Option<ScalarClass>)>>;

/// Two inline modules can declare one name: then no field of it has a known class.
pub(super) fn add_struct(name: &str, fields: &[Field], names: &mut StructFields) {
    let classes: Vec<_> = fields
        .iter()
        .map(|f| (f.name.clone(), scalar_class_of_ann(&f.ty)))
        .collect();
    names
        .entry(name.to_string())
        .and_modify(|known| {
            let differs = known.iter_mut().filter(|field| !classes.contains(field));
            differs.for_each(|field| field.1 = None);
            known.extend(classes.iter().map(|(name, _)| (name.clone(), None)));
        })
        .or_insert(classes);
}

fn struct_value_name(node: &Node, ctx: &ClassCtx) -> Option<String> {
    match node {
        // A closure is no struct value: its name has a rule of its own (E2037).
        _ if closure_names::is_environment(node) => None,
        Node::StructLit { name, .. } if struct_name_in_scope(name) => Some(name.clone()),
        Node::Paren(inner, _) => struct_value_name(inner, ctx),
        Node::Lit(Literal::Ident(name), _) => ctx.structs.get(name).cloned(),
        Node::Call { callee, .. } => intra_lookup_fn(callee).and_then(|sig| match sig.ret_type {
            Some(TypeAnn::Named(name)) if struct_name_in_scope(&name) => Some(name),
            _ => None,
        }),
        _ => None,
    }
}

/// Inline modules are transparent declaration blocks. Do not descend into
/// function bodies: their local declarations belong to a separate scope.
pub(super) fn collect_struct_names(items: &[Node], names: &mut StructFields) {
    for item in items {
        match item {
            Node::StructDef { name, fields, .. } => add_struct(name, fields, names),
            Node::Block { stmts, .. } => collect_struct_names(stmts, names),
            _ => {}
        }
    }
}

pub(super) fn seed_let(name: &str, ann: &Option<TypeAnn>, value: &Node, ctx: &mut ClassCtx) {
    let struct_name = match ann {
        Some(TypeAnn::Named(ty)) if struct_name_in_scope(ty) => Some(ty.clone()),
        Some(_) => None,
        None => struct_value_name(value, ctx),
    };
    if let Some(ty) = struct_name {
        ctx.structs.insert(name.to_string(), ty);
    } else {
        ctx.structs.remove(name);
    }
}

pub(super) fn check_assignment(
    name: &str,
    value: &Node,
    ctx: &ClassCtx,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    if let Some(struct_name) = ctx
        .structs
        .get(name)
        .filter(|_| confident_scalar_class(value, ctx).is_some())
    {
        let message = format!(
            "cannot replace struct binding `{name}` (`{struct_name}`) with a scalar; construct a struct value"
        );
        errs.push(diag_from_span(
            src,
            file,
            message,
            value.span(),
            SCALAR_INTO_STRUCT_CODE,
        ));
    }
}

// ── E2026 — locally-declared struct names ─────────────────────────────
//
// The names of every module-level `struct` in the file being checked, so the
// `let` arm can recognise a struct-typed annotation (`let v: Value = …`) even
// inside the FnDef-body mini-module recursion (whose sub-module holds only the
// body statements, NO `StructDef` items). Same merge-on-install / restore-on-
// drop discipline as `INTRA_FN_SIGS` / `FIXED_BYTES_LOCALS`.
thread_local! {
    static STRUCT_NAMES: std::cell::RefCell<Option<StructFields>> =
        const { std::cell::RefCell::new(None) };
}

/// True iff `name` is a `struct` declared in the module currently being
/// checked. `false` when the side-table is unpopulated (no module context).
pub(super) fn struct_name_in_scope(name: &str) -> bool {
    STRUCT_NAMES.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|set| set.contains_key(name))
    })
}

/// The field `field` of the struct `of`, with its class when it is a scalar.
pub(super) fn field_of(of: &str, field: &str) -> Option<Option<ScalarClass>> {
    STRUCT_NAMES.with(|cell| {
        let slot = cell.borrow();
        let fields = slot.as_ref()?.get(of)?;
        fields.iter().find(|(n, _)| n == field).map(|(_, c)| *c)
    })
}

/// A number goes into a field as into a `let`: one of the other class needs a cast.
pub(super) fn check_field_value(
    (of, field): (&str, &str),
    value: &Node,
    ctx: &ClassCtx,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let (Some(want), Some(got)) = (
        field_of(of, field).flatten(),
        confident_scalar_class(value, ctx),
    ) else {
        return;
    };
    if clash(want, got, value, src) {
        let hint = match want {
            ScalarClass::Float => "write `3.0` for `3`, and `n as f64` for a variable",
            ScalarClass::Int => "use an explicit cast (`x as i64`)",
        };
        let message = format!(
            "no implicit int↔float conversion: the field `{field}` of `{of}` takes {}, and this is {}; {hint}",
            class_noun(want),
            class_noun(got),
        );
        errs.push(diag_from_span(
            src,
            file,
            message,
            value.span(),
            LET_CLASS_MISMATCH_CODE,
        ));
    }
}

/// Check the struct literals of `node`, also inside of a literal of a struct, an array or a tuple.
pub(super) fn check_literals(
    node: &Node,
    ctx: &ClassCtx,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    match node {
        Node::StructLit { name, fields, .. } => {
            for f in fields {
                check_field_value((name, &f.name), &f.value, ctx, src, file, errs);
                check_literals(&f.value, ctx, src, file, errs);
            }
        }
        Node::ArrayLit { elements, .. } | Node::Tuple { elements, .. } => {
            for element in elements {
                check_literals(element, ctx, src, file, errs);
            }
        }
        Node::Paren(inner, _) => check_literals(inner, ctx, src, file, errs),
        _ => {}
    }
}

/// RAII guard for `STRUCT_NAMES`; merges onto any parent table (so the fn-body
/// recursion keeps the enclosing module's structs visible) and restores the
/// previous table on drop.
pub(super) struct StructNamesGuard {
    prev: Option<StructFields>,
}

impl StructNamesGuard {
    pub(super) fn install(names: StructFields) -> Self {
        let prev = STRUCT_NAMES.with(|cell| {
            let mut slot = cell.borrow_mut();
            let prev = slot.clone();
            match slot.as_mut() {
                Some(existing) => existing.extend(names),
                None => *slot = Some(names),
            }
            prev
        });
        StructNamesGuard { prev }
    }
}

impl Drop for StructNamesGuard {
    fn drop(&mut self) {
        STRUCT_NAMES.with(|cell| *cell.borrow_mut() = self.prev.take());
    }
}
