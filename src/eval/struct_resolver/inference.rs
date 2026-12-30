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

//! Declaration-driven record inference used by the field-access AST walk.

use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::type_names::FIXED_COPY;
use crate::scope_map::ScopeMap;

use super::{Callees, FieldTypes, binders};

/// Peel borrow / slice wrappers off a type annotation and return the
/// inner `Named` type name, if any. `&Cfg` / `&mut Cfg` / `[Cfg]` /
/// `&[Cfg]` all resolve to `Cfg`; a bare `Named(Cfg)` passes through.
///
/// This is what lets a by-reference struct parameter (`c: &Cfg`) or a
/// `-> &Cfg` return type seed the same field-access machinery that a
/// by-value `c: Cfg` parameter already used. It is purely additive:
/// non-`Ref`/`Slice` annotations that aren't `Named` still return
/// `None`, so no previously-emitted byte changes.
pub(super) fn unwrap_to_named(ty: &TypeAnn) -> Option<&str> {
    match ty {
        TypeAnn::Named(t) => Some(t.as_str()),
        TypeAnn::Ref { target, .. } => unwrap_to_named(target),
        TypeAnn::Slice { element, .. } => unwrap_to_named(element),
        _ => None,
    }
}

/// The type of `out` when `value` is a copy `{ .. let mut out: T = ..; .. out }` of a list for a
/// fixed array (`int_types::places::fixed_copy`).
pub(super) fn copied(value: &Node) -> Option<&TypeAnn> {
    let Node::Block { stmts, .. } = value else {
        return None;
    };
    let [.., Node::Lit(Literal::Ident(out), _)] = &stmts[..] else {
        return None;
    };
    let mut lets = stmts.iter().filter_map(|stmt| match stmt {
        Node::Let { name, ann, .. } if name == out => ann.as_ref(),
        _ => None,
    });
    lets.next().filter(|_| out.starts_with(FIXED_COPY))
}

fn array_element_struct(ty: &TypeAnn, struct_defs: &[String]) -> Option<String> {
    let TypeAnn::Array { element, .. } = ty else {
        return None;
    };
    let name = unwrap_to_named(element)?;
    struct_defs
        .iter()
        .any(|known| known == name)
        .then(|| name.to_string())
}

pub(super) fn fixed_array_element_key(name: &str) -> String {
    // NUL cannot occur in a parsed identifier, so this internal side-table key
    // cannot alias a user binding.
    format!("\0fixed-array-element:{name}")
}

// A present scalar binding must stop Ident inference from falling back to a
// same-named module const. NUL cannot occur in source identifiers or struct
// names, so this value occupies the lexical slot without resolving as a type.
pub(super) const NON_AGGREGATE_BINDING: &str = "\0non-aggregate-binding";

pub(super) fn update_binding(
    name: &str,
    ann: Option<&TypeAnn>,
    value: Option<&Node>,
    struct_defs: &[String],
    returns: &Callees,
    field_types: &FieldTypes,
    out: &mut ScopeMap<String>,
) {
    // Resolve the new value against the previous lexical binding first (`let a
    // = a` may intentionally read an outer `a`), then replace both side-table
    // entries together. A scalar shadow or reassignment must clear stale struct
    // and array-element knowledge instead of authorizing a later field load.
    let declared_struct = if value.is_none() || returns.written {
        ann.and_then(unwrap_to_named)
            .filter(|candidate| struct_defs.iter().any(|known| known == *candidate))
            .map(str::to_string)
    } else {
        None
    };
    let direct = value
        .and_then(|node| infer_struct(node, out, returns, field_types))
        .or(declared_struct);
    let element = ann
        .and_then(|ty| array_element_struct(ty, struct_defs))
        .or_else(|| {
            value.and_then(|node| infer_array_element_struct(node, out, returns, field_types))
        });
    let facts = binders::facts(ann, value, out, returns, field_types);

    out.remove(name);
    out.remove(&fixed_array_element_key(name));
    out.insert(
        name.to_string(),
        direct
            .filter(|name| struct_defs.iter().any(|s| s == name))
            .unwrap_or_else(|| NON_AGGREGATE_BINDING.to_string()),
    );
    out.insert(
        fixed_array_element_key(name),
        element
            .filter(|name| struct_defs.iter().any(|s| s == name))
            .unwrap_or_else(|| NON_AGGREGATE_BINDING.to_string()),
    );
    binders::install(name, facts, out);
}

pub(super) fn infer_array_element_struct(
    expr: &Node,
    vars: &ScopeMap<String>,
    returns: &Callees,
    field_types: &FieldTypes,
) -> Option<String> {
    match expr {
        Node::Lit(Literal::Ident(name), _) => vars
            .get(&fixed_array_element_key(name))
            .cloned()
            .or_else(|| {
                crate::ir::module_const_type(name).and_then(|ty| match ty {
                    TypeAnn::Array { element, .. } => unwrap_to_named(&element).map(str::to_string),
                    _ => None,
                })
            }),
        Node::Block { .. } => match copied(expr)? {
            TypeAnn::Generic { args: parts, .. } => {
                unwrap_to_named(parts.first()?).map(str::to_string)
            }
            TypeAnn::Array { element, .. } => unwrap_to_named(element).map(str::to_string),
            _ => None,
        },
        Node::ArrayLit { elements, .. } if !elements.is_empty() => {
            let first = infer_struct(&elements[0], vars, returns, field_types)?;
            elements
                .iter()
                .all(|item| {
                    infer_struct(item, vars, returns, field_types).as_deref() == Some(&first)
                })
                .then_some(first)
        }
        Node::Call { callee, args, span } => {
            let ret = call_type(callee, args, *span, vars, returns, field_types)?;
            match ret {
                TypeAnn::Array { element, .. } => match *element {
                    TypeAnn::Named(name) => Some(name),
                    _ => None,
                },
                _ => None,
            }
        }
        Node::Paren(inner, _) | Node::Ref { inner, .. } => {
            infer_array_element_struct(inner, vars, returns, field_types)
        }
        _ => None,
    }
}

/// The declared result of a call, a generic one at the records of its arguments.
pub(super) fn call_type(
    callee: &str,
    args: &[Node],
    span: Span,
    vars: &ScopeMap<String>,
    returns: &Callees,
    field_types: &FieldTypes,
) -> Option<TypeAnn> {
    let record = |at: usize| infer_struct(args.get(at)?, vars, returns, field_types);
    returns.returns_at(callee, span, record)
}

/// The declared result of `method` of a record `owner`, a generic one as [`call_type`] reads it.
pub(super) fn method_type(
    owner: &str,
    method: &str,
    args: &[Node],
    vars: &ScopeMap<String>,
    returns: &Callees,
    field_types: &FieldTypes,
) -> Option<TypeAnn> {
    let name = format!("{}_{method}", owner.to_lowercase());
    // A method of a value of std gives what std declares, also beside a function of that name.
    returns.std_result(owner, method).unwrap_or_else(|| {
        returns.method_returns_at(&name, |at| match at.checked_sub(1) {
            Some(at) => infer_struct(args.get(at)?, vars, returns, field_types),
            None => Some(owner.to_string()),
        })
    })
}

/// Infer the struct-type name of an expression, if known. Returns
/// `None` for scalar / unresolvable / not-a-struct expressions.
pub(super) fn infer_struct(
    expr: &Node,
    vars: &ScopeMap<String>,
    returns: &Callees,
    field_types: &FieldTypes,
) -> Option<String> {
    match expr {
        // The most common cases first — direct StructLit + Ident lookup.
        Node::StructLit { name, .. } => Some(name.clone()),
        Node::Lit(Literal::Ident(v), _) => vars.get(v).cloned().or_else(|| {
            crate::ir::module_const_type(v).and_then(|ty| unwrap_to_named(&ty).map(str::to_string))
        }),
        Node::Call { callee, args, span } => {
            let ret = call_type(callee, args, *span, vars, returns, field_types)?;
            unwrap_to_named(&ret).map(str::to_owned)
        }
        Node::Lit(Literal::Str(_), _) if returns.written => Some("String".to_string()),
        Node::Paren(inner, _) => infer_struct(inner, vars, returns, field_types),
        Node::Ref { inner, .. } => infer_struct(inner, vars, returns, field_types),
        Node::IndexAccess { receiver, .. } => {
            infer_array_element_struct(receiver, vars, returns, field_types)
                .filter(|of| of != NON_AGGREGATE_BINDING)
                .or_else(|| match returns.before {
                    true => None,
                    false => binders::element_of(receiver, vars, returns, field_types),
                })
        }
        // Chained access — `a.b` resolves to the struct type of field `b`
        // when that field is itself struct-typed. We first resolve the
        // receiver `a` to its struct name `S` (recursively, so deeper
        // chains `a.b.c` work), then look up `(S, b)` in the per-field
        // type table built from the `StructDef` declarations. The table
        // already peeled `&T` / `[T]` wrappers and dropped scalar fields,
        // so a hit is always a known inner struct name and a scalar field
        // (`o.tag`) returns `None` exactly as before — keeping this arm
        // purely additive (nested struct-typed fields are absent from the
        // keystone and all of std, so no currently-emitted byte changes).
        Node::FieldAccess {
            receiver, field, ..
        } => {
            let recv_struct = infer_struct(receiver, vars, returns, field_types)?;
            field_types.get(&(recv_struct, field.clone())).cloned()
        }
        // BLOCKER 2 — UFCS method call bound to a `let`. `let s2 = s.grow(b)`
        // desugars in lowering to the free function `{lowercase(T)}_{method}`
        // (here `buf_grow`) with the receiver threaded first. For a later
        // `s2.field` access to resolve, `s2` must be recorded as the desugared
        // target's *return* struct type — exactly as the direct-call form
        // (`let s2 = buf_grow(s, b)`) already resolves through the `Node::Call`
        // arm above. We resolve the receiver's struct `T`, form the same
        // `{T.to_lowercase()}_{method}` name the lowering arm emits, and look
        // up its declared return type. A zero-arg accessor of a struct field
        // of `T` has the type of the field, unless `T` has a method of that name.
        Node::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            let found = infer_struct(receiver, vars, returns, field_types);
            let Some(recv_struct) = found.filter(|of| of != NON_AGGREGATE_BINDING) else {
                return binders::read_of(receiver, method, vars, returns, field_types);
            };
            let field = field_types.get(&(recv_struct.clone(), method.clone()));
            if let Some(field) = field.filter(|_| {
                args.is_empty() && returns.method_over_field(&recv_struct, method).is_none()
            }) {
                return Some(field.clone());
            }
            let ret = method_type(&recv_struct, method, args, vars, returns, field_types)?;
            unwrap_to_named(&ret).map(str::to_owned)
        }
        _ => None,
    }
}
