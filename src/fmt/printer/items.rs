// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Declarations: functions, records, enums, constants, imports, extern blocks, modules.

use super::Printer;
use super::exprs::{emit, emit_list};
use super::stmts::emit_block;
use crate::ast::{Attribute, EnumVariant, ExternFn, FnDefData, Node, Param, Span};

/// Emit an attribute list in canonical Rust-style `#[name]` / `#[name(args)]`
/// form (RFC 0012 §5), one per line at the current indent, up to the item.
pub(super) fn emit_attrs(p: &mut Printer, attrs: &[Attribute]) {
    for attr in attrs {
        p.push("#[");
        p.push_flat(attr.span.start(), attr.span.end());
        p.push("\n");
        p.push_indent();
    }
}

/// Emit `members` one to a line in braces, each with the comments that stand before it.
fn emit_members<T>(
    p: &mut Printer,
    members: &[T],
    span: Span,
    start: fn(&T) -> usize,
    each: fn(&mut Printer, &T),
) {
    p.push(" {\n");
    p.indent += 1;
    for member in members {
        p.emit_trivia_before(start(member));
        p.push_indent();
        each(p, member);
        p.push("\n");
    }
    p.emit_trivia_before(span.end());
    p.indent -= 1;
    p.push_indent();
    p.push("}");
}

pub(super) fn emit_item(p: &mut Printer, node: &Node) {
    match node {
        Node::FnDef(data, span) => emit_fn(p, data, *span),
        Node::StructDef {
            name,
            fields,
            attrs,
            span,
            ..
        } => {
            emit_attrs(p, attrs);
            p.push_pub(*span);
            // `struct X { … }` or `type X { … }`.
            let named = p.find(span.start(), name);
            p.push_flat(span.start(), named);
            p.push(" ");
            p.push(name);
            emit_members(
                p,
                fields,
                *span,
                |f| f.span.start(),
                |p, f| {
                    p.push_flat(f.span.start(), f.span.end());
                    p.push(",");
                },
            );
        }
        Node::EnumDef {
            name,
            variants,
            attrs,
            span,
            ..
        } => {
            emit_attrs(p, attrs);
            p.push_pub(*span);
            p.push("enum ");
            p.push(name);
            emit_members(p, variants, *span, |v| v.span.start(), emit_variant);
        }
        Node::Const {
            name,
            ty,
            value,
            attrs,
            span,
        } => {
            emit_attrs(p, attrs);
            p.push_pub(*span);
            p.push("const ");
            p.push(name);
            emit_annotation(p, ty.is_some(), span.start());
            p.push(" = ");
            emit(p, value);
        }
        Node::ExternConst { span, .. } | Node::Export { span, .. } => {
            p.push_pub(*span);
            emit_line(p, *span);
        }
        Node::TypeAlias { attrs, span, .. } => {
            emit_attrs(p, attrs);
            p.push_pub(*span);
            let eq = p.find(span.start(), "=");
            p.push_flat(span.start(), eq);
            p.push(" = ");
            emit_line(p, Span::new(eq + 1, span.end()));
        }
        Node::Import {
            path, alias, span, ..
        } => {
            p.push_pub(*span);
            p.push("import ");
            p.push(&path.join("."));
            // The alias is the name that each call site uses, so it is never left out.
            if let Some(name) = alias {
                p.push(" as ");
                p.push(name);
            }
            p.push(";");
        }
        Node::TraitDef {
            name,
            methods,
            span,
            ..
        } => {
            p.push_pub(*span);
            p.push("trait ");
            p.push(name);
            emit_members(
                p,
                methods,
                *span,
                |m| m.span.start(),
                |p, m| {
                    emit_signature(p, &m.name, &[], &m.params, m.ret_type.is_some(), m.span);
                    if p.code[m.span.end()..].trim_start().starts_with(';') {
                        p.push(";");
                    }
                },
            );
        }
        Node::ImplBlock {
            trait_name,
            type_name,
            methods,
            span,
        } => {
            p.push_pub(*span);
            p.push(&format!("impl {trait_name} for {type_name}"));
            emit_members(p, methods, *span, Node::span_start, emit);
        }
        // RFC 0010 Phase A: the extern "C" block in canonical form.
        Node::ExternBlock { fns, span, .. } => {
            p.push_pub(*span);
            p.push_flat(span.start(), p.find(span.start(), "{"));
            emit_members(p, fns, *span, |f| f.span.start(), emit_extern_fn);
        }
        _ => emit(p, node),
    }
}

/// Print a one-line declaration as canonical text, with no `;`.
fn emit_line(p: &mut Printer, span: Span) {
    let text = p.text(span.start(), span.end());
    let text = text.strip_suffix(';').unwrap_or(text);
    p.push(&crate::fmt::tokens::flat(text));
}

/// Print `: T` for a `let` or `const` that starts at `start` and has an annotation.
pub(super) fn emit_annotation(p: &mut Printer, written: bool, start: usize) {
    if written {
        let colon = p.find(start, ":");
        p.push(": ");
        p.push_flat(colon + 1, p.find(colon, "="));
    }
}

fn emit_variant(p: &mut Printer, v: &EnumVariant) {
    // The discriminant stays as the source has it: for `#[bimap]` a table that is not valid
    // (E2020) must not become a valid one.
    let eq = p.find(v.span.start(), "=").min(v.span.end());
    p.push_flat(v.span.start(), eq);
    if eq < v.span.end() {
        p.push(" = ");
        p.push(p.text(eq + 1, v.span.end()));
    }
    p.push(",");
}

fn emit_fn(p: &mut Printer, data: &FnDefData, span: Span) {
    emit_attrs(p, &data.attrs);
    p.push_pub(span);
    let ret = data.ret_type.is_some();
    emit_signature(p, &data.name, &data.type_params, &data.params, ret, span);
    p.push(" ");
    emit_block(p, &data.body, span.end());
}

/// Print `fn name<T>(a: A) -> R`. A receiver `self` is printed as written, with or with no type.
fn emit_signature(
    p: &mut Printer,
    name: &str,
    type_params: &[String],
    params: &[Param],
    has_ret: bool,
    span: Span,
) {
    p.push("fn ");
    p.push(name);
    if !type_params.is_empty() {
        p.push(&format!("<{}>", type_params.join(", ")));
    }
    p.push("(");
    emit_params(p, params);
    p.push(")");
    emit_return_type(p, params, has_ret, span);
}

pub(super) fn emit_params(p: &mut Printer, params: &[Param]) {
    emit_list(p, params, |p, param| {
        p.push_flat(param.span.start(), param.span.end());
    });
}

/// Print ` -> R`, read between the last parameter and the body or the end of `span`.
pub(super) fn emit_return_type(p: &mut Printer, params: &[Param], has_ret: bool, span: Span) {
    if has_ret {
        let from = params.last().map_or(span.start(), |q| q.span.end());
        let arrow = p.find(from, "->");
        p.push(" -> ");
        p.push_flat(arrow + 2, p.find(arrow, "{").min(span.end()));
    }
}

fn emit_extern_fn(p: &mut Printer, f: &ExternFn) {
    // `safe`, `unsafe` or neither, as written.
    let head = p.find(f.span.start(), "(");
    p.push_flat(f.span.start(), head);
    p.push("(");
    emit_params(p, &f.params);
    if f.is_varargs {
        p.push(if f.params.is_empty() { "..." } else { ", ..." });
    }
    p.push(")");
    emit_return_type(p, &f.params, f.ret_type.is_some(), f.span);
    p.push(";");
}

/// Emit a `module` or an `invariant`, which the tree holds as a plain block. Returns `false`
/// when the source wrote a plain block.
pub(super) fn emit_named_block(p: &mut Printer, stmts: &[Node], span: Span) -> bool {
    let text = p.text(span.start(), span.end());
    if text.starts_with("invariant") {
        // The tree keeps the predicates of an invariant only, so its text stays as written.
        p.push_pub(span);
        p.push_verbatim(span);
        return true;
    }
    if !text.starts_with("module") {
        return false;
    }
    emit_recorded_attrs(p, span);
    p.push_pub(span);
    if text.ends_with('}') {
        p.push_flat(span.start(), p.find(span.start(), "{"));
        p.push(" ");
        emit_block(p, stmts, span.end());
    } else {
        // `module NAME` with no braces: the file is the module.
        p.push_flat(span.start(), span.end());
    }
    true
}

/// The attributes of a form whose node has no place for them (see `ast::SourceSpelling`).
pub(super) fn emit_recorded_attrs(p: &mut Printer, span: Span) {
    let module = p.module;
    let recorded = module.spelling.module_attrs.iter();
    for (_, attrs) in recorded.filter(|(at, _)| *at == span) {
        emit_attrs(p, attrs);
    }
}
