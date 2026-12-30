// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! One name, two declarations. The `module { ... }` blocks of one file share one namespace.
//! The last `const` of a name is the one that each of them reads, so a block that declares the
//! name with another value and reads it is refused. So is a block that casts or prints a value
//! which can be of its own `enum`, when a later `enum` of that name has another number for one of
//! its variants, or parts where the first has none. A block inside of a block sees the names around
//! it, at every depth: a read there is one of the block that declares the name. A read that sees no
//! declaration around it could mean each of the two.

use super::diag_from_span;
use crate::ast::{EnumVariant, Literal, Node, Pattern, Span, TypeAnn};
use crate::diagnostics::Diagnostic;
#[cfg(feature = "std-surface")]
use crate::diagnostics::{Severity, VALUE_CHANGE_CODE};
use crate::eval::closures::node_children_ref;

#[path = "duplicate_blocks.rs"]
mod blocks;

/// A `const` and the items of the block that declares it.
struct Declared<'a> {
    name: &'a str,
    ty: &'a Option<TypeAnn>,
    text: &'a str,
    span: Span,
    scope: &'a [Node],
}

pub(super) fn check(items: &[Node], src: &str, file: Option<&str>, errs: &mut Vec<Diagnostic>) {
    #[cfg(feature = "std-surface")]
    for (at, text) in crate::parser::lost::declared_again(items, src) {
        let mut warning = diag_from_span(src, file, text, at, VALUE_CHANGE_CODE);
        warning.severity = Severity::Warning;
        errs.push(warning);
    }
    enums(items, src, file, errs);
    blocks::check(items, src, file, errs);
    let mut all = Vec::new();
    collect(items, src, &mut all);
    for (at, one) in all.iter().enumerate() {
        // The last declaration of the name gives its value to every reader.
        let Some(last) = all[at + 1..].iter().rfind(|d| d.name == one.name) else {
            continue;
        };
        let other = (one.ty, one.text) != (last.ty, last.text);
        let read = || {
            let mut readers = readers(items, one.scope, one.name).into_iter();
            readers.any(|item| reads_free(item, one.name))
        };
        if other && read() {
            let name = one.name;
            errs.push(diag_from_span(
                src,
                file,
                format!(
                    "duplicate constant `{name}` with another value in the transparent module \
                     namespace; rename one declaration"
                ),
                one.span,
                "E2035",
            ));
        }
    }
}

/// The constants of `items` and of its module blocks, in the order of the constant table.
fn collect<'a>(items: &'a [Node], src: &'a str, all: &mut Vec<Declared<'a>>) {
    for item in items {
        match item {
            Node::Const {
                name,
                ty,
                value,
                span,
                ..
            } => {
                let at = value.span();
                all.push(Declared {
                    name,
                    ty,
                    text: src.get(at.start()..at.end()).unwrap_or_default(),
                    span: *span,
                    scope: items,
                });
            }
            Node::Block { stmts, .. } => collect(stmts, src, all),
            _ => {}
        }
    }
}

/// An enum that a later one replaces, with another number for a variant of the same name or with parts
/// where this one has none, and with a cast or a print of it in its own block. Each other variant
/// keeps its number.
fn enums(items: &[Node], src: &str, file: Option<&str>, errs: &mut Vec<Diagnostic>) {
    let mut all = Vec::new();
    collect_enums(items, &mut all);
    for (at, (name, variants, span, scope)) in all.iter().enumerate() {
        // Two enums of one list have a warning instead (`lost::twice`).
        let later = all[at + 1..].iter();
        let later = later.filter(|(n, _, _, list)| n == name && !std::ptr::eq(*scope, *list));
        let later: Vec<_> = later.flat_map(|(_, variants, ..)| *variants).collect();
        // The last enum with the variant gives its number to every block.
        let moved = |variant: &EnumVariant| {
            let last = later.iter().rfind(|other| other.name == variant.name);
            last.is_some_and(|other| other.number != variant.number)
        };
        // A value of an enum with parts is an address, and one of an enum without is a number.
        let parts = |variant: &EnumVariant| !variant.payload.is_empty();
        let other_form = later.iter().any(|variant| parts(variant)) != variants.iter().any(parts);
        if later.is_empty() || !other_form && !variants.iter().any(moved) {
            continue;
        }
        let mut functions = Vec::new();
        for item in readers(items, scope, name) {
            match item {
                Node::FnDef(..) => functions.push(item),
                Node::ImplBlock { methods, .. } => functions.extend(methods),
                _ => {}
            }
        }
        let of = Of { name, items, scope };
        let found = |f: &Node| any(vec![f], &|n| of.casts(n, f));
        if functions.into_iter().any(found) {
            errs.push(diag_from_span(
                src,
                file,
                format!(
                    "duplicate enum declaration `{name}` with other variants in the \
                     transparent module namespace, where a cast would give the number of the \
                     last one; rename one declaration"
                ),
                *span,
                "E2035",
            ));
        }
    }
}

/// An `enum`: its name, its variants, its place and the block that declares it.
type Enum<'a> = (&'a str, &'a [EnumVariant], Span, &'a [Node]);

fn collect_enums<'a>(items: &'a [Node], all: &mut Vec<Enum<'a>>) {
    for item in items {
        match item {
            Node::EnumDef {
                name,
                variants,
                span,
                ..
            } => all.push((name, variants, *span, items)),
            Node::Block { stmts, .. } => collect_enums(stmts, all),
            _ => {}
        }
    }
}

/// An enum by its name, with the file and with the block that declares it.
struct Of<'a> {
    name: &'a str,
    items: &'a [Node],
    scope: &'a [Node],
}

impl Of<'_> {
    /// Is `node` a cast in `function` of a value that can be of the enum, or the print of one? A
    /// value that is declared as another type, or made from a number, is not: `n as i32` stays.
    fn casts(&self, node: &Node, function: &Node) -> bool {
        match node {
            Node::As { expr, .. } => self.gives(expr, function),
            Node::Print { args, .. } => args.iter().any(|arg| self.gives(arg, function)),
            _ => false,
        }
    }

    /// Can `value` be of the enum? A call, a field and an element are what their declaration says.
    fn gives(&self, value: &Node, function: &Node) -> bool {
        let last = |list: &[Node]| list.last().is_some_and(|end| self.gives(end, function));
        match value {
            Node::Paren(inner, _) => self.gives(inner, function),
            Node::Lit(Literal::Ident(path), _) if path.contains("::") => owner_is(path, self.name),
            Node::Lit(Literal::Ident(local), _) => {
                let kinds = bindings(function, local, self.name, self.scope);
                kinds.is_empty() || kinds.contains(&true)
            }
            Node::Call { callee, .. } => self.declared(callee),
            Node::MethodCall {
                receiver, method, ..
            } => self.declared(method) || self.gives(receiver, function),
            Node::FieldAccess {
                receiver, field, ..
            } => self.declared(field) || self.gives(receiver, function),
            Node::IndexAccess { receiver, .. } => self.gives(receiver, function),
            Node::Block { stmts, .. } => last(stmts),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => last(then_branch) || last(else_branch.as_deref().unwrap_or_default()),
            Node::Match { arms, .. } => arms.iter().any(|arm| self.gives(&arm.body, function)),
            Node::Try { inner, .. } | Node::Ref { inner, .. } => self.gives(inner, function),
            _ => false,
        }
    }

    /// Does the file declare a function, a method or a field `written` whose type names the enum?
    fn declared(&self, written: &str) -> bool {
        let bare = written.rsplit([':', '.']).next().unwrap_or(written);
        let is = |name: &str| {
            let of = name.strip_suffix(bare);
            of.is_some_and(|of| of.is_empty() || of.ends_with('_'))
        };
        owner_is(written, self.name)
            || any(self.items.iter().collect(), &|node| match node {
                Node::FnDef(data, _) => {
                    is(&data.name) && data.ret_type.iter().any(|ty| type_is(ty, self.name))
                }
                Node::StructDef { fields, .. } => {
                    let mut own = fields.iter().filter(|field| field.name == bare);
                    own.any(|field| type_is(&field.ty, self.name))
                }
                _ => false,
            })
    }
}

fn owner_is(path: &str, name: &str) -> bool {
    path.rsplit_once("::")
        .is_some_and(|(owner, _)| owner.rsplit(['.', ':']).next() == Some(name))
}

/// For each parameter, `let` and range variable `local` of `function`: can it be of `name`?
fn bindings(function: &Node, local: &str, name: &str, scope: &[Node]) -> Vec<bool> {
    let mut kinds = Vec::new();
    if let Node::FnDef(data, _) = function {
        let own = data.params.iter().filter(|p| p.name == local);
        kinds.extend(own.map(|p| type_is(&p.ty, name)));
    }
    let found = std::cell::RefCell::new(kinds);
    any(vec![function], &|node| {
        match node {
            Node::Let {
                name: bound,
                ann,
                value,
                ..
            } if bound == local => found.borrow_mut().push(match ann {
                Some(ty) => type_is(ty, name),
                None => value_can_be(value, name, scope),
            }),
            Node::For { var, .. } if var == local => found.borrow_mut().push(false),
            Node::LetTuple { names, .. } if names.iter().any(|n| n == local) => {
                found.borrow_mut().push(true);
            }
            Node::ForEach { var, .. } if var == local => found.borrow_mut().push(true),
            _ => {}
        }
        false
    });
    found.into_inner()
}

/// Is `ty` the enum `name`, or has it a part of that type?
fn type_is(ty: &TypeAnn, name: &str) -> bool {
    let found = std::cell::Cell::new(false);
    crate::eval::type_aliases::each_name(ty.clone(), &|n| {
        found.set(found.get() || n.rsplit(['.', ':']).next() == Some(name));
        None
    });
    found.get()
}

fn value_can_be(value: &Node, name: &str, scope: &[Node]) -> bool {
    match value {
        Node::Paren(inner, _) => value_can_be(inner, name, scope),
        Node::Lit(Literal::Ident(path), _) => !path.contains("::") || owner_is(path, name),
        Node::Lit(..) | Node::Binary { .. } | Node::Logical { .. } | Node::As { .. } => false,
        Node::Call { callee, .. } if callee.contains("::") => owner_is(callee, name),
        Node::Call { callee, .. } => scope
            .iter()
            .find_map(|item| match item {
                Node::FnDef(data, _) if data.name == *callee => Some(data.ret_type.as_ref()),
                _ => None,
            })
            .is_none_or(|ret| ret.is_some_and(|ty| type_is(ty, name))),
        _ => true,
    }
}

/// Is `node` a read of `name`, as a value or as a bare pattern?
fn reads(node: &Node, name: &str) -> bool {
    match node {
        Node::Lit(Literal::Ident(read), _) => read == name,
        Node::Match { arms, .. } => arms
            .iter()
            .any(|arm| matches!(&arm.pattern, Pattern::Ident(read) if read == name)),
        _ => false,
    }
}

/// Does `item` read a `name` that it does not bind itself?
fn reads_free(item: &Node, name: &str) -> bool {
    match item {
        #[cfg(feature = "std-surface")]
        Node::FnDef(function, _) => {
            let own = function.params.iter().any(|param| param.name == name);
            !own && crate::eval::name_reads::reads(&function.body, name)
        }
        Node::ImplBlock { methods, .. } => methods.iter().any(|method| reads_free(method, name)),
        _ => any(vec![item], &|node| reads(node, name)),
    }
}

/// The declarations that see the `name` of the block `scope`, and those that see none.
fn readers<'a>(items: &'a [Node], scope: &'a [Node], name: &str) -> Vec<&'a Node> {
    let mut found = seen(scope, name);
    found.extend(outside(items, name));
    found
}

/// The declarations of the file `items` that see no declaration of `name` around them.
fn outside<'a>(items: &'a [Node], name: &str) -> Vec<&'a Node> {
    match declares(items, name) {
        true => Vec::new(),
        false => seen(items, name),
    }
}

/// The declarations of `scope`, and of each block in it that does not declare `name` again.
fn seen<'a>(scope: &'a [Node], name: &str) -> Vec<&'a Node> {
    let mut found = Vec::new();
    for item in scope {
        match item {
            Node::Block { stmts, .. } if declares(stmts, name) => {}
            Node::Block { stmts, .. } => found.extend(seen(stmts, name)),
            _ => found.push(item),
        }
    }
    found
}

fn declares(scope: &[Node], name: &str) -> bool {
    scope.iter().any(|item| match item {
        Node::Const { name: own, .. }
        | Node::EnumDef { name: own, .. }
        | Node::TypeAlias { name: own, .. } => own == name,
        _ => false,
    })
}

/// Is `wanted` true for a node of one of these declarations?
fn any(mut pending: Vec<&Node>, wanted: &dyn Fn(&Node) -> bool) -> bool {
    while let Some(node) = pending.pop() {
        if wanted(node) {
            return true;
        }
        match node {
            Node::FnDef(function, _) => pending.extend(&function.body),
            Node::Closure(closure, _) => pending.extend(&closure.body),
            Node::ImplBlock { methods, .. } => pending.extend(methods),
            _ => pending.extend(node_children_ref(node)),
        }
    }
    false
}
