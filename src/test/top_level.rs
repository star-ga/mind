// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Traversal of transparent blocks at module-item scope.

use std::collections::BTreeMap;

use crate::ast::{Literal, Module, Node, TypeAnn};
use crate::eval::closures::node_children_mut;
use crate::eval::eval_owned_symbol;

/// Return module items in source order, recursively flattening only blocks
/// encountered at module-item scope. Function bodies are opaque because a
/// `FnDef` is emitted directly and is never traversed.
pub(super) fn refs(items: &[Node]) -> Vec<&Node> {
    fn append<'a>(items: &'a [Node], out: &mut Vec<&'a Node>) {
        for item in items {
            match item {
                Node::Block { stmts, .. } => append(stmts, out),
                other => out.push(other),
            }
        }
    }
    let mut out = Vec::new();
    append(items, &mut out);
    out
}

pub(super) fn cloned(items: &[Node]) -> Vec<Node> {
    let mut items = items.to_vec();
    // The flat list loses which module declares an enum, so its casts are read before.
    number_block(&mut items, &Enums::new());
    refs(&items).into_iter().cloned().collect()
}

/// The enums that a line sees: the name, then the number of each variant. An enum with a payload
/// variant has none here.
type Enums = BTreeMap<String, BTreeMap<String, i64>>;

/// Write the number of `E::V` in each `E::V as <integer>` of `items`, by the nearest enclosing
/// block that declares `E`.
fn number_block(items: &mut [Node], outer: &Enums) {
    let mut seen = outer.clone();
    for item in items.iter() {
        if let Node::EnumDef { name, variants, .. } = item {
            let unit = variants.iter().all(|v| v.payload.is_empty());
            let numbers = variants.iter().filter(|_| unit);
            let numbers = numbers.map(|v| (v.name.clone(), v.number));
            seen.insert(name.clone(), numbers.collect());
        }
    }
    for item in items {
        number_casts(item, &seen);
    }
}

fn number_casts(node: &mut Node, seen: &Enums) {
    match node {
        Node::Block { stmts, .. } => return number_block(stmts, seen),
        Node::FnDef(function, _) => {
            function.body.iter_mut().for_each(|n| number_casts(n, seen));
        }
        Node::Closure(closure, _) => {
            closure.body.iter_mut().for_each(|n| number_casts(n, seen));
        }
        Node::As { expr, ty, .. } if is_integer(ty) => {
            if let Some(number) = variant_number(expr, seen) {
                **expr = Node::Lit(Literal::Int(number), expr.span());
            }
        }
        _ => {}
    }
    for child in node_children_mut(node) {
        number_casts(child, seen);
    }
}

fn variant_number(node: &Node, seen: &Enums) -> Option<i64> {
    match node {
        Node::Paren(inner, _) => variant_number(inner, seen),
        Node::Lit(Literal::Ident(path), _) => {
            let (name, variant) = path.rsplit_once("::")?;
            seen.get(name)?.get(variant).copied()
        }
        _ => None,
    }
}

fn is_integer(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32 | TypeAnn::ScalarI64 | TypeAnn::ScalarU32 => true,
        TypeAnn::Named(name) => matches!(
            name.as_str(),
            "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64"
        ),
        _ => false,
    }
}

/// Give the declarations of an imported module their owned names. A call keeps the written name, so
/// an end that a call of a function without a result leaves open is closed before, as in a build.
pub(super) fn qualify_module_declarations(module: &mut Module, owner: &str, globals: bool) {
    fn qualify(items: &mut [Node], owner: &str, globals: bool) {
        for item in items {
            match item {
                Node::FnDef(function, _) => {
                    function.name = eval_owned_symbol(owner, &function.name);
                }
                Node::Const { name, .. } => {
                    *name = eval_owned_symbol(owner, name);
                }
                Node::Let { name, .. } if globals => {
                    *name = eval_owned_symbol(owner, name);
                }
                Node::Block { stmts, .. } => qualify(stmts, owner, globals),
                _ => {}
            }
        }
    }
    #[cfg(feature = "std-surface")]
    if let Some(closed) = crate::type_checker::lowering_refusals::close_open_ends(module, false) {
        *module = closed;
    }
    qualify(&mut module.items, owner, globals);
    #[cfg(feature = "std-surface")]
    crate::eval::type_names::resolve_aliases(module);
}
