// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! May an argument of an insert give its place another map?
//!
//! `rebind` writes `PLACE.insert(k, v)` as an assignment that reads the map after the arguments
//! ran. With `o.ids.insert(1, swap(o))`, where `swap` does `o.ids = mk()`, that changes what the
//! program computes. So an argument that assigns the place itself is in doubt. A call gives a
//! local variable no other map; it may give one to a field or an element when it gets more than
//! numbers, bools and strings, and either the module stores one somewhere that is no insert, or
//! the module can call a function of another file, or the argument calls one of an `extern` block.
//! No call is followed. Everything that is done with an array counts as a store of an element, but
//! for what `changes` names.

use std::collections::BTreeSet;

use super::ty::{Ty, element, is_float};
use super::{Engine, Typer};
use crate::ast::{Literal, Module, Node, TypeAnn};
use crate::eval::callees;
use crate::type_checker::nerve_walk::{any, walk};

impl Typer<'_> {
    /// Is an insert in `place` with `args` not certain? Then its statement stays as it is.
    pub(super) fn in_doubt(&mut self, place: &Node, args: &[Node]) -> bool {
        let at = marks(place);
        let slot = at.iter().any(|mark| mark.starts_with('['));
        // A call and a store by an address give a local variable no other map.
        let end = match at.last() {
            Some(end) if end.starts_with('[') => "[]",
            Some(end) if end.starts_with('.') => end,
            _ => "",
        };
        let hits = |node: &Node| match replaces(node) {
            // `lends` reads the type of the receiver.
            Some(_) if matches!(node, Node::MethodCall { .. }) => false,
            Some(mark) if mark == "[]" => slot,
            Some(mark) => at.contains(&mark) || mark.is_empty() && !end.is_empty(),
            None => false,
        };
        let hit = args.iter().any(|arg| any(arg, &hits));
        let open = self.stores.contains(end) || self.stores.contains("");
        // A function of an `extern` block may store by an address, also of one in another file.
        let far =
            |node: &Node| matches!(node, Node::Call { callee, .. } if callees::is_foreign(callee));
        let open = open || args.iter().any(|arg| any(arg, &far));
        hit || !end.is_empty() && open && args.iter().any(|arg| self.lends(arg, end == "[]"))
    }

    /// Does `arg` call a function of the program that gets more than numbers, bools and strings,
    /// or a method that changes the elements of an array, when the place is one (`slot`)?
    fn lends(&mut self, arg: &Node, slot: bool) -> bool {
        let mut nodes = Vec::new();
        walk(arg, &mut |node| nodes.push(node));
        nodes.into_iter().any(|node| match node {
            // A function value may hold the struct itself.
            Node::Call { callee, args, span } => {
                self.bound(callee).is_some()
                    || self.decls.std_params(callee, *span).is_none() && self.hands(args)
            }
            // A method of a collection is one of std, or the program has a function of its name.
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } => {
                let of = self.expr(&mut (**receiver).clone());
                let changes = callees::is_own_method(method) || slot && changes(method).is_some();
                let inner = element(of.clone());
                !plain(&of) && (inner == Ty::No || changes && !plain(&inner)) || self.hands(args)
            }
            _ => false,
        })
    }

    /// Is one of `args` more than a number, a bool or a string? A cast hides nothing.
    fn hands(&mut self, args: &[Node]) -> bool {
        args.iter().any(|arg| {
            let of = match arg {
                Node::As { expr, .. } => &**expr,
                other => other,
            };
            !plain(&self.expr(&mut of.clone()))
        })
    }
}

/// A number, a bool or a string: no map is reached through it.
fn plain(ty: &Ty) -> bool {
    let word = |name: &str| matches!(name, "bool" | "string" | "String" | "str");
    match ty {
        Ty::Lit | Ty::Is(TypeAnn::ScalarBool) => true,
        Ty::Is(TypeAnn::Named(name)) if word(name) => true,
        Ty::Is(of) => ty.int().is_some() || is_float(of),
        Ty::Never | Ty::No => false,
    }
}

/// The variable of a place, then each field and slot on the way to it.
fn marks(place: &Node) -> Vec<String> {
    match place {
        Node::Lit(Literal::Ident(name), _) => vec![name.clone()],
        Node::Paren(inner, _) => marks(inner),
        Node::FieldAccess {
            receiver, field, ..
        } => under(receiver, format!(".{field}")),
        Node::IndexAccess {
            receiver, index, ..
        } => under(receiver, slot(index)),
        _ => Vec::new(),
    }
}

fn under(place: &Node, mark: String) -> Vec<String> {
    let mut at = marks(place);
    at.push(mark);
    at
}

fn slot(index: &Node) -> String {
    match index {
        Node::Lit(at, _) => format!("[{at:?}]"),
        _ => "[]".to_string(),
    }
}

/// The mark of `name`, a method or the `vec_NAME` of std, but for one that leaves each element in
/// its slot. An append does: only a `pop` or a `remove` before it makes room for another element.
fn changes(name: &str) -> Option<String> {
    let kept = "new zeroed len length cap addr is_empty get get_str last contains contains_key \
                has clone push insert add";
    (!kept.split(' ').any(|kept| kept == name)).then(|| "[]".to_string())
}

/// What `node` gives another value: a variable, a field `.f`, an element `[]`, or by an address
/// any of them (the mark ""). An update of std that is stored to its own place replaces nothing.
fn replaces(node: &Node) -> Option<String> {
    let (mark, target, value) = match node {
        Node::Assign { name, value, .. } => (name.clone(), vec![name.clone()], value),
        Node::FieldAssign {
            receiver,
            field,
            value,
            ..
        } => {
            let mark = format!(".{field}");
            (mark.clone(), under(receiver, mark), value)
        }
        Node::IndexAssign {
            receiver,
            index,
            value,
            ..
        } => ("[]".to_string(), under(receiver, slot(index)), value),
        Node::Call { callee, .. } if callee.starts_with("__mind_store") => return Some("".into()),
        Node::Call { callee, .. } => return changes(callee.rsplit_once("vec_")?.1),
        Node::MethodCall { method, .. } => return changes(method),
        _ => return None,
    };
    let own = matches!(&**value, Node::MethodCall { receiver, method, .. }
        if matches!(method.as_str(), "insert" | "add" | "push") && marks(receiver) == target
            && !callees::is_own_method(method));
    (!own).then_some(mark)
}

/// The two questions to the module, for the pass of the updates: what does it give another value,
/// and can it call another file of the program (the mark "")?
pub(super) fn stores(module: &Module, engine: Engine) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    if engine == Engine::Updates {
        for item in &module.items {
            walk(item, &mut |node| found.extend(replaces(node)));
        }
        found.extend(callees::has_foreign().then(String::new));
    }
    found
}
