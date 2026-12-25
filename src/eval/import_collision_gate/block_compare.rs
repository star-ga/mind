// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Does the function of one module do what the function of the same name of another one does?

use std::collections::BTreeSet;

use super::super::world::{Kind, World};
use super::super::{shape, without_spans};
use super::block_types::types;
use crate::ast::{FnDefData, Literal, Node, Span};
use crate::type_checker::nerve_walk;

/// The three answers. Of several, the last one here stands.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::import_collision_gate) enum Verdict {
    Same,
    /// The gate can not see it.
    Unknown,
    Different,
}

/// The pairs that are compared already: is it a constant, the two modules and the name.
pub(super) type Seen<'w> = BTreeSet<(bool, &'w str, &'w str, String)>;

/// A name that a body takes from outside of itself.
enum Part {
    Call,
    Read,
    Type,
}

#[derive(Default)]
struct Parts<'a> {
    taken: Vec<(Part, &'a str, Span)>,
    /// Something here is not followed, as a field read or a method call.
    opaque: bool,
}

/// The functions `name` of `bound` and of `meant`.
pub(super) fn functions<'w>(
    world: &'w World,
    name: &str,
    bound: &'w str,
    meant: &'w str,
    seen: &mut Seen<'w>,
) -> Verdict {
    if bound == meant || !seen.insert((false, bound, meant, name.to_string())) {
        return Verdict::Same;
    }
    let (Some(mine), Some(theirs)) = (world.units.get(bound), world.units.get(meant)) else {
        return Verdict::Different;
    };
    // No function of the name there: an `extern "C"` one is another function.
    let (Some(&a), Some(&b)) = (mine.fns.get(name), theirs.fns.get(name)) else {
        return Verdict::Different;
    };
    let text = shape(a);
    // Other names for the parameters and bindings alone say nothing about the value.
    let renamed = text != shape(b);
    if renamed && by_position(a) != by_position(b) {
        return Verdict::Different;
    }
    let (mine, theirs) = (own_names(a), own_names(b));
    // A name that is bound here can be read outside of its `let`: then it is the outer one.
    let outer = |name: &&str| is_outer(world, bound, name) || is_outer(world, meant, name);
    let verdict = match renamed || bindings(a).iter().any(outer) {
        true => Verdict::Unknown,
        false => Verdict::Same,
    };
    let verdict = verdict.max(same_types(world, bound, meant, &text));
    let here = parts(a.body.iter(), &mine);
    let there = parts(b.body.iter(), &theirs);
    verdict.max(taken(world, (bound, meant), here, there, seen))
}

/// The parameters and bindings of `fd`.
fn own_names(fd: &FnDefData) -> BTreeSet<&str> {
    let mut names: BTreeSet<&str> = bindings(fd).into_iter().collect();
    names.extend(fd.params.iter().map(|p| p.name.as_str()));
    names
}

/// Compare what two bodies of one shape take from outside: the parts pair up in order.
fn taken<'w>(
    world: &'w World,
    (bound, meant): (&'w str, &'w str),
    mine: Parts,
    theirs: Parts,
    seen: &mut Seen<'w>,
) -> Verdict {
    let mut verdict = match mine.opaque {
        true => Verdict::Unknown,
        false => Verdict::Same,
    };
    for ((part, name, here), (_, _, there)) in mine.taken.into_iter().zip(theirs.taken) {
        // `E::V`: the two sides mean one variant where `E` is one type.
        let of_type = name.rsplit_once("::").map(|(of_type, _)| of_type);
        let of_type = of_type.map(|of_type| format!("Named(\"{of_type}\")"));
        let next = match (part, of_type) {
            (Part::Type, _) => same_types(world, bound, meant, &format!("Named(\"{name}\")")),
            (Part::Read, Some(text)) => same_types(world, bound, meant, &text),
            (Part::Call, Some(text)) => {
                // Of a type that is no enum, `T::m` is a method, which is not followed here.
                let of_enum = types(world, bound, &text)
                    .is_some_and(|found| found.iter().all(|one| one.starts_with("enum ")));
                let same = same_types(world, bound, meant, &text);
                match of_enum {
                    true => same,
                    false => same.max(Verdict::Unknown),
                }
            }
            (Part::Read, None) => constants(world, name, (bound, here), (meant, there), seen),
            (Part::Call, None) => {
                let pair = (
                    world.meaning(bound, name, here),
                    world.meaning(meant, name, there),
                );
                match pair {
                    (Some(x), Some(y)) => functions(world, name, x, y, seen),
                    (None, None) => Verdict::Same,
                    _ => Verdict::Unknown,
                }
            }
        };
        verdict = verdict.max(next);
    }
    verdict
}

/// The constants that the name `name` means at its place in `bound` and in `meant`.
fn constants<'w>(
    world: &'w World,
    name: &str,
    (bound, here): (&str, Span),
    (meant, there): (&str, Span),
    seen: &mut Seen<'w>,
) -> Verdict {
    let found = |from: &str, at: Span| {
        let word = world.units.get(from).and_then(|unit| unit.qualifier(at));
        world.declaring(from, name, word, Kind::Const)
    };
    let (mine, theirs) = (found(bound, here), found(meant, there));
    let (&[x], &[y]) = (mine.as_slice(), theirs.as_slice()) else {
        return Verdict::Unknown;
    };
    if x == y || !seen.insert((true, x, y, name.to_string())) {
        return Verdict::Same;
    }
    let (Some((a_type, a)), Some((b_type, b))) =
        (constant(world, x, name), constant(world, y, name))
    else {
        return Verdict::Unknown;
    };
    let text = without_spans(format!("{a:?}"));
    if text != without_spans(format!("{b:?}")) {
        return Verdict::Different;
    }
    let annotated = match a_type == b_type {
        true => same_types(world, x, y, &format!("{a_type} {text}")),
        false => Verdict::Unknown,
    };
    let none = BTreeSet::new();
    let (here, there) = (
        parts(std::iter::once(a), &none),
        parts(std::iter::once(b), &none),
    );
    annotated.max(taken(world, (x, y), here, there, seen))
}

/// The written type and the value of the constant `name` of `module`.
fn constant<'a>(world: &World<'a>, module: &str, name: &str) -> Option<(String, &'a Node)> {
    let mut found = None;
    for item in &world.units.get(module)?.module.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::Const {
                name: n, ty, value, ..
            } = node
            else {
                return;
            };
            if n == name {
                found = Some((without_spans(format!("{ty:?}")), value.as_ref()));
            }
        });
    }
    found
}

/// Is `name` a constant that `module` sees, or a `let` outside of its functions?
fn is_outer(world: &World, module: &str, name: &str) -> bool {
    fn global(items: &[Node], name: &str) -> bool {
        items.iter().any(|item| match item {
            Node::Let { name: n, .. } => n == name,
            Node::Block { stmts, .. } => global(stmts, name),
            _ => false,
        })
    }
    !world.declaring(module, name, None, Kind::Const).is_empty()
        || (world.units.get(module)).is_some_and(|unit| global(&unit.module.items, name))
}

/// Do the type names in `text` mean the same in the two modules?
fn same_types(world: &World, bound: &str, meant: &str, text: &str) -> Verdict {
    match (types(world, bound, text), types(world, meant, text)) {
        (Some(x), Some(y)) if x == y => Verdict::Same,
        (Some(_), Some(_)) => Verdict::Different,
        _ => Verdict::Unknown,
    }
}

fn parts<'a>(nodes: impl Iterator<Item = &'a Node>, names: &BTreeSet<&str>) -> Parts<'a> {
    let mut out = Parts::default();
    for statement in nodes {
        nerve_walk::walk(statement, &mut |node| match node {
            Node::Call { callee, span, .. } => out.taken.push((Part::Call, callee, *span)),
            Node::Lit(Literal::Ident(read), span) => {
                if !names.contains(read.as_str()) {
                    out.taken.push((Part::Read, read, *span));
                }
            }
            Node::StructLit { name, span, .. } => {
                out.opaque = true;
                out.taken.push((Part::Type, name, *span));
            }
            Node::Assign { name, .. } => out.opaque |= !names.contains(name.as_str()),
            Node::Lit(..)
            | Node::Binary { .. }
            | Node::Logical { .. }
            | Node::Bitwise { .. }
            | Node::Neg { .. }
            | Node::Not { .. }
            | Node::BitNot { .. }
            | Node::Paren(..)
            | Node::Tuple { .. }
            | Node::As { .. }
            | Node::Let { .. }
            | Node::LetTuple { .. }
            | Node::Block { .. }
            | Node::If { .. }
            | Node::For { .. }
            | Node::While { .. }
            | Node::Break { .. }
            | Node::Continue { .. }
            | Node::Return { .. } => {}
            _ => out.opaque = true,
        });
    }
    out
}

/// The names that the body of `fd` binds, in their order.
fn bindings(fd: &FnDefData) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    for statement in &fd.body {
        nerve_walk::walk(statement, &mut |node| match node {
            Node::Let { name, .. } => out.push(name),
            Node::LetTuple { names, .. } => out.extend(names.iter().map(String::as_str)),
            Node::For { var, .. } => out.push(var),
            _ => {}
        });
    }
    out
}

/// The text of `fd` with each parameter and binding named by its place.
fn by_position(fd: &FnDefData) -> String {
    let mut names: Vec<&str> = fd.params.iter().map(|p| p.name.as_str()).collect();
    names.extend(bindings(fd));
    let mut seen = BTreeSet::new();
    names.retain(|name| seen.insert(*name));
    let mut text = shape(fd);
    // A string literal can hold the same letters as a name: then nothing is replaced.
    if text.contains("Str(") {
        return text;
    }
    for (place, name) in names.into_iter().enumerate() {
        text = text.replace(&format!("\"{name}\""), &format!("\"#{place}\""));
    }
    text
}
