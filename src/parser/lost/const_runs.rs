// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A constant is worked out at each read of it, so a print in its value runs at each read.
//!
//! Refused: a print that surely runs, in a constant that is surely read two times or in a loop.
//! Every other constant whose value may print, or store into memory that it did not make, has
//! its value as release 0.10.6 gives it, and a warning names it. "Surely" is what runs on each
//! way: no branch of an `if` or a `match`, nothing behind a `return`, a `break` or a `?`, and the
//! body of a loop only where its bounds are written numbers.

use std::collections::{BTreeMap, BTreeSet};

use super::names::{Names, pattern_names};
use super::{Literal, Node, Span, node_children_ref};
use crate::ast::{BinOp, FnDefData};

/// Each constant of `items`: its name and its value.
fn constants<'m>(items: &'m [Node], found: &mut Vec<(&'m str, &'m Node)>) {
    for item in items {
        match item {
            Node::Const { name, value, .. } => found.push((name, value)),
            Node::Block { stmts, .. } => constants(stmts, found),
            _ => {}
        }
    }
}

/// The warnings of `source`: the place and what can go wrong. None for a source that does not
/// parse, so a refused constant has its refusal alone.
pub(crate) fn warnings(source: &str) -> Vec<(Span, String)> {
    let acts = source.contains("print") || source.contains("__mind_store");
    if !acts || !source.contains("const ") {
        return Vec::new();
    }
    let Ok(module) = crate::parser::parse(source) else {
        return Vec::new();
    };
    let names = Names::of(&module.items);
    let mut all = Vec::new();
    constants(&module.items, &mut all);
    all.into_iter()
        .filter(|(_, value)| names.prints(value))
        .map(|(name, value)| {
            let message = format!(
                "the value of `{name}` is worked out at each use, so a print or a store in it \
                 runs at each read: where one run is wanted, make the value with `let` in the \
                 function that uses it"
            );
            (value.span(), message)
        })
        .collect()
}

/// Is it seen that the program prints more often than it reads: does the value of the constant
/// `name` surely print, and is it surely read two times or in a loop?
pub(super) fn prints_again<'m>(names: &Names<'m>, items: &'m [Node], name: &str) -> bool {
    let mut all = Vec::new();
    constants(items, &mut all);
    let bodies = names.bodies();
    let mut prints = vec![false; bodies.len()];
    loop {
        let more: Vec<bool> = bodies
            .iter()
            .map(|f| surely_prints(names, f.body.iter(), &prints))
            .collect();
        if more == prints {
            break;
        }
        prints = more;
    }
    let mut own = all.iter().filter(|(of, _)| *of == name);
    if !own.any(|(_, value)| surely_prints(names, std::iter::once(*value), &prints)) {
        return false;
    }
    reads(names, &all).get(name).is_some_and(|&n| n > 1)
}

fn surely_prints<'m>(
    names: &Names<'m>,
    nodes: impl Iterator<Item = &'m Node>,
    prints: &[bool],
) -> bool {
    let mut found = false;
    run(nodes, false, &mut Vec::new(), &mut |node, in_loop, _| {
        let call = match node {
            Node::Print { .. } => {
                found |= !in_loop;
                return;
            }
            Node::Call { callee, .. } => names.targets(callee, false),
            Node::MethodCall { method, .. } => names.targets(method, true),
            _ => return,
        };
        found |= !in_loop && !call.is_empty() && call.iter().all(|&f| prints[f]);
    });
    found
}

/// How often each constant is surely read, up to 2; a read in a loop body counts as two. Only
/// what surely runs from `main` counts. A file without one is a module: no function of it surely
/// runs, so its constants have the warning alone.
fn reads<'m>(names: &Names<'m>, all: &[(&'m str, &'m Node)]) -> BTreeMap<&'m str, u8> {
    let consts: BTreeSet<&str> = all.iter().map(|(name, _)| *name).collect();
    let bodies = names.bodies();
    let mut runs = vec![BTreeMap::new(); bodies.len()];
    loop {
        let functions = bodies.iter();
        let more: Vec<_> = functions
            .map(|function| one_run(names, &consts, function, &runs))
            .collect();
        if more == runs {
            break;
        }
        runs = more;
    }
    let main = names.targets("main", false);
    let mut counts = BTreeMap::new();
    for (name, count) in main.iter().flat_map(|&at| &runs[at]) {
        let known: &mut u8 = counts.entry(*name).or_default();
        *known = add(*known, *count, false);
    }
    through_constants(&counts, all, &consts)
}

/// What one run of `function` surely reads, with the functions that it surely calls: `runs` holds
/// what each of them reads.
fn one_run<'m>(
    names: &Names<'m>,
    consts: &BTreeSet<&str>,
    function: &'m FnDefData,
    runs: &[BTreeMap<&'m str, u8>],
) -> BTreeMap<&'m str, u8> {
    let mut hidden = function.params.iter().map(|p| p.name.as_str()).collect();
    let mut found: BTreeMap<&'m str, u8> = BTreeMap::new();
    run(
        function.body.iter(),
        false,
        &mut hidden,
        &mut |node, in_loop, hidden| match node {
            Node::Call { callee, .. } => {
                if let [at] = names.targets(callee, false)[..] {
                    for (name, count) in &runs[at] {
                        let known = found.entry(*name).or_default();
                        *known = add(*known, *count, in_loop);
                    }
                }
            }
            Node::Lit(Literal::Ident(name), _) => {
                let name = name.as_str();
                if consts.contains(name) && !hidden.contains(&name) {
                    let known = found.entry(name).or_default();
                    *known = add(*known, 1, in_loop);
                }
            }
            _ => {}
        },
    );
    found
}

/// A constant that reads another one reads it as often as it is read itself.
fn through_constants<'m>(
    direct: &BTreeMap<&'m str, u8>,
    all: &[(&'m str, &'m Node)],
    consts: &BTreeSet<&str>,
) -> BTreeMap<&'m str, u8> {
    let mut counts = direct.clone();
    loop {
        let mut more = direct.clone();
        for &(of, value) in all {
            let times = counts.get(of).copied().unwrap_or(0);
            let value = std::iter::once(value);
            run(value, false, &mut Vec::new(), &mut |node, in_loop, _| {
                if let Node::Lit(Literal::Ident(name), _) = node {
                    if consts.contains(name.as_str()) {
                        let count = more.entry(name.as_str()).or_default();
                        *count = add(*count, times, in_loop);
                    }
                }
            });
        }
        if more == counts {
            return counts;
        }
        counts = more;
    }
}

/// `count` and one more site that runs `times`, up to 2.
fn add(count: u8, times: u8, in_loop: bool) -> u8 {
    (count + times * if in_loop { 2 } else { 1 }).min(2)
}

/// `see` for each node that surely runs when `nodes` run, in a scope of their own. It gets
/// whether the node stands in a loop, and the names that a binding hides at this place.
fn run<'m>(
    nodes: impl Iterator<Item = &'m Node>,
    in_loop: bool,
    hidden: &mut Vec<&'m str>,
    see: &mut See<'_, 'm>,
) {
    let outer = hidden.len();
    for node in nodes {
        surely(node, in_loop, hidden, see);
        if leaves(node) {
            break;
        }
    }
    hidden.truncate(outer);
}

type See<'a, 'm> = dyn FnMut(&'m Node, bool, &[&'m str]) + 'a;

fn surely<'m>(node: &'m Node, in_loop: bool, hidden: &mut Vec<&'m str>, see: &mut See<'_, 'm>) {
    see(node, in_loop, hidden);
    match node {
        // A binding hides the name from here to the end of its block, not in its own value.
        Node::Let { name, value, .. } => {
            surely(value, in_loop, hidden, see);
            hidden.push(name);
        }
        Node::LetTuple { names, value, .. } => {
            surely(value, in_loop, hidden, see);
            hidden.extend(names.iter().map(String::as_str));
        }
        Node::If { cond, .. } => surely(cond, in_loop, hidden, see),
        Node::Match {
            scrutinee,
            arms,
            span,
        } => {
            surely(scrutinee, in_loop, hidden, see);
            // `let P { x } = p;` is a `match` with one arm that is the whole statement.
            if let [arm] = &arms[..] {
                if arm.span == *span {
                    let mut names = BTreeSet::new();
                    pattern_names(&arm.pattern, &mut names);
                    hidden.extend(names);
                }
            }
        }
        Node::Logical { left, .. } => surely(left, in_loop, hidden, see),
        Node::Closure(..) | Node::FnDef(..) => {}
        #[cfg(feature = "std-surface")]
        // The body can run no time.
        Node::While { cond, .. } => surely(cond, in_loop, hidden, see),
        Node::For {
            var,
            start,
            end,
            body,
            inclusive,
            ..
        } => {
            surely(start, in_loop, hidden, see);
            surely(end, in_loop, hidden, see);
            let turns = match (&**start, &**end) {
                (Node::Lit(Literal::Int(a), _), Node::Lit(Literal::Int(b), _)) => {
                    b.saturating_sub(*a).saturating_add(i64::from(*inclusive))
                }
                _ => 0,
            };
            // A loop that can be left does not surely turn again.
            let again = turns > 1 && !body.iter().any(leaves);
            if turns > 0 {
                hidden.push(var);
                run(body.iter(), in_loop || again, hidden, see);
                hidden.pop();
            }
        }
        Node::ForEach {
            var,
            collection,
            body,
            ..
        } => {
            surely(collection, in_loop, hidden, see);
            let turns = match &**collection {
                Node::ArrayLit { elements, .. } => elements.len(),
                _ => 0,
            };
            // A loop that can be left does not surely turn again.
            let again = turns > 1 && !body.iter().any(leaves);
            if turns > 0 {
                hidden.push(var);
                run(body.iter(), in_loop || again, hidden, see);
                hidden.pop();
            }
        }
        Node::Block { stmts, .. } => run(stmts.iter(), in_loop, hidden, see),
        _ => run(node_children_ref(node).into_iter(), in_loop, hidden, see),
    }
}

/// May the code behind `node` be skipped because of a part of it?
fn leaves(node: &Node) -> bool {
    let here = matches!(node, Node::Return { .. } | Node::Try { .. });
    #[cfg(feature = "std-surface")]
    let here = here || matches!(node, Node::Break { .. } | Node::Continue { .. });
    here || node_children_ref(node).into_iter().any(leaves)
}

/// The names that hold memory that `nodes` make themselves: a store there changes nothing that
/// was before. `params` are the names that hold what the caller gave.
pub(super) fn made_memory<'m>(
    nodes: &[&'m Node],
    params: impl Iterator<Item = &'m str>,
) -> BTreeSet<&'m str> {
    let mut made = BTreeSet::new();
    let mut other: BTreeSet<&str> = params.collect();
    nodes.iter().for_each(|n| hold(n, &mut made, &mut other));
    made.retain(|name| !other.contains(name));
    made
}

fn hold<'m>(node: &'m Node, made: &mut BTreeSet<&'m str>, other: &mut BTreeSet<&'m str>) {
    match node {
        Node::Let { name, value, .. } | Node::Assign { name, value, .. } => {
            match is_made(value, made) {
                true => _ = made.insert(name),
                false => _ = other.insert(name),
            }
        }
        Node::LetTuple { names, .. } => other.extend(names.iter().map(String::as_str)),
        Node::For { var, .. } | Node::ForEach { var, .. } => _ = other.insert(var),
        Node::Match { arms, .. } => arms.iter().for_each(|a| pattern_names(&a.pattern, other)),
        Node::Closure(closure, _) => {
            other.extend(closure.params.iter().map(|p| p.name.as_str()));
            closure.body.iter().for_each(|n| hold(n, made, other));
        }
        _ => {}
    }
    node_children_ref(node)
        .into_iter()
        .for_each(|n| hold(n, made, other));
}

/// Is `value` an address in memory that this code made?
pub(super) fn is_made(value: &Node, made: &BTreeSet<&str>) -> bool {
    match value {
        Node::Call { callee, .. } => callee == "__mind_alloc",
        Node::Lit(Literal::Ident(name), _) => made.contains(name.as_str()),
        Node::Paren(inner, _) | Node::As { expr: inner, .. } => is_made(inner, made),
        Node::Binary {
            op, left, right, ..
        } => match op {
            BinOp::Add => is_made(left, made) || is_made(right, made),
            BinOp::Sub => is_made(left, made),
            _ => false,
        },
        _ => false,
    }
}
