// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A constant of another module whose value calls a function.
//!
//! The value of a constant is worked out where the constant is read, so a call in it is bound
//! from the reading module. Where that can reach a function which is not the one the constant's
//! module means, the build would give another value: the read is refused by name.

use std::collections::BTreeSet;

use crate::ast::{FnDefData, Literal, Module, Node, Span as AstSpan, TypeAnn};
use crate::diagnostics::{
    ColorChoice, Diagnostic, DiagnosticEmitter, DiagnosticFormat, Severity, Span,
};
use crate::project::active_module_table::owned_consts::given::{Imports, declaration};
use crate::project::one_read::Tree;
use crate::type_checker::nerve_walk;

#[path = "block_meaning.rs"]
pub(super) mod block_meaning;
#[path = "const_reads.rs"]
mod scoped;
pub(crate) use scoped::hidden_reads;
#[path = "const_value.rs"]
mod value;
#[path = "const_calls_world.rs"]
mod world;
use world::{Kind, Unit, World};

const HELP: &str =
    "write the value in the constant, or give the function of one of the two modules another name";

/// `text` without the source positions its syntax tree records.
fn without_spans(text: String) -> String {
    let mut parts = text.split("Span { start: ");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        out.push_str(part.split_once('}').map_or(part, |(_, rest)| rest));
    }
    out
}

fn shape(fd: &FnDefData) -> String {
    without_spans(format!("{:?}", (&fd.params, &fd.ret_type, &fd.body)))
}

/// Names with their places, as they are written in a text.
type Written<'a> = Vec<(&'a str, AstSpan)>;

/// What a text takes from its module: the constants that it reads and the functions that it calls.
struct Uses<'a> {
    reads: Written<'a>,
    calls: Written<'a>,
}

/// The uses of `nodes`, written in `unit`, where `scope` holds the names that are bound there.
fn uses<'a>(
    unit: &Unit,
    nodes: impl Iterator<Item = &'a Node>,
    mut scope: Vec<&'a str>,
) -> Uses<'a> {
    let (mut reads, mut calls) = (Vec::new(), Vec::new());
    for node in nodes {
        scoped::walk(
            node,
            &mut scope,
            &mut |name: &'a str, span, bound: &[&'a str]| {
                if unit.qualifier(span).is_some() || !bound.contains(&name) {
                    reads.push((name, span));
                }
            },
        );
        nerve_walk::walk(node, &mut |node| {
            if let Node::Call { callee, span, .. } = node {
                calls.push((callee.as_str(), *span));
            }
        });
    }
    Uses { reads, calls }
}

/// The uses of the body of `fd`, with its parameters in scope.
fn uses_of<'a>(unit: &Unit, fd: &'a FnDefData) -> Uses<'a> {
    let params = fd.params.iter().map(|p| p.name.as_str()).collect();
    uses(unit, fd.body.iter(), params)
}

/// The modules whose constant the name `read` at `span` of `from` can be. A module that neither
/// declares nor imports the name has it from the project.
fn constants_of<'w>(world: &'w World, from: &str, read: &str, span: AstSpan) -> Vec<&'w str> {
    let word = world.units[from].qualifier(span);
    let found = world.giving(from, read, word);
    if !found.is_empty() || word.is_some() {
        return found;
    }
    let all = world.units.iter();
    all.filter(|(_, unit)| unit.consts.contains_key(read))
        .map(|(path, _)| path.as_str())
        .collect()
}

/// The pairs that are compared already (the two modules and the name), and the first constant
/// of which it cannot be told whether the two sides give it one value.
#[derive(Default)]
struct Seen<'w> {
    done: BTreeSet<(&'w str, &'w str, String)>,
    unsure: Option<String>,
}

/// Do the uses of two texts of one shape, one in `bound` and one in `meant`, mean the same?
fn same_uses<'w>(
    world: &'w World,
    bound: &'w str,
    meant: &'w str,
    (mine, theirs): (Uses, Uses),
    seen: &mut Seen<'w>,
) -> bool {
    // A read that one side has and the other binds is not the same text.
    if mine.reads.len() != theirs.reads.len() || mine.calls.len() != theirs.calls.len() {
        return false;
    }
    let mut reads = mine.reads.iter().zip(&theirs.reads);
    let mut calls = mine.calls.iter().zip(&theirs.calls);
    reads.all(|(&(read, a), &(_, b))| {
        let first = constants_of(world, bound, read, a);
        let second = constants_of(world, meant, read, b);
        // A name that is a constant on one side only is not the same.
        first == second
            || !first.is_empty()
                && !second.is_empty()
                && first.iter().all(|&x| {
                    second
                        .iter()
                        .all(|&y| same_constant(world, read, x, y, seen))
                })
    }) && calls.all(|(&(callee, a), &(_, b))| {
        let pair = (
            world.meaning(bound, callee, a),
            world.meaning(meant, callee, b),
        );
        match pair {
            (Some(x), Some(y)) => same(world, callee, x, y, seen),
            // The reader's own, where the constant's module names none.
            (Some(x), None) => x != world.reader,
            _ => true,
        }
    })
}

/// Can the constant `name` of `bound` stand for the one of `meant`? `false` where they are
/// seen to differ: two numbers, two literal values, or what one text reads and calls. Where that
/// cannot be seen, `true`, and `seen` says so.
fn same_constant<'w>(
    world: &'w World,
    name: &str,
    bound: &'w str,
    meant: &'w str,
    seen: &mut Seen<'w>,
) -> bool {
    let key = (bound, meant, format!("const {name}"));
    if bound == meant || !seen.done.insert(key) {
        return true;
    }
    let (mine, theirs) = (&world.units[bound], &world.units[meant]);
    let (Some((my_type, my_value)), Some((their_type, their_value))) = (
        declaration(&mine.module.items, name),
        declaration(&theirs.module.items, name),
    ) else {
        return false;
    };
    let first = value::number(world, bound, name);
    let second = value::number(world, meant, name);
    if let (Some((a, my_type)), Some((b, their_type))) = (first, second) {
        if a == b && my_type != their_type {
            seen.unsure.get_or_insert_with(|| name.to_string());
        }
        return a == b;
    }
    let shown = |path: &str, ty: Option<&TypeAnn>, value: &Node| {
        let ty = value::written_type(world, path, ty);
        without_spans(format!("{:?}", (ty, value)))
    };
    if shown(bound, my_type, my_value) != shown(meant, their_type, their_value) {
        if value::literal(my_value) && value::literal(their_value) {
            return false;
        }
        seen.unsure.get_or_insert_with(|| name.to_string());
        return true;
    }
    let first = uses(mine, std::iter::once(my_value), Vec::new());
    let second = uses(theirs, std::iter::once(their_value), Vec::new());
    same_uses(world, bound, meant, (first, second), seen)
}

/// Does the function `name` of `bound` do what the one of `meant` does, with the functions and
/// constants that the two read?
fn same<'w>(
    world: &'w World,
    name: &str,
    bound: &'w str,
    meant: &'w str,
    seen: &mut Seen<'w>,
) -> bool {
    if bound == meant || !seen.done.insert((bound, meant, name.to_string())) {
        return true;
    }
    let (mine, theirs) = (&world.units[bound], &world.units[meant]);
    let (my_fn, their_fn) = (mine.fns[name], theirs.fns[name]);
    if shape(my_fn) != shape(their_fn) {
        return false;
    }
    let pair = (uses_of(mine, my_fn), uses_of(theirs, their_fn));
    same_uses(world, bound, meant, pair, seen)
}

/// Why the constant `name` of `owner` has no value here: a call in it, or in a constant that it
/// reads, which the reader binds to another function, or a name that several imports give.
fn no_value<'w>(
    world: &'w World,
    imports: &Imports<impl Tree>,
    owner: &'w str,
    name: &str,
    unsure: &mut Option<String>,
) -> Option<String> {
    let mut pending = vec![(owner, name.to_string())];
    let mut done = BTreeSet::new();
    while let Some((path, name)) = pending.pop() {
        let unit = &world.units[path];
        let Some(value) = unit.consts.get(name.as_str()) else {
            continue;
        };
        if !done.insert((path, name.clone())) {
            continue;
        }
        // A call that is written out in the constant's module binds nothing in the reader.
        let taken = |call: &str| imports.function(path, &unit.module.items, call);
        let written = crate::project::active_module_table::owned_consts::inline::value(
            unit.module,
            value,
            &taken,
        );
        let written_out = written.is_some();
        let mut calls = Vec::new();
        let mut several = None;
        nerve_walk::walk(value, &mut |node| match node {
            Node::Lit(Literal::Ident(read), span) => {
                let word = unit.qualifier(*span);
                let found = world.giving(path, read, word);
                let givers = || imports.constants(path, &unit.module.items, read).len();
                if word.is_none() && found.len() > 1 && givers() > 1 {
                    let mut seen = Seen::default();
                    let one = found[1..]
                        .iter()
                        .all(|other| same_constant(world, read, found[0], other, &mut seen));
                    if !one {
                        several.get_or_insert_with(|| read.clone());
                    }
                    *unsure = unsure.take().or(seen.unsure);
                }
                for next in found {
                    pending.push((next, read.clone()));
                }
            }
            Node::Call { callee, span, .. } if !written_out => calls.push((callee, *span)),
            _ => {}
        });
        if let Some(read) = several {
            return Some(format!(
                "reads `{read}`, which several imports of `{path}` give"
            ));
        }
        for (callee, span) in calls {
            let Some(meant) = world.meaning(path, callee, span) else {
                // No module of the program: the reader must not have one of its own.
                let reader = &world.units[world.reader.as_str()];
                let back = world.declaring(path, callee, None, Kind::Fn);
                if reader.fns.contains_key(callee.as_str()) && back.is_empty() {
                    return Some(another(world, callee, &world.reader));
                }
                continue;
            };
            // A reader that sees no `abs` of the program would take the one of std.
            let own = world.units[world.reader.as_str()]
                .fns
                .contains_key(callee.as_str());
            if !own && crate::number_fns::of_std::unseen(callee) {
                return Some(format!(
                    "calls `{callee}` of `{meant}`, which this module does not see: `{callee}` is the one of std here"
                ));
            }
            for bound in world.bound(callee, meant) {
                let mut seen = Seen::default();
                if !same(world, callee, bound, meant, &mut seen) {
                    return Some(another(world, callee, bound));
                }
                *unsure = unsure.take().or(seen.unsure);
            }
        }
    }
    None
}

/// The reason of a call that would reach the function `callee` of `other`.
fn another(world: &World, callee: &str, other: &str) -> String {
    let other = if other == world.reader {
        "in this module".to_string()
    } else {
        format!("in `{other}`, which this build would call")
    };
    format!("calls `{callee}`, and `{callee}` is another function {other}")
}

/// Each read of another module's constant in `items`: the name, its place and the written word.
/// A bare name is such a read where the reader has no constant, parameter or binding in scope of
/// it.
fn reads<'a>(world: &World<'a>, items: &'a [Node], out: &mut Vec<(&'a str, AstSpan)>) {
    let reader = &world.units[world.reader.as_str()];
    let mut read = |name: &'a str, span: AstSpan, scope: &[&'a str]| {
        let local = reader.consts.contains_key(name) || scope.contains(&name);
        if reader.qualifier(span).is_some() || !local {
            out.push((name, span));
        }
    };
    let mut pending: Vec<&'a Node> = items.iter().rev().collect();
    while let Some(item) = pending.pop() {
        match item {
            Node::Block { stmts, .. } => pending.extend(stmts.iter().rev()),
            Node::ImplBlock { methods, .. } => pending.extend(methods.iter().rev()),
            Node::FnDef(fd, _) => {
                let mut scope: Vec<&str> = fd.params.iter().map(|p| p.name.as_str()).collect();
                for stmt in &fd.body {
                    scoped::walk(stmt, &mut scope, &mut read);
                }
            }
            _ => scoped::walk(item, &mut Vec::new(), &mut read),
        }
    }
}

/// Refuse the first read of each constant of another module whose value calls a function that
/// can be another one here, or reads a name that says no one constant.
pub(super) fn check(module: &Module, src: &str, file: Option<&str>) -> Vec<Diagnostic> {
    let here = crate::qualified_enums::current_module_path();
    let project = crate::ir::with_global_enums(|g| g.string_project.clone());
    let (Some(project), Some(here)) = (project, here) else {
        return Vec::new();
    };
    // As the build writes the values: `math.abs(x)` has its whole name there.
    let modules = crate::number_fns::of_std::all_named_here(&project.modules);
    let world = World::new(&modules, here, module);
    let imports = Imports::new(&modules);
    let constants: BTreeSet<&str> = (world.units.values())
        .flat_map(|unit| unit.consts.keys().copied())
        .collect();
    let mut found = Vec::new();
    reads(&world, &module.items, &mut found);
    let reader = &world.units[world.reader.as_str()];
    let mut judged = BTreeSet::new();
    let mut refused = Vec::new();
    let mut warnings = Vec::new();
    for (name, at) in found {
        if !constants.contains(name) {
            continue;
        }
        let word = reader.qualifier(at);
        for owner in world.giving(&world.reader, name, word) {
            if owner == world.reader || !judged.insert((owner, name)) {
                continue;
            }
            let mut unsure = None;
            let why = no_value(&world, &imports, owner, name, &mut unsure);
            let (refuses, message) = match (why, unsure) {
                (Some(why), _) => (true, format!("the constant `{name}` of `{owner}` {why}")),
                (None, Some(read)) => (
                    false,
                    format!(
                        "the constant `{name}` of `{owner}` depends on `{read}`, and it cannot be \
                         told whether the two modules give `{read}` one value"
                    ),
                ),
                (None, None) => continue,
            };
            let mut said = Diagnostic::error("lower", "lower::imported_constant_call", message)
                .with_span(Span::from_offsets(src, at.start(), at.end(), file))
                .with_help(HELP);
            if refuses {
                refused.push(said);
            } else {
                said.severity = Severity::Warning;
                warnings.push(said);
            }
        }
    }
    if !warnings.is_empty() {
        DiagnosticEmitter::new(DiagnosticFormat::Human, ColorChoice::Auto)
            .emit_all(&warnings, Some(src));
    }
    refused
}
