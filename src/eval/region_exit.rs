// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An assignment inside a `region` block to a variable outside it, for the lowering.
//!
//! The region instruction gives one value to the code after it, so `region { r = 7; }` left the
//! outer `r` as it was: a silent wrong value. A region that assigns one outer variable gives that
//! variable as its value: `r = region { r = 7; r };`. A name that no code reads again needs no
//! exit. A region is refused when several of its names are read again, or one of them and the
//! region has a value of its own. A record that leaves the region stays in memory
//! (`mlir::region_records`).
//!
//! An insert in an outer map or set is such an assignment too (`int_types::rebind`), and so is an
//! append of std (`int_types::std_statements`); a program may have several of them beside one of
//! its own or a value. A region that keeps one and has more than one of these holds one block,
//! which the lowering takes as the branch of an `if`: its exits carry each variable out of the region.
//!
//! A store in a fixed array makes a new value of the array, so the code after the region would
//! read the old one: a store in a fixed array from outside the region is refused at every depth,
//! but where the text shows that no later code can read the stored value (`region_reads`).

mod kept;
#[path = "region_reads.rs"]
mod region_reads;

use std::collections::{HashMap, HashSet};

use crate::ast::{Literal, Module, Node, Span};
use crate::eval::closures::node_children_mut;
use crate::eval::name_reads;
use crate::eval::operand_order::HIDDEN;
use crate::eval::operand_order::assigned::{self, Of};
use crate::type_checker::nerve_walk::any;
use kept::block;
pub(super) use kept::{carried, ids};
use region_reads::Text;

/// Why a region cannot hand over what it assigns, and where.
type Refusal = (Span, &'static str);

/// The module with these exits written out, or the refusal of a region. `stores` takes the
/// stores that leave a region.
pub(super) fn normalize(
    module: &Module,
    stores: &mut HashSet<Span>,
) -> Result<Option<Module>, Refusal> {
    stores.clear();
    let region = |node: &Node| matches!(node, Node::Region { .. });
    if !module.items.iter().any(|item| any(item, &region)) {
        return Ok(None);
    }
    let mut out = module.clone();
    out.items.iter().for_each(|item| outer_stores(item, stores));
    // The statements of a script are a list as the body of a function is one.
    let reads = Reads::of(&out.items);
    list(&mut out.items, false, &reads)?;
    Ok(Some(out))
}

/// The stores of each region in an array from outside it that some code may miss. The lowering
/// refuses such a store in a fixed array; one in memory (`array<T>`, `bytes[N]`) goes through the
/// handle of the array. A region that assigns the whole array gives the array as its value, with
/// the stores in it.
fn outer_stores(item: &Node, out: &mut HashSet<Span>) {
    let (body, params) = match item {
        Node::FnDef(fd, _) => (&fd.body[..], &fd.params[..]),
        other => (std::slice::from_ref(other), &[][..]),
    };
    let text = Text::of(params, body);
    for region in &text.regions {
        let whole = exits(region.node);
        let stores = assigned::stores(std::slice::from_ref(region.node)).into_iter();
        let outer = stores.filter(|store| !store.local && !whole.iter().any(|n| n == store.name));
        let lost = outer.filter(|store| {
            !leaves(region.node, store.span) && !text.keeps(region, store.name, body)
        });
        out.extend(lost.map(|store| store.span));
    }
    for inner in text.functions {
        outer_stores(inner, out);
    }
}

/// Does the code of the region around the store always return? A list of it ends with `return`
/// and has no `break` or `continue`.
fn leaves(region: &Node, store: Span) -> bool {
    let Node::Region { body, .. } = region else {
        return false;
    };
    let inner = Text::of(&[], body);
    inner.returns_around(store.start())
}

/// The outer variables that `region` assigns.
fn exits(region: &Node) -> Vec<String> {
    assigned::in_node(region, Of::Variable)
}

/// What one function reads after each of its regions: the starts of the regions after which a name
/// is read. `None` outside of a function: there each name counts as read.
#[derive(Default)]
struct Reads(Option<HashMap<String, HashSet<usize>>>);

impl Reads {
    fn of(body: &[Node]) -> Self {
        let region = |n: &Node| matches!(n, Node::Region { .. });
        if !body.iter().any(|s| any(s, &region)) {
            return Reads::default();
        }
        let names = assigned::in_list(body, Of::VariableOrLocal);
        let after = names.into_iter().map(|name| {
            let regions = name_reads::read_after(body, &name).regions;
            (name, regions)
        });
        Reads(Some(after.collect()))
    }

    /// The names of the region at `span` that are read after it.
    fn read(&self, names: Vec<String>, span: Span) -> Vec<String> {
        let Some(after) = &self.0 else {
            return names;
        };
        let read = |name: &String| {
            let regions = after.get(name);
            regions.is_some_and(|regions| regions.contains(&span.start()))
        };
        names.into_iter().filter(read).collect()
    }
}

/// The text of a refusal lives as long as the compiler: one is made for each refused module.
fn refusal(span: Span, text: String) -> Refusal {
    (span, Box::leak(text.into_boxed_str()))
}

/// The refusal of a region that cannot give the names that are read after it.
fn several(span: Span, names: &[String]) -> Refusal {
    let named: Vec<String> = names.iter().map(|name| format!("`{name}`")).collect();
    let named = named.join(", ");
    let text = match names.len() {
        1 => format!(
            "region with a value that assigns {named}, which is read after it (end the region \
             with no value)"
        ),
        _ => format!(
            "region that assigns several outer variables that are read after it: {named} (keep \
             one such name for each region)"
        ),
    };
    refusal(span, text)
}

fn walk(node: &mut Node, reads: &Reads) -> Result<(), Refusal> {
    match node {
        Node::FnDef(fd, _) => {
            let reads = Reads::of(&fd.body);
            return list(&mut fd.body, true, &reads);
        }
        Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => {
            return list(stmts, false, reads);
        }
        Node::While { cond, body, .. } => {
            walk(cond, reads)?;
            return list(body, false, reads);
        }
        Node::For { body, .. } | Node::ForEach { body, .. } => {
            list(body, false, reads)?;
            return heads(node, reads);
        }
        Node::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            walk(cond, reads)?;
            list(then_branch, false, reads)?;
            return else_branch
                .as_mut()
                .map_or(Ok(()), |branch| list(branch, false, reads));
        }
        _ => {}
    }
    values(node_children_mut(node), reads)
}

/// The range or the collection of a loop: values that run in front of it.
fn heads(node: &mut Node, reads: &Reads) -> Result<(), Refusal> {
    match node {
        Node::For { start, end, .. } => values(vec![&mut **start, &mut **end], reads),
        Node::ForEach { collection, .. } => values(vec![&mut **collection], reads),
        _ => Ok(()),
    }
}

fn values(nodes: Vec<&mut Node>, reads: &Reads) -> Result<(), Refusal> {
    for child in nodes {
        let read = match child {
            Node::Region { .. } => reads.read(exits(child), child.span()),
            _ => Vec::new(),
        };
        walk(child, reads)?;
        if !read.is_empty() {
            block(child, &read)?;
        }
    }
    Ok(())
}

/// Statements in order; the variables of a function end with its last one.
fn list(stmts: &mut [Node], function: bool, reads: &Reads) -> Result<(), Refusal> {
    let last = stmts.len().saturating_sub(1);
    for (at, stmt) in stmts.iter_mut().enumerate() {
        let Node::Region { body, span } = stmt else {
            walk(stmt, reads)?;
            continue;
        };
        let span = *span;
        list(body, false, reads)?;
        let has_value = body.last().is_some_and(gives_value);
        let names = exits(stmt);
        if names.is_empty() || (at == last && function) {
            continue;
        }
        let read = reads.read(names.clone(), span);
        let value_used = at == last && has_value;
        let name = match (&names[..], &read[..]) {
            ([only], _) if !value_used => only.clone(),
            (_, []) => continue,
            (_, [only]) if !value_used => only.clone(),
            _ => {
                block(stmt, &read)?;
                continue;
            }
        };
        if let Node::Region { body, .. } = stmt {
            give(body, &name, span);
        }
        let value = Box::new(std::mem::replace(stmt, Node::Lit(Literal::Int(0), span)));
        *stmt = Node::Assign { name, value, span };
    }
    Ok(())
}

/// Can the code around `stmt`, the last one of a list, read a value of it? Behind a jump no code
/// runs that could.
fn gives_value(stmt: &Node) -> bool {
    let last = |stmts: &[Node]| stmts.last().is_some_and(gives_value);
    match stmt {
        Node::Let { .. }
        | Node::LetTuple { .. }
        | Node::Assign { .. }
        | Node::IndexAssign { .. }
        | Node::FieldAssign { .. }
        | Node::While { .. }
        | Node::For { .. }
        | Node::ForEach { .. }
        | Node::Break { .. }
        | Node::Continue { .. }
        | Node::Return { .. } => false,
        Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => last(stmts),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => else_branch
            .as_ref()
            .is_some_and(|other| last(then_branch) || last(other)),
        Node::Match { arms, .. } => arms.iter().any(|arm| gives_value(&arm.body)),
        _ => true,
    }
}

/// End the region `body` with the value that the outer variable `name` has in it. A `let` of
/// the same name hides that variable, so its value is read before the `let`.
fn give(body: &mut Vec<Node>, name: &str, span: Span) {
    let read = |name: &str| Node::Lit(Literal::Ident(name.to_string()), span);
    let hides = |stmt: &Node| match stmt {
        Node::Let { name: own, .. } => own == name,
        Node::LetTuple { names, .. } => names.iter().any(|own| own == name),
        _ => false,
    };
    let Some(at) = body.iter().position(hides) else {
        body.push(read(name));
        return;
    };
    // The value of the hiding `let` may still assign the outer variable: then it runs first.
    let mut at = at;
    if let Node::Let { value, .. } = &mut body[at] {
        if exits(value).iter().any(|own| own == name) {
            let hidden = format!("{HIDDEN}exit");
            let run = std::mem::replace(&mut **value, read(&hidden));
            body.insert(at, bind(hidden, run, span));
            at += 1;
        }
    }
    let exit = format!("__mind_exit_{name}");
    body.insert(at, bind(exit.clone(), read(name), span));
    body.push(read(&exit));
}

fn bind(name: String, value: Node, span: Span) -> Node {
    Node::Let {
        name,
        mutable: false,
        ann: None,
        value: Box::new(value),
        span,
    }
}
