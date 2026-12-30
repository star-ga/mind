// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The stores into an element of a constant array that release 0.10.8 built with the value that
//! the text says: this release warns there, and release 0.11 refuses them.
//!
//! A function that reads a constant array makes a copy of it, and a store changed that copy. So a
//! store had the value of the text where one function alone names the array, where the store stands
//! in no loop and in no closure, and where no call of that function reads what an earlier one
//! stored. Each other store was lost for its reader, and it stays refused.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use crate::ast::{FnDefData, Literal, Module, Node, Span, TypeAnn};
use crate::parser::unit_variants::is_inner;
use crate::type_checker::nerve_walk::{for_each_child, walk};

/// How many calls are followed from `main` to the function with the store.
const DEEPEST: usize = 8;

/// Is each store into the constant `name` of `module` one that its readers saw in 0.10.8?
pub(super) fn are_seen(module: &Module, name: &str) -> bool {
    if !is_fixed_array(module, name) {
        return false;
    }
    let named = |f: &&FnDefData| f.body.iter().any(|node| mentions(node, name) > 0);
    let mut owners = functions(module).filter(named);
    let (Some(owner), None) = (owners.next(), owners.next()) else {
        return false;
    };
    // The constant itself is no mention: a second one stands in another item.
    let all: usize = module.items.iter().map(|item| mentions(item, name)).sum();
    let uses = Uses::of(module, owner, name);
    // 0.10.8 could not print what an inner function gives, so no program with one is let in.
    all == uses.understood()
        && !is_inner(&owner.name)
        && !hidden(owner, name)
        && (runs_once(module, owner, DEEPEST) || uses.stores_before_it_reads())
}

fn functions(module: &Module) -> impl Iterator<Item = &FnDefData> {
    module.items.iter().filter_map(|item| match item {
        Node::FnDef(function, _) => Some(&**function),
        _ => None,
    })
}

fn is(node: &Node, name: &str) -> bool {
    matches!(node, Node::Lit(Literal::Ident(found), _) if found == name)
}

/// Is `name` one constant of the items of `module`, an array of written values that no other file
/// reads? One of a `module` block counts as read outside: the block is checked without its spelling.
/// 0.10.8 built no store into a list, and none into an array of `f32`.
fn is_fixed_array(module: &Module, name: &str) -> bool {
    let mut found = module.items.iter().filter_map(|item| match item {
        Node::Const {
            name: of,
            ty,
            value,
            ..
        } if of == name => Some((item, ty, value)),
        _ => None,
    });
    let (Some((item, ty, value)), None) = (found.next(), found.next()) else {
        return false;
    };
    let fixed = match ty {
        Some(TypeAnn::Array { element, .. }) => !matches!(**element, TypeAnn::ScalarF32),
        Some(_) => false,
        None => true,
    };
    let written = |node: &Node| match node {
        Node::Neg { operand, .. } => matches!(**operand, Node::Lit(..)),
        Node::Lit(Literal::Ident(_), _) => false,
        node => matches!(node, Node::Lit(..)),
    };
    let elements = |node: &Node| match node {
        Node::ArrayLit { elements, .. } => elements.iter().all(written),
        _ => false,
    };
    fixed && elements(value) && !module.spelling.is_pub(item)
}

/// How often `node` names `name`, also behind a path or as a member.
fn mentions(node: &Node, name: &str) -> usize {
    let last = |path: &str| path.rsplit(['.', ':']).next() == Some(name);
    let mut count = 0;
    walk(node, &mut |node| {
        count += usize::from(match node {
            Node::Lit(Literal::Ident(path), _) | Node::Call { callee: path, .. } => last(path),
            Node::FieldAccess { field, .. } => field == name,
            Node::MethodCall { method, .. } => method == name,
            _ => false,
        });
    });
    count
}

/// Is `name` a name of `owner` itself, or does a function or a closure inside of it read it? The
/// inner one has a copy of its own.
fn hidden(owner: &FnDefData, name: &str) -> bool {
    let mut found = owner.params.iter().any(|param| param.name == name);
    for node in &owner.body {
        walk(node, &mut |node| {
            found |= match node {
                Node::Let { name: of, .. } | Node::Const { name: of, .. } => of == name,
                Node::Assign { name: of, .. } => of == name,
                Node::For { var, .. } | Node::ForEach { var, .. } => var == name,
                Node::LetTuple { names, .. } => names.iter().any(|of| of == name),
                Node::FnDef(..) => mentions(node, name) > 0,
                Node::Closure(closure, _) => {
                    closure.captures.iter().any(|of| of == name)
                        || closure.body.iter().any(|node| mentions(node, name) > 0)
                }
                _ => false,
            };
        });
    }
    found
}

/// What the one function that names a constant does with it.
#[derive(Default)]
struct Uses {
    /// The place of each store, and its index where that is a written number.
    stores: Vec<(Span, Option<i64>)>,
    /// Is a store inside of a branch?
    branches: bool,
    /// The same for each read of an element, and of the whole array.
    reads: Vec<(Span, Option<i64>)>,
}

impl Uses {
    fn of(module: &Module, owner: &FnDefData, name: &str) -> Self {
        let mut uses = Uses::default();
        for node in &owner.body {
            uses.store(node, name);
            // 0.10.8 built a store in a branch where the other branch has one too.
            if let Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } = node
            {
                let mut ways = [Uses::default(), Uses::default()];
                then_branch.iter().for_each(|n| ways[0].store(n, name));
                other.iter().for_each(|n| ways[1].store(n, name));
                if ways.iter().all(|way| !way.stores.is_empty()) {
                    uses.branches = true;
                    uses.stores
                        .extend(ways.into_iter().flat_map(|way| way.stores));
                }
            }
            walk(node, &mut |node| uses.read(module, node, name));
        }
        uses
    }

    fn store(&mut self, node: &Node, name: &str) {
        if let Node::IndexAssign {
            receiver,
            index,
            span,
            ..
        } = node
        {
            if is(receiver, name) {
                self.stores.push((*span, written(index)));
            }
        }
    }

    /// `A[i]`, `let b = A` and `f(A)` with a parameter `[T; N]`: what 0.10.8 built.
    fn read(&mut self, module: &Module, node: &Node, name: &str) {
        match node {
            Node::IndexAccess {
                receiver,
                index,
                span,
            } if is(receiver, name) => self.reads.push((*span, written(index))),
            Node::Let {
                ann: None,
                value,
                span,
                ..
            } if is(value, name) => self.reads.push((*span, None)),
            Node::Call { callee, args, .. } => {
                let mut called = functions(module).filter(|f| f.name == *callee);
                let Some(called) = called.next() else { return };
                for (arg, param) in args.iter().zip(&called.params) {
                    if is(arg, name) && matches!(param.ty, TypeAnn::Array { .. }) {
                        self.reads.push((arg.span(), None));
                    }
                }
            }
            _ => {}
        }
    }

    fn understood(&self) -> usize {
        self.stores.len() + self.reads.len()
    }

    /// Does each call store an element before it reads it, or never store it? Then no call sees
    /// what an earlier one left. The stores stand in the body itself, so the text has their order.
    fn stores_before_it_reads(&self) -> bool {
        let stores = || self.stores.iter();
        let last = stores().map(|(span, _)| span.end()).max().unwrap_or(0);
        let own = |(read, index): &(Span, Option<i64>)| {
            let of_it = || stores().filter(|(_, stored)| stored == index);
            let before = of_it().any(|(store, _)| store.end() <= read.start());
            read.start() >= last || index.is_some() && (before || of_it().next().is_none())
        };
        let known = stores().all(|(_, index)| index.is_some());
        !self.branches && known && self.reads.iter().all(own)
    }
}

/// The number that `index` is written as.
fn written(index: &Node) -> Option<i64> {
    match index {
        Node::Lit(Literal::Int(n), _) => Some(*n),
        _ => None,
    }
}

/// Is `function` run at most one time? `main` and a test are, and so is a function that one of
/// them calls at one place outside of each loop and each closure.
fn runs_once(module: &Module, function: &FnDefData, depth: usize) -> bool {
    let name = function.name.as_str();
    let named: usize = module.items.iter().map(|item| mentions(item, name)).sum();
    if name == "main" || function.is_test {
        return named == 0;
    }
    if depth == 0 || function.is_pub || named != 1 {
        return false;
    }
    let caller = functions(module).find(|f| f.body.iter().any(|node| calls(node, name)));
    caller.is_some_and(|caller| runs_once(module, caller, depth - 1))
}

/// Does `node` call `name` outside of each loop, each closure and each inner function?
fn calls(node: &Node, name: &str) -> bool {
    let mut found = matches!(node, Node::Call { callee, .. } if callee == name);
    match node {
        Node::For { .. }
        | Node::ForEach { .. }
        | Node::While { .. }
        | Node::Closure(..)
        | Node::FnDef(..) => return false,
        node => for_each_child(node, &mut |child| found = found || calls(child, name)),
    }
    found
}
