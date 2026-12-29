// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The value of a function that comes to its end without one is 0, as its warning says.
//!
//! The lowering gives a function the value of its last statement. A binding, an assignment and a
//! call of a function with no result leave a value there that no line gives. [`close`] writes a 0
//! behind such a statement, on each way that ends in one, and in each `return;` of a function with
//! a result type: one place, before the lowering. A function that is not warned, and one that gives
//! 0 already, keep their bytes.

use std::collections::{BTreeMap, BTreeSet};

use super::bare_returns::{give, stands_in};
use super::walk::Walk;
use super::{Facts, at};
use crate::ast::{FnDefData, Literal, Module, Node, Span, TypeAnn};
use crate::eval::lower::collection_result::{functions, value_reads};

/// The places of the statements that end a way and give no value.
type Open = BTreeSet<(usize, usize)>;

/// `module` with a 0 at the end of each open way, or `None` where no statement leaves a value. The
/// lowering gives some of them 0 already (`lowered`) and `mindc test` does not.
pub(crate) fn close(module: &Module, lowered: bool) -> Option<Module> {
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let untyped = defs.iter().filter(|(_, def)| def.ret_type.is_none());
    let untyped: BTreeSet<String> = untyped.map(|(name, _)| name.clone()).collect();
    // A look at the last statements: most files have no such function and need no facts. The
    // place of a function in the list is its key: a module of the evaluator joins several files.
    let own = |name: &str, def: &FnDefData| name != "main" || def.ret_type.is_some();
    let may_leave = |def: &FnDefData| {
        let look = Look {
            untyped: &untyped,
            lowered: lowered && !is_float(def),
        };
        look.may_leave(&def.body, None) || (lowered && gives_nothing(def))
    };
    let (typed, mut some): (Vec<_>, Vec<_>) = (defs.into_iter().enumerate())
        .filter(|(_, (name, def))| own(name, def) && may_leave(def))
        .partition(|(_, (_, def))| def.ret_type.is_some());
    if typed.is_empty() && some.is_empty() {
        return None;
    }
    let facts = Facts::of(module);
    // Without a result type only a read is warned, and only of a function that may give a value.
    some.retain(|(_, (_, def))| Walk::gives_on_some_way(&facts, def));
    let names: BTreeSet<String> = some.iter().map(|(_, (name, _))| name.clone()).collect();
    if !names.is_empty()
        && value_reads(module, BTreeSet::new(), names, &|_, _, _| false)
            .1
            .is_empty()
    {
        some.clear();
    }
    let warned = |def: &FnDefData| def.ret_type.as_ref().is_none_or(|ty| facts.has_value(ty));
    let warned = typed
        .iter()
        .chain(&some)
        .filter(|(_, (_, def))| warned(def));
    let open = |def| Walk::ways(&facts, def).1.into_iter().map(at).collect();
    let open: BTreeMap<usize, Open> = warned.map(|(key, (_, def))| (*key, open(*def))).collect();
    let mut closed = module.clone();
    let mut close = Close {
        lowered,
        given: lowered,
        changed: false,
        next: 0,
    };
    close.items(&mut closed.items, &open);
    close.changed.then_some(closed)
}

/// The functions without a result type that give a value on one way or on each.
pub(crate) fn giving(module: &Module) -> BTreeSet<String> {
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let facts = Facts::of(module);
    let gives = |def: &FnDefData| def.ret_type.is_none() && Walk::gives_value(&facts, def);
    let giving = defs.into_iter().filter(|(_, def)| gives(def));
    giving.map(|(name, _)| name).collect()
}

/// A look at the last statements of a function, without its facts: may one leave a value that no
/// line gives? [`Walk::ways`] decides.
pub(super) struct Look<'l> {
    /// The functions without a result type.
    pub(super) untyped: &'l BTreeSet<String>,
    /// Does the lowering give the 0 behind a loop?
    pub(super) lowered: bool,
}

/// The statements of a list, and of the lists around it.
pub(super) struct Lists<'l> {
    stmts: &'l [Node],
    outer: Option<&'l Lists<'l>>,
}

impl Look<'_> {
    pub(super) fn may_leave(&self, stmts: &[Node], outer: Option<&Lists<'_>>) -> bool {
        let lists = Lists { stmts, outer };
        stmts.last().is_some_and(|last| self.leaves(last, &lists))
    }

    fn leaves(&self, last: &Node, lists: &Lists<'_>) -> bool {
        let list = |stmts: &[Node]| self.may_leave(stmts, Some(lists));
        match last {
            Node::Let { .. } | Node::LetTuple { .. } => true,
            Node::Assign { .. } | Node::IndexAssign { .. } => true,
            // The lowering gives the integer 0 behind these. The evaluator has the value of the last
            // round, of the store, or `()`.
            Node::For { .. } | Node::ForEach { .. } | Node::While { .. } => !self.lowered,
            Node::FieldAssign { .. } | Node::Print { .. } | Node::Assert { .. } => !self.lowered,
            Node::Tuple { elements, .. } => !self.lowered && elements.is_empty(),
            Node::Call { callee, .. } => self.untyped.contains(callee),
            Node::MethodCall { method, .. } => self.untyped.iter().any(|name| {
                (name.strip_suffix(&**method)).is_some_and(|owner| owner.ends_with('_'))
            }),
            Node::Lit(Literal::Ident(name), _) => self.names_nothing(name, lists),
            Node::Paren(inner, _) => self.leaves(inner, lists),
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => list(stmts),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => list(then_branch) || (else_branch.as_ref()).is_some_and(|other| list(other)),
            Node::Match { arms, .. } => arms.iter().any(|arm| self.leaves(&arm.body, lists)),
            _ => false,
        }
    }

    /// May the innermost `let` of `name` bind a form that has no value? A part of a `let` with more
    /// names may: [`Walk::ways`] reads the parts.
    fn names_nothing(&self, name: &str, lists: &Lists<'_>) -> bool {
        let binds = |node: &Node| match node {
            Node::Let { name: own, .. } => own == name,
            Node::LetTuple { names, .. } => names.iter().any(|own| own == name),
            _ => false,
        };
        let Some(at) = lists.stmts.iter().rposition(binds) else {
            return (lists.outer).is_some_and(|outer| self.names_nothing(name, outer));
        };
        let Node::Let { value, .. } = &lists.stmts[at] else {
            return true;
        };
        let before = Lists {
            stmts: &lists.stmts[..at],
            outer: lists.outer,
        };
        match &**value {
            Node::Block { .. } | Node::Region { .. } | Node::If { .. } | Node::Match { .. } => true,
            value => self.leaves(value, &before),
        }
    }
}

/// `node` without the parentheses around it.
pub(super) fn bare(mut node: &mut Node) -> &mut Node {
    while let Node::Paren(inner, _) = node {
        node = inner;
    }
    node
}

/// What gives the 0. `mindc test` reads the types of a module behind this pass, and a number there
/// would be a second type beside the value of another way: a `return` without a value gives 0 too.
/// It stands behind the statement: a check that reads a literal in the text finds none there.
fn given(zero: Option<&Literal>, span: Span) -> Node {
    match zero {
        Some(zero) => Node::Lit(zero.clone(), span),
        None => Node::Return { value: None, span },
    }
}

/// Is the result of `def` a float? The lowering has no 0 of its own for it.
fn is_float(def: &FnDefData) -> bool {
    let ty = def.ret_type.as_ref();
    matches!(ty, Some(TypeAnn::ScalarF64 | TypeAnn::ScalarF32))
}

/// Does `def` have a result type and a `return;`? `mindc test` gives 0 there by itself.
fn gives_nothing(def: &FnDefData) -> bool {
    def.ret_type.is_some() && def.body.iter().any(stands_in)
}

struct Close {
    /// Of the whole module, and of the function around the cursor.
    lowered: bool,
    given: bool,
    changed: bool,
    /// The functions so far, as [`functions`] lists them.
    next: usize,
}

impl Close {
    fn items(&mut self, items: &mut [Node], open: &BTreeMap<usize, Open>) {
        for item in items {
            match item {
                Node::FnDef(def, _) => {
                    let ways = open.get(&self.next);
                    self.next += 1;
                    let float = is_float(def);
                    self.given = self.lowered && !float;
                    let zero = match (float, self.lowered) {
                        (true, _) => Some(Literal::Float(0.0)),
                        (false, true) => Some(Literal::Int(0)),
                        (false, false) => None,
                    };
                    if let Some(open) = ways {
                        self.way(&mut def.body, open, zero.as_ref(), true);
                        if let Some(zero) = zero.filter(|_| self.lowered && gives_nothing(def)) {
                            let zero = Node::Lit(zero, Span::new(0, 0));
                            def.body.iter_mut().for_each(|node| give(node, &zero));
                            self.changed = true;
                        }
                    }
                }
                Node::Block { stmts, .. } => self.items(stmts, open),
                Node::ImplBlock { methods, .. } => self.items(methods, open),
                _ => {}
            }
        }
    }

    /// Write `zero` behind the last statement of `stmts`, or of the ways inside of it.
    fn way(&mut self, stmts: &mut Vec<Node>, open: &Open, zero: Option<&Literal>, body: bool) {
        let Some(last) = stmts.last_mut().map(bare) else {
            return;
        };
        let span = last.span();
        if !open.contains(&at(span)) {
            self.within(last, open, zero);
        } else if !self.given || leaves(stmts, body) {
            stmts.push(given(zero, Span::new(span.end(), span.end())));
            self.changed = true;
        }
    }

    /// The ways inside of the form `last`.
    fn within(&mut self, last: &mut Node, open: &Open, zero: Option<&Literal>) {
        match last {
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => {
                self.way(stmts, open, zero, false);
            }
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                for branch in std::iter::once(then_branch).chain(else_branch) {
                    self.way(branch, open, zero, false);
                }
            }
            Node::Match { arms, .. } => {
                for arm in arms {
                    let form = bare(&mut arm.body);
                    let span = form.span();
                    if open.contains(&at(span)) {
                        let stmts = vec![form.clone()];
                        *form = Node::Block { stmts, span };
                        if let Node::Block { stmts, .. } = form {
                            self.way(stmts, open, zero, false);
                        }
                    } else {
                        self.within(form, open, zero);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Does the lowering find another value than 0 at the end of `stmts`? In the `body` of a function
/// a binding is passed over: the statement before it counts.
fn leaves(stmts: &[Node], body: bool) -> bool {
    let binds = |node: &&Node| {
        matches!(
            node,
            Node::Let { .. } | Node::LetTuple { .. } | Node::Assign { .. }
        )
    };
    match stmts.iter().rev().find(|node| !(body && binds(node))) {
        None => false,
        Some(Node::While { .. } | Node::For { .. } | Node::ForEach { .. } | Node::Print { .. }) => {
            false
        }
        Some(Node::Return { .. } | Node::Break { .. } | Node::Continue { .. }) => false,
        Some(Node::FieldAssign { .. }) => false,
        Some(Node::Tuple { elements, .. }) if elements.is_empty() => false,
        Some(Node::Block { stmts, .. }) => leaves(stmts, false),
        Some(Node::If {
            then_branch,
            else_branch,
            ..
        }) => {
            leaves(then_branch, false)
                || (else_branch.as_ref()).is_some_and(|other| leaves(other, false))
        }
        Some(_) => true,
    }
}
