// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Operands that assign a variable, written out in evaluation order before a program runs.
//!
//! A block, an `if` or a `match` in operand position may assign an outer variable:
//! `{ s = 5; 2 } + s`. The operands run from left to right, so the right one reads 5. Both
//! engines evaluate an operand on a fixed view of the variables, so the assignment was lost: a
//! silent wrong value. This pass gives such an operand a `let` of its own before the statement,
//! `let t = { s = 5; 2 }; t + s`, a position from which both engines carry the assignment out.
//! An operand that runs earlier gets a `let` too when it reads a name that is assigned later.

use std::collections::BTreeSet;

use crate::ast::{BinOp, Literal, LogicalOp, MatchArm, Module, Node, Span};
use crate::eval::closures::{node_children_mut, node_children_ref};

pub(super) type Names = BTreeSet<String>;

/// The names that evaluating `node` assigns, directly or as an indexed store.
fn assigned(node: &Node, out: &mut Names) {
    match node {
        Node::Assign { name, .. } => {
            out.insert(name.clone());
        }
        Node::IndexAssign { receiver, .. } => {
            if let Node::Lit(Literal::Ident(name), _) = &**receiver {
                out.insert(name.clone());
            }
        }
        _ => {}
    }
    for child in node_children_ref(node) {
        assigned(child, out);
    }
}

fn bind(node: &Node, out: &mut Names) {
    match node {
        Node::Let { name, .. } => {
            out.insert(name.clone());
        }
        Node::LetTuple { names, .. } => out.extend(names.iter().cloned()),
        _ => {}
    }
    for child in node_children_ref(node) {
        bind(child, out);
    }
}

/// The names that `node` assigns and that a `let` inside it does not bind.
pub(super) fn effects(node: &Node) -> Names {
    let (mut names, mut locals) = (Names::new(), Names::new());
    assigned(node, &mut names);
    if !names.is_empty() {
        bind(node, &mut locals);
    }
    names.difference(&locals).cloned().collect()
}

fn is_region(node: &Node) -> bool {
    matches!(
        node,
        Node::Block { .. } | Node::If { .. } | Node::Match { .. } | Node::Region { .. }
    )
}

/// May the value of `node` change when `names` are assigned? Memory is read as it is now.
fn reads(node: &Node, names: &Names) -> bool {
    match node {
        Node::Lit(Literal::Ident(name), _) => names.contains(name),
        Node::Lit(..) => false,
        Node::Call { .. }
        | Node::MethodCall { .. }
        | Node::FieldAccess { .. }
        | Node::IndexAccess { .. } => true,
        _ => node_children_ref(node).into_iter().any(|n| reads(n, names)),
    }
}

/// Does an expression below a statement of `node` assign a name of its scope?
fn needs(node: &Node) -> bool {
    let children = node_children_ref(node);
    if !matches!(node, Node::Block { .. } | Node::Region { .. }) {
        let mut held = children.iter().filter(|child| {
            let statement = matches!(
                node,
                Node::If { .. } | Node::Match { .. } | Node::For { .. }
            ) || matches!(node, Node::ForEach { .. } | Node::While { .. });
            !statement && !matches!(child, Node::Assign { .. }) && !effects(child).is_empty()
        });
        if held.next().is_some() {
            return true;
        }
    }
    let head = match node {
        Node::If { cond, .. } | Node::While { cond, .. } => !effects(cond).is_empty(),
        Node::Match { scrutinee, .. } => !effects(scrutinee).is_empty(),
        Node::ForEach { collection, .. } => !effects(collection).is_empty(),
        Node::For { start, end, .. } => !effects(start).is_empty() || !effects(end).is_empty(),
        _ => false,
    };
    head || children.into_iter().any(needs)
}

/// The module with every such operand in a `let` of its own; `None` when there is none.
pub(super) fn normalize(module: &Module) -> Option<Module> {
    fn functions(items: &mut [Node], order: &mut Order) {
        for item in items {
            match item {
                Node::FnDef(fd, _) if fd.body.iter().any(needs) => order.list(&mut fd.body),
                Node::Block { stmts, .. } => functions(stmts, order),
                _ => {}
            }
        }
    }
    let found = |item: &Node| match item {
        Node::FnDef(fd, _) => fd.body.iter().any(needs),
        Node::Block { stmts, .. } => stmts.iter().any(|item| match item {
            Node::FnDef(fd, _) => fd.body.iter().any(needs),
            _ => false,
        }),
        _ => false,
    };
    if !module.items.iter().any(found) {
        return None;
    }
    let mut out = module.clone();
    functions(&mut out.items, &mut Order { next: 0 });
    Some(out)
}

struct Order {
    next: usize,
}

impl Order {
    fn list(&mut self, stmts: &mut Vec<Node>) {
        for mut stmt in std::mem::take(stmts) {
            self.stmt(&mut stmt, stmts);
            stmts.push(stmt);
        }
    }

    /// Move the assigning operands of `stmt` into `out`, in the order in which they run.
    fn stmt(&mut self, stmt: &mut Node, out: &mut Vec<Node>) {
        match stmt {
            Node::Let { value, .. }
            | Node::LetTuple { value, .. }
            | Node::Assign { value, .. }
            | Node::Return {
                value: Some(value), ..
            } => self.root(value, out),
            Node::While { cond, body, span } => {
                self.list(body);
                if !effects(cond).is_empty() {
                    // The condition runs before each iteration, so it moves into the body.
                    let mut again = Vec::new();
                    let mut test =
                        std::mem::replace(&mut **cond, Node::Lit(Literal::Int(1), *span));
                    self.lift(&mut test, &mut again);
                    again.push(Node::If {
                        cond: Box::new(test),
                        then_branch: std::mem::take(body),
                        else_branch: Some(vec![Node::Break { span: *span }]),
                        span: *span,
                    });
                    *body = again;
                }
            }
            Node::For {
                start, end, body, ..
            } => {
                self.operands(vec![&mut **start, &mut **end], out);
                self.list(body);
            }
            Node::ForEach {
                collection, body, ..
            } => {
                self.lift(collection, out);
                self.list(body);
            }
            _ => self.root(stmt, out),
        }
    }

    /// A value whose own block, `if` or `match` already stands where its assignments survive.
    fn root(&mut self, node: &mut Node, out: &mut Vec<Node>) {
        match node {
            Node::Paren(inner, _) => self.root(inner, out),
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.list(stmts),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.lift(cond, out);
                self.list(then_branch);
                if let Some(branch) = else_branch {
                    self.list(branch);
                }
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.lift(scrutinee, out);
                for arm in arms {
                    self.arm(arm);
                }
            }
            _ => self.lift(node, out),
        }
    }

    fn arm(&mut self, arm: &mut MatchArm) {
        if let Node::Block { stmts, .. } = &mut arm.body {
            self.list(stmts);
        } else if needs(&arm.body) {
            let span = arm.body.span();
            let body = std::mem::replace(&mut arm.body, Node::Lit(Literal::Int(0), span));
            let mut stmts = vec![body];
            self.list(&mut stmts);
            arm.body = Node::Block { stmts, span };
        }
    }

    /// Leave an expression in `node` that assigns nothing outside itself.
    fn lift(&mut self, node: &mut Node, out: &mut Vec<Node>) {
        if effects(node).is_empty() {
            if needs(node) {
                self.inside(node);
            }
            return;
        }
        if let Node::Logical { .. } = node {
            branches(node);
        }
        if is_region(node) {
            self.root(node, out);
            self.name(node, out);
            return;
        }
        // The place of an indexed store is no value: only its index and its value run.
        let place = matches!(node, Node::IndexAssign { .. });
        let operands = node_children_mut(node).into_iter().skip(place as usize);
        self.operands(operands.collect(), out);
    }

    /// Operands that run in this order: up to the last assignment, each one is a name.
    fn operands(&mut self, mut operands: Vec<&mut Node>, out: &mut Vec<Node>) {
        for at in 0..operands.len() {
            let mut later = Names::new();
            for operand in &operands[at + 1..] {
                later.extend(effects(operand));
            }
            self.lift(operands[at], out);
            if !later.is_empty() && reads(operands[at], &later) {
                self.name(operands[at], out);
            }
        }
    }

    /// The statement lists of a value that assigns nothing outside itself.
    fn inside(&mut self, node: &mut Node) {
        match node {
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.list(stmts),
            Node::If { .. } | Node::Match { .. } => self.root(node, &mut Vec::new()),
            _ => {
                for child in node_children_mut(node) {
                    self.inside(child);
                }
            }
        }
    }

    /// `let name = node;` in `out`, and the name in place of `node`.
    fn name(&mut self, node: &mut Node, out: &mut Vec<Node>) {
        let span = node.span();
        let name = format!("__mind_operand_{}", self.next);
        self.next += 1;
        let read = Node::Lit(Literal::Ident(name.clone()), span);
        let value = Box::new(std::mem::replace(node, read));
        out.push(Node::Let {
            name,
            mutable: false,
            ann: None,
            value,
            span,
        });
    }
}

/// `a && b` as `if a { b } else { false }`, and `a || b` as `if a { true } else { b }`: the
/// right operand, which assigns, runs only when the left one does not decide.
fn branches(node: &mut Node) {
    let span = node.span();
    let old = std::mem::replace(node, Node::Lit(Literal::Int(0), span));
    let Node::Logical {
        op, left, right, ..
    } = old
    else {
        *node = old;
        return;
    };
    let truth = |value: i64, span: Span| Node::Binary {
        op: BinOp::Eq,
        left: Box::new(Node::Lit(Literal::Int(value), span)),
        right: Box::new(Node::Lit(Literal::Int(1), span)),
        span,
    };
    let (then, other) = match op {
        LogicalOp::And => (*right, truth(0, span)),
        LogicalOp::Or => (truth(1, span), *right),
    };
    *node = Node::If {
        cond: left,
        then_branch: vec![then],
        else_branch: Some(vec![other]),
        span,
    };
}
