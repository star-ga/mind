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

use crate::ast::{Literal, MatchArm, Module, Node};
use crate::eval::closures::{node_children_mut, node_children_ref};
use crate::eval::lower::print_call::operand_mut;
use crate::parser::is_part_name;

pub(crate) mod assigned;
pub(in crate::eval) mod exits;
pub(crate) mod guard_bindings;
mod guards;
pub(super) mod match_names;
pub(in crate::eval) mod run_once;
mod truth;
use assigned::Of;
use truth::branches;

pub(super) type Names = BTreeSet<String>;

/// The start of the name that this pass gives an operand.
pub(super) const HIDDEN: &str = "__mind_operand_";
/// The start of the name that says which exit left the condition of a `while`.
const LEFT: &str = "__mind_left_";

/// Is `name` the name of an operand? The operand keeps its own type, that of a literal too.
pub(super) fn is_operand(name: &str) -> bool {
    name.starts_with(HIDDEN)
}

/// The variable that a store in a fixed array gives its new value. The array that a call or a
/// block gives has only the name of a part: nobody could read the store, so it is refused.
pub(super) fn stored_name(array: &Node) -> Option<&String> {
    match array {
        Node::Lit(Literal::Ident(name), _) if !is_part_name(name) => Some(name),
        _ => None,
    }
}

/// The names from outside `node` that it assigns, directly or as an indexed store.
pub(super) fn effects(node: &Node) -> Names {
    assigned::in_node(node, Of::VariableOrElement)
        .into_iter()
        .collect()
}

fn is_region(node: &Node) -> bool {
    matches!(
        node,
        Node::Block { .. } | Node::If { .. } | Node::Match { .. } | Node::Region { .. }
    )
}

/// May the value of `node` change when `names` are assigned? Memory is read as it is now.
pub(super) fn reads(node: &Node, names: &Names) -> bool {
    match node {
        Node::Lit(Literal::Ident(name), _) => names.contains(name),
        Node::Lit(..) => false,
        Node::Call { .. }
        | Node::MethodCall { .. }
        | Node::FieldAccess { .. }
        | Node::IndexAccess { .. }
        | Node::SliceRange { .. }
        | Node::ForEach { .. } => true,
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
        Node::While { cond, .. } => !effects(cond).is_empty() || exits::leaves(cond),
        Node::If { cond, .. } => !effects(cond).is_empty(),
        Node::Match {
            scrutinee, arms, ..
        } => {
            let assigns = |arm| !assigned::in_guard(arm, Of::VariableOrElement).is_empty();
            !effects(scrutinee).is_empty() || arms.iter().any(assigns)
        }
        Node::ForEach { collection, .. } => !effects(collection).is_empty(),
        Node::For { start, end, .. } => [start, end]
            .iter()
            .any(|bound| !effects(bound).is_empty() || exits::leaves(bound)),
        _ => false,
    };
    head || children.into_iter().any(needs)
}

/// The module with every such operand in a `let` of its own; `None` when there is none.
pub(super) fn normalize(module: &Module) -> Option<Module> {
    // A guard that is written again in front of its body is ordered with the rest.
    let again = guard_bindings::replay(module);
    in_order(again.as_ref().unwrap_or(module)).or(again)
}

/// Is `item` of a file a statement? A script has them outside of a function.
pub(super) fn is_statement(item: &Node) -> bool {
    let declares = matches!(
        item,
        Node::FnDef(..)
            | Node::StructDef { .. }
            | Node::EnumDef { .. }
            | Node::TraitDef { .. }
            | Node::ImplBlock { .. }
            | Node::TypeAlias { .. }
    );
    let table = matches!(
        item,
        Node::Const { .. }
            | Node::ExternConst { .. }
            | Node::ExternBlock { .. }
            | Node::Import { .. }
            | Node::Export { .. }
    );
    !declares && !table
}

fn in_order(module: &Module) -> Option<Module> {
    // A `module { }` in a module is read too, to any depth.
    fn ordered(items: &mut Vec<Node>, order: &mut Order) {
        for mut item in std::mem::take(items) {
            if let Node::FnDef(fd, _) = &mut item {
                if fd.body.iter().any(needs) {
                    order.list(&mut fd.body);
                }
            } else if let Node::Block { stmts, .. } = &mut item {
                ordered(stmts, order);
            } else if is_statement(&item) && needs(&item) {
                order.stmt(&mut item, items);
            }
            items.push(item);
        }
    }
    fn found(item: &Node) -> bool {
        match item {
            Node::FnDef(fd, _) => fd.body.iter().any(needs),
            Node::Block { stmts, .. } => stmts.iter().any(found),
            _ => is_statement(item) && needs(item),
        }
    }
    if !module.items.iter().any(found) {
        return None;
    }
    let mut out = module.clone();
    ordered(&mut out.items, &mut Order { next: 0 });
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
            // Its lowering reads the value only, so the value gets a `let` of its own.
            Node::LetTuple { value, .. } => self.lift(value, out),
            Node::Let { value, .. }
            | Node::Assign { value, .. }
            | Node::Return {
                value: Some(value), ..
            } => self.root(value, out),
            Node::While { cond, body, span } => {
                self.list(body);
                let left = exits::leaves(cond).then(|| self.new_name(LEFT));
                if let Some(name) = &left {
                    exits::note(cond, name);
                }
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
                } else {
                    self.within(cond);
                }
                if let Some(name) = left {
                    let inner = std::mem::replace(stmt, Node::Lit(Literal::Int(0), stmt.span()));
                    *stmt = exits::handed_on(inner, &name);
                }
            }
            Node::For {
                start, end, body, ..
            } => {
                self.operands(vec![&mut **start, &mut **end], out);
                // The range is read in each round, so an exit in it runs in front of the loop.
                if exits::leaves(start) || exits::leaves(end) {
                    self.name(start, out);
                    self.name(end, out);
                }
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
                self.guards(scrutinee, arms, out);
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
            self.within(node);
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
        if let Node::IndexAccess {
            receiver, index, ..
        } = node
        {
            let later = effects(index);
            self.lift(receiver, out);
            if !later.is_empty() {
                self.base(receiver, &later, out);
            }
            self.lift(index, out);
            return;
        }
        let place = matches!(node, Node::IndexAssign { .. });
        let mut operands = node_children_mut(node);
        if place {
            // The array of an indexed store is no value, but its record is one. Another array
            // than a variable or a field is refused by both engines.
            let array = operands.remove(0);
            if let Node::FieldAccess { receiver, .. } = array {
                operands.insert(0, receiver.as_mut());
            }
        }
        self.operands(operands, out);
    }

    /// Operands that run in this order: up to the last assignment, each one is a name when it
    /// reads what a later one assigns, or does something that is seen at another time.
    fn operands(&mut self, mut operands: Vec<&mut Node>, out: &mut Vec<Node>) {
        for at in 0..operands.len() {
            let mut later = Names::new();
            for operand in &operands[at + 1..] {
                later.extend(effects(operand));
            }
            self.lift(operands[at], out);
            if !later.is_empty() && (reads(operands[at], &later) || run_once::seen(operands[at])) {
                self.name(operand_mut(operands[at]), out);
            }
        }
    }

    /// The statement lists of a value that assigns nothing outside itself.
    fn inside(&mut self, node: &mut Node) {
        match node {
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.list(stmts),
            // Its condition, its scrutinee and its guards assign nothing outside it.
            Node::If { .. } | Node::Match { .. } => self.root(node, &mut Vec::new()),
            _ => {
                for child in node_children_mut(node) {
                    self.inside(child);
                }
            }
        }
    }

    /// The base of a read, before an index that assigns `later` runs. A place (a variable, a
    /// field or an element of one) stays where it is, so the element is read from what it
    /// holds then, also a new array; the indexes in it are values of before. Any other base
    /// is a value.
    fn base(&mut self, node: &mut Node, later: &Names, out: &mut Vec<Node>) {
        match node {
            Node::Lit(Literal::Ident(_), _) => {}
            Node::Paren(inner, _)
            | Node::FieldAccess {
                receiver: inner, ..
            } => self.base(inner, later, out),
            Node::IndexAccess {
                receiver, index, ..
            } => {
                self.base(receiver, later, out);
                if reads(index, later) || run_once::seen(index) {
                    self.name(index, out);
                }
            }
            _ => {
                if reads(node, later) || run_once::seen(node) {
                    self.name(node, out);
                }
            }
        }
    }

    fn new_name(&mut self, start: &str) -> String {
        self.next += 1;
        format!("{start}{}", self.next - 1)
    }

    /// `let name = node;` in `out`, and the name in place of `node`.
    fn name(&mut self, node: &mut Node, out: &mut Vec<Node>) {
        let span = node.span();
        let name = self.new_name(HIDDEN);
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
