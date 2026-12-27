// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `match` on numbers that gives a value has an arm for every number, and one with a guard on
//! each arm has a `_` arm too.
//!
//! Such a `match` ran no arm and gave 0, without a message. One that stands as a statement, and
//! one whose arms give no value, are not judged.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

mod ends;

use std::collections::BTreeSet;

use super::super::{Enums, Refusal};
use crate::ast::{Literal, MatchArm, Node, Pattern, Span, TypeAnn};
use crate::eval::closures::node_children_ref;
use ends::{End, Ends};

const NUMBERS: &str =
    "this `match` gives a value and has no arm for the other numbers; add a `_` arm";
const GUARDS: &str =
    "this `match` gives a value and each arm has a guard; add a `_` arm for the other values";

/// Each `match` whose value is read. An item of the file is a statement. `braces` are the lists
/// that end in `;`.
pub(in crate::parser::unit_variants) fn check<'e>(
    items: &'e [Node],
    enums: &'e Enums<'_, '_>,
    src: &'e str,
    braces: &'e [Span],
    out: &'e mut Vec<Refusal>,
) {
    let ends = Ends::of(items, braces);
    let mut numbers = Numbers {
        enums,
        src,
        ends,
        out,
        called: BTreeSet::new(),
    };
    // Each walk finds more calls whose value is read, also those that end such a function; the
    // last one, which finds no more, judges.
    let before = numbers.out.len();
    loop {
        let known = numbers.called.len();
        numbers.out.truncate(before);
        numbers.list(items, false);
        if numbers.called.len() == known {
            return;
        }
    }
}

/// Does `node`, the end of a function, give a written number or a calculation in an arm? A call can
/// stand there for what it does.
fn writes_number(node: &Node) -> bool {
    let last = |list: &[Node]| list.last().is_some_and(writes_number);
    match node {
        Node::Paren(inner, _) => writes_number(inner),
        Node::Block { stmts, .. } => last(stmts),
        Node::If {
            then_branch,
            else_branch: Some(other),
            ..
        } => last(then_branch) || last(other),
        Node::Match { arms, .. } => arms.iter().any(|arm| {
            let number = |body: &Node| {
                matches!(
                    body,
                    Node::Lit(Literal::Int(_), _) | Node::Neg { .. } | Node::Binary { .. }
                )
            };
            number(&arm.body) || writes_number(&arm.body)
        }),
        _ => false,
    }
}

/// `()` as a result type.
fn is_unit(ty: &Option<TypeAnn>) -> bool {
    match ty {
        Some(TypeAnn::Tuple { elements }) => elements.is_empty(),
        Some(TypeAnn::Named(name)) => name == "unit",
        _ => false,
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Called<'e> {
    Function(&'e str),
    Method(&'e str),
}

struct Numbers<'e, 'p, 'a> {
    enums: &'e Enums<'p, 'a>,
    src: &'e str,
    ends: Ends<'e>,
    out: &'e mut Vec<Refusal>,
    /// The functions with a call whose value is read, and the methods.
    called: BTreeSet<Called<'e>>,
}

impl<'e> Numbers<'e, '_, '_> {
    /// Statements in order: the value of the last one is the value of the list.
    fn list(&mut self, statements: &'e [Node], read: bool) {
        for (i, statement) in statements.iter().enumerate() {
            self.node(statement, read && i + 1 == statements.len());
        }
    }

    /// `read`: is the value of `node` used?
    fn node(&mut self, node: &'e Node, read: bool) {
        match node {
            Node::FnDef(f, _) => {
                // Another file can read the value of a `pub` function.
                let gives = match &f.ret_type {
                    None => {
                        self.is_read(&f.name)
                            || f.is_pub && f.body.last().is_some_and(writes_number)
                    }
                    ty => !is_unit(ty),
                };
                self.list(&f.body, gives);
            }
            // A closure without a result type has the value of its body.
            Node::Closure(c, _) => self.list(&c.body, !is_unit(&c.ret_type)),
            Node::ImplBlock { methods, .. } => self.list(methods, false),
            Node::Block { stmts, .. } => self.list(stmts, read),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.list(body, read),
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.node(cond, true);
                self.list(body, false);
            }
            Node::For {
                start, end, body, ..
            } => {
                self.node(start, true);
                self.node(end, true);
                self.list(body, false);
            }
            Node::ForEach {
                collection, body, ..
            } => {
                self.node(collection, true);
                self.list(body, false);
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond, true);
                self.list(then_branch, read);
                if let Some(other) = else_branch {
                    self.list(other, read);
                }
            }
            Node::Paren(inner, _) => self.node(inner, read),
            // Braces with one statement in them read as a set, and as statements they run it.
            Node::SetLit { elements, .. } => {
                for element in elements {
                    self.node(element, read);
                }
            }
            Node::Match {
                scrutinee,
                arms,
                span,
            } => {
                if read {
                    if let Some(message) = self.left_out(arms) {
                        if self.ends.arms(arms) != End::Nothing {
                            let refusal = (*span, "match::non_exhaustive", message.to_string());
                            self.out.push(refusal);
                        }
                    }
                }
                self.node(scrutinee, true);
                for arm in arms {
                    if let Some(guard) = &arm.guard {
                        self.node(guard, true);
                    }
                    self.node(&arm.body, read);
                }
            }
            _ => {
                match node {
                    Node::Call { callee, .. } if read => {
                        self.called.insert(Called::Function(callee));
                    }
                    Node::MethodCall { method, .. } if read => {
                        self.called.insert(Called::Method(method));
                    }
                    _ => {}
                }
                for child in node_children_ref(node) {
                    self.node(child, true);
                }
            }
        }
    }

    /// Does a call read the value of the function `name`? The function `p_pick` is the method
    /// `pick` of a `P` too.
    fn is_read(&self, name: &str) -> bool {
        self.called.iter().any(|called| match called {
            Called::Function(of) => *of == name,
            Called::Method(of) => {
                let before = name.strip_suffix(of);
                before.is_some_and(|before| before.is_empty() || before.ends_with('_'))
            }
        })
    }

    /// The message for arms that are numbers, `true`, `false` and arms that take any value, when
    /// no number is sure to have an arm. A guarded arm covers nothing.
    fn left_out(&self, arms: &[MatchArm]) -> Option<&'static str> {
        // Unguarded `false`, unguarded `true`.
        let mut bools = [false; 2];
        let (mut literal, mut number) = (false, false);
        for arm in arms {
            let mut pattern = &arm.pattern;
            while let Pattern::Tuple(parts) = pattern {
                let [part] = parts.as_slice() else { break };
                pattern = part;
            }
            let open = match pattern {
                Pattern::Literal(Literal::Int(_) | Literal::Float(_)) => false,
                Pattern::Wildcard => true,
                // A variant name is judged by the rules of the enums.
                Pattern::Ident(name) if !self.enums.is_variant(name) => true,
                // Another kind of `match`.
                _ => return None,
            };
            if open {
                arm.guard.as_ref()?;
                continue;
            }
            literal = true;
            // `true` and `false` are read as 1 and 0; only the text tells them apart.
            let text = self.src[arm.span.start()..].trim_start_matches(['(', ' ', '\t', '\n']);
            match ["false", "true"].iter().position(|w| text.starts_with(w)) {
                Some(word) => bools[word] |= arm.guard.is_none(),
                None => number = true,
            }
        }
        if literal {
            return (number || bools != [true; 2]).then_some(NUMBERS);
        }
        (!arms.is_empty()).then_some(GUARDS)
    }
}
