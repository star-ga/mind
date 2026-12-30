// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name of a float type that holds an integer as it is.
//!
//! `let x: f64 = s.v; return x;` gives the integer `s.v` in a function with an integer result:
//! 0.10.8 kept the integer itself in the name, a number above 2^53 too. This release does the same
//! where each reader of the name wants an integer or only shows it. The value has the warning that
//! an integer has in each float place, and 0.11 refuses it there. A name with another reader is the
//! float of its type, and a float that is returned as an integer is refused.

use super::ty::int_of;
use crate::ast::{FnDefData, Literal, Node, TypeAnn};
use crate::type_checker::nerve_walk::for_each_child;
use std::collections::{BTreeMap, BTreeSet};

/// The one switch: `true` refuses each such name, as release 0.11 does.
const FLOAT_WORDS_ARE_REFUSED: bool = false;

/// Who reads a value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reader {
    /// The result of the function, or an index.
    Integer,
    /// A `print`, or a cast to an integer.
    Shown,
    Other,
}

struct Names<'a> {
    /// The function has an integer or a `bool` as its result.
    whole: bool,
    /// Each `let` with a float type.
    lets: BTreeMap<&'a str, Vec<&'a Node>>,
    integer: BTreeSet<&'a str>,
    other: BTreeSet<&'a str>,
}

fn is_whole(ty: &TypeAnn) -> bool {
    int_of(ty).is_some() || matches!(ty, TypeAnn::ScalarBool)
}

/// A part that is read out of a record or a list.
fn is_part(value: &Node) -> bool {
    match value {
        Node::Paren(inner, _) => is_part(inner),
        value => matches!(value, Node::FieldAccess { .. } | Node::IndexAccess { .. }),
    }
}

/// Is `node` a `let` with a float type and such a part?
fn can_hold(node: &Node) -> bool {
    let float = |ty: &TypeAnn| matches!(ty, TypeAnn::ScalarF64 | TypeAnn::ScalarF32);
    matches!(node, Node::Let { ann: Some(ty), value, .. } if float(ty) && is_part(value))
}

/// Has `node` a `let` of that form in it? Most functions have none, and pay for this look only.
fn has_one(node: &Node) -> bool {
    let mut found = can_hold(node);
    for_each_child(node, &mut |child| found = found || has_one(child));
    found
}

impl<'a> Names<'a> {
    fn read(&mut self, node: &'a Node, at: Reader) {
        match node {
            Node::Lit(Literal::Ident(name), _) => match at {
                Reader::Integer => drop(self.integer.insert(name)),
                Reader::Shown => {}
                Reader::Other => drop(self.other.insert(name)),
            },
            Node::Paren(inner, _) => self.read(inner, at),
            Node::Return {
                value: Some(value), ..
            } if self.whole => self.read(value, Reader::Integer),
            Node::IndexAccess {
                receiver, index, ..
            } => {
                self.read(receiver, Reader::Other);
                self.read(index, Reader::Integer);
            }
            Node::Print { args, .. } => {
                for arg in args {
                    self.read(arg, Reader::Shown);
                }
            }
            Node::As { expr, ty, .. } if int_of(ty).is_some() => self.read(expr, Reader::Shown),
            Node::Let { name, value, .. } => {
                if can_hold(node) {
                    self.lets.entry(name).or_default().push(node);
                } else {
                    self.other.insert(name);
                }
                self.read(value, Reader::Other);
            }
            Node::Assign { name, value, .. } => {
                if !is_part(value) {
                    self.other.insert(name);
                }
                self.read(value, Reader::Other);
            }
            // A function of its own has another result.
            Node::FnDef(..) | Node::Closure(..) => {
                let whole = std::mem::replace(&mut self.whole, false);
                for_each_child(node, &mut |child| self.read(child, Reader::Other));
                self.whole = whole;
            }
            _ => for_each_child(node, &mut |child| self.read(child, Reader::Other)),
        }
    }
}

/// Each `let` of `fd` with a float type whose name holds its integer as it is, when the value is an
/// integer: the caller knows its type.
pub(crate) fn float_words(fd: &FnDefData) -> Vec<&Node> {
    if FLOAT_WORDS_ARE_REFUSED || !fd.body.iter().any(has_one) {
        return Vec::new();
    }
    let mut names = Names {
        whole: fd.ret_type.as_ref().is_some_and(is_whole),
        lets: BTreeMap::new(),
        integer: BTreeSet::new(),
        other: fd.params.iter().map(|p| p.name.as_str()).collect(),
    };
    for node in &fd.body {
        names.read(node, Reader::Other);
    }
    let Names {
        lets,
        integer,
        other,
        ..
    } = names;
    lets.into_iter()
        .filter(|(name, _)| integer.contains(name) && !other.contains(name))
        .flat_map(|(_, lets)| lets)
        .collect()
}

impl super::Typer<'_> {
    /// Give each name of [`float_words`] whose value is an integer the type of that integer.
    pub(super) fn hold_word(&mut self, node: &mut Node) {
        let Node::Let {
            ann, value, span, ..
        } = node
        else {
            return;
        };
        if !self.float_words.contains(span) {
            return;
        }
        let ty = self.at(&mut value.clone(), None);
        match ty {
            super::ty::Ty::Is(of) if int_of(&of).is_some() => *ann = Some(of),
            super::ty::Ty::Is(TypeAnn::ScalarBool) => *ann = Some(TypeAnn::ScalarI64),
            _ => {}
        }
    }
}
