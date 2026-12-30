// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a read as an `i64` does to the forms that a function gives back.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

mod types;

use std::cell::RefCell;
use std::collections::BTreeMap;

use super::super::Facts;
use super::names::{Held, Names, names};
use super::read::{Read, mentions, part_of, typed};
use crate::ast::{BinOp, BitOp, FnDefData, Literal, Node, TypeAnn};
use crate::eval::int_types::{Int, Ty, number_beside, starts_low};
use crate::opt::fold::const_int;
use types::is_method;

/// A name: what a line of the function gives it, or a constant of the file.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Name<'f> {
    Own(usize),
    Const(&'f str),
}

/// Is `ty` an integer of 8 or 16 bits?
fn is_narrow(ty: &Ty) -> bool {
    matches!(ty.int(), Some(Int::Narrow(_)))
}

/// The values of one function.
pub(super) struct Values<'f, 'a> {
    facts: &'f Facts<'a>,
    /// The type parameters of the function.
    generic: &'f [String],
    names: Names<'f>,
    /// The constants of the file.
    consts: &'f BTreeMap<&'f str, &'f Node>,
    /// The functions that declare no result, as far as they are read.
    known: &'f BTreeMap<String, Read>,
    /// What the names give; `None` while one is read: its own value says nothing more of it.
    read: RefCell<BTreeMap<Name<'f>, Option<Read>>>,
}

impl<'f, 'a: 'f> Values<'f, 'a> {
    pub(super) fn of(
        facts: &'f Facts<'a>,
        def: &'f FnDefData,
        consts: &'f BTreeMap<&'f str, &'f Node>,
        known: &'f BTreeMap<String, Read>,
    ) -> Self {
        Values {
            facts,
            generic: &def.type_params,
            names: names(facts, def),
            consts,
            known,
            read: RefCell::default(),
        }
    }

    /// What a read as an `i64` does to a value of the type `ty`.
    fn typed(&self, ty: &TypeAnn) -> Read {
        typed(self.facts, ty, self.generic)
    }

    /// The read of a value that has the type of each of `nodes`.
    fn all(&self, nodes: &'f [Node], both: fn(Read, Read) -> Read) -> Read {
        let all = nodes.iter().map(|node| self.read(node));
        all.reduce(both).unwrap_or(Read::Right)
    }

    /// The read of the result of an operation on `left` and `right`.
    fn beside(&self, left: &'f Node, right: &'f Node) -> Read {
        let (l, r) = (self.read(left), self.read(right));
        // A float literal takes the type of an `f32` beside it.
        let single = |read: &&Read| matches!(read, Read::Changed(Some(of)) if of == "f32");
        if let Some(read) = [&l, &r].into_iter().find(single) {
            return read.clone();
        }
        // A number that the 32 bits of the value beside it do not hold is an `i64`.
        let number = |node: &Node, own: &Read, beside: &Read| match (own, const_int(node)) {
            (Read::Open, Some(n)) => {
                let is_wide = |ty: Ty| number_beside(n, &ty) != Ty::Lit;
                match beside.int().is_some_and(is_wide) {
                    true => Read::Right,
                    false => Read::Open,
                }
            }
            _ => own.clone(),
        };
        number(left, &l, &r).beside(number(right, &r, &l))
    }

    /// The read of the part `at` of the value of `node`.
    fn part(&self, node: &'f Node, at: usize) -> Read {
        match node {
            Node::Paren(inner, _) => self.part(inner, at),
            Node::Tuple { elements, .. } if at < elements.len() => self.read(&elements[at]),
            _ => {
                let of = self.ty(node);
                match of.as_ref().and_then(|ty| part_of(self.facts, ty, at)) {
                    Some(ty) => self.typed(ty),
                    None => self.read(node).part(),
                }
            }
        }
    }

    /// The same for the end of a list of statements, which is no value where it is a statement.
    pub(super) fn end(&self, stmts: &'f [Node]) -> Read {
        stmts.last().map_or(Read::Open, |last| self.read(last))
    }

    /// The read of the name `name` at `node`.
    fn name(&self, node: &'f Node, name: &'f str) -> Read {
        let key = self.names.at(node).map_or(Name::Const(name), Name::Own);
        if let Some(read) = self.read.borrow().get(&key) {
            return read.clone().unwrap_or(Read::Right);
        }
        self.read.borrow_mut().insert(key, None);
        let read = match key {
            Name::Own(at) => self.held(self.names.held(at)),
            Name::Const(name) => match self.consts.get(name) {
                Some(Node::Const { ty: Some(ty), .. }) => self.typed(ty),
                Some(Node::Const { value, .. }) => self.read(value),
                _ if name.contains("::") || name == "None" => Read::Right,
                _ => Read::Unseen,
            },
        };
        let read = read.alone();
        self.read.borrow_mut().insert(key, Some(read.clone()));
        read
    }

    /// The place of the name that `node` reads or sets, and what that name holds.
    #[cfg(feature = "cross-module-imports")]
    pub(super) fn held_by(&self, node: &'f Node) -> Option<(usize, Held<'f>)> {
        let at = self.names.at(node)?;
        Some((at, self.names.held(at)))
    }

    /// Are the elements of the list `node` integers whose type a line shows?
    #[cfg(feature = "cross-module-imports")]
    pub(super) fn holds_whole(&self, node: &'f Node) -> bool {
        self.part(node, 0).int().is_some_and(|ty| ty != Ty::Lit)
    }

    fn held(&self, held: Held<'f>) -> Read {
        match held {
            Held::Typed(ty) => self.typed(ty),
            Held::Value(value) => self.read(value),
            Held::Count(start, end) => self.count(start, end),
            Held::Part(of, at) => self.part(of, at),
            Held::Unseen => Read::Unseen,
        }
    }

    /// The counter of a loop holds each value of the range, and an `i64` holds them too, but where
    /// the range starts at a `u64`. Its type for a calculation is the one of the bounds.
    fn count(&self, start: &'f Node, end: &'f Node) -> Read {
        match self.beside(start, end) {
            read @ Read::Changed(_) => match read.int().and_then(|ty| ty.int()) {
                Some(Int::U64) if !starts_low(start) => read,
                Some(_) => Read::Unseen,
                None => read,
            },
            read => read,
        }
    }

    /// What a read as an `i64` does to the value of `node`.
    pub(super) fn read(&self, node: &'f Node) -> Read {
        match node {
            Node::Lit(Literal::Int(_), _) if crate::eval::int_types::above_i64(node) => {
                Read::Changed(Some("u64".to_string()))
            }
            Node::Lit(Literal::Int(_), _) => Read::Open,
            Node::Lit(Literal::Str(_), _) => Read::Right,
            Node::Lit(Literal::Float(_), _) => Read::Changed(Some("f64".to_string())),
            Node::Lit(Literal::Ident(name), _) => self.name(node, name),
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.read(inner),
            Node::BitNot { operand: inner, .. } | Node::Ref { inner, .. } => self.read(inner),
            Node::As { ty, .. } => self.typed(ty),
            Node::Logical { .. } | Node::Not { .. } | Node::StructLit { .. } => Read::Right,
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                right,
                ..
            } => self.beside(left, right),
            Node::Binary { .. } => Read::Right,
            Node::Bitwise {
                op, left, right, ..
            } => match op {
                BitOp::Shl | BitOp::Shr => self.read(left),
                // Of 8 or 16 bits the result has no bit that an operand does not have.
                _ => match self.beside(left, right) {
                    read if read.int().is_some_and(|ty| is_narrow(&ty)) => Read::Unseen,
                    read => read,
                },
            },
            Node::Tuple { elements, .. } => self.all(elements, Read::with).held(|_| None),
            Node::ArrayLit { elements, .. } => self.all(elements, Read::join).held(|_| None),
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.end(stmts),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                let other = else_branch.as_deref().unwrap_or_default();
                self.end(then_branch).join(self.end(other))
            }
            Node::Match { arms, .. } => {
                let ends = arms.iter().map(|arm| self.read(&arm.body));
                ends.reduce(Read::join).unwrap_or(Read::Open)
            }
            Node::FieldAccess {
                receiver, field, ..
            }
            | Node::FieldAssign {
                receiver, field, ..
            } => self.field(node, receiver, field),
            Node::IndexAccess { receiver, .. } | Node::IndexAssign { receiver, .. } => {
                self.part(receiver, 0)
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } => self.method(receiver, method, args),
            Node::Call { callee, args, .. } => self.call(callee, args),
            // A form that gives no value; a `return` is read by itself.
            Node::Let { .. } | Node::LetTuple { .. } | Node::Assign { .. } => Read::Open,
            Node::While { .. } | Node::For { .. } | Node::ForEach { .. } => Read::Open,
            Node::Return { .. } | Node::Break { .. } | Node::Continue { .. } => Read::Open,
            Node::Assert { .. } | Node::Print { .. } => Read::Open,
            _ => Read::Unseen,
        }
    }

    fn field(&self, node: &'f Node, receiver: &'f Node, field: &str) -> Read {
        if let Some(ty) = self.ty(node) {
            return self.typed(&ty);
        }
        if let Ok(at) = field.parse() {
            return self.part(receiver, at);
        }
        match field {
            "length" | "len" => Read::Right,
            // The record is not seen, or it is one of another file. A field of this name in a
            // record of this file says nothing of it.
            _ => Read::Unseen,
        }
    }

    fn method(&self, receiver: &'f Node, method: &str, args: &'f [Node]) -> Read {
        let of = self.ty(receiver);
        let map = match of.as_ref().map(|ty| self.facts.resolve(ty)) {
            Some(TypeAnn::Generic { name, .. }) => name == "map",
            Some(_) => false,
            // The method of a record that is not seen: one of this name says nothing of it.
            None => {
                let mut fns = self.facts.fns.iter();
                if fns.any(|((owner, name), defs)| is_method(owner, name, defs, method)) {
                    return Read::Unseen;
                }
                false
            }
        };
        if let Some((key, defs)) = of.and_then(|of| self.own(&of, method)) {
            return self.results(&defs, &key, None);
        }
        match method {
            "len" | "length" | "cap" | "is_empty" | "contains" | "contains_key" | "has"
            | "starts_with" | "ends_with" | "is_some" | "is_none" | "is_ok" | "is_err" => {
                Read::Right
            }
            // The collection that it changed: `m.insert(k, v)` at the end.
            "insert" | "push" | "add" | "clone" => self.read(receiver),
            "unwrap_or" => self.part(receiver, 0).join(self.all(args, Read::join)),
            "unwrap" | "expect" | "pop" | "last" | "first" => self.part(receiver, 0),
            "get" => self.part(receiver, usize::from(map)),
            _ => Read::Unseen,
        }
    }

    /// The read of the result of `defs`, called by the name `key` with `args`.
    fn results(&self, defs: &[&'a FnDefData], key: &str, args: Option<&'f [Node]>) -> Read {
        Read::agree(defs.iter().map(|def| {
            let read = match &def.ret_type {
                Some(ty) => typed(self.facts, ty, &def.type_params),
                None => self.known.get(key).cloned().unwrap_or(Read::Right),
            };
            let types = def.params.iter().map(|param| &param.ty);
            self.given(read, types, args)
        }))
    }

    /// `read`, or for a result of a type parameter what the arguments of its type give. `types`:
    /// those of the parameters.
    fn given<'t>(
        &self,
        read: Read,
        types: impl Iterator<Item = &'t TypeAnn>,
        args: Option<&'f [Node]>,
    ) -> Read {
        let (Read::Generic(name, whole), Some(args)) = (&read, args) else {
            return match read {
                Read::Generic(..) => Read::Unseen,
                read => read,
            };
        };
        let of = args.iter().zip(types).filter(|(_, ty)| mentions(ty, name));
        let of = of.map(|(arg, _)| self.read(arg)).reduce(Read::join);
        let of = of.unwrap_or(Read::Unseen).alone();
        of.held(|_| whole.clone())
    }

    /// What the call of the function `def` of this file, whose result has the type parameter that
    /// `read` names, gives with `args`.
    pub(super) fn argument(&self, read: &Read, def: &FnDefData, args: &'f [Node]) -> Read {
        let types = def.params.iter().map(|param| &param.ty);
        self.given(read.clone(), types, Some(args))
    }

    fn call(&self, callee: &str, args: &'f [Node]) -> Read {
        match callee {
            "Some" => {
                return self
                    .all(args, Read::with)
                    .held(|of| Some(format!("Option<{of}>")));
            }
            "Ok" | "Err" => return self.all(args, Read::with).held(|_| None),
            // The type of a payload is the one that its enum declares.
            _ if callee.contains("::") => return Read::Right,
            _ => {}
        }
        match self.facts.fns.get(&("", callee)) {
            Some(defs) => self.results(defs, callee, Some(args)),
            None => self.far(callee, args),
        }
    }

    /// The same for a function that no line of this file declares.
    #[cfg(feature = "cross-module-imports")]
    fn far(&self, callee: &str, args: &'f [Node]) -> Read {
        let Some(found) = crate::type_checker::cm_lookup_fn(callee) else {
            return Read::Unseen;
        };
        let read = match &found.ret_type {
            Some(ty) => typed(self.facts, ty, &found.type_params),
            None => super::far(callee, None),
        };
        self.given(read, found.param_types.iter(), Some(args))
    }

    #[cfg(not(feature = "cross-module-imports"))]
    fn far(&self, _: &str, _: &'f [Node]) -> Read {
        Read::Unseen
    }
}
