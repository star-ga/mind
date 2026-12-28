// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a read as an `i64` does to the forms that a function gives back.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::cell::RefCell;
use std::collections::BTreeMap;

use super::super::Facts;
#[cfg(feature = "cross-module-imports")]
use super::super::{UNDECLARED, UNSEEN};
use super::names::{Held, names};
use super::read::{Read, mentions, part_of, typed};
use crate::ast::{BinOp, BitOp, FnDefData, Literal, Node, TypeAnn};
use crate::eval::lower::collection_result::method_of_record;

/// The values of one function.
pub(super) struct Values<'f, 'a> {
    facts: &'f Facts<'a>,
    /// The type parameters of the function.
    generic: &'f [String],
    names: BTreeMap<&'f str, Vec<Held<'f>>>,
    /// The constants of the file.
    consts: &'f BTreeMap<&'f str, &'f Node>,
    /// The functions that declare no result, as far as they are read.
    known: &'f BTreeMap<String, Read>,
    /// What the names give; `None` while one is read: its own value says nothing more of it.
    read: RefCell<BTreeMap<&'f str, Option<Read>>>,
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

    /// The type of `node` where a line declares it.
    fn ty(&self, node: &'f Node) -> Option<&'f TypeAnn> {
        self.ty_at(node, 0)
    }

    /// `depth`: `let x = x[0];` with a constant `x` leads back to itself.
    fn ty_at(&self, node: &'f Node, depth: usize) -> Option<&'f TypeAnn> {
        if depth > 32 {
            return None;
        }
        let ty = |node: &'f Node| self.ty_at(node, depth + 1);
        match node {
            Node::Paren(inner, _) => ty(inner),
            Node::As { ty, .. } => Some(ty),
            Node::Lit(Literal::Ident(name), _) => match self.names.get(name.as_str())?.as_slice() {
                [Held::Typed(ty)] => Some(ty),
                [Held::Value(value)] if !matches!(value, Node::Lit(..)) => ty(value),
                [Held::Part(of, at)] => part_of(self.facts, ty(of)?, *at),
                _ => None,
            },
            Node::Call { callee, .. } => match self.facts.fns.get(&("", callee.as_str()))?[..] {
                [def] if def.type_params.is_empty() => def.ret_type.as_ref(),
                _ => None,
            },
            Node::FieldAccess {
                receiver, field, ..
            } => match self.facts.resolve(ty(receiver)?) {
                TypeAnn::Named(of) => {
                    let of = self.facts.fields.get(&(of.as_str(), field.as_str()));
                    of.copied()
                }
                of => part_of(self.facts, of, field.parse().ok()?),
            },
            Node::IndexAccess { receiver, .. } => part_of(self.facts, ty(receiver)?, 0),
            _ => None,
        }
    }

    fn all(&self, nodes: &'f [Node]) -> Read {
        let all = nodes.iter().map(|node| self.read(node));
        all.reduce(Read::join).unwrap_or(Read::Right)
    }

    /// The read of the part `at` of the value of `node`.
    fn part(&self, node: &'f Node, at: usize) -> Read {
        match node {
            Node::Paren(inner, _) => self.part(inner, at),
            Node::Tuple { elements, .. } if at < elements.len() => self.read(&elements[at]),
            _ => match self.ty(node).and_then(|ty| part_of(self.facts, ty, at)) {
                Some(ty) => self.typed(ty),
                None => self.read(node).part(),
            },
        }
    }

    /// The same for the end of a list of statements, which is no value where it is a statement.
    pub(super) fn end(&self, stmts: &'f [Node]) -> Read {
        stmts.last().map_or(Read::Right, |last| self.read(last))
    }

    fn name(&self, name: &'f str) -> Read {
        if let Some(read) = self.read.borrow().get(name) {
            return read.clone().unwrap_or(Read::Right);
        }
        self.read.borrow_mut().insert(name, None);
        let read = match (self.names.get(name), self.consts.get(name)) {
            (Some(held), _) => Read::agree(held.iter().map(|held| self.held(*held))),
            (None, Some(Node::Const { ty: Some(ty), .. })) => self.typed(ty),
            (None, Some(Node::Const { value, .. })) => self.read(value),
            _ if name.contains("::") || name == "None" => Read::Right,
            _ => Read::Unseen,
        };
        self.read.borrow_mut().insert(name, Some(read.clone()));
        read
    }

    fn held(&self, held: Held<'f>) -> Read {
        match held {
            Held::Typed(ty) => self.typed(ty),
            Held::Value(value) => self.read(value),
            Held::Count(start, end) => self.read(start).join(self.read(end)),
            Held::Part(of, at) => self.part(of, at),
            Held::Unseen => Read::Unseen,
        }
    }

    /// What a read as an `i64` does to the value of `node`.
    pub(super) fn read(&self, node: &'f Node) -> Read {
        match node {
            Node::Lit(Literal::Int(_), _) if crate::eval::int_types::above_i64(node) => {
                Read::Changed(Some("u64".to_string()))
            }
            Node::Lit(Literal::Int(_) | Literal::Str(_), _) => Read::Right,
            Node::Lit(Literal::Float(_), _) => Read::Changed(Some("f64".to_string())),
            Node::Lit(Literal::Ident(name), _) => self.name(name),
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.read(inner),
            Node::BitNot { operand: inner, .. } | Node::Ref { inner, .. } => self.read(inner),
            Node::As { ty, .. } => self.typed(ty),
            Node::Logical { .. } | Node::Not { .. } | Node::StructLit { .. } => Read::Right,
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                right,
                ..
            } => self.read(left).join(self.read(right)),
            Node::Binary { .. } => Read::Right,
            Node::Bitwise {
                op, left, right, ..
            } => match op {
                BitOp::Shl | BitOp::Shr => self.read(left),
                _ => self.read(left).join(self.read(right)),
            },
            Node::Tuple { elements, .. } | Node::ArrayLit { elements, .. } => {
                self.all(elements).held(|_| None)
            }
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
                ends.reduce(Read::join).unwrap_or(Read::Right)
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
            Node::Let { .. } | Node::LetTuple { .. } | Node::Assign { .. } => Read::Right,
            Node::While { .. } | Node::For { .. } | Node::ForEach { .. } => Read::Right,
            Node::Return { .. } | Node::Break { .. } | Node::Continue { .. } => Read::Right,
            Node::Assert { .. } | Node::Print { .. } => Read::Right,
            _ => Read::Unseen,
        }
    }

    fn field(&self, node: &'f Node, receiver: &'f Node, field: &str) -> Read {
        if let Some(ty) = self.ty(node) {
            return self.typed(ty);
        }
        if let Ok(at) = field.parse() {
            return self.part(receiver, at);
        }
        if matches!(field, "length" | "len") {
            return Read::Right;
        }
        // A record of another file.
        if self.ty(receiver).is_some() {
            return Read::Unseen;
        }
        // The type is known when each struct that has the field gives it one that agrees.
        let fields = self.facts.fields.iter();
        let of = fields.filter(|((_, name), _)| *name == field);
        Read::agree(of.map(|(_, ty)| self.typed(ty)))
    }

    fn method(&self, receiver: &'f Node, method: &str, args: &'f [Node]) -> Read {
        let of = self.ty(receiver).map(|ty| self.facts.resolve(ty));
        let map = matches!(of, Some(TypeAnn::Generic { name, .. }) if name == "map");
        // A method of the program is `fn k` of an `impl`, or the function `s_k` of the record `S`.
        let record = match of {
            Some(TypeAnn::Named(name)) => Some(format!("{}_{method}", name.to_lowercase())),
            _ => None,
        };
        let own = self.facts.fns.iter().filter_map(|((owner, name), defs)| {
            let first = defs.iter().find_map(|def| def.params.first());
            let is_method = match owner.is_empty() {
                true => method_of_record(name, first.map(|param| &param.ty), method),
                false => *name == method,
            };
            let key = match owner.is_empty() {
                true => name.to_string(),
                false => format!("{}_{name}", owner.to_lowercase()),
            };
            let of_other = record.as_ref().is_some_and(|record| *record != key);
            (is_method && !of_other).then_some((key, defs))
        });
        let mut own = own.peekable();
        if own.peek().is_some() {
            let results = own.map(|(key, defs)| self.results(defs, &key, None));
            return Read::agree(results);
        }
        match method {
            "len" | "length" | "cap" | "is_empty" | "contains" | "contains_key" | "has"
            | "starts_with" | "ends_with" | "is_some" | "is_none" | "is_ok" | "is_err" => {
                Read::Right
            }
            // The collection that it changed: `m.insert(k, v)` at the end.
            "insert" | "push" | "add" | "clone" => self.read(receiver),
            "unwrap_or" => self.part(receiver, 0).join(self.all(args)),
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
        of.unwrap_or(Read::Unseen).held(|_| whole.clone())
    }

    /// What the call of the function `def` of this file, whose result has the type parameter that
    /// `read` names, gives with `args`.
    pub(super) fn argument(&self, read: &Read, def: &FnDefData, args: &'f [Node]) -> Read {
        let types = def.params.iter().map(|param| &param.ty);
        self.given(read.clone(), types, Some(args))
    }

    fn call(&self, callee: &str, args: &'f [Node]) -> Read {
        match callee {
            "Some" => return self.all(args).held(|of| Some(format!("Option<{of}>"))),
            "Ok" | "Err" => return self.all(args).held(|_| None),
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
        use crate::project::active_module_table::function_says;
        let Some(found) = crate::type_checker::cm_lookup_fn(callee) else {
            return Read::Unseen;
        };
        let read = match &found.ret_type {
            Some(ty) => typed(self.facts, ty, &found.type_params),
            None if function_says(callee, None, UNDECLARED) => Read::Changed(None),
            None if function_says(callee, None, UNSEEN) => Read::Unseen,
            None => Read::Right,
        };
        self.given(read, found.param_types.iter(), Some(args))
    }

    #[cfg(not(feature = "cross-module-imports"))]
    fn far(&self, _: &str, _: &'f [Node]) -> Read {
        Read::Unseen
    }
}
