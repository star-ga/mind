// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The sign of a constant without a written type. One that computes with a `u64` and has a number
//! above `i64::MAX` is a `u64`, so that a comparison, a division or a print of it reads that
//! number. Every other one takes the type of its place: an `i64` beside it keeps its sign.

use std::collections::BTreeMap;

use super::ty::{Int, int_of};
use crate::ast::{BinOp, BitOp, Literal, Node, TypeAnn};
use crate::eval::declared_width::apply_narrow_kind;
use crate::eval::module_bindings::symbol_owner;
use crate::eval::type_aliases::resolve_active;

/// The declared type of a constant and its value.
type Entry<'a> = (&'a Option<TypeAnn>, &'a Node);

/// The constants of a module by name.
pub(super) type All<'a> = BTreeMap<String, Entry<'a>>;

/// A number and whether it is a `u64`.
type Number = (i128, bool);

/// Has the constant `name` with the value `value` a number of a `u64` above `i64::MAX`? `other`
/// gives the key of a name that a constant reads, `imported` the type of a constant of another
/// module.
pub(super) fn above_i64(
    value: &Node,
    name: &str,
    all: &All,
    other: &dyn Fn(&str, &str) -> String,
    imported: &dyn Fn(&str) -> Option<TypeAnn>,
) -> bool {
    let scope = Scope {
        all,
        other,
        imported,
        lowered: false,
    };
    // A chain is at most as long as the list: a circle ends here.
    let found = scope.number(value, name, all.len() + 1);
    let above = |n: i128| u64::try_from(n).is_ok_and(|n| i64::try_from(n).is_err());
    found.is_some_and(|(n, unsigned)| unsigned && above(n))
}

/// Is `value`, of a constant without a type, a number that computes with a `u64` and that an `i64`
/// holds? The build writes the value at the place of the name: there it is the number, not a `u64`,
/// so that `-12 / P` is signed. The names are those of the module that is lowered.
pub(in crate::eval) fn is_small_of_u64(value: &Node) -> bool {
    let scope = Scope {
        all: &All::new(),
        other: &|_, name| name.to_string(),
        imported: &|_| None,
        lowered: true,
    };
    // A circle of constants is refused elsewhere: it ends here.
    let found = scope.number(value, "", 64);
    found.is_some_and(|(n, unsigned)| unsigned && i64::try_from(n).is_ok())
}

struct Scope<'a> {
    all: &'a All<'a>,
    other: &'a dyn Fn(&str, &str) -> String,
    imported: &'a dyn Fn(&str) -> Option<TypeAnn>,
    /// The names are asked of the module that is lowered and of its project.
    lowered: bool,
}

impl Scope<'_> {
    /// The number of `value`, written in the constant `reader`; `None` where it is not known.
    fn number(&self, value: &Node, reader: &str, depth: usize) -> Option<Number> {
        let of = |node: &Node| self.number(node, reader, depth);
        match value {
            Node::Paren(inner, _) => of(inner),
            // A negative word is a literal above `i64::MAX`.
            Node::Lit(Literal::Int(n), _) if *n < 0 => Some((i128::from(*n as u64), false)),
            Node::Lit(Literal::Int(n), _) => Some((i128::from(*n), false)),
            Node::Neg { operand, .. } => of(operand).map(|(n, unsigned)| (-n, unsigned)),
            Node::BitNot { operand, .. } => {
                of(operand).map(|(n, unsigned)| word(!(n as i64), unsigned))
            }
            Node::As { expr, ty, .. } => cast(of(expr)?.0, ty),
            Node::Binary {
                op, left, right, ..
            } => {
                let ((l, left), (r, right)) = (of(left)?, of(right)?);
                let n = match op {
                    BinOp::Add => l.checked_add(r),
                    BinOp::Sub => l.checked_sub(r),
                    BinOp::Mul => l.checked_mul(r),
                    BinOp::Div => l.checked_div(r),
                    BinOp::Mod => l.checked_rem(r),
                    _ => None,
                };
                n.map(|n| (n, left || right))
            }
            Node::Bitwise {
                op, left, right, ..
            } => {
                let ((l, left), (r, right)) = (of(left)?, of(right)?);
                let count = u32::try_from(r).ok().filter(|count| *count < 64);
                match op {
                    BitOp::And => Some(word(l as i64 & r as i64, left || right)),
                    BitOp::Or => Some(word(l as i64 | r as i64, left || right)),
                    BitOp::Xor => Some(word(l as i64 ^ r as i64, left || right)),
                    // A shift has the type of the value that is shifted.
                    BitOp::Shl => count.map(|count| word((l as i64) << count, left)),
                    BitOp::Shr if left => count.map(|count| word((l as u64 >> count) as i64, true)),
                    BitOp::Shr => count.map(|count| word(l as i64 >> count, false)),
                }
            }
            Node::Lit(Literal::Ident(name), _) if depth > 0 => self.named(name, reader, depth - 1),
            _ => None,
        }
    }

    /// The number of the constant that `reader` calls `name`.
    fn named(&self, name: &str, reader: &str, depth: usize) -> Option<Number> {
        if self.lowered {
            let value = crate::ir::module_const_value(name)?;
            let found = self.number(&value, name, depth)?;
            let ty = crate::ir::module_const_type(name);
            return ty.map_or(Some(found), |ty| cast(found.0, &ty));
        }
        let key = (self.other)(reader, name);
        let (key, &(ty, value)) = match self.all.get_key_value(&key) {
            Some(found) => found,
            None => match self.far(name) {
                Some(found) => found,
                None => return self.elsewhere(name),
            },
        };
        let found = self.number(value, key, depth)?;
        ty.as_ref().map_or(Some(found), |ty| cast(found.0, ty))
    }

    /// The constant `name` of another module among those of this run, when one module has it.
    fn far(&self, name: &str) -> Option<(&String, &Entry<'_>)> {
        let (module, bare) = name
            .rsplit_once('.')
            .map_or((None, name), |(module, bare)| (Some(module), bare));
        let short = |path: &str| path.strip_prefix("crate.").unwrap_or(path).to_string();
        let mut found = self.all.iter().filter(|(key, _)| {
            let is = |owner: &str| module.is_none_or(|module| short(owner) == short(module));
            key.ends_with(&format!("\0{bare}")) && symbol_owner(key).is_some_and(is)
        });
        let first = found.next();
        first.filter(|_| found.next().is_none())
    }

    /// The constant `name` of a module that is compiled for itself.
    // shortcut: a value there that names another constant is not known, its type stays open.
    fn elsewhere(&self, name: &str) -> Option<Number> {
        let ty = (self.imported)(name)?;
        let value = crate::ir::module_const_value(name)?;
        let none = All::new();
        let scope = Scope {
            all: &none,
            other: self.other,
            imported: &|_| None,
            lowered: false,
        };
        cast(scope.number(&value, name, 0)?.0, &ty)
    }
}

fn word(n: i64, unsigned: bool) -> Number {
    match unsigned {
        true => (i128::from(n as u64), true),
        false => (i128::from(n), false),
    }
}

/// `n as ty`.
fn cast(n: i128, ty: &TypeAnn) -> Option<Number> {
    Some(match int_of(&resolve_active(ty))? {
        Int::U64 => word(n as i64, true),
        Int::Wide => word(n as i64, false),
        Int::Narrow(kind) | Int::Half(kind) => word(apply_narrow_kind(n as i64, kind), false),
    })
}
