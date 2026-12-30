// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The arguments of a C function: the place rule of `stored` for its named parameters.
//!
//! A C call passes the low bits of each argument, so a value wider than its parameter was cut
//! with no message. A variadic function has no type for its other arguments, and a
//! `bind(.address)` prototype takes the code address before the named ones.
//!
//! A value that the source fixes and that the parameter has no room for is refused. A value that
//! is computed while the program runs passes its low bits, as before: a warning names the cast.

use std::collections::{BTreeMap, BTreeSet};

use super::super::aliases::{const_record, foreign_params};
use super::Stores;
use super::types::{Ty, above_i64, integer};
use crate::ast::{BinOp, BitOp, ExternBinding, Literal, Node, Span, TypeAnn};
use crate::doc::render_type;
use crate::type_checker::{TYPE_ERR_CODE, nerve_walk};

mod constants;

/// The words for the place; a fault there names the cast.
pub(super) const C_ARGUMENT: &str = "a C argument";

/// Nesting bound for constants defined through other constants.
const DEPTH_LIMIT: usize = 32;

/// The type that each argument of a call meets, by position; `None` for the code address.
pub(in super::super) type Params = Vec<Option<TypeAnn>>;

/// The named parameters of each C function, by name.
pub(in super::super) struct Externs {
    local: BTreeMap<String, Params>,
    imported: BTreeMap<String, Params>,
}

impl Externs {
    pub(in super::super) fn new(items: &[Node]) -> Self {
        let mut local = BTreeMap::new();
        declared(items, &mut local);
        Externs {
            local,
            imported: imported(),
        }
    }

    /// A declaration of the file hides an imported one, also an imported function of the
    /// program (`known`); an imported C function does not.
    pub(in super::super) fn params(&self, callee: &str, known: bool) -> Option<&Params> {
        let imported = || self.imported.get(callee).filter(|_| !known);
        self.local.get(callee).or_else(imported)
    }
}

fn positions<'a>(binding: &ExternBinding, types: impl Iterator<Item = &'a TypeAnn>) -> Params {
    let address = (*binding == ExternBinding::Address).then_some(None);
    let named = types.map(|ty| Some(ty.clone()));
    address.into_iter().chain(named).collect()
}

fn declared(items: &[Node], out: &mut BTreeMap<String, Params>) {
    for item in items {
        match item {
            Node::ExternBlock { fns, binding, .. } => {
                for function in fns {
                    let types = function.params.iter().map(|p| &p.ty);
                    out.insert(function.name.clone(), positions(binding, types));
                }
            }
            Node::Block { stmts, .. } => declared(stmts, out),
            _ => {}
        }
    }
}

#[cfg(feature = "cross-module-imports")]
fn imported() -> BTreeMap<String, Params> {
    let owner = crate::qualified_enums::current_module_path();
    crate::project::active_module_table::visible_externs(owner.as_deref())
        .into_iter()
        .map(|ext| {
            let params = positions(&ext.binding, ext.param_types.iter());
            (ext.name, params)
        })
        .collect()
}

#[cfg(not(feature = "cross-module-imports"))]
fn imported() -> BTreeMap<String, Params> {
    BTreeMap::new()
}

/// A value that the source fixes. Arithmetic on a narrow operand wraps at its width, so only
/// `wide` (64-bit) operands are computed here.
#[derive(Clone, Copy)]
pub(super) struct Constant {
    value: i128,
    wide: bool,
}

impl Constant {
    pub(super) fn number(self) -> i128 {
        self.value
    }

    /// Is this value a mark in a place of a list: 0 for "no list", -1 for a cleared one?
    pub(super) fn marks_no_list(self) -> bool {
        matches!(self.value, 0 | -1)
    }
}

/// The names that some statement assigns: none of them is fixed.
pub(in super::super) fn assigned(body: &[Node]) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for stmt in body {
        nerve_walk::walk(stmt, &mut |node| {
            if let Node::Assign { name, .. } = node {
                names.insert(name.clone());
            }
        });
    }
    names
}

/// `found` in a place of the type `ty`. A narrow place keeps a value that fits it, and arithmetic
/// on it wraps, so it is no operand here.
fn placed(found: Constant, ty: &TypeAnn) -> Option<Constant> {
    if *ty == TypeAnn::ScalarI64 {
        // An `i64` place holds the 64 bits of a literal above its largest number.
        let value = i128::from(found.value as i64);
        return Some(Constant { value, ..found });
    }
    let int = integer(ty)?;
    let top = 1i128 << (int.bits - u32::from(int.signed));
    let low = if int.signed { -top } else { 0 };
    let kept = Constant {
        wide: false,
        ..found
    };
    (low..top).contains(&found.value).then_some(kept)
}

fn wide(value: i128) -> Option<Constant> {
    let value = i64::try_from(value).ok()?.into();
    Some(Constant { value, wide: true })
}

impl Stores<'_> {
    /// Is `node` a calculation with a module constant and numbers only? Its rule names the number
    /// that a small type cuts.
    pub(super) fn of_constants(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.of_constants(inner),
            Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                let number = |node: &Node| matches!(node, Node::Lit(Literal::Int(_), _));
                let (a, b) = (self.of_constants(left), self.of_constants(right));
                a && (b || number(right)) || b && number(left)
            }
            Node::Lit(Literal::Ident(name), span) => {
                constants::of_module(name, *span).is_some()
                    || self.bound(name).is_none() && const_record(name, 0).is_some()
            }
            _ => false,
        }
    }

    /// The arguments of a call of the C function `callee`; `None` when the call reaches none.
    pub(super) fn foreign(&mut self, callee: &str, known: bool, args: &[Node]) -> Option<Ty> {
        let params = foreign_params(callee, known)?;
        for (at, arg) in args.iter().enumerate() {
            let param = params.get(at).cloned().flatten();
            if let Some(param) = &param {
                self.written(param, arg);
            }
            self.store(arg, param.map(Ty::Is), C_ARGUMENT);
        }
        Some(Ty::Unknown)
    }

    /// A number written with literals takes the type of its place, so its type does not tell
    /// whether it fits, and a constant of a wider type may fit: compare the value that the source
    /// fixes. `-1` for an unsigned parameter is a C idiom.
    fn written(&mut self, param: &TypeAnn, arg: &Node) {
        let Some(bits) = integer(param).map(|int| int.bits).filter(|bits| *bits < 64) else {
            return;
        };
        // A literal is judged as in every place.
        let mut written = arg;
        while let Node::Paren(inner, _) | Node::Neg { operand: inner, .. } = written {
            written = inner;
        }
        if matches!(written, Node::Lit(Literal::Int(_), _)) {
            return;
        }
        let Some(Constant { value, .. }) = self.constant(arg, 0) else {
            return;
        };
        if (-(1i128 << (bits - 1))..1i128 << bits).contains(&value) {
            return;
        }
        let ty = render_type(param);
        let message = format!(
            "{C_ARGUMENT} of type `{ty}` cannot hold this value {value}: write the cast `as {ty}` \
             to keep its low {bits} bits"
        );
        self.report(message, arg.span(), TYPE_ERR_CODE);
    }

    /// The value of the `let` of `name`, when the source fixes it.
    pub(super) fn fixed(
        &self,
        name: &str,
        ann: Option<&TypeAnn>,
        value: &Node,
        mutable: bool,
    ) -> Option<Constant> {
        if mutable || self.assigned.contains(name) {
            return None;
        }
        let found = self.constant(value, 0)?;
        match ann {
            Some(ty) => placed(found, ty),
            None => Some(found),
        }
    }

    /// The value of the constant `name` of a module, as it is written.
    pub(super) fn module_value(&self, name: &str, span: Span) -> Option<Node> {
        let found = constants::of_module(name, span).unwrap_or_else(|| const_record(name, 0));
        found.map(|(_, value)| value)
    }

    /// Whether `node` is the name of a constant of a module with a written type.
    pub(super) fn names_typed_constant(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.names_typed_constant(inner),
            Node::Lit(Literal::Ident(name), span) => {
                let found =
                    constants::of_module(name, *span).unwrap_or_else(|| const_record(name, 0));
                found.is_some_and(|(declared, _)| !declared.is_empty())
            }
            _ => false,
        }
    }

    pub(super) fn constant(&self, node: &Node, depth: usize) -> Option<Constant> {
        if depth > DEPTH_LIMIT {
            return None;
        }
        match node {
            Node::Paren(inner, _) => self.constant(inner, depth + 1),
            Node::Lit(Literal::Int(n), _) if above_i64(node) => Some(Constant {
                value: (*n as u64).into(),
                wide: false,
            }),
            Node::Lit(Literal::Int(n), _) => wide((*n).into()),
            Node::Lit(Literal::Ident(name), span) => {
                let (declared, value) = match constants::of_module(name, *span) {
                    // `lib.K` is the constant of `lib`, whatever a name in scope or here holds.
                    Some(found) => found?,
                    None => match self.bound(name) {
                        Some(bound) => return bound.constant,
                        None => const_record(name, depth)?,
                    },
                };
                let found = self.constant(&value, depth + 1)?;
                declared.iter().try_fold(found, placed)
            }
            Node::As {
                expr,
                ty: TypeAnn::ScalarI64,
                ..
            } => wide(self.constant(expr, depth + 1)?.value),
            Node::Neg { operand, .. } => {
                let found = self.constant(operand, depth + 1)?;
                found.wide.then(|| wide(-found.value)).flatten()
            }
            Node::Binary {
                op, left, right, ..
            } => {
                let (a, b) = self.operands(left, right, depth)?;
                wide(match op {
                    BinOp::Add => a.checked_add(b)?,
                    BinOp::Sub => a.checked_sub(b)?,
                    BinOp::Mul => a.checked_mul(b)?,
                    BinOp::Div => a.checked_div(b)?,
                    BinOp::Mod => a.checked_rem(b)?,
                    _ => return None,
                })
            }
            Node::Bitwise {
                op, left, right, ..
            } => {
                let (a, b) = self.operands(left, right, depth)?;
                let count = u32::try_from(b).ok().filter(|count| *count < 64);
                wide(match op {
                    BitOp::And => a & b,
                    BitOp::Or => a | b,
                    BitOp::Xor => a ^ b,
                    BitOp::Shl => a.checked_shl(count?)?,
                    BitOp::Shr => a >> count?,
                })
            }
            _ => None,
        }
    }

    fn operands(&self, left: &Node, right: &Node, depth: usize) -> Option<(i128, i128)> {
        let (a, b) = (
            self.constant(left, depth + 1)?,
            self.constant(right, depth + 1)?,
        );
        (a.wide && b.wide).then_some((a.value, b.value))
    }
}
