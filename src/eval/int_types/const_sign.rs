// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The sign of a constant without a written type comes from its number, however the program writes
//! it. One that computes with a `u64` and has a number above `i64::MAX` is a `u64`, so that a
//! comparison, a division or a print of it reads that number, and one below 0 is signed. Every other
//! one takes the type of its place: an `i64` beside it keeps its sign.

use std::collections::{BTreeMap, BTreeSet};

use super::decls::Numbers;
use super::ty::{Int, Ty, arith, int_of};
use crate::ast::{BinOp, BitOp, Literal, Node, Span, TypeAnn};
use crate::eval::declared_width::apply_narrow_kind;
use crate::eval::module_bindings::symbol_owner;
use crate::eval::type_aliases::resolve_active;

/// The declared type of a constant and its value.
type Entry<'a> = (&'a Option<TypeAnn>, &'a Node);

/// The constants of a module by name.
pub(super) type All<'a> = BTreeMap<String, Entry<'a>>;

/// A number and its type: `Ty::Lit` for one of literals alone.
type Number = (i128, Ty);

/// The type that the number of the constant `name`, with the value `value` and no written type,
/// gives it: a number below 0 is signed, one above `i64::MAX` that computes with a `u64` is a `u64`.
/// `other` gives the key of a name that a constant reads, `imported` the type of a constant of
/// another module.
pub(super) fn type_of(
    value: &Node,
    name: &str,
    all: &All,
    other: &dyn Fn(&str, &str) -> String,
    imported: &dyn Fn(&str) -> Option<TypeAnn>,
) -> Option<TypeAnn> {
    let scope = Scope {
        all,
        other,
        imported,
        lowered: false,
    };
    // A chain is at most as long as the list: a circle ends here.
    let (n, ty) = scope.number(value, name, all.len() + 1)?;
    let above = u64::try_from(n).is_ok() && i64::try_from(n).is_err();
    match ty.int() {
        Some(Int::U64) => above.then(|| ty.ann()),
        _ => (n < 0).then(|| ty.or_i64().ann()),
    }
}

static NO_TYPE: Option<TypeAnn> = None;

/// The variants of the enums with numbers of their own: `E::A as i64` in a constant is the number.
pub(crate) struct Variants(Vec<(String, Node)>);

impl Variants {
    pub(crate) fn of(numbers: &Numbers) -> Self {
        let number = |n: i64| Node::Lit(Literal::Int(n.abs()), Span::new(0, 0));
        let signed = |n: i64| match n < 0 {
            true => Node::Neg {
                operand: Box::new(number(n)),
                span: Span::new(0, 0),
            },
            false => number(n),
        };
        let all = numbers.iter();
        Variants(all.map(|(key, (_, n))| (key.clone(), signed(*n))).collect())
    }

    /// Each one as a constant without a type.
    pub(crate) fn constants(&self) -> impl Iterator<Item = (&String, &Option<TypeAnn>, &Node)> {
        self.0.iter().map(|(name, value)| (name, &NO_TYPE, value))
    }
}

/// Is `name` one of [`Variants`]?
pub(super) fn is_variant(name: &str) -> bool {
    name.contains("::")
}

/// The constants of `all`, those of one module, with a number below 0.
pub(super) fn below_zero(
    all: &All,
    imported: &dyn Fn(&str) -> Option<TypeAnn>,
) -> BTreeSet<String> {
    let scope = Scope {
        all,
        other: &|_, name| name.to_string(),
        imported,
        lowered: false,
    };
    let low = |name: &&String| !is_variant(name) && is_low(scope.named(name, "", all.len() + 1));
    all.keys().filter(low).cloned().collect()
}

/// Is the number of the constant `name` of another module, which the lowering inlines, below 0?
pub(super) fn imported_below_zero(name: &str) -> bool {
    // A circle of constants is refused elsewhere: it ends here.
    is_low(LOWERED.named(name, "", 64))
}

/// Is the constant `name` written as a number below 0: `-1`, `(-1)`, or the name of such a constant? With
/// `named` the `-` may stand before a name too. `value_of` gives the value of a constant.
pub(super) fn written_below_zero(
    name: &str,
    named: bool,
    value_of: &dyn Fn(&str) -> Option<Node>,
) -> bool {
    let (mut next, mut below) = (value_of(name), false);
    // A circle of constants is refused elsewhere: it ends here.
    for _ in 0..64 {
        next = match next {
            Some(Node::Paren(inner, _)) => Some(*inner),
            Some(Node::Neg { operand, .. }) => {
                let number = matches!(*operand, Node::Lit(Literal::Int(_), _) | Node::Paren(..));
                if !number && !named {
                    return false;
                }
                below = !below;
                Some(*operand)
            }
            Some(Node::Lit(Literal::Ident(name), _)) => value_of(&name),
            // A negative word is a literal above `i64::MAX`.
            Some(Node::Lit(Literal::Int(n), _)) => return below && n > 0,
            _ => return false,
        };
    }
    false
}

fn is_low(number: Option<Number>) -> bool {
    number.is_some_and(|(n, ty)| n < 0 && ty.int() != Some(Int::U64))
}

/// Is `value`, of a constant without a type, a number that computes with a `u64` and that an `i64`
/// holds? The build writes the value at the place of the name: there it is the number, not a `u64`,
/// so that `-12 / P` is signed. The names are those of the module that is lowered.
pub(in crate::eval) fn is_small_of_u64(value: &Node) -> bool {
    // A circle of constants is refused elsewhere: it ends here.
    let found = LOWERED.number(value, "", 64);
    found.is_some_and(|(n, ty)| ty.int() == Some(Int::U64) && i64::try_from(n).is_ok())
}

static NONE: All<'static> = All::new();
/// The names of the module that is lowered and of its project.
const LOWERED: Scope<'static> = Scope {
    all: &NONE,
    other: &|_, name| name.to_string(),
    imported: &|_| None,
    lowered: true,
};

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
            Node::Lit(Literal::Int(n), _) if *n < 0 => Some((i128::from(*n as u64), Ty::Lit)),
            Node::Lit(Literal::Int(n), _) => Some((i128::from(*n), Ty::Lit)),
            Node::Neg { operand, .. } => of(operand).map(|(n, ty)| held(-n, ty)),
            Node::BitNot { operand, .. } => of(operand).map(|(n, ty)| word(!(n as i64), ty)),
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
                Some(held(n?, arith(left, right)))
            }
            Node::Bitwise {
                op, left, right, ..
            } => {
                let ((l, left), (r, right)) = (of(left)?, of(right)?);
                // The count is taken modulo the width of the value that is shifted.
                let bits = left.int().map_or(64, Int::bits);
                let count = (r as i64 as u64 % u64::from(bits)) as u32;
                let unsigned = left.int() == Some(Int::U64);
                match op {
                    BitOp::And => Some(word(l as i64 & r as i64, arith(left, right))),
                    BitOp::Or => Some(word(l as i64 | r as i64, arith(left, right))),
                    BitOp::Xor => Some(word(l as i64 ^ r as i64, arith(left, right))),
                    // A shift has the type of the value that is shifted.
                    BitOp::Shl => Some(word((l as i64) << count, left)),
                    BitOp::Shr if unsigned => Some(word((l as u64 >> count) as i64, left)),
                    BitOp::Shr => Some(word(l as i64 >> count, left)),
                }
            }
            Node::Lit(Literal::Ident(name), _) if depth > 0 => self.named(name, reader, depth - 1),
            Node::FieldAccess {
                receiver, field, ..
            } if depth > 0 => self.field(receiver, field, reader, depth - 1),
            _ => None,
        }
    }

    /// The number of the field `field` of the constant record `record`.
    fn field(&self, record: &Node, field: &str, reader: &str, depth: usize) -> Option<Number> {
        let Node::Lit(Literal::Ident(name), _) = record else {
            return None;
        };
        let key = (self.other)(reader, name);
        let (key, (_, value)) = self.all.get_key_value(&key).or_else(|| self.far(name))?;
        let Node::StructLit { fields, .. } = value else {
            return None;
        };
        let written = fields.iter().find(|one| one.name == field)?;
        let (n, ty) = self.number(&written.value, key, depth)?;
        // Only a `u64` field holds a number above `i64::MAX`.
        let above = ty == Ty::Lit && i64::try_from(n).is_err() && n > 0;
        let of_u64 = above.then(|| Ty::Is(TypeAnn::Named("u64".to_string())));
        Some((n, of_u64.unwrap_or(ty)))
    }

    /// The number of the constant that `reader` calls `name`.
    fn named(&self, name: &str, reader: &str, depth: usize) -> Option<Number> {
        if self.lowered {
            let value = crate::ir::module_const_value(name)?;
            let found = self.number(&value, name, depth)?;
            let ty = crate::ir::module_const_type(name);
            return match ty {
                Some(ty) => cast(found.0, &ty),
                None => Some(untyped(found)),
            };
        }
        let key = (self.other)(reader, name);
        let (key, &(ty, value)) = match self.all.get_key_value(&key) {
            Some(found) => found,
            None => match self.far(name) {
                Some(found) => found,
                None => return variant_of(reader, name).or_else(|| self.elsewhere(name)),
            },
        };
        let found = self.number(value, key, depth)?;
        match ty {
            Some(ty) => cast(found.0, ty),
            None => Some(untyped(found)),
        }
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

/// The number of the variant `path`, which the constant `reader` of another module of this run names.
#[cfg(feature = "cross-module-imports")]
fn variant_of(reader: &str, path: &str) -> Option<Number> {
    let (name, variant) = path.rsplit_once("::")?;
    let module = symbol_owner(reader)?;
    let all = crate::ir::with_global_enums(|g| g.qualified.numbers_of(name, module))?;
    let is = |key: &str| key.rsplit("::").next() == Some(variant);
    let (_, (_, number)) = all.iter().find(|(key, _)| is(key))?;
    Some((i128::from(*number), Ty::Lit))
}

#[cfg(not(feature = "cross-module-imports"))]
fn variant_of(_reader: &str, _path: &str) -> Option<Number> {
    None
}

/// The number of a constant without a written type, where another one reads it: one that computes
/// with a `u64` and that an `i64` holds is an `i64` there, as the build has it.
fn untyped((n, ty): Number) -> Number {
    match ty.int() {
        Some(Int::U64) if i64::try_from(n).is_ok() => (n, Ty::Is(TypeAnn::ScalarI64)),
        _ => (n, ty),
    }
}

/// `n` as the type of a calculation holds it.
fn held(n: i128, ty: Ty) -> Number {
    let n = match ty.int() {
        Some(Int::U64) => i128::from(n as u64),
        Some(Int::Wide) => i128::from(n as i64),
        Some(Int::Narrow(kind) | Int::Half(kind)) => i128::from(apply_narrow_kind(n as i64, kind)),
        _ => n,
    };
    (n, ty)
}

/// The 64 bits of a bit operation. Those of literals alone have no sign: the place gives it.
fn word(n: i64, ty: Ty) -> Number {
    match ty.int() {
        Some(Int::U64) | None => (i128::from(n as u64), ty),
        _ => held(i128::from(n), ty),
    }
}

/// `n as ty`.
fn cast(n: i128, ty: &TypeAnn) -> Option<Number> {
    let ty = resolve_active(ty);
    int_of(&ty)?;
    let ty = Ty::Is(ty);
    Some(match ty.int() {
        Some(Int::U64) => (i128::from(n as u64), ty),
        _ => held(n, ty),
    })
}
