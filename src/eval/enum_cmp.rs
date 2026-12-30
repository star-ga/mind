// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Equality of two enum values, and of two values of a struct without fields, in the tree
//! evaluator.
//!
//! A compiled program compares an enum with no payload variant by its tag, and
//! a boxed enum (one with any payload variant) by its heap record, not by its
//! value: two `Shape::Empty` values compare unequal there. Only an enum known
//! to be unit-only therefore has an equality the evaluator and the compiled
//! program agree on. Any other enum, and any operator other than `==` / `!=`,
//! stays unsupported, the same as the catch-all arm.

use std::cell::RefCell;
use std::collections::BTreeMap;

use super::{EvalError, Value};
use crate::ast::{BinOp, Node, TypeAnn};

mod shape;
pub(super) use shape::{field_names, is_number_of};

thread_local! {
    /// Enum name -> whether any variant carries a payload, for the module
    /// under test.
    static ENUM_DEFS: RefCell<BTreeMap<String, bool>> = const { RefCell::new(BTreeMap::new()) };
}

/// `E::V` of an enum without a payload variant -> its number; `None` when two declarations of the
/// name in the program disagree.
type Numbers = BTreeMap<String, Option<i64>>;

/// `E::V` -> the names of its fields as declared, empty without names; `None` when two
/// declarations of the name in the program disagree.
type Fields = BTreeMap<String, Option<Vec<String>>>;

thread_local! {
    static ENUM_NUMBERS: RefCell<Numbers> = const { RefCell::new(BTreeMap::new()) };
    static ENUM_FIELDS: RefCell<Fields> = const { RefCell::new(BTreeMap::new()) };
}

/// Restores the previous module's enum declarations on drop.
pub(crate) struct EnumDefsGuard(BTreeMap<String, bool>, Numbers, Fields);

impl Drop for EnumDefsGuard {
    fn drop(&mut self) {
        ENUM_DEFS.with(|defs| *defs.borrow_mut() = std::mem::take(&mut self.0));
        ENUM_NUMBERS.with(|numbers| *numbers.borrow_mut() = std::mem::take(&mut self.1));
        ENUM_FIELDS.with(|fields| *fields.borrow_mut() = std::mem::take(&mut self.2));
    }
}

/// Record the enum declarations in `items` for one evaluation; the `mindc test`
/// runner installs the module under test.
pub(crate) fn install_enum_defs(items: &[Node]) -> EnumDefsGuard {
    let mut defs = BTreeMap::new();
    let mut numbers = Numbers::new();
    let mut fields = Fields::new();
    let mut pending: Vec<&Node> = items.iter().collect();
    while let Some(item) = pending.pop() {
        match item {
            Node::EnumDef { name, variants, .. } => {
                let boxed = variants.iter().any(|variant| !variant.payload.is_empty());
                defs.insert(name.clone(), boxed);
                for variant in variants {
                    let number = (!boxed).then_some(variant.number);
                    let key = format!("{name}::{}", variant.name);
                    let names = Some(variant.field_names.clone());
                    let same = fields.entry(key.clone()).or_insert_with(|| names.clone());
                    if *same != names {
                        *same = None;
                    }
                    let known = numbers.entry(key).or_insert(number);
                    if *known != number {
                        *known = None;
                    }
                }
            }
            Node::Block { stmts, .. } => pending.extend(stmts),
            _ => {}
        }
    }
    for (variant, known) in &mut numbers {
        if known.is_some_and(|number| !agreed(variant, number)) {
            *known = None;
        }
    }
    EnumDefsGuard(
        ENUM_DEFS.with(|cell| cell.replace(defs)),
        ENUM_NUMBERS.with(|cell| cell.replace(numbers)),
        ENUM_FIELDS.with(|cell| cell.replace(fields)),
    )
}

/// Does each enum of the project that has a variant spelled `variant` give it `number`? A value
/// carries that spelling and not the module of its enum.
fn agreed(variant: &str, number: i64) -> bool {
    #[cfg(feature = "cross-module-imports")]
    return crate::ir::with_global_enums(|global| {
        let all = &global.qualified;
        all.variant_tags.iter().all(|(key, tag)| {
            let other = key.strip_suffix(variant);
            let same = other.is_some_and(|owner| owner.is_empty() || owner.ends_with("::"));
            let theirs = all.numbers.get(key).map_or(*tag, |(_, number)| *number);
            !same || theirs == number
        })
    });
    #[cfg(not(feature = "cross-module-imports"))]
    {
        let _ = (variant, number);
        true
    }
}

/// Does each enum of the project with the variant that `path` ends in, `E::V`, give it `number`?
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn one_number(path: &str, number: i64) -> bool {
    let start = path.rmatch_indices("::").nth(1);
    agreed(&path[start.map_or(0, |(at, _)| at + 2)..], number)
}

/// Is `name` written with `::`? Each call asks, and the search for one character says no first.
pub(super) fn is_path(name: &str) -> bool {
    name.contains(':') && name.contains("::")
}

/// Whether the call `path(..)` builds a declared variant. A function that has the bare name of
/// the variant is another callee.
pub(super) fn is_declared_variant(path: &str) -> bool {
    if !is_path(path) {
        return false;
    }
    let Some((owner, variant)) = path.rsplit_once("::") else {
        return false;
    };
    let name = owner.rsplit("::").next().unwrap_or(owner);
    ENUM_NUMBERS.with(|numbers| {
        let numbers = numbers.borrow();
        numbers.contains_key(&format!("{name}::{variant}"))
    })
}

/// `value as ty`: a variant of an enum without payload is its number where `ty` is an integer and
/// every declaration of the enum agrees on it. Each other value stays as it is.
pub(super) fn as_number(value: Value, ty: &TypeAnn) -> Value {
    let integer = matches!(
        ty,
        TypeAnn::ScalarI32 | TypeAnn::ScalarI64 | TypeAnn::ScalarU32
    ) || matches!(ty, TypeAnn::Named(name) if name.starts_with(['i', 'u']));
    let number = match &value {
        Value::Enum { variant, payload } if integer && payload.is_empty() => {
            ENUM_NUMBERS.with(|numbers| numbers.borrow().get(variant).copied().flatten())
        }
        _ => None,
    };
    match number {
        Some(number) => Value::Int(super::declared_width::apply_scalar_cast(number, ty)),
        None => value,
    }
}

/// Does `value` hold as a condition? A variant of an enum without payload counts by its number, as
/// in a build; an enum value without such a number has no truth value here.
pub(super) fn holds(value: Value) -> Result<bool, EvalError> {
    match as_number(value, &TypeAnn::ScalarI64) {
        Value::Enum { variant, .. } => Err(EvalError::UnsupportedMsg(format!(
            "`{variant}` is no truth value: write a comparison or a `match`"
        ))),
        value => Ok(!matches!(value, Value::Int(0))),
    }
}

/// `value` in a place of the type `ty`: a build makes 0 or 1 of a variant in a `bool` place.
pub(super) fn in_place(ty: &TypeAnn, value: Value) -> Result<Value, EvalError> {
    let truth = matches!(ty, TypeAnn::ScalarBool) && matches!(value, Value::Enum { .. });
    if truth {
        return holds(value).map(|holds| Value::Int(i64::from(holds)));
    }
    Ok(value)
}

/// The two numbers of a comparison of an integer with a variant, which a build compares.
fn with_number(left: &Value, right: &Value) -> Option<(i64, i64)> {
    let of = |value: &Value| match value {
        Value::Int(number) => Some(*number),
        Value::Enum { variant, payload } if payload.is_empty() => shape::number_of(variant),
        _ => None,
    };
    let one = matches!(left, Value::Int(_)) != matches!(right, Value::Int(_));
    one.then(|| of(left).zip(of(right))).flatten()
}

pub(super) fn cmp(op: BinOp, left: Value, right: Value) -> Result<Value, EvalError> {
    if let Some((a, b)) = with_number(&left, &right) {
        let holds = match op {
            BinOp::Eq => a == b,
            BinOp::Ne => a != b,
            BinOp::Lt => a < b,
            BinOp::Le => a <= b,
            BinOp::Gt => a > b,
            BinOp::Ge => a >= b,
            _ => return Err(EvalError::Unsupported),
        };
        return Ok(Value::Int(i64::from(holds)));
    }
    if let (Value::Struct { name: a, fields: l }, Value::Struct { name: b, fields: r }) =
        (&left, &right)
    {
        // Each `E { }` of a struct without fields is the address 0 in a compiled program.
        let equal = a == b && l.fields().is_empty() && r.fields().is_empty();
        if equal && matches!(op, BinOp::Eq | BinOp::Ne) {
            return Ok(Value::Int(i64::from(matches!(op, BinOp::Eq))));
        }
    }
    let (
        Value::Enum {
            variant: left_variant,
            payload: left_payload,
        },
        Value::Enum {
            variant: right_variant,
            payload: right_payload,
        },
    ) = (left, right)
    else {
        return Err(EvalError::Unsupported);
    };
    if !matches!(op, BinOp::Eq | BinOp::Ne) {
        return Err(EvalError::Unsupported);
    }
    let (left_variant, right_variant) = (keyed(left_variant), keyed(right_variant));
    for variant in [&left_variant, &right_variant] {
        match unit_only(variant) {
            Some(true) => {}
            Some(false) => {
                return Err(EvalError::UnsupportedMsg(format!(
                    "`{variant}` belongs to an enum with a payload variant; a compiled \
                     program compares those values by heap record, not by value, so \
                     the evaluator does not compare them"
                )));
            }
            None => return Err(EvalError::Unsupported),
        }
    }
    let equal = left_variant == right_variant && left_payload == right_payload;
    Ok(Value::Int(i64::from(equal == matches!(op, BinOp::Eq))))
}

/// The key of the project for a value that its own module spelled `E::V`: another file spells it
/// with the module where the name needs one. The spelling itself when no single enum has it.
#[cfg(feature = "cross-module-imports")]
fn keyed(variant: String) -> String {
    let found = crate::ir::with_global_enums(|global| {
        let tags = &global.qualified.variant_tags;
        if tags.contains_key(&variant) {
            return None;
        }
        let of_a_module = |key: &&String| {
            let owner = key.strip_suffix(variant.as_str());
            owner.is_some_and(|owner| owner.ends_with("::"))
        };
        let mut all = tags.keys().filter(of_a_module);
        all.next().filter(|_| all.next().is_none()).cloned()
    });
    found.unwrap_or(variant)
}

#[cfg(not(feature = "cross-module-imports"))]
fn keyed(variant: String) -> String {
    variant
}

/// `Some(true)` when `variant` names a variant of an enum with no payload
/// variant, `Some(false)` when its enum is boxed, `None` when no declaration
/// of its enum is known. The project registry answers first; the module under
/// evaluation answers for its own declarations.
fn unit_only(variant: &str) -> Option<bool> {
    let (enum_key, _) = variant.rsplit_once("::")?;
    crate::ir::with_global_enums(|global| registry_unit_only(global, variant, enum_key)).or_else(
        || {
            let name = enum_key.rsplit("::").next().unwrap_or(enum_key);
            ENUM_DEFS.with(|defs| defs.borrow().get(name).map(|boxed| !boxed))
        },
    )
}

fn registry_unit_only(
    global: &crate::ir::GlobalEnums,
    variant: &str,
    enum_key: &str,
) -> Option<bool> {
    #[cfg(feature = "cross-module-imports")]
    if global.qualified.variant_tags.contains_key(variant) {
        return Some(!global.qualified.boxed.contains(enum_key));
    }
    #[cfg(feature = "std-surface")]
    if global.variant_tags.contains_key(variant) {
        return Some(!global.boxed.contains(enum_key));
    }
    let _ = (global, variant, enum_key);
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(variant: &str, payload: Vec<Value>) -> Value {
        Value::Enum {
            variant: variant.to_string(),
            payload,
        }
    }

    fn with_defs<R>(src: &str, f: impl FnOnce() -> R) -> R {
        let module = crate::parser::parse(src).expect("parse enum declarations");
        let _defs = install_enum_defs(&module.items);
        f()
    }

    const DECLS: &str =
        "enum Color {\n    Red,\n    Blue,\n}\nenum Shape {\n    Circle(i64),\n    Empty,\n}\n";

    #[test]
    fn unit_only_enum_compares_by_variant() {
        with_defs(DECLS, || {
            let red = || value("Color::Red", Vec::new());
            let blue = || value("Color::Blue", Vec::new());
            assert!(matches!(cmp(BinOp::Eq, red(), red()), Ok(Value::Int(1))));
            assert!(matches!(cmp(BinOp::Eq, red(), blue()), Ok(Value::Int(0))));
            assert!(matches!(cmp(BinOp::Ne, red(), blue()), Ok(Value::Int(1))));
            assert!(matches!(cmp(BinOp::Ne, red(), red()), Ok(Value::Int(0))));
        });
    }

    #[test]
    fn ordering_operators_stay_unsupported() {
        with_defs(DECLS, || {
            for op in [BinOp::Lt, BinOp::Le, BinOp::Gt, BinOp::Ge] {
                let got = cmp(
                    op,
                    value("Color::Red", Vec::new()),
                    value("Color::Blue", Vec::new()),
                );
                assert!(matches!(got, Err(EvalError::Unsupported)));
            }
        });
    }

    #[test]
    fn a_boxed_enum_is_not_compared() {
        with_defs(DECLS, || {
            let unit = cmp(
                BinOp::Eq,
                value("Shape::Empty", Vec::new()),
                value("Shape::Empty", Vec::new()),
            );
            assert!(
                matches!(&unit, Err(EvalError::UnsupportedMsg(m)) if m.contains("heap record")),
                "a unit variant of a boxed enum: {unit:?}"
            );
            let payload = cmp(
                BinOp::Ne,
                value("Shape::Circle", vec![Value::Int(1)]),
                value("Shape::Circle", vec![Value::Int(2)]),
            );
            assert!(matches!(payload, Err(EvalError::UnsupportedMsg(_))));
        });
    }

    #[test]
    fn an_undeclared_enum_is_not_compared() {
        let got = cmp(
            BinOp::Eq,
            value("Color::Red", Vec::new()),
            value("Color::Red", Vec::new()),
        );
        assert!(matches!(got, Err(EvalError::Unsupported)));
    }

    #[cfg(feature = "std-surface")]
    #[test]
    fn the_project_registry_decides_boxing() {
        let mut enums = crate::ir::GlobalEnums::default();
        enums.variant_tags.insert("Mode::On".to_string(), 0);
        enums.variant_tags.insert("Tree::Leaf".to_string(), 0);
        enums.boxed.insert("Tree".to_string());
        crate::ir::set_global_enums(enums);
        let on = || value("Mode::On", Vec::new());
        let leaf = || value("Tree::Leaf", Vec::new());
        let unit = cmp(BinOp::Eq, on(), on());
        let boxed = cmp(BinOp::Eq, leaf(), leaf());
        crate::ir::set_global_enums(crate::ir::GlobalEnums::default());
        assert!(matches!(unit, Ok(Value::Int(1))));
        assert!(matches!(boxed, Err(EvalError::UnsupportedMsg(_))));
    }
}
