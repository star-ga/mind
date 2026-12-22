// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `Result` / `Option` methods of the stdlib table: `is_ok`, `is_err`,
//! `is_some`, `is_none`, `unwrap` and `unwrap_or`.
//!
//! Both engines read the variant tag of a value whose type is a prelude sum.
//! The tree evaluator reads the variant of a [`Value::Enum`]. The compiled build
//! desugars the call to a `match` on the same prelude variants
//! (`Result::Ok` / `Result::Err`, `Option::Some` / `Option::None`), so a
//! method call and the hand-written `match` are one program. `unwrap` on `Err`
//! or `None` stops the program on both engines: the build reaches the assert
//! trap, the evaluator fails the test.
//!
//! shortcut: the build desugars only when the receiver's declared type is known
//! (a call to a fn with a declared return type, a typed `let` or parameter, or
//! a constructor); any other receiver keeps the loud refusal of an unresolved
//! method. Upgrade path: read the receiver type from the type checker.
//! The MIND replacement: the self-hosted lowering desugars the same six names.

use super::{EvalError, Value};

thread_local! {
    /// The declared `Result` / `Option` return of each fn of the module being lowered. The
    /// body of an `if`, a loop or a match arm lowers into a scratch sub-module that copies no
    /// `fn_signatures` (`lower.rs::sub_ir_from`), so the desugar reads the type here there.
    /// Set once per module by [`record_sum_returns`], like `NARROW_LOCALS`.
    #[cfg(feature = "std-surface")]
    static SUM_RETURNS: std::cell::RefCell<std::collections::BTreeMap<String, crate::ast::TypeAnn>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

/// Record the fns of `ir`, the module being lowered, whose declared return is a prelude sum.
#[cfg(feature = "std-surface")]
pub(super) fn record_sum_returns(ir: &crate::ir::IRModule) {
    let sums = ir.fn_signatures.iter().filter_map(|(name, (_, ret))| {
        let ret = ret.as_ref().filter(|t| family_of_ty(t).is_some())?;
        Some((name.clone(), ret.clone()))
    });
    SUM_RETURNS.with(|s| *s.borrow_mut() = sums.collect());
}

/// The prelude sum a method belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Family {
    Result,
    Option,
}

/// The six method names of the stdlib table; `None` for every other name.
/// `unwrap` and `unwrap_or` belong to both families.
fn method_families(method: &str) -> Option<&'static [Family]> {
    match method {
        "is_ok" | "is_err" => Some(&[Family::Result]),
        "is_some" | "is_none" => Some(&[Family::Option]),
        "unwrap" | "unwrap_or" => Some(&[Family::Result, Family::Option]),
        _ => None,
    }
}

/// Is `method` one of the six table methods?
pub(crate) fn is_sum_method(method: &str) -> bool {
    method_families(method).is_some()
}

/// `(family, is the success variant)` of a prelude variant spelling, bare or
/// qualified; `None` for any other variant (a user enum is never one).
fn prelude_variant(variant: &str) -> Option<(Family, bool)> {
    match variant {
        "Ok" | "Result::Ok" => Some((Family::Result, true)),
        "Err" | "Result::Err" => Some((Family::Result, false)),
        "Some" | "Option::Some" => Some((Family::Option, true)),
        "None" | "Option::None" => Some((Family::Option, false)),
        _ => None,
    }
}

/// Evaluate `receiver.method(args)` for a table method (`is_sum_method`).
pub(crate) fn eval(receiver: &Value, method: &str, args: &[Value]) -> Result<Value, EvalError> {
    let refuse = || EvalError::UnsupportedMsg(format!("no method .{method}() for {receiver:?}"));
    let families = method_families(method).ok_or_else(refuse)?;
    let Value::Enum { variant, payload } = receiver else {
        return Err(refuse());
    };
    let (family, success) = prelude_variant(variant).ok_or_else(refuse)?;
    if !families.contains(&family) {
        return Err(refuse());
    }
    let arity = usize::from(method == "unwrap_or");
    if args.len() != arity {
        return Err(EvalError::UnsupportedMsg(format!(
            ".{method}() takes {arity} argument(s), got {}",
            args.len()
        )));
    }
    let inner = || -> Result<Value, EvalError> {
        match payload.as_slice() {
            [one] => Ok(one.clone()),
            [] => Ok(Value::Tuple(Vec::new())),
            _ => Err(refuse()),
        }
    };
    match method {
        "is_ok" | "is_some" => Ok(Value::Int(i64::from(success))),
        "is_err" | "is_none" => Ok(Value::Int(i64::from(!success))),
        "unwrap" if success => inner(),
        "unwrap" => Err(EvalError::UnsupportedMsg(format!(
            "called `unwrap()` on a `{variant}` value (the compiled build traps here)"
        ))),
        _ if success => inner(),
        _ => Ok(args[0].clone()),
    }
}

/// The family of a declared type: `Result<..>` or `Option<..>`.
#[cfg(feature = "std-surface")]
pub(crate) fn family_of_ty(ty: &crate::ast::TypeAnn) -> Option<Family> {
    match ty {
        crate::ast::TypeAnn::Generic { name, .. } if name == "Result" => Some(Family::Result),
        crate::ast::TypeAnn::Generic { name, .. } if name == "Option" => Some(Family::Option),
        _ => None,
    }
}

/// The family of a constructor receiver (`Ok(..)`, `None`, ...).
#[cfg(feature = "std-surface")]
pub(crate) fn family_of_ctor(receiver: &crate::ast::Node) -> Option<Family> {
    use crate::ast::{Literal, Node};
    match receiver {
        Node::Call { callee, .. } => prelude_variant(callee).map(|(f, _)| f),
        Node::Lit(Literal::Ident(name), _) => prelude_variant(name).map(|(f, _)| f),
        _ => None,
    }
}

/// The compiled form of `receiver.method(args)` for a receiver of `family`: a
/// `match` over the prelude variants that evaluates `receiver` once. `None`
/// when `method` is not a table method of `family` or the arity is wrong, so
/// the caller keeps its refusal. `trap` builds the assert trap call for a
/// message (`unwrap` on the failure variant).
#[cfg(feature = "std-surface")]
pub(crate) fn lower_desugar(
    receiver: &crate::ast::Node,
    method: &str,
    args: &[crate::ast::Node],
    span: crate::ast::Span,
    family: Family,
    trap: impl FnOnce(&str) -> crate::ast::Node,
) -> Option<crate::ast::Node> {
    use crate::ast::{Literal, MatchArm, Node, Pattern};
    if !method_families(method)?.contains(&family) {
        return None;
    }
    if args.len() != usize::from(method == "unwrap_or") {
        return None;
    }
    let (ok_path, fail_path, fail_has_payload) = match family {
        Family::Result => ("Result::Ok", "Result::Err", true),
        Family::Option => ("Option::Some", "Option::None", false),
    };
    let bind = format!("__sum_method_{}", span.start());
    let int = |v: i64| Node::Lit(Literal::Int(v), span);
    let (ok_body, ok_arg, fail_body) = match method {
        "is_ok" | "is_some" => (int(1), Pattern::Wildcard, int(0)),
        "is_err" | "is_none" => (int(0), Pattern::Wildcard, int(1)),
        "unwrap" => {
            let msg = format!("called `unwrap()` on a `{fail_path}` value");
            let fail = Node::Block {
                stmts: vec![trap(&msg), int(0)],
                span,
            };
            (
                Node::Lit(Literal::Ident(bind.clone()), span),
                Pattern::Ident(bind),
                fail,
            )
        }
        _ => (
            Node::Lit(Literal::Ident(bind.clone()), span),
            Pattern::Ident(bind),
            args[0].clone(),
        ),
    };
    let arm = |path: &str, args: Vec<Pattern>, body: Node| MatchArm {
        pattern: Pattern::EnumVariant {
            path: path.to_string(),
            args,
        },
        guard: None,
        body,
        span,
    };
    let fail_args = if fail_has_payload {
        vec![Pattern::Wildcard]
    } else {
        Vec::new()
    };
    Some(Node::Match {
        scrutinee: Box::new(receiver.clone()),
        arms: vec![
            arm(ok_path, vec![ok_arg], ok_body),
            arm(fail_path, fail_args, fail_body),
        ],
        span,
    })
}

/// `receiver.method(args)` as the `match` of a stdlib `Result` / `Option`
/// method when the receiver's declared type is a prelude sum (the lowering of
/// `lower.rs`): a call to a fn with a declared return type (`fn_signatures`, or
/// `SUM_RETURNS` in a sub-module body), a typed `let` or parameter
/// (`NARROW_LOCALS`), or a constructor. `None` otherwise.
#[cfg(feature = "std-surface")]
pub(super) fn sum_method_desugar(
    receiver: &crate::ast::Node,
    method: &str,
    args: &[crate::ast::Node],
    span: crate::ast::Span,
    ir: &crate::ir::IRModule,
) -> Option<crate::ast::Node> {
    use crate::ast::{Literal, Node};
    if !is_sum_method(method) {
        return None;
    }
    let declared = match receiver {
        Node::Call { callee, .. } => ir
            .fn_signatures
            .get(callee)
            .and_then(|(_, ret)| ret.clone())
            .or_else(|| SUM_RETURNS.with(|s| s.borrow().get(callee).cloned()))
            .or_else(|| crate::ir::with_global_enums(|g| g.fn_returns.get(callee).cloned())),
        Node::Lit(Literal::Ident(name), _) => {
            super::lower::NARROW_LOCALS.with(|n| n.borrow().get(name).cloned())
        }
        _ => None,
    };
    let family = declared
        .as_ref()
        .and_then(family_of_ty)
        .or_else(|| family_of_ctor(receiver))?;
    lower_desugar(receiver, method, args, span, family, |msg| {
        super::lower::assert_trap::trap_call(Some(msg), span)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(v: i64) -> Value {
        Value::Enum {
            variant: "Ok".into(),
            payload: vec![Value::Int(v)],
        }
    }

    fn none() -> Value {
        Value::Enum {
            variant: "Option::None".into(),
            payload: Vec::new(),
        }
    }

    fn int(v: Result<Value, EvalError>) -> i64 {
        match v {
            Ok(Value::Int(n)) => n,
            other => panic!("expected an Int, got {other:?}"),
        }
    }

    #[test]
    fn tags_read_the_variant() {
        assert_eq!(int(eval(&ok(3), "is_ok", &[])), 1);
        assert_eq!(int(eval(&ok(3), "is_err", &[])), 0);
        assert_eq!(int(eval(&none(), "is_none", &[])), 1);
        assert_eq!(int(eval(&none(), "is_some", &[])), 0);
    }

    #[test]
    fn unwrap_reads_the_payload_or_stops() {
        assert_eq!(int(eval(&ok(3), "unwrap", &[])), 3);
        assert!(eval(&none(), "unwrap", &[]).is_err());
        assert_eq!(int(eval(&none(), "unwrap_or", &[Value::Int(7)])), 7);
        assert_eq!(int(eval(&ok(3), "unwrap_or", &[Value::Int(7)])), 3);
    }

    #[test]
    fn a_wrong_family_or_a_user_enum_is_refused() {
        assert!(eval(&none(), "is_ok", &[]).is_err());
        assert!(eval(&ok(1), "is_some", &[]).is_err());
        let user = Value::Enum {
            variant: "Mode::Ok".into(),
            payload: Vec::new(),
        };
        assert!(eval(&user, "is_ok", &[]).is_err());
        assert!(eval(&Value::Int(1), "unwrap", &[]).is_err());
    }
}
