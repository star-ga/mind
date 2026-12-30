// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2005: a method of a list, a map or a set gets as many arguments as it takes. `v.pop(0)` runs as
//! `v.pop()` and gives the last element, not the first one: a warning until release 0.11.

use super::borders::refused;
use super::facts::{Decls, Env, Fact};
use super::truths::is_of_program;
use super::{Refused, RefusedKind};
use crate::ast::{Node, Span};
use crate::diagnostics::VALUE_CHANGE_CODE;

/// How many arguments the method `method` of a value with `fact` takes.
fn takes(fact: &Fact, method: &str) -> Option<usize> {
    let list = match fact {
        Fact::Elems(element, _) if **element != Fact::Never => true,
        Fact::Vec(_) => true,
        // `Vec` without its element, as `vec_new()` gives it.
        Fact::Record(name) if name == "std.vec.Vec" => true,
        Fact::Map(..) => false,
        _ => return None,
    };
    Some(match method {
        "len" | "length" | "is_empty" | "clear" => 0,
        "pop" | "last" | "clone" if list => 0,
        "push" if list => 1,
        "get" if list => 1,
        "set" if list => 2,
        "insert" if !list => 2,
        "contains" | "contains_key" | "remove" if !list => 1,
        _ => return None,
    })
}

impl Decls {
    /// The refusal of the call `receiver.method(args)` with another number of arguments.
    pub(super) fn method_arity(
        &self,
        (receiver, method): (&Node, &str),
        args: &[Node],
        span: Span,
        env: &Env,
    ) -> Option<Refused> {
        let of = self.value_fact(receiver, env);
        // A method that only reads leaves a surplus argument, and a warning names it (`int_types::unread_args`).
        let reads = matches!(
            method,
            "len" | "length" | "get" | "contains" | "contains_key"
        );
        let other = |wanted: &usize| args.len() < *wanted || args.len() > *wanted && !reads;
        let wanted = takes(&of, method).filter(other)?;
        // A function of the program with the name of the method can take more, of this file or not.
        let own = |ty: &str| {
            let name = format!("{ty}_{method}");
            self.params.contains_key(&name) || is_of_program(&name)
        };
        if ["vec", "map", "set", "array"].into_iter().any(own) {
            return None;
        }
        let count = match wanted {
            0 => "no argument".to_string(),
            1 => "1 argument".to_string(),
            many => format!("{many} arguments"),
        };
        let what = format!(
            "`{method}` takes {count}, and this call gives {}",
            args.len()
        );
        if method == "pop" {
            let what = format!(
                "{what}: it is dropped, and the last element goes out; write `.pop()`; it is a \
                 warning now, and release 0.11 refuses it"
            );
            return Some(refused(RefusedKind::Said(VALUE_CHANGE_CODE), span, what));
        }
        Some(refused(RefusedKind::Arity, span, what))
    }
}
