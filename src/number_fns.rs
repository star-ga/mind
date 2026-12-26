// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `abs`, `min`, `max`, `pow`, `gcd` and `clamp`, which a program calls without an import.
//!
//! Each one is a function of `std/num.mind`, one for `i64` and, for four of them, one for
//! `f64`. A call means it only when nothing else claims the name: a function, a constant or an
//! import of the program wins. A compile that calls one loads `std.num`, and the integer pass
//! writes the name of the function for the argument types into the call, for both back ends.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::cell::RefCell;
use std::collections::BTreeSet;

use crate::ast::{Module, Node};

/// The std module that holds the functions.
pub(crate) const MODULE: &str = "std.num";

/// One name, the number of its arguments and the functions of `std.num` it means.
pub(crate) struct NumberFn {
    pub(crate) name: &'static str,
    pub(crate) arity: usize,
    pub(crate) int: &'static str,
    pub(crate) float: Option<&'static str>,
}

const fn number_fn(
    name: &'static str,
    arity: usize,
    int: &'static str,
    float: Option<&'static str>,
) -> NumberFn {
    NumberFn {
        name,
        arity,
        int,
        float,
    }
}

const NUMBER_FNS: [NumberFn; 6] = [
    number_fn("abs", 1, "num_abs_i64", Some("num_abs_f64")),
    number_fn("clamp", 3, "num_clamp_i64", Some("num_clamp_f64")),
    number_fn("gcd", 2, "num_gcd_i64", None),
    number_fn("max", 2, "num_max_i64", Some("num_max_f64")),
    number_fn("min", 2, "num_min_i64", Some("num_min_f64")),
    number_fn("pow", 2, "num_pow_i64", None),
];

pub(crate) fn find(name: &str) -> Option<&'static NumberFn> {
    NUMBER_FNS.iter().find(|f| f.name == name)
}

/// The names that `items` give a function, a constant or a variant with a payload.
fn declared(items: &[Node], out: &mut BTreeSet<String>) {
    for item in items {
        match item {
            Node::FnDef(function, _) => out.extend([function.name.clone()]),
            Node::Const { name, .. } | Node::Let { name, .. } => out.extend([name.clone()]),
            Node::ExternBlock { fns, .. } => out.extend(fns.iter().map(|f| f.name.clone())),
            Node::EnumDef { variants, .. } => {
                let built = variants.iter().filter(|v| !v.payload.is_empty());
                out.extend(built.map(|v| v.name.clone()));
            }
            Node::Block { stmts, .. } => declared(stmts, out),
            _ => {}
        }
    }
}

/// Does `module` call one of the names that it does not declare itself?
pub(crate) fn calls_one(module: &Module) -> bool {
    let calls = |wanted: &dyn Fn(&str) -> bool| {
        let found = |node: &Node| {
            let Node::Call { callee, .. } = node else {
                return false;
            };
            find(callee).is_some() && wanted(callee)
        };
        let mut items = module.items.iter();
        items.any(|item| crate::type_checker::nerve_walk::any(item, &found))
    };
    if !calls(&|_| true) {
        return false;
    }
    let mut own = BTreeSet::new();
    declared(&module.items, &mut own);
    calls(&|callee| !own.contains(callee))
}

thread_local! {
    /// While a file is checked: the number names that it or an import of std gives a function.
    static CLAIMED: RefCell<Option<BTreeSet<String>>> = const { RefCell::new(None) };
}

/// The claims of the file under check; dropping it puts the ones before back.
pub(crate) struct Claims(Option<BTreeSet<String>>);

impl Claims {
    pub(crate) fn of(module: &Module) -> Self {
        let mut names = BTreeSet::new();
        declared(&module.items, &mut names);
        #[cfg(feature = "cross-module-imports")]
        names.extend(
            crate::type_checker::bundled_std_fn_signatures(module).map(|(name, ..)| name.clone()),
        );
        names.retain(|name| find(name).is_some());
        Claims(CLAIMED.with(|claimed| claimed.replace(Some(names))))
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        CLAIMED.with(|claimed| claimed.replace(self.0.take()));
    }
}

/// Is `name` the function of `std.num` in the file under check? `false` outside of a check.
pub(crate) fn unclaimed(name: &str) -> bool {
    CLAIMED.with(|claimed| {
        let claimed = claimed.borrow();
        claimed.as_ref().is_some_and(|names| !names.contains(name))
    })
}

/// `roots` with `std.num`, when `module` calls one of its functions.
pub(crate) fn add_import(module: &Module, roots: &mut Vec<String>) {
    if calls_one(module) && !roots.iter().any(|root| root == MODULE) {
        roots.push(MODULE.to_string());
    }
}
