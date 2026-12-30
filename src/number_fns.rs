// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The number functions of `std/num.mind`, called without an import unless the name is taken.
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::cell::RefCell;
use std::collections::BTreeSet;

use crate::ast::{Module, Node};

#[cfg(feature = "cross-module-imports")]
pub(crate) mod of_std;

pub(crate) const MODULE: &str = "std.num";

/// Name, argument count, `i64` function and `f64` function.
pub(crate) type NumberFn = (&'static str, usize, &'static str, Option<&'static str>);

pub(crate) const NUMBER_FNS: [NumberFn; 6] = [
    ("abs", 1, "__mind_num_abs_i64", Some("__mind_num_abs_f64")),
    (
        "clamp",
        3,
        "__mind_num_clamp_i64",
        Some("__mind_num_clamp_f64"),
    ),
    ("gcd", 2, "__mind_num_gcd_i64", None),
    ("max", 2, "__mind_num_max_i64", Some("__mind_num_max_f64")),
    ("min", 2, "__mind_num_min_i64", Some("__mind_num_min_f64")),
    ("pow", 2, "__mind_num_pow_i64", None),
];

/// The number function `name`, also with the std module that it is written with (`of_std`).
pub(crate) fn find(name: &str) -> Option<&'static NumberFn> {
    #[cfg(feature = "cross-module-imports")]
    let name = match name.rsplit_once('.') {
        Some((module, name)) if of_std::no_source(module) => name,
        _ => name,
    };
    NUMBER_FNS.iter().find(|f| f.0 == name)
}

/// Is `name` in the compiler's own namespace, where no program defines a function? The
/// functions of `std.num` are in it and are still emitted as functions.
pub(crate) fn reserved(name: &str) -> bool {
    let number = |f: &NumberFn| f.2 == name || f.3 == Some(name);
    name.starts_with("__mind_") && !NUMBER_FNS.iter().any(number)
}

/// Is `name`, in `source`, a definition that `std.num` itself makes?
pub(crate) fn own(name: &str, source: &str) -> bool {
    #[cfg(feature = "std-surface")]
    return !reserved(name)
        && crate::project::stdlib::std_source(MODULE).is_some_and(|own| own == source);
    #[cfg(not(feature = "std-surface"))]
    false
}

/// The names that `items` give a function, a constant or a variant with a payload.
pub(crate) fn declared(items: &[Node], out: &mut BTreeSet<String>) {
    each_declared(items, &mut |name| {
        out.insert(name.to_string());
    });
}

/// The names of number functions among [`declared`]: most modules have none.
fn declared_numbers(items: &[Node]) -> BTreeSet<String> {
    let mut own = BTreeSet::new();
    each_declared(items, &mut |name| {
        if find(name).is_some() {
            own.insert(name.to_string());
        }
    });
    own
}

fn each_declared(items: &[Node], note: &mut impl FnMut(&str)) {
    for item in items {
        match item {
            Node::FnDef(function, _) => note(&function.name),
            Node::Const { name, .. } | Node::Let { name, .. } => note(name),
            Node::ExternBlock { fns, .. } => fns.iter().for_each(|f| note(&f.name)),
            Node::EnumDef { variants, .. } => {
                let built = variants.iter().filter(|v| !v.payload.is_empty());
                built.for_each(|v| note(&v.name));
            }
            Node::Block { stmts, .. } => each_declared(stmts, note),
            _ => {}
        }
    }
}

/// Does `module` call one of the names that it does not declare itself, or one of std?
pub(crate) fn calls_one(module: &Module) -> bool {
    #[cfg(feature = "cross-module-imports")]
    if of_std::calls_one(module) {
        return true;
    }
    let own = declared_numbers(&module.items);
    let found = |node: &Node| {
        matches!(node, Node::Call { callee, .. }
            if find(callee).is_some() && !own.contains(callee))
    };
    let mut items = module.items.iter();
    items.any(|item| crate::type_checker::nerve_walk::any(item, &found))
}

thread_local! {
    /// While a file is checked: the number names that it or an import of std gives a function.
    static CLAIMED: RefCell<Option<BTreeSet<String>>> = const { RefCell::new(None) };
}

/// The claims of the file under check; dropping it puts the ones before back.
pub(crate) struct Claims(Option<BTreeSet<String>>);

impl Claims {
    pub(crate) fn of(module: &Module) -> Self {
        #[cfg_attr(not(feature = "cross-module-imports"), allow(unused_mut))]
        let mut names = declared_numbers(&module.items);
        #[cfg(feature = "cross-module-imports")]
        {
            let extras = crate::project::stdlib::imported_std_extras(module);
            let std = crate::type_checker::std_fns(extras);
            let given = NUMBER_FNS.iter().map(|f| f.0);
            names.extend(
                given
                    .filter(|name| std.contains_key(name))
                    .map(str::to_string),
            );
        }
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
