// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The number of a variant and the names of its fields, for a pattern of `mindc test`.
//!
//! A value and a pattern can spell one variant in two ways, and two modules can declare an enum
//! of one name. The declarations under evaluation answer first; where they disagree, the module
//! that the pattern names or that runs decides.

use super::{ENUM_FIELDS, ENUM_NUMBERS, EvalError};

/// `module.E::V`, `module.E.V` and `E.V` without the module: `E::V`.
fn without_module(path: &str) -> String {
    let path = path.replace("::", ".");
    let mut parts = path.rsplitn(3, '.');
    match (parts.next(), parts.next()) {
        (Some(variant), Some(owner)) => format!("{owner}::{variant}"),
        _ => path,
    }
}

/// What `read` gives for the variant that `path` names in the running function: the enum of its
/// own module first, else each enum of the project with that path. `None` when they disagree.
fn in_project<T: PartialEq>(
    path: &str,
    read: impl Fn(&crate::ir::GlobalEnums, &str) -> Option<T>,
) -> Option<T> {
    #[cfg(feature = "cross-module-imports")]
    return crate::ir::with_global_enums(|global| {
        let path = path.replace("::", ".");
        let one = |want: &str| {
            let end = format!(".{want}");
            let keys = global.qualified.variant_tags.keys();
            let mut found = keys.filter(|key| {
                let key = key.replace("::", ".");
                key == want || key.ends_with(&end)
            });
            let first = read(global, found.next()?)?;
            let same = |key: &String| read(global, key).as_ref() == Some(&first);
            found.all(same).then_some(first)
        };
        let own = crate::eval::current_eval_owner().map(|owner| format!("{owner}.{path}"));
        own.and_then(|own| one(&own)).or_else(|| one(&path))
    });
    #[cfg(not(feature = "cross-module-imports"))]
    {
        let _ = (path, read);
        None
    }
}

/// The names of the fields of the variant `path` in declared order.
pub(in crate::eval) fn field_names(path: &str) -> Result<Vec<String>, EvalError> {
    let key = without_module(path);
    let known = ENUM_FIELDS.with(|fields| fields.borrow().get(&key).cloned().flatten());
    #[cfg(feature = "cross-module-imports")]
    let read = |global: &crate::ir::GlobalEnums, key: &str| {
        global.qualified.struct_field_names.get(key).cloned()
    };
    #[cfg(not(feature = "cross-module-imports"))]
    let read = |_: &crate::ir::GlobalEnums, _: &str| None;
    known.or_else(|| in_project(path, read)).ok_or_else(|| {
        EvalError::UnsupportedMsg(format!(
            "the fields of `{path}` are not known here: no enum or more than one has this variant"
        ))
    })
}

/// Is `value` the number of the variant `path`? A build compares the two.
pub(in crate::eval) fn is_number_of(value: i64, path: &str) -> bool {
    listed(path).flatten().or_else(|| far_number(path)) == Some(value)
}

/// The number of the variant `path` where each enum with that path agrees on it; a variant of an
/// enum with a payload has none.
pub(super) fn number_of(path: &str) -> Option<i64> {
    listed(path).unwrap_or_else(|| far_number(path))
}

/// The number that the enums of the program give to `path`, `Some(None)` where two disagree.
fn listed(path: &str) -> Option<Option<i64>> {
    ENUM_NUMBERS.with(|numbers| numbers.borrow().get(&without_module(path)).copied())
}

fn far_number(path: &str) -> Option<i64> {
    #[cfg(feature = "cross-module-imports")]
    let read = |global: &crate::ir::GlobalEnums, key: &str| {
        let all = &global.qualified;
        let boxed = key
            .rsplit_once("::")
            .is_some_and(|(owner, _)| all.boxed.contains(owner));
        let tag = all.variant_tags.get(key).copied();
        let number = all.numbers.get(key).map(|(_, number)| *number);
        number.or(tag).filter(|_| !boxed)
    };
    #[cfg(not(feature = "cross-module-imports"))]
    let read = |_: &crate::ir::GlobalEnums, _: &str| None;
    in_project(path, read)
}
