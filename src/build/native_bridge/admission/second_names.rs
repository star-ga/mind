// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A std function that changes its first argument, in a form where the program can have the old
//! value too: the two back ends could give two answers (`type_checker::push_alias::strict`).

use crate::ast::{Module, Node};
use crate::ir::native_lane_profile::LaneProfileRejection;

pub(in crate::build::native_bridge) const CHANGED_ARGUMENT: &str = "lane.call.changed_argument";

/// Refuse the first such change, at its call. `records`: the compiler that will run takes the
/// records of a program. Without it each value that std changes is refused by its type.
pub(in crate::build::native_bridge) fn refuse_second_names(
    ast: &Module,
    text: &str,
    records: bool,
) -> Result<(), LaneProfileRejection> {
    #[cfg(feature = "std-surface")]
    let found = records.then(|| crate::type_checker::second_name_of_a_change(ast, text));
    // Without that grammar no program calls std.
    #[cfg(not(feature = "std-surface"))]
    let found = (records && text.is_empty() && ast.items.is_empty()).then_some(None);
    let Some(at) = found.flatten() else {
        return Ok(());
    };
    let function = ast.items.iter().find_map(|item| match item {
        Node::FnDef(f, span) if (span.start()..span.end()).contains(&at) => Some(f.name.clone()),
        _ => None,
    });
    Err(LaneProfileRejection {
        construct: CHANGED_ARGUMENT,
        at: Some(at),
        function,
        seed_module: None,
    })
}

#[cfg(all(test, feature = "std-surface"))]
#[path = "second_names_tests.rs"]
mod tests;
