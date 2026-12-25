// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A binding that may hold a record of an import, beside an enum of its name.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use crate::ast::Node;

/// Is `owner.member(..)` refused as a variant for its count, where `owner` is also a binding?
///
/// The records and methods of an import are not always read when a file is parsed (`mindc test`
/// reads the file alone). Where the variant reading can only be refused, the binding is read, and
/// the check of the method calls then asks for a record that may have the method.
pub(super) fn only_the_binding_fits(
    items: &[&Node],
    owner: &str,
    member: &str,
    args: Option<&[Node]>,
) -> bool {
    let Some(given) = args.map(<[Node]>::len) else {
        return false;
    };
    let imports = items.iter().any(|item| matches!(item, Node::Import { .. }));
    let refused = |item: &&Node| match item {
        Node::EnumDef { name, variants, .. } if name == owner => variants
            .iter()
            .any(|variant| variant.name == member && variant.payload.len() != given),
        _ => false,
    };
    imports && items.iter().any(refused)
}

/// As [`only_the_binding_fits`], for a record of an import whose functions can not be asked: the
/// thread that runs a test has the records of the program and no table of its modules.
pub(super) fn method_unread(
    items: &[&Node],
    owner: &str,
    member: &str,
    args: Option<&[Node]>,
) -> bool {
    #[cfg(feature = "cross-module-imports")]
    if crate::project::active_module_table::with(|table| table.is_some()) {
        return false;
    }
    only_the_binding_fits(items, owner, member, args)
}
