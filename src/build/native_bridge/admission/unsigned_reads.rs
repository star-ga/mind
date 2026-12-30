// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `let t = 18446744073709551615; if t > -1 { .. }`: the name is a `u64`, and the native compiler
//! has its 64 bits without a type. It answered for the `i64` with these bits, a silent wrong value.
//! Release 0.10.8 refused such a program at the conversion that the lowering writes for it.

use crate::ast::Module;
use crate::ir::native_lane_profile::LaneProfileRejection;

/// Behind the words of the refusal: why, and what to write.
pub(in crate::build::native_bridge) const WHY: &str = " A number above the largest `i64` without a \
    written type is a `u64`, and this place reads it as one: write `as i64` behind the number for \
    the `i64` with the same 64 bits.";

/// Refuse the first place of `ast` whose value needs the `u64`.
pub(in crate::build::native_bridge) fn refuse_unsigned_reads(
    ast: &Module,
) -> Result<(), LaneProfileRejection> {
    match crate::eval::int_types::unsigned_read(ast) {
        Some(at) => Err(LaneProfileRejection {
            construct: "lane.call.unknown",
            at: Some(at.start()),
            function: None,
            seed_module: None,
        }),
        None => Ok(()),
    }
}
