// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The std modules that `mindc test` of a program with files of its own runs.

use crate::parser::{EvalParsedModule, parse_for_eval};
use crate::test::std_import_fns::std_link_set::as_built;

/// The bundled std module `owner`, with the functions that a build links.
pub(super) fn parsed(owner: &str) -> Result<EvalParsedModule, String> {
    let source = crate::project::stdlib::std_source(owner)
        .ok_or_else(|| format!("unresolved bundled evaluator module `{owner}`"))?;
    let built = |mut parsed: EvalParsedModule| {
        parsed.module = as_built(owner, parsed.module)?;
        Ok(parsed)
    };
    parse_for_eval(source).and_then(built).map_err(|errors| {
        let errors: Vec<String> = errors.iter().map(ToString::to_string).collect();
        let errors = errors.join("; ");
        format!("bundled evaluator parse failed for `{owner}`: {errors}")
    })
}
