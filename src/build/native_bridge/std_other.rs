// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The std texts of a build that are not the shipped ones, from `MINDC_STD_DIR` or
//! `MIND_STDLIB_PATH`.
//!
//! A shipped text was written for this back end, so its sizes and its opens are taken as they are.
//! Nobody has looked at another text: it gets the repairs that the text of a program gets, and it
//! obeys the same rules, each refusal with the file and the line of that text.

use super::{admission, alloc_guard, float_separator, inclusive_range, open_host, truth_places};
use crate::project::stdlib::STDLIB_MIND_SOURCES;

/// The helpers that a repair puts behind a text: one text of std holds each of them.
const HELPERS: [&str; 3] = [
    alloc_guard::DEFINITION,
    alloc_guard::REALLOC_DEFINITION,
    open_host::HELPER,
];

fn is_shipped(module: &str, source: &[u8]) -> bool {
    let mut rows = STDLIB_MIND_SOURCES.iter();
    let row = rows.find(|(path, _)| path.strip_prefix("std.") == Some(module));
    row.is_some_and(|(_, text)| text.as_bytes() == source)
}

/// Repair each other text of `sources`, refuse it where a rule of the program text says no, and give
/// back which ones they are. `scopes`: does the compiler give each nested `let` its own storage?
pub(super) fn route(
    modules: &[&str],
    sources: &mut [Vec<u8>],
    scopes: &dyn Fn() -> bool,
) -> Result<Vec<usize>, String> {
    let mut others = Vec::new();
    let mut held = [false; HELPERS.len()];
    for (at, source) in sources.iter_mut().enumerate() {
        if is_shipped(modules[at], source) {
            continue;
        }
        others.push(at);
        let file = format!("std/{}.mind", modules[at]);
        let origins = [(file.clone(), 0)];
        let (texts, refused) = truth_places::route(vec![std::mem::take(source)], &origins);
        if let Some(refusal) = refused {
            return Err(refusal);
        }
        let texts = alloc_guard::number_fns::route(texts);
        let mut texts = alloc_guard::route_dynamic_sizes(texts, true);
        open_host::host_open_errors(&mut texts);
        let mut text = String::from_utf8(texts.concat())
            .map_err(|e| format!("`{file}` is not valid UTF-8: {e}"))?;
        obeys(&text, &file, &origins, scopes)?;
        for (helper, held) in HELPERS.iter().zip(&mut held) {
            if text.contains(helper) && std::mem::replace(held, true) {
                text = text.replacen(helper, "", 1);
            }
        }
        *source = text.into_bytes();
    }
    Ok(others)
}

/// The rules for the text of a program that the walk of a reached function does not hold.
fn obeys(
    text: &str,
    file: &str,
    origins: &[(String, usize)],
    scopes: &dyn Fn() -> bool,
) -> Result<(), String> {
    let ast = match crate::parser::parse_with_diagnostics_in_file(text, Some(file)) {
        Ok(ast) => ast,
        Err(errors) => super::refuse_parse(&errors, text),
    };
    let mut types = admission::refuse_check_time_lowering(&ast, text, file)?;
    types.extend(admission::refuse_checked(&ast, text, file)?);
    admission::refuse_symbolic_dims_read_as_values(&ast, text, file)?;
    let open = super::unterminated_imports(&ast, text.as_bytes());
    if !open.is_empty() {
        return Err(super::unterminated_import_refusal(file, &open));
    }
    admission::refuse_shadowing(&ast, text, origins, scopes)?;
    float_separator::refuse(&ast, text, origins)?;
    inclusive_range::refuse(&ast, text, origins)?;
    admission::refuse_types(types, &ast, text, file)
}
