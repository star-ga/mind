// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Native lane: give each number call a function name that the program does not declare, and
//! append those functions. The native compiler reads any `__mind_` call as an intrinsic.

#[cfg(feature = "cross-module-imports")]
use std::collections::{BTreeMap, BTreeSet};

#[cfg(not(feature = "cross-module-imports"))]
pub(crate) fn route(sources: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    sources
}

#[cfg(feature = "cross-module-imports")]
fn definition<'a>(source: &'a str, name: &str) -> Option<&'a str> {
    let start = source.find(&format!("\npub fn {name}("))?;
    let end = source[start..].find("\n}\n")? + start + 3;
    Some(&source[start..end])
}

#[cfg(feature = "cross-module-imports")]
pub(crate) fn route(mut sources: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    let region = crate::build::native_image::compose_user_region(&sources);
    let Ok(text) = std::str::from_utf8(&region) else {
        return sources;
    };
    let Some(tree) = crate::parser::one_parse::parse(text) else {
        return sources;
    };
    let module = &tree.0;
    if !crate::number_fns::calls_one(module) {
        return sources;
    }
    let Some(std_source) = crate::project::stdlib::std_source(crate::number_fns::MODULE) else {
        return sources;
    };
    let mut own = BTreeSet::new();
    crate::number_fns::declared(&module.items, &mut own);
    let mut named = BTreeMap::new();
    let targets = crate::eval::int_types::calls::number_calls::targets(module);
    let mut start = 0;
    for source in &mut sources {
        let end = start + source.len();
        // From the last call to the first: a longer name moves what stands after it.
        let inside = targets.iter().rev();
        for (at, target) in inside.filter(|(at, _)| *at >= start && *at < end) {
            let meant = |f: &&crate::number_fns::NumberFn| f.2 == target || f.3 == Some(target);
            let Some((written, ..)) = crate::number_fns::NUMBER_FNS.iter().find(meant) else {
                continue;
            };
            if text[*at..].starts_with(written) {
                let at = at - start;
                let mut free = target.trim_start_matches("__mind_").to_string();
                while own.contains(&free) {
                    free.push('_');
                }
                source.splice(at..at + written.len(), free.bytes());
                named.insert(target.clone(), free);
            }
        }
        start = end + 1;
    }
    if let Some(last) = sources.last_mut() {
        for (name, free) in &named {
            if let Some(body) = definition(std_source, name) {
                last.extend_from_slice(body.replacen(name, free, 1).as_bytes());
            }
        }
    }
    sources
}
