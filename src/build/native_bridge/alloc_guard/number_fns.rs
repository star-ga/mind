// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `abs`, `min`, `max`, `pow`, `gcd` and `clamp` in the native-lane user image.
//!
//! The marked native compiler reads text, and its std image holds no `std.num`. So the image
//! gets what the MLIR build gets from the integer pass: each call of a number function takes
//! the name of the `std.num` function for its arguments, and the source of each function that
//! is named is appended after the last user source. No line moves. An image with no such call
//! is returned unchanged, byte for byte.

#[cfg(feature = "cross-module-imports")]
use std::collections::BTreeSet;

/// No std bundle in this build, so no `std.num`: admission refuses the calls.
#[cfg(not(feature = "cross-module-imports"))]
pub(crate) fn route(sources: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    sources
}

/// The source of one function of `std.num`, from its `pub fn` line to its closing brace.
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
    let Ok(module) = crate::parser::parse(text) else {
        return sources;
    };
    if !crate::number_fns::calls_one(&module) {
        return sources;
    }
    let Some(std_source) = crate::project::stdlib::std_source(crate::number_fns::MODULE) else {
        return sources;
    };
    let mut named = BTreeSet::new();
    let targets = crate::eval::int_types::calls::number_calls::targets(&module);
    let mut start = 0;
    for source in &mut sources {
        let end = start + source.len();
        // From the last call to the first: a longer name moves what stands after it.
        let inside = targets.iter().rev();
        for (at, target) in inside.filter(|(at, _)| *at >= start && *at < end) {
            let spelled = text[*at..].split(|c: char| !(c.is_alphanumeric() || c == '_'));
            let Some(written) = spelled.into_iter().next() else {
                continue;
            };
            let meant = crate::number_fns::find(written)
                .is_some_and(|f| f.int == target || f.float == Some(target.as_str()));
            if meant {
                let at = at - start;
                source.splice(at..at + written.len(), target.bytes());
                named.insert(target.clone());
            }
        }
        start = end + 1;
    }
    if let Some(last) = sources.last_mut() {
        for name in &named {
            if let Some(body) = definition(std_source, name) {
                last.extend_from_slice(body.as_bytes());
            }
        }
    }
    sources
}
