// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The place of a refusal of the native lane, and what to write instead.

use crate::ir::native_lane_profile::LaneProfileRejection;

/// Where a candidate-lane refusal happened, as text for its diagnostic: the
/// function and the 1-based line/column of the refused node in `text`, the
/// composed user image the profile checked (for a single-file program, that
/// is the file itself). A refusal inside a reached std seed function names
/// `std/<m>.mind` instead and is located in `seed_text`, that module's text
/// (no line when it is unavailable). Empty when the refusal carries neither. A name that two
/// functions have gets the way out behind it ([`way_out`]).
pub(in super::super) fn lane_rejection_site(
    r: &LaneProfileRejection,
    text: &str,
    seed_text: Option<&str>,
) -> String {
    let mut site = String::new();
    let module = r.seed_module.as_deref();
    if module.is_some() || r.function.is_some() {
        site.push_str(" in");
    }
    if let Some(module) = module {
        site.push_str(&format!(" {module}"));
    }
    if let Some(name) = &r.function {
        site.push_str(&format!(" fn `{name}`"));
    }
    let (text, place) = match module {
        Some(module) => (seed_text, module),
        None => (Some(text), "the composed user image"),
    };
    if let Some((text, at)) = text
        .zip(r.at)
        .filter(|&(text, at)| at <= text.len() && text.is_char_boundary(at))
    {
        let before = &text[..at];
        let line = before.matches('\n').count() + 1;
        let column = before.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
        site.push_str(&format!(" at line {line}, column {column} of {place}"));
    }
    site.push_str(&way_out(r, text).unwrap_or_default());
    site
}

/// What to write for a change of std that has no root of its own.
const WAY_BACK: &str = ": this function of std changes the record of its first argument in place. The \
    native back end takes the call when the result goes back to the same name \
    (`s = string_push_byte(s, x)`), when that name is a local of this function with a value of its \
    own (for a parameter or a field begin with `let mut s = string_slice_from(t, 0)`), and when each \
    other name, field, list or `return` of it stands behind the last such call and in no loop with \
    one. Or build with `--backend mlir`";

/// What to write for a call that can mean two functions. The refusal stands at the call, or at the
/// own function where the back end has the name for itself (`fn vec_push` beside an `array`). In a
/// text of std there is nothing to write.
fn way_out(r: &LaneProfileRejection, text: Option<&str>) -> Option<String> {
    if r.construct == super::second_names::CHANGED_ARGUMENT {
        return Some(WAY_BACK.to_string());
    }
    if r.construct != "lane.call.ambiguous" || r.seed_module.is_some() {
        return None;
    }
    let of_name = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
    let at = r.at.and_then(|at| text?.get(at..));
    let word = at.and_then(|rest| rest.split(|c| !of_name(c)).next());
    let called = word.filter(|word| !["", "fn", "pub", "export"].contains(word));
    let name = called.or(r.function.as_deref())?;
    let name = name.rsplit('.').next().unwrap_or(name);
    Some(format!(
        ": the program has a function `{name}`, and the native back end knows another one, of an \
         import of std or of its own. Give the function of the program another name, or build with \
         `--backend mlir`"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(construct: &'static str, at: usize, function: &str, seed: Option<&str>) -> String {
        let text = "fn push() {}\nfn main() { json.push(4); push(4); }";
        let r = LaneProfileRejection {
            construct,
            at: Some(at),
            function: Some(function.to_string()),
            seed_module: seed.map(str::to_string),
        };
        lane_rejection_site(&r, text, Some(text))
    }

    #[test]
    fn an_ambiguous_call_says_the_name_and_what_to_write() {
        let way = "has a function `push`, and the native back end";
        for (at, function) in [(25, "main"), (39, "main"), (0, "push")] {
            let site = said("lane.call.ambiguous", at, function, None);
            assert!(
                site.contains(way) && site.contains("another name"),
                "{site}"
            );
            assert!(
                site.starts_with(&format!(" in fn `{function}` at line ")),
                "{site}"
            );
        }
        let std = said("lane.call.ambiguous", 0, "push", Some("std/json.mind"));
        assert!(!std.contains("another name"), "{std}");
        let other = said("lane.call.unknown", 25, "main", None);
        assert_eq!(
            other,
            " in fn `main` at line 2, column 13 of the composed user image"
        );
    }
}
