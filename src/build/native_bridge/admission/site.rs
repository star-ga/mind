// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The place of a refusal of the native lane, and what to write instead.

use crate::ast::{Module, Node};
use crate::ir::native_closure::ClosureRejection;
use crate::ir::native_lane_profile::{CHANGED_ARGUMENT, LaneProfileRejection};

/// ` at line L, column C` for the byte `at` of `text`.
fn place(text: &str, at: usize) -> Option<String> {
    let before = text.get(..at)?;
    let line = before.matches('\n').count() + 1;
    let column = before.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
    Some(format!(" at line {line}, column {column}"))
}

/// The item of `ast` that holds the byte `at`, as a refusal names it. A function in another one is an
/// item too, so the first item that holds the byte is the one that the text shows.
pub(super) fn item_at(ast: &Module, at: usize) -> Option<String> {
    let holds = |item: &&Node| (item.span().start()..item.span().end()).contains(&at);
    let first = |item: &&Node| item.span().start();
    Some(match ast.items.iter().filter(holds).min_by_key(first)? {
        Node::FnDef(f, _) => format!("fn `{}`", f.name),
        Node::StructDef { name, .. } => format!("struct `{name}`"),
        Node::EnumDef { name, .. } => format!("enum `{name}`"),
        Node::TraitDef { name, .. } => format!("trait `{name}`"),
        Node::Const { name, .. } => format!("const `{name}`"),
        _ => return None,
    })
}

/// Where the function `name` starts: the last one of a name, which is the one that the compiler takes.
fn definition(ast: &Module, name: &str) -> Option<usize> {
    let of_name = |item: &&Node| matches!(item, Node::FnDef(f, _) if f.name == name);
    ast.items.iter().rfind(of_name).map(|f| f.span().start())
}

/// The item that holds the byte `at` of `text`, and the line and the column of the byte.
pub(in super::super) fn item_and_place(ast: &Module, text: &str, at: usize) -> String {
    let item = item_at(ast, at).map_or(String::new(), |item| format!(" in {item}"));
    item + &place(text, at).unwrap_or_default() + " of the composed user image"
}

/// The words of a refusal of the closure check for the program in the file `path`. The check names a
/// function and no file. A program without `main` is told what it has: its first function, or no
/// function up to its end.
pub(in super::super) fn closure_refusal(
    r: &ClosureRejection,
    ast: &Module,
    text: &str,
    path: &str,
) -> String {
    let said = format!("`{path}`: {} ({})", r.detail, r.kind);
    if r.kind == "closure.missing_entry_root" {
        let first = ast.items.iter().find_map(|item| match item {
            Node::FnDef(f, span) => Some((format!("begins with fn `{}`", f.name), span.start())),
            _ => None,
        });
        let end = || {
            (
                "has no function and ends".to_string(),
                text.trim_end().len(),
            )
        };
        let (has, at) = first.unwrap_or_else(end);
        let at = place(text, at).unwrap_or_default();
        return format!(
            "{said}. The program {has}{at}. An executable starts at `fn main() -> i64`; \
             `mindc check` reads a file without one"
        );
    }
    let named = r.detail.split('`').nth(1).unwrap_or("");
    let at = definition(ast, named).map(|at| item_and_place(ast, text, at));
    said + &at.unwrap_or_default()
}

/// The words of the refusal `r` of the program in the file `path`.
pub(in super::super) fn lane_refusal(
    r: &LaneProfileRejection,
    path: &str,
    ast: &Module,
    text: &str,
    seed_text: Option<&str>,
) -> String {
    format!(
        "`{path}` is outside candidate native-lane-v1 ({}){}. No artifact written.",
        r.construct,
        lane_rejection_site(r, ast, text, seed_text)
    )
}

/// Where a candidate-lane refusal happened, as text for its diagnostic: the
/// function and the 1-based line/column of the refused node in `text`, the
/// composed user image the profile checked (for a single-file program, that
/// is the file itself), with its tree `ast`. A refusal of the lowered module knows its function and
/// no node: it stands at the start of the function. One outside of a function names its item. A
/// refusal inside a reached std seed function names
/// `std/<m>.mind` instead and is located in `seed_text`, that module's text
/// (no line when it is unavailable). A name that two
/// functions have gets the way out behind it ([`way_out`]).
fn lane_rejection_site(
    r: &LaneProfileRejection,
    ast: &Module,
    text: &str,
    seed_text: Option<&str>,
) -> String {
    let module = r.seed_module.as_deref();
    let (function, at) = (r.function.as_deref(), r.at);
    let item = function.map(|name| format!("fn `{name}`"));
    let (text, of, item, at) = match module {
        Some(module) => (seed_text, module, item, at),
        None => {
            let item = item.or_else(|| item_at(ast, at?));
            let at = at.or_else(|| definition(ast, function?));
            (Some(text), "the composed user image", item, at)
        }
    };
    let words: Vec<&str> = module.into_iter().chain(item.as_deref()).collect();
    let mut site = match words.is_empty() {
        true => String::new(),
        false => format!(" in {}", words.join(" ")),
    };
    if let Some(place) = text.zip(at).and_then(|(text, at)| place(text, at)) {
        site.push_str(&format!("{place} of {of}"));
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
    if r.construct == CHANGED_ARGUMENT {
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
        let ast = crate::parser::parse(text).expect(text);
        lane_rejection_site(&r, &ast, text, Some(text))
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

    // Mutants: the first function of a name; a place for a name that the program has not. The other
    // words stand in tests/native_lane_refusal_keys/facts.tsv.
    #[test]
    fn a_refusal_of_a_name_has_the_place_of_its_last_function() {
        let text = "fn f() -> i64 { return 1; }\nfn main() -> i64 { return f(); }\n  fn f() {}\n";
        let ast = crate::parser::parse(text).expect(text);
        let said = |name: &str| {
            let (kind, detail) = ("closure.missing_body", format!("`{name}` is wrong"));
            closure_refusal(&ClosureRejection { kind, detail }, &ast, text, "a.mind")
        };
        let place = "in fn `f` at line 3, column 3 of the composed user image";
        let f = format!("`a.mind`: `f` is wrong (closure.missing_body) {place}");
        assert_eq!(said("f"), f);
        assert_eq!(said("g"), "`a.mind`: `g` is wrong (closure.missing_body)");
    }
}
