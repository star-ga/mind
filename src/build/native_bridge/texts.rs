// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The texts of a program as the lane and the native compiler read them.
//!
//! The MLIR route writes some rules into its tree; here they are written into the text. A failing
//! `assert` names its place in its own file, and the compiler reads one text of all files. So when a
//! place moved, the last line of the text gives the places (`nbat_places` in
//! `examples/mindc_mind/nb_assert.mind`): `//@assert ` and three numbers for each `assert`, its start
//! in the program text, then its start and its end in its own file.

use super::{alloc_guard, open_host, truth_places};
use crate::ast::{Node, Span};
use crate::build::native_image::compose_user_region;

const LINE: &str = "//@assert ";

/// `sources` as the MLIR build means them, and the refusal of a number at the place of a `bool`.
/// `written` are the files of the composed sources.
pub(super) fn of(
    sources: Vec<Vec<u8>>,
    written: &[(String, usize)],
    lane_v1: bool,
) -> (Vec<Vec<u8>>, Option<String>) {
    let own = places(&sources);
    let (sources, number_in_bool) = truth_places::route(sources, written);
    let sources = alloc_guard::number_fns::route(sources);
    let mut sources = alloc_guard::route_dynamic_sizes(sources, lane_v1);
    open_host::host_open_errors(&mut sources);
    note(&mut sources, &own);
    (sources, number_in_bool)
}

/// The place of each `assert` in its own file, over all `sources`.
pub(super) fn places(sources: &[Vec<u8>]) -> Vec<Span> {
    sources.iter().flat_map(|s| asserts(s)).collect()
}

/// The place of each `assert` of `text`, in source order.
fn asserts(text: &[u8]) -> Vec<Span> {
    let text = std::str::from_utf8(text).unwrap_or("");
    let module = text.contains("assert").then(|| crate::parser::parse(text));
    let mut found = Vec::new();
    for item in module.iter().flatten().flat_map(|module| &module.items) {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            if let Node::Assert { span, .. } = node {
                found.push(*span);
            }
        });
    }
    found
}

/// The line of the places, when an `assert` moved or when the program itself has such a line.
pub(super) fn note(sources: &mut [Vec<u8>], own: &[Span]) {
    let region = compose_user_region(sources);
    let now = asserts(&region);
    let line = region.windows(LINE.len()).any(|w| w == LINE.as_bytes());
    let Some(last) = sources.last_mut().filter(|_| line || now != own) else {
        return;
    };
    let rows = now.iter().zip(own).map(|(now, own)| {
        let (start, end) = (own.start(), own.end());
        format!("{} {start} {end} ", now.start())
    });
    last.extend_from_slice(format!("\n{LINE}{}", rows.collect::<String>()).as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(sources: &[&str]) -> Vec<String> {
        let bytes = sources.iter().map(|s| s.as_bytes().to_vec()).collect();
        let (texts, _) = of(bytes, &[("a.mind".to_string(), 0)], true);
        let texts = texts.into_iter().map(|t| String::from_utf8(t).unwrap());
        texts.collect()
    }

    #[test]
    fn an_assert_that_stays_at_its_place_adds_no_line() {
        for source in [
            "fn f(n: i64) -> i64 { assert(n > 1); return n; }",
            "fn f(n: i64) -> i64 { return n; }",
        ] {
            assert_eq!(texts(&[source]), [source]);
        }
    }

    #[test]
    fn a_moved_assert_keeps_the_place_of_its_own_file() {
        let a = "fn a(n: i64) -> i64 { let b: bool = n; assert(n > 1); return n; }";
        let texts_a = texts(&[a]);
        assert!(texts_a[0].contains("= n != 0; assert"), "{}", texts_a[0]);
        assert!(
            texts_a[0].ends_with("\n//@assert 44 39 53 "),
            "{}",
            texts_a[0]
        );
        let b = "fn b(n: i64) -> i64 { assert(n > 1); return n; }";
        let c = b.replace("fn b", "fn c");
        let both = texts(&[b, &c]);
        assert_eq!(both[0], b);
        assert_eq!(both[1], format!("{c}\n//@assert 22 22 36 71 22 36 "));
    }

    #[test]
    fn the_line_of_the_level_moves_no_assert() {
        let source = b"fn f(n: i64) -> i64 { assert(n > 1); return n; }".to_vec();
        let own = places(&[source.clone()]);
        let at = |full| super::super::at_full_level(vec![source.clone()], full, &own);
        assert_eq!(at(false), [source.clone()]);
        assert!(at(true)[0].ends_with(b"\n//@assert 49 22 36 "));
    }

    #[test]
    fn a_program_cannot_write_the_line_itself() {
        let source = "fn f(n: i64) -> i64 { assert(n > 1); return n; }\n//@assert 22 1 2 ";
        assert_eq!(texts(&[source]), [format!("{source}\n//@assert 22 22 36 ")]);
    }
}
