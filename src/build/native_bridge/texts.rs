// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The texts of a program as the lane and the native compiler read them.
//!
//! The MLIR route writes some rules into its tree; here they are written into the text. A failing
//! `assert` names its place in its own file, and the compiler reads one text of all files. So when a
//! place moved, the last line of the text gives the places (`nbat_places` in
//! `examples/mindc_mind/nb_assert.mind`): `//@assert ` and three numbers for each `assert`, its start
//! in the program text, then its start and its end in its own file. The `assert`s of the std modules
//! outside of the seed (`StdAsserts`) have rows too: their first number is `STD_BASE` and the start in
//! the text of std.

use super::{alloc_guard, open_host, truth_places};
use crate::ast::{Node, Span};
use crate::build::native_image::compose_user_region;
use crate::parser::one_parse;

const LINE: &str = "//@assert ";

/// `nbat_std_base` of the compiler.
const STD_BASE: usize = 1 << 32;

/// The `assert`s of the std modules behind the first `seed` ones, in their own files.
pub(super) struct StdAsserts {
    seed: usize,
    own: Vec<Vec<Span>>,
}

impl StdAsserts {
    /// Read before a repair makes one of `texts` longer.
    pub(super) fn of(texts: &[Vec<u8>], seed: usize) -> Self {
        let own = texts[seed..].iter().map(|text| asserts(text)).collect();
        Self { seed, own }
    }

    /// The three numbers of each one, when `texts` are the texts of the build.
    fn rows(&self, texts: &[Vec<u8>]) -> Vec<[usize; 3]> {
        let mut rows = Vec::new();
        let mut first = texts[..self.seed]
            .iter()
            .map(|t| t.len() + 1)
            .sum::<usize>();
        for (text, own) in texts[self.seed..].iter().zip(&self.own) {
            if !own.is_empty() {
                let row = |(now, own): (Span, &Span)| {
                    [STD_BASE + first + now.start(), own.start(), own.end()]
                };
                rows.extend(asserts(text).into_iter().zip(own).map(row));
            }
            first += text.len() + 1;
        }
        rows
    }
}

/// `sources` as the MLIR build means them, and the refusal of a number at the place of a `bool`.
/// `written` are the files of the composed sources, `places` those of their `assert`s.
pub(super) fn of(
    sources: Vec<Vec<u8>>,
    written: &[(String, usize)],
    lane_v1: bool,
    places: &Places,
) -> (Vec<Vec<u8>>, Option<String>) {
    let (sources, number_in_bool) = truth_places::route(sources, written);
    let sources = alloc_guard::number_fns::route(sources);
    let mut sources = alloc_guard::route_dynamic_sizes(sources, lane_v1);
    open_host::host_open_errors(&mut sources);
    note(&mut sources, places);
    (sources, number_in_bool)
}

/// Where each `assert` of a build stands in its own file.
pub(super) struct Places {
    program: Vec<Span>,
    std: Vec<[usize; 3]>,
}

impl Places {
    /// `sources` are the files as written, `std` the `assert`s of `std_texts`, the texts of the build.
    pub(super) fn of(sources: &[Vec<u8>], std: &StdAsserts, std_texts: &[Vec<u8>]) -> Self {
        let program = sources.iter().flat_map(|s| asserts(s)).collect();
        let std = std.rows(std_texts);
        Self { program, std }
    }
}

/// The place of each `assert` of `text`, in source order.
fn asserts(text: &[u8]) -> Vec<Span> {
    let text = std::str::from_utf8(text).unwrap_or("");
    let tree = text.contains("assert").then(|| one_parse::parse(text));
    let mut found = Vec::new();
    for item in tree.iter().flatten().flat_map(|tree| &tree.0.items) {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            if let Node::Assert { span, .. } = node {
                found.push(*span);
            }
        });
    }
    found
}

/// The line of the places, when an `assert` moved, when std has one, or when the program itself has
/// such a line.
pub(super) fn note(sources: &mut [Vec<u8>], places: &Places) {
    let region = compose_user_region(sources);
    let now = asserts(&region);
    let line = region.windows(LINE.len()).any(|w| w == LINE.as_bytes());
    let needed = line || now != places.program || !places.std.is_empty();
    let Some(last) = sources.last_mut().filter(|_| needed) else {
        return;
    };
    let rows = now.iter().zip(&places.program).map(|(now, own)| {
        let (start, end) = (own.start(), own.end());
        format!("{} {start} {end} ", now.start())
    });
    let std = places
        .std
        .iter()
        .map(|[at, start, end]| format!("{at} {start} {end} "));
    let rows: String = rows.chain(std).collect();
    last.extend_from_slice(format!("\n{LINE}{rows}").as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(sources: &[&str]) -> Vec<String> {
        let bytes: Vec<Vec<u8>> = sources.iter().map(|s| s.as_bytes().to_vec()).collect();
        let places = Places::of(&bytes, &StdAsserts::of(&[], 0), &[]);
        let (texts, _) = of(bytes, &[("a.mind".to_string(), 0)], true, &places);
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

    /// The parses of the steps up to the admission for `text`, and what they hand to it.
    #[cfg(feature = "cross-module-imports")]
    fn steps(text: &str) -> (usize, Vec<Vec<u8>>, String) {
        use crate::parser::one_parse::tests::MADE;
        let (before, path) = (MADE.get(), std::path::Path::new("a.mind"));
        let resolved =
            crate::build::native_scope::resolve_native_sources(path, text.as_bytes(), "cpu");
        let (set, scope) = resolved.expect("one file");
        assert!(scope.is_none());
        set.warn_inactive_directives();
        let parts = super::super::std_parts::of(&set, &[], &[]).expect("std");
        assert!(parts.is_empty(), "the program imports nothing");
        let source = vec![text.as_bytes().to_vec()];
        let places = Places::of(&source, &StdAsserts::of(&[], 0), &[]);
        let (sources, refusal) = of(source, &[("a.mind".to_string(), 0)], true, &places);
        assert_eq!(refusal, None);
        let region = String::from_utf8(compose_user_region(&sources)).unwrap();
        let module = one_parse::take(&region).expect("the text parses");
        (MADE.get() - before, sources, format!("{module:?}"))
    }

    /// Each text is parsed one time, and the steps give what they give without a kept tree.
    // Mutants: `parse` asks no kept tree; the text of a tree is not compared.
    #[cfg(feature = "cross-module-imports")]
    #[test]
    fn the_steps_in_front_of_the_admission_parse_a_text_one_time() {
        let same = "fn f(n: i64) -> bool { assert(n > 1); return n > 2; }\n\
                    fn main() -> i64 { return 0; }";
        let routed = "fn f(n: i64) -> i64 { let b: bool = n; assert(b); return __mind_alloc(n); }";
        for (text, kept, alone) in [(same, 1, 8), (routed, 4, 10)] {
            let (many, sources, module) = steps(text);
            assert_eq!(many, alone, "the control, without a kept tree: {text}");
            let open = one_parse::Kept::open();
            let (few, kept_sources, kept_module) = steps(text);
            drop(open);
            assert_eq!(few, kept, "{text}");
            assert_eq!((kept_sources, kept_module), (sources, module), "{text}");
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
    fn an_assert_of_a_std_module_outside_of_the_seed_has_a_row() {
        let bytes = |texts: [&str; 3]| texts.map(|t| t.as_bytes().to_vec());
        let text = "fn b(n: i64) -> i64 { assert(n > 1); return n; }";
        let std = bytes(["fn s() { assert(1 > 0); }", "fn t() {}", text]);
        let asserts = StdAsserts::of(&std, 1);
        let program = vec![b"fn main() {}".to_vec()];
        let longer = bytes([
            "fn s() { assert(1 > 0); }",
            "fn t() {}",
            &format!(" {text}"),
        ]);
        let files = [("a.mind".to_string(), 0)];
        let places = Places::of(&program, &asserts, &longer);
        let (texts, _) = of(program, &files, true, &places);
        let at = STD_BASE + 26 + 10 + 1 + 22;
        let expected = format!("fn main() {{}}\n//@assert {at} 22 36 ");
        assert_eq!(String::from_utf8_lossy(&texts[0]), expected);
    }

    #[test]
    fn the_line_of_the_level_moves_no_assert() {
        let source = b"fn f(n: i64) -> i64 { assert(n > 1); return n; }".to_vec();
        let own = Places::of(&[source.clone()], &StdAsserts::of(&[], 0), &[]);
        let at = |full| super::super::at_full_level(vec![source.clone()], full, &own);
        assert_eq!(at(false), [source.clone()]);
        assert!(at(true)[0].ends_with(b"\n//@assert 49 22 36 "));
        // The last line counts, so the one of the level has the rows of std too.
        let std = [b"fn s() { assert(1 > 0); }".to_vec()];
        let own = Places::of(&[source.clone()], &StdAsserts::of(&std, 0), &std);
        let row = format!("\n//@assert 49 22 36 {} 9 23 ", STD_BASE + 9);
        assert!(super::super::at_full_level(vec![source], true, &own)[0].ends_with(row.as_bytes()));
    }

    #[test]
    fn a_program_cannot_write_the_line_itself() {
        let source = "fn f(n: i64) -> i64 { assert(n > 1); return n; }\n//@assert 22 1 2 ";
        assert_eq!(texts(&[source]), [format!("{source}\n//@assert 22 22 36 ")]);
    }
}
