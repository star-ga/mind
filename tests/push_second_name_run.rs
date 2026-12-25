// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `let before = s;` gives a text a second name and copies nothing, and a function that pushes
//! into its parameter changes the text of its caller. The warning `push_alias` stands at such a
//! push where the other name is read behind it, and at no push that changes one name alone.
//! Each line of a program here that has to be warned ends in `// warns`.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test push_second_name_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

const T: &str = "push_second_name_run";

/// The name of the program, its text and what it gives.
type Row = (&'static str, &'static str, i32);

const WARNED: &[Row] = &[
    (
        "helper_with_an_own_name",
        r#"fn pad(s: string, n: i64) -> string {
    if s.len() >= n { return s; }
    let mut out = s;
    while out.len() < n {
        out = string_push_byte(out, 32);
    }
    return out;
}
fn main() -> i64 {
    let name = string_push_str(string_new(), "abc");
    let cell = pad(name, 8); // warns
    return name.len() * 10 + cell.len();
}
"#,
        88,
    ),
    (
        "helper_that_gives_a_number",
        r#"fn width(s: string) -> i64 {
    let t = string_push_byte(s, 46);
    return t.len();
}
fn main() -> i64 {
    let a = string_push_str(string_new(), "abc");
    let w = width(a); // warns
    return a.len() * 10 + w;
}
"#,
        44,
    ),
    (
        "helper_of_a_map",
        r#"fn count(m: Map, k: i64) -> Map {
    return map_insert(m, k, 1);
}
fn main() -> i64 {
    let a = map_new();
    let b = count(a, 3); // warns
    return a.len() * 10 + b.len();
}
"#,
        11,
    ),
    (
        "joined_on_the_way_out_of_a_loop",
        r#"fn main() -> i64 {
    let mut cur = string_new();
    let mut key = string_new();
    let mut i = 0;
    while i < 3 {
        if i == 2 { key = cur; break; }
        cur = string_push_byte(cur, 97);
        i = i + 1;
    }
    cur = string_push_byte(cur, 98); // warns
    return key.len() * 10 + cur.len();
}
"#,
        33,
    ),
];

const QUIET: &[Row] = &[
    (
        "helper_with_a_copy",
        r#"fn dot(s: string) -> string {
    s = string_slice(s, 0, string_len(s));
    s = string_push_byte(s, 46);
    return s;
}
fn main() -> i64 {
    let a = string_push_str(string_new(), "abc");
    let b = dot(a);
    return a.len() * 10 + b.len();
}
"#,
        34,
    ),
    (
        "helper_with_the_copy_of_another",
        r#"fn trim(s: string) -> string {
    return string_slice(s, 1, string_len(s));
}
fn clean(s: string) -> string {
    s = trim(s);
    s = string_push_str(s, "...");
    return s;
}
fn main() -> i64 {
    let a = string_push_str(string_new(), " a");
    let b = clean(a);
    return a.len() * 10 + b.len();
}
"#,
        24,
    ),
    (
        "two_texts_from_one_constant",
        r#"const PREFIX: string = "id_";
fn main() -> i64 {
    let mut a: string = PREFIX;
    a = string_push_byte(a, 65);
    let mut b: string = PREFIX;
    b = string_push_byte(b, 66);
    return a.len() * 10 + b.len();
}
"#,
        44,
    ),
    (
        "joined_at_the_end_of_the_loop",
        r#"fn main() -> i64 {
    let mut cur = string_new();
    let mut key = string_new();
    let mut i = 0;
    while i < 5 {
        if i == 2 { key = cur; break; }
        cur = string_push_byte(cur, 97);
        i = i + 1;
    }
    return key.len();
}
"#,
        2,
    ),
];

/// The lines of the `push_alias` warnings of `mindc check`, which exits 0 with them.
fn warned(stem: &str, src: &str) -> (Vec<usize>, String) {
    let (rc, out) = legs::check(T, stem, src);
    assert_eq!(rc, 0, "{stem}: {out}");
    let line = |l: &str| -> Option<usize> {
        let (_, at) = l.split_once(".mind:")?;
        at.split(':').next()?.parse().ok()
    };
    let ours = out.lines().filter(|l| l.ends_with("::push_alias]"));
    let lines = ours.map(|l| line(l).expect("a line number")).collect();
    (lines, out)
}

fn as_marked(rows: &[Row], some: bool) {
    let mut wrong = Vec::new();
    for (stem, src, value) in rows {
        let lines = src.lines().enumerate();
        let marked = lines.filter(|(_, l)| l.ends_with("// warns"));
        let marked: Vec<usize> = marked.map(|(at, _)| at + 1).collect();
        assert_eq!(!marked.is_empty(), some, "{stem}: the marks of the program");
        let (lines, out) = warned(stem, src);
        if lines != marked {
            wrong.push(format!(
                "{stem}: marked {marked:?}, warned {lines:?}: {out}"
            ));
        }
        let code = legs::mlir_exit(T, stem, src);
        if code.is_some_and(|code| code != *value) {
            wrong.push(format!("{stem}: {code:?} and not {value}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_push_that_a_second_name_reads_is_warned() {
    as_marked(WARNED, true);
}

#[test]
fn a_push_into_a_text_of_its_own_is_not_warned() {
    as_marked(QUIET, false);
}
