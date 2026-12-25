// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the warning `push_alias` says holds on the way on which it stands. Names that one
//! branch joins are not joined in another one, and a way to a `continue` joins them at the top
//! of the next turn and not behind its branch.
//! Each line of a program here that has to be warned ends in `// warns`.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test push_words_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

const T: &str = "push_words_run";

/// The name of the program, its text and what it gives.
type Row = (&'static str, &'static str, i32);

const WARNED: &[Row] = &[
    (
        "joined_in_one_branch_and_read_behind_it",
        r#"import std.string;
fn label(kind: i64, name: String) -> i64 {
    let mut out: String = "ab";
    let mut n = 0;
    if kind == 0 {
        out = name;
    } else {
        n = 1;
    }
    let marked = string_push_byte(name, 33); // warns
    return string_len(out) * 10 + string_len(marked) + n;
}
fn main() -> i64 {
    let a = string_push_str(string_new(), "xyz");
    let b = string_push_str(string_new(), "xyz");
    return label(1, a) + label(0, b);
}
"#,
        69,
    ),
    (
        "joined_in_one_turn_for_the_other_branch",
        r#"import std.string;
fn label(name: String) -> i64 {
    let mut out: String = "ab";
    let mut n = 0;
    let mut i = 0;
    while i < 2 {
        if i == 0 {
            out = name;
        } else {
            let marked = string_push_byte(name, 33); // warns
            n = string_len(out) * 10 + string_len(marked);
        }
        i = i + 1;
    }
    return n;
}
fn main() -> i64 {
    return label(string_push_str(string_new(), "xyz"));
}
"#,
        44,
    ),
    (
        "joined_for_the_next_turn",
        r#"import std.string;
fn main() -> i64 {
    let mut cur: String = string_push_byte(string_new(), 97);
    let mut key: String = "";
    let mut i = 0;
    while i < 3 {
        i = i + 1;
        if i == 1 {
            key = cur;
            continue;
        }
        cur = string_push_byte(cur, 98); // warns
    }
    return string_len(key) * 10 + string_len(cur);
}
"#,
        33,
    ),
    (
        "joined_for_the_next_turn_through_a_name_of_the_loop",
        r#"import std.string;
fn main() -> i64 {
    let mut cur: String = string_push_byte(string_new(), 97);
    let mut key: String = "";
    let mut i = 0;
    while i < 3 {
        i = i + 1;
        if i == 1 {
            let t = cur;
            key = t;
            continue;
        }
        cur = string_push_byte(cur, 98); // warns
    }
    return string_len(key) * 10 + string_len(cur);
}
"#,
        33,
    ),
];

const QUIET: &[Row] = &[
    (
        "joined_in_the_other_branch",
        r#"import std.string;
fn label(kind: i64, name: String) -> i64 {
    let mut out: String = "ab";
    if kind == 0 {
        out = name;
    } else {
        let marked = string_push_byte(name, 33);
        return string_len(out) * 10 + string_len(marked);
    }
    return string_len(out);
}
fn main() -> i64 { return label(1, "xyz") + label(0, "xyz"); }
"#,
        27,
    ),
    (
        "joined_in_the_other_arm",
        r#"import std.string;
fn label(kind: i64, name: String) -> i64 {
    let mut out: String = "ab";
    let mut n = 0;
    match kind {
        0 => { out = name; }
        _ => {
            let marked = string_push_byte(name, 33);
            n = string_len(out) * 10 + string_len(marked);
        }
    }
    return n;
}
fn main() -> i64 { return label(1, "xyz") + label(0, "xyz"); }
"#,
        24,
    ),
    (
        "a_map_joined_in_the_other_branch",
        r#"import std.map;
fn pick(kind: i64) -> i64 {
    let mut a: map<i64, i64> = {};
    a.insert(1, 5);
    let mut b: map<i64, i64> = {};
    b.insert(1, 7);
    if kind == 0 {
        b = a;
    } else {
        a.insert(2, 6);
        return b.get(1) * 10 + a.len();
    }
    return b.len();
}
fn main() -> i64 { return pick(1) + pick(0); }
"#,
        73,
    ),
    (
        "joined_on_the_way_to_the_top_of_the_loop",
        r#"import std.string;
fn get(i: i64) -> String {
    if i == 0 { return "ab"; }
    return "abcd";
}
fn main() -> i64 {
    let mut prev: String = "";
    let mut n = 0;
    let mut i = 0;
    while i < 3 {
        let mut line: String = get(i);
        i = i + 1;
        if i == 1 {
            prev = line;
            continue;
        }
        line = string_push_byte(line, 98);
        n = n + string_len(prev) + string_len(line);
    }
    return n;
}
"#,
        14,
    ),
    (
        "taken_back_before_continue",
        r#"import std.string;
fn main() -> i64 {
    let mut cur: String = string_push_byte(string_new(), 97);
    let mut key: String = "";
    let mut i = 0;
    while i < 3 {
        i = i + 1;
        if i == 1 {
            key = cur;
            key = "kk";
            continue;
        }
        cur = string_push_byte(cur, 98);
    }
    return string_len(key) * 10 + string_len(cur);
}
"#,
        23,
    ),
    (
        "taken_back_before_break",
        r#"import std.string;
fn main() -> i64 {
    let mut cur: String = string_push_byte(string_new(), 97);
    let mut key: String = "";
    let mut i = 0;
    while i < 3 {
        i = i + 1;
        if i == 2 {
            key = cur;
            key = "kk";
            break;
        }
    }
    cur = string_push_byte(cur, 98);
    return string_len(key) * 10 + string_len(cur);
}
"#,
        22,
    ),
];

/// The lines of the `push_alias` warnings of `mindc check`, which exits 0 with them.
fn warned(stem: &str, src: &str) -> (Vec<usize>, String) {
    let (rc, out) = legs::check(T, stem, src);
    assert_eq!(rc, 0, "{stem}: {out}");
    (lines_of(".mind:", &out), out)
}

/// The lines of the `push_alias` warnings in `out` of the file that `file` ends.
fn lines_of(file: &str, out: &str) -> Vec<usize> {
    let line = |l: &str| -> Option<usize> {
        let (_, at) = l.split_once(file)?;
        at.split(':').next()?.parse().ok()
    };
    let ours = out.lines().filter(|l| l.ends_with("::push_alias]"));
    ours.map(|l| line(l).expect("a line number")).collect()
}

fn marked(src: &str) -> Vec<usize> {
    let lines = src.lines().enumerate();
    let lines = lines.filter(|(_, l)| l.ends_with("// warns"));
    lines.map(|(at, _)| at + 1).collect()
}

fn as_marked(rows: &[Row], some: bool) {
    let mut wrong = Vec::new();
    for (stem, src, value) in rows {
        let marked = marked(src);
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
fn a_push_that_a_second_name_reads_on_its_way_is_warned() {
    as_marked(WARNED, true);
}

#[test]
fn a_name_that_is_joined_on_another_way_is_not_named() {
    as_marked(QUIET, false);
}
