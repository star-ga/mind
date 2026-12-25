// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A push changes its first argument in place and gives that value back. `mindc check` warns
//! (`push_alias`) where another name or place takes the result and the old name is read again.
//! Each line of a program here that has to be warned ends in `// warns`.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test push_result_name_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

const T: &str = "push_result_name_run";

/// Each place that takes the result beside its first argument, and the old name read again.
const PLACES: &str = r#"import std.string;
import std.vec;
import std.map;

struct Rec {
    text: String,
    n: i64,
}

fn forms() -> i64 {
    let mut base: String = string_new();
    base = string_push_byte(base, 97);
    let a = string_push_byte(base, 98); // warns
    let mut b: String = string_new();
    b = string_push_str(base, a); // warns
    let mut r = Rec { text: string_new(), n: 0 };
    r.text = string_push_i64(base, 7); // warns
    let s = Rec { text: string_push_byte(base, 99), n: 1 }; // warns
    let mut cells: array<String> = [string_new()];
    cells[0] = string_push_byte(base, 1); // warns
    let mut l = vec_new();
    let l2 = vec_push(l, 2); // warns
    let m = map_new();
    let m2 = map_insert(m, 1, 2); // warns
    let c = string_push_byte(r.text, 100); // warns
    let d = (string_push_byte(s.text, 101)); // warns
    print(string_len(s.text));
    return string_len(base) + string_len(r.text) + vec_len(l) + map_len(m) + r.n;
}

fn main() -> i64 {
    return forms();
}
"#;

/// The forms that are not warned. The last pair of `main` is warned: the check did run.
const QUIET: &str = r#"import std.string;

struct Rec {
    text: String,
    n: i64,
}

fn kept(p: String) -> String {
    return string_push_byte(p, 97);
}

fn quiet(n: i64) -> i64 {
    let mut s: String = string_new();
    s = string_push_byte(s, 97);
    let s = string_push_byte(s, 98);
    let mut r = Rec { text: string_new(), n: 0 };
    r.text = string_push_byte(r.text, 99);
    r.n = string_len(s);
    let w: String = string_new();
    let w1 = string_push_byte(w, 1);
    let w2 = string_push_byte(w1, 2);
    let lit = string_push_byte("ab", 3);
    let call = string_push_byte(string_new(), 4);
    let st: String = string_new();
    string_push_byte(st, 5);
    let k: String = string_new();
    let mut again: String = k;
    let k1 = string_push_byte(again, 6);
    again = string_new();
    let h: String = string_new();
    let h1 = string_push_byte(h, 7);
    let h: String = string_new();
    let q: String = string_new();
    if n > 0 {
        let q1 = string_push_byte(q, 8);
        return string_len(q1) + string_len(st) + string_len(again) + string_len(h);
    }
    let e: String = string_new();
    if n > 1 {
        let e1 = string_push_byte(e, 9);
        print(string_len(e1));
    } else {
        print(string_len(e));
    }
    let mut i: i64 = 0;
    while i < 3 {
        let f: String = string_new();
        let f1 = string_push_byte(f, 10);
        i = i + 1;
    }
    let mut g: String = string_new();
    for j in 0..3 {
        let g1 = string_push_byte(g, j);
        g = string_new();
    }
    return string_len(q) + r.n + string_len(r.text) + string_len(g);
}

fn main() -> i64 {
    let seen = string_push_byte(kept(string_new()), 1);
    let ctl: String = string_new();
    let twin = string_push_byte(ctl, 1); // warns
    return quiet(1) + string_len(seen) + string_len(ctl);
}
"#;

/// Loops, an inner block and a conditional assignment: a read can follow the push.
const FLOW: &str = r#"import std.string;

fn flow(n: i64) -> i64 {
    let outer: String = string_new();
    let mut i: i64 = 0;
    while i < 3 {
        let seen = string_push_byte(outer, 65); // warns
        i = i + 1;
    }
    let inner: String = string_new();
    let i1 = string_push_byte(inner, 1); // warns
    if n > 0 {
        print(string_len(inner));
    }
    let o: String = string_new();
    if n > 0 {
        let o1 = string_push_byte(o, 1); // warns
    }
    let mut late: String = string_new();
    let t1 = string_push_byte(late, 1); // warns
    if n > 5 {
        late = string_new();
    }
    let cond: String = string_new();
    let mut j: i64 = 0;
    while string_len(cond) < 2 {
        let c1 = string_push_byte(cond, 1); // warns
        j = j + 1;
    }
    return string_len(o) + string_len(late) + j;
}

fn main() -> i64 {
    return flow(1);
}
"#;

/// Another value under the same name: a `let` in a loop or a block, a name of a pattern and
/// the name of a `for`. The last push of `main` is warned: the check did run.
const SHADOWED: &str = r#"import std.string;
import std.vec;

fn main() -> i64 {
    let mut v = vec_new();
    v = vec_push(v, 5);
    let mut t = 0;
    for i in 0..2 {
        let v = vec_new();
        let w = vec_push(v, i);
        t = t + vec_len(w);
    }
    let mut s: String = string_new();
    s = string_push_byte(s, 65);
    if t > 0 {
        let s: String = string_new();
        let u = string_push_byte(s, 66);
        t = t + string_len(u);
    }
    let a = vec_new();
    let b = vec_push(a, 5);
    let r: Option<i64> = Some(6);
    let g = match r { Some(a) => a, None => 0 };
    for a in 0..3 { t = t + a; }
    let c = vec_new();
    let d = vec_push(c, 1); // warns
    return t + g + vec_len(v) + string_len(s) + vec_len(b) + vec_len(c) + vec_len(d);
}
"#;

/// `break` ends the way to the code behind the branch, not the way out of the loop, and
/// `continue` leads to the top of the loop.
const JUMPS: &str = r#"import std.vec;

fn quiet() -> i64 {
    let mut buf = vec_new();
    buf = vec_push(buf, 5);
    let mut out = vec_new();
    let mut n = 0;
    let mut i = 0;
    while i < 9 {
        if i == 2 {
            out = vec_push(buf, 33);
            break;
        }
        n = n + vec_len(buf);
        i = i + 1;
    }
    return n + vec_len(out);
}

fn behind(k: i64) -> i64 {
    let a = vec_new();
    let mut b = vec_new();
    while k > 0 {
        b = vec_push(a, 1); // warns
        break;
    }
    return vec_len(a) + vec_len(b);
}

fn top(k: i64) -> i64 {
    let c = vec_new();
    let mut d = vec_new();
    let mut i = 0;
    let mut n = 0;
    while i < k {
        i = i + 1;
        n = n + vec_len(c);
        if i > 1 {
            d = vec_push(c, 1); // warns
            continue;
        }
    }
    return n + vec_len(d);
}

fn main() -> i64 {
    return quiet() + behind(1) + top(3);
}
"#;

/// A function of the program with the name of a push.
const OWN: &str = r#"import std.string;

fn vec_push(v: i64, x: i64) -> i64 {
    return v + x;
}

fn main() -> i64 {
    let v: i64 = 1;
    let w = vec_push(v, 2);
    let base: String = string_new();
    let a = string_push_byte(base, 97); // warns
    return v + w + string_len(base);
}
"#;

/// The push written with its module and with the alias of an import.
const ALIAS: &str = r#"import std.string as text;

fn main() -> i64 {
    let one: String = text.string_new();
    let a = text.string_push_byte(one, 97); // warns
    let two: String = string.string_new();
    let b = string.string_push_byte(two, 98); // warns
    return string_len(one) + string_len(two);
}
"#;

/// Two pushes into one text: three names, one value.
const TWO_NAMES: &str = r#"import std.string;

pub fn main() -> i64 {
    let mut base = string_new();
    base = string_push_byte(base, 97);
    let x = string_push_byte(base, 48); // warns
    let y = string_push_byte(base, 49); // warns
    print(string_len(base));
    return 0;
}
"#;

/// The lines of `push_alias` warnings of `mindc check`, which exits 0 with them, and its output.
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

fn marked(src: &str) -> Vec<usize> {
    let lines = src.lines().enumerate();
    let lines = lines.filter(|(_, l)| l.ends_with("// warns"));
    lines.map(|(i, _)| i + 1).collect()
}

fn as_marked(stem: &str, src: &str) -> String {
    let (lines, out) = warned(stem, src);
    assert!(!marked(src).is_empty(), "{stem}: nothing is marked");
    assert_eq!(lines, marked(src), "{stem}: {out}");
    out
}

#[test]
fn each_place_that_takes_the_result_is_warned() {
    let out = as_marked("places", PLACES);
    for words in [
        "changes `base` itself; write string_slice(base, 0, string_len(base)) for a copy",
        "changes `r.text` itself; write string_slice(r.text, 0, string_len(r.text)) for a copy",
        "changes `l` itself; both names mean one list",
        "changes `m` itself; both names mean one map",
    ] {
        assert!(out.contains(words), "no `{words}` in: {out}");
    }
}

#[test]
fn a_result_that_no_second_name_holds_is_not_warned() {
    as_marked("quiet", QUIET);
}

#[test]
fn a_read_that_can_follow_the_push_is_found() {
    as_marked("flow", FLOW);
}

#[test]
fn another_value_under_the_same_name_is_not_warned() {
    as_marked("shadowed", SHADOWED);
}

#[test]
fn break_and_continue_end_a_way_as_return_does() {
    as_marked("jumps", JUMPS);
}

#[test]
fn a_function_of_the_program_is_no_push() {
    as_marked("own", OWN);
}

#[test]
fn a_qualified_name_and_an_alias_are_the_push() {
    as_marked("alias", ALIAS);
}

/// The warning refuses nothing: the program builds, and both pushes went into `base`.
#[test]
fn the_warned_program_runs_with_one_text() {
    as_marked("two_names", TWO_NAMES);
    let src = TWO_NAMES.replace("return 0;", "return string_len(base);");
    if let Some(code) = legs::mlir_exit(T, "two_names_run", &src) {
        assert_eq!(code, 3);
    }
}

/// The example of the docs, `base` "ab" and `copy` "abc". The native lane does not take
/// `string_slice` yet: it refuses the program by name.
const DOCS_EXAMPLE: &str = r#"import std.string;

fn main() -> i64 {
    let mut base: String = "";
    base = string_push_byte(base, 'a');
    let same = string_push_byte(base, 'b'); // warned: `same` and `base` are one text
    let copy = string_slice(base, 0, string_len(base));
    string_push_byte(copy, 'c'); // changes `copy` alone
    return string_len(base) * 10 + string_len(copy);
}
"#;

#[test]
fn the_example_of_the_docs_gives_23() {
    if let Some(code) = legs::mlir_exit(T, "docs_example", DOCS_EXAMPLE) {
        assert_eq!(code, 23);
    }
    match legs::native(T, "docs_example_native", DOCS_EXAMPLE) {
        legs::Native::Ran(code) => assert_eq!(code, 23),
        legs::Native::Refused(_) => {}
        legs::Native::Failed(why) => panic!("{why}"),
    }
}
