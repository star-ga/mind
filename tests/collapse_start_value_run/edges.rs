// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The edges of a loop with `#[collapse]`: bounds whose distance passes the largest `i64`, the
//! place at the end of a body, constant bounds near the end of the type, and the widths and traps
//! that the evaluator of a map does not hold. The expected numbers are worked out by hand.
//!
//! Faults that turn a row red: a signed half of the rounds (`distances`), no empty loop behind a
//! replacement (`the_end_of_a_body_has_no_value_of_the_loop`), `u64` allowed in a map or no
//! width of a callee in `src/opt/collapse/proof.rs` (`the_map_holds_i64`), a wrapping division in
//! `eval_const_i64` (`a_quotient_that_wraps_stays`), an `if` without `else` that has a value and an
//! absolute value of the least number (`the_evaluator_says_why_it_has_no_value`).

use super::{TARGET, legs, prints, ran};
use libmind::ast::Node;
use libmind::opt::comptime::{CtFnTable, Q16Outcome, iterate_user_fixed_point};

/// The rounds are 64 bits without a sign, also between signed bounds.
#[test]
fn distances() {
    let src = "fn sum(lo: i64, hi: i64) -> i64 { let mut s: i64 = 0; #[collapse] for i in lo..hi { s = s + i } s }
fn to3(lo: i64) -> i64 { let mut s: i64 = 0; #[collapse] for i in lo..3 { s = s + i } s }
fn line(lo: i64, hi: i64) -> i64 { let mut s: i64 = 0; #[collapse] for i in lo..hi { s = s + (3 * i + 5) } s }
fn count(lo: i64, hi: i64) -> i64 { let mut s: i64 = 0; #[collapse] for i in lo..hi { s = s + 1 } s }
fn power(r: i64, lo: i64, hi: i64) -> i64 { let mut s: i64 = 1; #[collapse] for i in lo..hi { s = s * r } s }
fn usum(lo: u64, hi: u64) -> u64 { let mut s: u64 = 0; #[collapse] for i in lo..hi { s = s + i } s }
fn from0(hi: u64) -> u64 { let mut s: u64 = 0; #[collapse] for i in 0..hi { s = s + i } s }
fn upower(r: u64, hi: u64) -> u64 { let mut s: u64 = 1; #[collapse] for i in 0..hi { s = s * r } s }
pub fn main() -> i64 {
    let max: i64 = 9223372036854775807; let min: i64 = 0 - max - 1;
    print(to3(min + 2)); print(sum(min + 2, 2)); print(sum(min, max)); print(count(min, max));
    print(line(0 - 4, max)); print(sum(max, min)); print(sum(min + 2, min + 5));
    print(power(3, min + 1, 2)); print(power(5, min, max)); print(power(7, 0 - 7, max)); print(power(7, 2, 1));
    let top: u64 = 18446744073709551615;
    print(usum(0, top) as i64); print(from0(top) as i64); print(upower(3, top) as i64); print(upower(3, 4) as i64);
    0
}
";
    prints(
        "distances",
        src,
        "-4611686018427387902 -4611686018427387904 1 -1 \
         4611686018427387892 0 -9223372036854775799 \
         3 -3689348814741910323 117649 1 \
         -9223372036854775807 -9223372036854775807 -6148914691236517205 81",
    );
}

/// A body that ends in a loop has no value of the loop. With a result type that end is a warning and
/// a read of such a call is refused, for the marked loop as for the plain one; where the program is
/// accepted both give the same.
#[test]
fn the_end_of_a_body_has_no_value_of_the_loop() {
    let shapes = [
        (
            "sum",
            "(n: i64) -> i64 { let mut s: i64 = 0; @for i in 0..n { s = s + 1 } }",
        ),
        (
            "from",
            "(n: i64) -> i64 { let mut s: i64 = 0; @for i in n..99 { s = s + i } }",
        ),
        (
            "power",
            "(n: i64) -> i64 { let mut s: i64 = 1; @for i in 0..n { s = s * 3 } }",
        ),
        (
            "fixed",
            "(n: i64) -> i64 { let mut s: i64 = 1; @for i in 0..99 { s = s / 2 } }",
        ),
        (
            "branch",
            "(n: i64) -> i64 { let mut s: i64 = 0; if n > 0 { @for i in 0..n { s = s + 1 } } else { 5 } }",
        ),
        (
            "other",
            "(n: i64) -> i64 { let mut s: i64 = 0; if n < 0 { 5 } else { @for i in 0..n { s = s + 1 } } }",
        ),
        (
            "behind",
            "(n: i64) -> i64 { let mut s: i64 = 0; three(n); @for i in 0..17 { s = s + 1 } }",
        ),
        (
            "early",
            "(n: i64) -> i64 { let mut s: i64 = 0; @for i in 0..n { s = s + 1 } let t: i64 = s; s = t }",
        ),
        (
            "block",
            "(n: i64) -> i64 { let mut s: i64 = 0; { @for i in 0..n { s = s + 1 } } }",
        ),
        (
            "arm",
            "(n: i64) -> i64 { let mut s: i64 = 0; match n { 17 => { @for i in 0..n { s = s + 1 } } _ => { 5 } } }",
        ),
        (
            "inside",
            "(n: i64) -> i64 { let mut s: i64 = 0; for j in 0..3 { @for i in 0..n { s = s + 1 } } s }",
        ),
    ];
    let head = "trait Go { fn go(self) -> i64 }\nfn three(n: i64) -> i64 { n * 3 }\n";
    let (mut ends, mut src, mut calls) = (head.to_string(), head.to_string(), String::new());
    let (mut refused, mut reads) = (Vec::new(), String::new());
    for (kind, mark) in [("plain", ""), ("marked", "#[collapse] ")] {
        let method = |end: &str| {
            format!(
                "struct S{kind} {{ n: i64 }}\nimpl Go for S{kind} {{ fn go(self) -> i64 {{ let n = self.n; let mut s: i64 = 0; {mark}for i in 0..n {{ s = s + 1 }}{end} }} }}\n"
            )
        };
        ends += &method("");
        src += &method(" s");
        refused.push(format!("s{kind}_go"));
        reads += &format!(
            "let v{kind} = S{kind} {{ n: 17 }}; let g{kind}: i64 = v{kind}.go(); print(g{kind}); "
        );
        for (name, body) in shapes {
            let body = body.replace('@', mark);
            // These are accepted as they stand: `inside` ends in `s`, and in the three others
            // one branch gives 5. A marked one gives what the plain one gives.
            let twin = if matches!(name, "branch" | "other" | "arm" | "inside") {
                body.clone()
            } else {
                refused.push(format!("{kind}_{name}"));
                reads += &format!("print({kind}_{name}(17)); ");
                ends += &format!("fn {kind}_{name}{body}\n");
                format!("{}; s }}", &body[..body.len() - 2])
            };
            src += &format!("fn {kind}_{name}{twin}\n");
            calls += &format!("print({kind}_{name}(17)); ");
        }
        calls += &format!(
            "let v{kind} = S{kind} {{ n: 17 }}; let g{kind}: i64 = v{kind}.go(); print(g{kind}); "
        );
    }
    let (status, text) = legs::check(TARGET, "ends", &ends);
    assert_eq!(status, 0, "{text}");
    for name in &refused {
        let want = format!("the function `{name}` can come to its end without a value");
        let named = text
            .lines()
            .any(|l| l.contains(&want) && l.contains("no_value]"));
        assert!(named, "{name}: {text}");
    }
    let read = format!("{ends}pub fn main() -> i64 {{ {reads} 0 }}\n");
    let (status, text) = legs::check(TARGET, "ends_read", &read);
    assert_eq!(status, 1, "{text}");
    for name in &refused {
        let want = format!("no value is read here: the function `{name}` ");
        let named = text
            .lines()
            .any(|l| l.contains(&want) && l.contains("E2001]"));
        assert!(named, "{name}: {text}");
    }
    src += &format!("pub fn main() -> i64 {{ {calls} 0 }}\n");
    let row = "17 4715 129140163 0 0 0 17 17 17 0 51 17";
    prints("values", &src, &format!("{row} {row}"));
}

/// Constant bounds whose sum or distance overflows are an error; a power needs the distance only.
#[test]
fn constant_bounds_near_the_end_of_the_type() {
    let src = "pub fn main() -> i64 {
    let mut a: i64 = 0; #[collapse] for i in 4611686018427387900..4611686018427387904 { a = a + i } print(a);
    let mut d: i64 = 1; #[collapse] for i in 9223372036854775800..9223372036854775807 { d = d * 2 } print(d);
    0
}
";
    prints("near", src, "-10 128");
    let far = "-9223372036854775807..9223372036854775807";
    for (stem, range, step, code) in [
        ("far", far, "x + i", "E2201"),
        ("farther", far, "x * 3", "E2202"),
        (
            "far_sum",
            "9223372036854775800..9223372036854775807",
            "x + i",
            "E2201",
        ),
        (
            "lowest",
            "-9223372036854775807..-9223372036854775800",
            "x + 1",
            "E2201",
        ),
    ] {
        let src = format!(
            "pub fn f() -> i64 {{ let mut x: i64 = 1; #[collapse] for i in {range} {{ x = {step} }} x }}\n"
        );
        let (status, text) = legs::check(TARGET, stem, &src);
        assert_eq!(status, 1, "{stem}: {text}");
        let named = text.contains(code) && !text.contains("runs as written");
        assert!(named, "{stem}: {text}");
    }
}

/// A map over another type than `i64` runs: `u64` divides without a sign, and a function with a
/// parameter or a result of another width cuts its value.
#[test]
fn the_map_holds_i64() {
    let src = "fn above(x: u64) -> i64 { if x > 5 { 9 } else { 2 } }
fn low(x: i64) -> u8 { if x > 5 { (299 + x - x) as u8 } else { 2 } }
pub fn main() -> i64 {
    let mut a: u64 = 5; #[collapse] for i in 0..100 { a = (a - 9) / 3 } print(a as i64);
    let mut b: i64 = -1; #[collapse] for i in 0..100 { b = above(b) } print(b);
    let mut c: i64 = 7; #[collapse] for i in 0..100 { c = low(c) } print(c);
    0
}
";
    // 299 mod 256 is 43, and 43 is above 5 again.
    prints("holds", src, "587830499 9 43");
}

/// The evaluator of a map computes with a sign, so a function that takes `usize` runs: the plain
/// loop alone says what the type does with a number below 0.
#[test]
fn a_map_over_usize_runs() {
    let src = "fn above(x: usize) -> i64 { if x > 5 { 9 } else { 2 } }
fn marked() -> i64 { let mut b: i64 = -1; #[collapse] for i in 0..99 { b = above(b) } b }
fn plain() -> i64 { let mut b: i64 = -1; for i in 0..99 { b = above(b) } b }
pub fn main() -> i64 { print(marked() - plain()); 0 }
";
    prints("usize", src, "0");
    let (_, text) = legs::check(TARGET, "usize", src);
    assert!(text.contains("the loop runs as written"), "{text}");
}

/// An `if` without `else` has no value, and the least number has no absolute value.
#[test]
fn the_evaluator_says_why_it_has_no_value() {
    let src = "fn open(x: i64) -> i64 { if x < 5 { 3 } }
fn closed(x: i64) -> i64 { if x < 5 { 3 } else { 4 } }
fn least(x: i64) -> i64 { 0 - 9223372036854775807 - 1 }
";
    let module = libmind::parser::parse(src).expect("three functions");
    let mut table = CtFnTable::new();
    for item in &module.items {
        if let Node::FnDef(f, _) = item {
            let names = f.params.iter().map(|param| param.name.clone()).collect();
            table.insert(f.name.clone(), (names, f.body.clone()));
        }
    }
    let outcome = |name: &str| {
        let call = format!("fn f(x: i64) -> i64 {{ {name}(x) }}");
        let call = libmind::parser::parse(&call).expect("a call");
        let Node::FnDef(f, _) = &call.items[0] else {
            panic!("a function")
        };
        iterate_user_fixed_point(&f.body[0], "x", &table, 1, 100)
    };
    assert!(matches!(outcome("open"), Q16Outcome::Unheld));
    assert!(matches!(outcome("closed"), Q16Outcome::Fixed(3)));
    assert!(matches!(outcome("least"), Q16Outcome::Unheld));
}

/// A constant bound or start value whose division traps stays in the program and traps there.
#[test]
fn a_quotient_that_wraps_stays() {
    for (stem, op, half) in [("quotient", '/', "-18014398509481984"), ("rest", '%', "0")] {
        let least = format!("(-9223372036854775807 - 1) {op} (0 - 1)");
        let bound =
            format!("let mut s: i64 = 0; #[collapse] for i in 0..({least}) {{ s = s + 1 }}");
        let start = format!("let mut s: i64 = {least}; #[collapse] for i in 0..9 {{ s = s / 2 }}");
        for (place, body, end) in [("bound", bound, "0"), ("start", start, half)] {
            let src = format!("pub fn main() -> i64 {{ print(7); {body} print(s); 0 }}\n");
            let name = format!("{stem}_{place}");
            let Some(got) = ran(&name, &src) else { return };
            assert_eq!(got, (format!("7 {end}"), 0), "{name}");
        }
    }
}

/// A marked loop in a place that is not rewritten runs, and `mindc check` says so.
#[test]
fn the_check_names_a_loop_in_another_place() {
    let mark = "#[collapse] for i in 0..n { s = s + 1 }";
    let arm = format!(
        "fn f(n: i64) -> i64 {{ let mut s: i64 = 0; match n {{ 17 => {{ {mark} }} _ => {{ s = 5 }} }} s }}"
    );
    let value =
        format!("fn f(n: i64) -> i64 {{ let mut s: i64 = 0; let y: i64 = {{ {mark} s }}; y }}");
    let method = format!(
        "trait T {{ fn go(self) -> i64 }}\nstruct S {{ n: i64 }}\nimpl T for S {{ fn go(self) -> i64 {{ let n = self.n; let mut s: i64 = 0; {mark} s }} }}\nfn f(n: i64) -> i64 {{ let v = S {{ n: n }}; let g: i64 = v.go(); g }}"
    );
    for (stem, place) in [("arm", arm), ("value", value), ("method", method)] {
        let src = format!("{place}\npub fn main() -> i64 {{ print(f(17)); 0 }}\n");
        let (status, text) = legs::check(TARGET, &format!("place_{stem}"), &src);
        assert_eq!(status, 0, "{stem}: {text}");
        assert_eq!(text.matches("runs as written").count(), 1, "{stem}: {text}");
        prints(&format!("run_{stem}"), &src, "17");
    }
}
