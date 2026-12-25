// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A comment at each position of a program: none is lost, and none leaves its block.

use super::fmt;
use libmind::parser::parse;

/// One program with each kind of block, and a comment text in a string and a character.
const PROGRAM: &str = r#"#[bimap]
enum E { A = "a//b", B, }
struct S { a: i64, pub b: [i64; 2], }
trait T { fn m(self) -> i64; }
impl T for S { fn m(self) -> i64 { self.a } }
extern "C" { fn puts(s: *const u8) -> i32; safe fn g(a: i64, ...); }
module inner { const C: i64 = 1; fn h() { } }
fn f(a: i64, b: i64) -> i64 {
    let mut x = [a, b + 1][0];
    x *= 3 + g(a, (b, 1));
    if a == '"' { x = 1; } else if b > 2 { x = 2 } else { x = 3; }
    while x < 10 { x += 1; }
    for i in 0..=9 { print(i, "it's // no"); }
    let c = |a; d: i64| -> i64 { a + d };
    match x { 1 => { a }, E.A if a > 1 => b, _ => S { a: 1, b: [1, 2] }.a, }
}
"#;

/// The offsets where a `// …` line can stand: between two tokens.
fn gaps(src: &str) -> Vec<usize> {
    let b = src.as_bytes();
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut quote = None;
    let mut gaps = Vec::new();
    for i in 1..b.len() {
        let (before, here) = (b[i - 1], b[i]);
        match quote {
            Some(q) if before == q => quote = None,
            Some(_) => {}
            // Every quote of the program opens a literal at a token start.
            None if matches!(before, b'"' | b'\'') => quote = Some(before),
            None => {}
        }
        if quote.is_none() && !(word(before) && word(here)) {
            gaps.push(i);
        }
    }
    gaps
}

#[test]
fn a_comment_at_each_position_stays() {
    let code = |text: &str| -> String {
        let lines = text.split_inclusive('\n');
        lines
            .filter(|l| !matches!(l.trim(), "" | "// note"))
            .collect()
    };
    let mut tried = 0;
    for at in gaps(PROGRAM) {
        let (head, tail) = PROGRAM.split_at(at);
        let text = format!("{head}// note\n{tail}");
        // A line end inside `..=` or after `return` is another text; those do not parse.
        if parse(&text).is_err() {
            continue;
        }
        tried += 1;
        let out = fmt(&text);
        assert_eq!(out.matches("// note").count(), 1, "at {at}:\n{out}");
        // A line end can end a statement, so the other text has one too.
        let plain = fmt(&format!("{head}\n{tail}"));
        assert_eq!(
            code(&out),
            code(&plain),
            "at {at}, the comment moved code:\n{text}"
        );
    }
    assert!(tried > 250, "only {tried} positions parse");
}

#[test]
fn a_comment_stays_before_the_member_it_describes() {
    let text = "// 0
struct S {
    // 1
    a: i64,

    // 2
    b: i64,
    // 3
}

enum E {
    // 4
    A,
    // 5
}

trait T {
    // 6
    fn m(self);
    // 7
}

extern \"C\" {
    // 8
    fn a();
    // 9
}

fn f(x: i64) {
    match x {
        // 10
        1 => 2,
        // 11
        _ => 3,
        // 12
    }
    if x {
        // 13
        a
        // 14
    } else if y {
        // 15
    } else {
        // 16
    }
    let c = |; | {
        // 17
        1
        // 18
    };
    // 19
}
// 20
";
    assert_eq!(fmt(text), text);
}
