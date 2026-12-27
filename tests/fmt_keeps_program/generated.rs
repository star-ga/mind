// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! 2,000 generated programs: the values are the same before and after `fmt`.
//!
//! The mic@3 image is not compared here: the lowering makes names from source offsets, so a
//! `for i` inside a `for i` gives another block order after a layout change (same value).

use std::collections::HashMap;

use libmind::eval;

use super::fmt;

/// A fixed sequence of numbers: each run makes the same programs.
struct Gen(u64);

impl Gen {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }

    fn pick(&mut self, of: &[&str]) -> String {
        of[self.below(of.len() as u64) as usize].to_string()
    }

    /// Blanks where the grammar has no use for a line end: any amount, a new line, a comment.
    fn gap(&mut self) -> String {
        self.pick(&["", "", " ", "   ", "\n", "\n  // note \"\n", "\t"])
    }

    fn expr(&mut self, depth: u64) -> String {
        if depth == 0 || self.below(5) == 0 {
            return self.pick(&[
                "a", "b", "x", "x", "7", "0x1F", "1_000", "'a'", "'\"'", "true", "3u8", "0b101",
                "12",
            ]);
        }
        let d = depth - 1;
        let g = self.gap();
        match self.below(13) {
            0..=5 => {
                let op = self.pick(&[
                    "+", "-", "*", "&", "|", "^", "+", "-", "==", "!=", "<", "<=", ">", ">=", "&&",
                    "||",
                ]);
                let (l, r) = (self.expr(d), self.expr(d));
                // A bit operator beside another one or beside arithmetic needs parentheses.
                match op.as_str() {
                    "&" | "|" | "^" => format!("(({l}) {op}{g} ({r}))"),
                    _ => format!("{l} {op}{g} {r}"),
                }
            }
            6 => format!(
                "{} {}{g}(({}) | 1)",
                self.expr(d),
                self.pick(&["/", "%"]),
                self.expr(d)
            ),
            7 => format!(
                "(({}) {} (({}) & 7))",
                self.expr(d),
                self.pick(&["<<", ">>"]),
                self.expr(d)
            ),
            8 => format!(
                "{}({g}{})",
                self.pick(&["", "-", "~", "i64", "u8", "i32"]),
                self.expr(d)
            ),
            9 => format!(
                "({}) as {}",
                self.expr(d),
                self.pick(&["i64", "u8", "i32", "u32"])
            ),
            10 => format!("h({g}{},{g}k={})", self.expr(d), self.expr(d)),
            11 => format!(
                "(if {} > {} {{ {} }}{g}else {{ {} }})",
                self.expr(d),
                self.expr(0),
                self.expr(d),
                self.expr(d)
            ),
            _ => format!(
                "(match ({}) & 3 {{ 0 => {}, 0x1 => {}, _ => {}{g} }})",
                self.expr(d),
                self.expr(d),
                self.expr(0),
                self.expr(d)
            ),
        }
    }

    fn statement(&mut self, depth: u64) -> String {
        let g = self.gap();
        let target = self.pick(&["x", "y"]);
        match self.below(if depth == 0 { 6 } else { 9 }) {
            0..=3 => {
                let op = self.pick(&["+", "-", "*", "&", "|", "^", ""]);
                format!("{target} {op}={g}{};", self.expr(3))
            }
            4 => format!(
                "{target} {}= ({}) & 7;",
                self.pick(&["<<", ">>"]),
                self.expr(2)
            ),
            5 => format!(
                "{target} {}= ({}) | 1;",
                self.pick(&["/", "%"]),
                self.expr(2)
            ),
            6 => {
                let (then, other) = (self.statement(depth - 1), self.statement(depth - 1));
                let link = self.pick(&["else {", "else if a > b {"]);
                format!("if {} {{ {then} }}{g}{link} {other} }}", self.expr(1))
            }
            7 => format!(
                "for i in 0..{}3 {{{g}{} }}",
                self.pick(&["", "="]),
                self.statement(depth - 1)
            ),
            _ => format!(
                "n = 0; loop {{ n += 1;{g}if n > 2 {{ break; }} {} }}",
                self.statement(depth - 1)
            ),
        }
    }

    fn program(&mut self) -> String {
        let count = 1 + self.below(4);
        let body: Vec<String> = (0..count).map(|_| self.statement(2)).collect();
        format!(
            "fn h(j: i64, k: i64) -> i64 {{ return j - k * 3; }}\n\
             fn f(a: i64, b: i64) -> i64 {{ let mut x: i64 = a; let mut y: i64 = b; \
             let mut n: i64 = 0; {} return x * 31 + y; }}\n",
            body.join(&self.gap())
        )
    }
}

/// `f` of two pairs in the tree evaluator, or the text of its error (a trap is a result too).
fn values(src: &str) -> [String; 2] {
    ["5, 9", "0 - 3, 1000"].map(|args| {
        let probe = format!("{src}\nlet probe: i64 = f({args})\n");
        let module = libmind::parser::parse(&probe).unwrap_or_else(|e| panic!("{e:?}\n{probe}"));
        let mut env: HashMap<String, i64> = HashMap::new();
        match eval::eval_module_value_with_env(&module, &mut env, None) {
            Ok(value) => format!("{value:?}"),
            Err(error) => format!("error: {error}"),
        }
    })
}

#[test]
fn a_generated_program_gives_the_same_values_after_fmt() {
    let mut random = Gen(0x9E37_79B9_7F4A_7C15);
    let mut results = std::collections::BTreeSet::new();
    for k in 0..2_000 {
        let src = random.program();
        let out = fmt(&src);
        let before = values(&src);
        assert_eq!(before, values(&out), "program {k}\n{src}\n---\n{out}");
        results.insert(before);
    }
    // The programs do different work: a generator that prints one program proves nothing.
    assert!(results.len() > 1_000, "only {} results", results.len());
    let is_error = |r: &&[String; 2]| r[0].starts_with("error");
    let errors = results.iter().filter(is_error).count();
    assert!(errors < 5, "{errors} kinds of error");
}
