// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `//` is a comment only where the language reads one: not in a string, on whichever line
//! of it, not in a character literal, and not in the `/* .. */` of an `invariant` block.
//! One scan of the source decides that for the parser, the formatter and the lint rules.
//!
//! Mutants that turn this file red: start each line outside of a string; drop the character
//! literal from the scan; read a quote of a bare `invariant` field as the start of a string;
//! let a quote that nothing closes hide a `//` there; read `'"'` in the braces of a field as a
//! character literal.
//!
//! Gate: `cargo test --no-default-features --features std-surface --test comment_scan`

#![cfg(feature = "std-surface")]

use libmind::ast::{Literal, Node};
use libmind::fmt::format_source;
use libmind::parser::{TriviaKind, parse, parse_with_trivia};
use libmind::project::MindcraftFormatConfig;

#[derive(Debug, Clone, PartialEq)]
enum Value {
    Str(String),
    Int(i64),
}
use Value::{Int, Str};

/// A literal of the program: its value and its byte range in the source.
type Found = (Value, usize, usize);

fn literals(node: &Node, out: &mut Vec<Found>) {
    match node {
        Node::Lit(Literal::Str(s), at) => out.push((Str(s.clone()), at.start(), at.end())),
        Node::Lit(Literal::Int(n), at) => out.push((Int(*n), at.start(), at.end())),
        Node::Let { value, .. } => literals(value, out),
        Node::Call { args, .. } => args.iter().for_each(|a| literals(a, out)),
        Node::Binary { left, right, .. } => {
            literals(left, out);
            literals(right, out);
        }
        Node::MapLit { entries, .. } => entries.iter().for_each(|(k, v)| {
            literals(k, out);
            literals(v, out);
        }),
        Node::Block { stmts, .. } => stmts.iter().for_each(|s| literals(s, out)),
        Node::FnDef(f, _) => f.body.iter().for_each(|s| literals(s, out)),
        _ => {}
    }
}

/// The literals of `src`, or the parse error.
fn read(src: &str) -> Result<Vec<Found>, String> {
    let module = parse(src).map_err(|e| e[0].message.clone())?;
    let mut out = Vec::new();
    module.items.iter().for_each(|n| literals(n, &mut out));
    Ok(out)
}

fn values(src: &str) -> Result<Vec<Value>, String> {
    Ok(read(src)?.into_iter().map(|(v, _, _)| v).collect())
}

fn s(text: &str) -> Value {
    Str(text.to_string())
}

#[test]
fn a_string_keeps_what_follows_two_slashes_on_each_of_its_lines() {
    for (src, want) in [
        ("let a = \"x\ny // z\nw\"", vec![s("x\ny // z\nw")]),
        ("let a = \"x\nhttp://z\n\"", vec![s("x\nhttp://z\n")]),
        ("let a = \"x\ny // z\"\n", vec![s("x\ny // z")]),
        ("let a = \"\n//\n// b\n\" // c", vec![s("\n//\n// b\n")]),
        ("let a = \"x\n\\\" // z\n\" // c", vec![s("x\n\" // z\n")]),
        ("let a = \"x\\\\\" // c\n", vec![s("x\\")]),
        (
            "let a = \"x\r\n// y\r\n\"\r\n// c",
            vec![s("x\r\n// y\r\n")],
        ),
        ("f(b\"x\n//y\", 1) // c", vec![s("x\n//y"), Int(1)]),
        ("let a = \"x//y\"", vec![s("x//y")]),
        ("// \"\nlet a = \"x\n//\" // \"", vec![s("x\n//")]),
    ] {
        assert_eq!(values(src).as_ref(), Ok(&want), "{src}");
    }
}

#[test]
fn a_character_literal_opens_no_string() {
    for (src, want) in [
        ("let q = '\"'; // note", vec![Int(34)]),
        (
            "fn f() -> i64 {\n    let q = '\"'; // quote\n}",
            vec![Int(34)],
        ),
        ("let a = '\"'; let b = \"x//y\"", vec![Int(34), s("x//y")]),
        ("let a = '\\\"' // \"", vec![Int(34)]),
        ("let a = '\\'' // '\"", vec![Int(39)]),
        ("let a = ''' // \"", vec![Int(39)]),
        ("let a = '\\\\' // \"", vec![Int(92)]),
        ("let a = '/'//c", vec![Int(47)]),
        (
            "let a = '\u{e9}' // \"\nlet b = '\"'//",
            vec![Int(233), Int(34)],
        ),
        ("let a = '\"' + // c\n 1", vec![Int(34), Int(1)]),
        ("let a = { ''': 1 } // \"", vec![Int(39), Int(1)]),
    ] {
        assert_eq!(values(src).as_ref(), Ok(&want), "{src}");
    }
    // An apostrophe that closes nothing is not a character literal.
    assert!(values("let a = ' // '").is_err());
}

/// The key `')'` or `';'` closes nothing and ends nothing: the braces are a map.
///
/// Mutant: let the lookahead that tells a map from a block step over the first quote only.
#[test]
fn a_character_key_makes_a_map() {
    for (key, value) in [("')'", 41), ("';'", 59), ("'''", 39)] {
        let src = format!("let m = {{ {key}: 1 }}");
        assert_eq!(values(&src), Ok(vec![Int(value), Int(1)]), "{src}");
    }
}

/// The fields of an `invariant` block, each followed by a string over lines: the scan must be
/// outside of everything again when it gets there.
#[test]
fn an_invariant_block_is_read_as_the_parser_reads_it() {
    for block in [
        "invariant i { /* http://x */ }",
        "invariant i { /* a */// b\n }",
        "invariant i {\n /* a\n // b \"\n */\n }",
        "invariant i { /* a /* b */ d: 1\n }",
        "invariant i { d: { /* } // */ } }",
        "invariant i { d: { \"} // \" } // c \"\n }",
        "invariant i { d: { it's '\"' // } \" } }",
        "invariant i {\n d: \"x\n// y }\"\n}",
        "invariant i {\n d: 5\" wide\n}",
        "invariant i { d: 5\" wide }",
        "invariant i {\n a: 6\" // }\n}",
        "invariant i { d: 5\" // wide }\n}",
        "invariant i {\n d: x \"\\}\" // c\n}",
        "invariant i { /* see http://x.y */ a: 6\" // }\n }",
        "invariant i { d: see \"http://x\" }",
        "invariant i {\n d: x // \" }\n}",
        "invariant i {\n p: src/*\n}",
        "invariant i {\n d: it's\n}",
        "invariant i {\n d: '\"\n e: \"\\\"\"\n}",
        "invariant i // { \"\n // \"\n {\n d: 5\"\n}",
        "invariant i {\n p(a: i64): i64 { 'a' // }\"\n }\n d: 5\"\n}",
    ] {
        for tail in ["let s = \"a//b\n// c\"", "let s = \"*/\n//\" // d"] {
            let src = format!("{block}\n// note \"\n{tail}");
            let text = tail.split('"').nth(1).unwrap();
            let got = values(&src).unwrap_or_else(|e| panic!("{e}: {src}"));
            assert_eq!(got.last(), Some(&s(text)), "{src}");
        }
    }
}

#[test]
fn a_program_without_a_reading_stays_refused() {
    for src in [
        "let a = 1 /* c */",
        "let a = \"x\n// y",
        "let a = \"x\n\" // y\"\n\"",
        "invariant i { /* a ",
        "invariant i { d: 5 // }",
        "invariant i { d: 5\" // }",
        "invariant i { d: { '}' } }",
        "invariant i { d: \"5 }",
        "let q = '\"; // note\"",
    ] {
        assert!(read(src).is_err(), "{src}");
    }
    // Two statements on one line: a field `invariant`, then a record. The record is no block,
    // so its text may not be read as one.
    // Mutant: leave the `'` out of the marks that the parser must meet in such a block.
    for record in ["i { a: f(\"\n// b\") }", "i { a: { '\"': \"// b\n\" } }"] {
        let src = format!("x.invariant {record}");
        let error = read(&src).expect_err(&src);
        assert!(error.contains("`invariant`"), "{error}");
        assert!(read(&format!("x.invariant\n{record}")).is_ok(), "{src}");
    }
    let src = "let w = 7 +\ninvariant i { d: a +\n \"x//y\", e: \"//\" }";
    assert!(parse(src).is_ok(), "{src}");
}

/// splitmix64: the programs are the same on each host and each run.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
    fn pick<'a, T: ?Sized>(&mut self, all: &[&'a T]) -> &'a T {
        all[self.below(all.len())]
    }
}

/// Pieces of a string body as `(source, value)`.
const BODY: &[(&str, &str)] = &[
    ("//", "//"),
    ("http://x", "http://x"),
    ("\n", "\n"),
    ("\n\n", "\n\n"),
    ("\r\n", "\r\n"),
    (" \t", " \t"),
    ("\\\"", "\""),
    ("\\\\", "\\"),
    ("\\n", "\n"),
    ("'", "'"),
    ("\\'", "'"),
    ("/*", "/*"),
    ("*/", "*/"),
    ("{", "{"),
    ("}", "}"),
    ("invariant i { d: ", "invariant i { d: "),
    ("\u{e9}\u{1f600}", "\u{e9}\u{1f600}"),
    ("a", "a"),
];
const CHARS: &[(&str, i64)] = &[
    ("'\"'", 34),
    ("'\\\"'", 34),
    ("'''", 39),
    ("'\\''", 39),
    ("'\\\\'", 92),
    ("'/'", 47),
    ("'{'", 123),
    ("'\u{e9}'", 233),
];
/// Pieces of a comment, and of text that the parser drops. A blank follows each one.
const NOISE: &[&str] = &[
    "\"",
    "'",
    "\\",
    "/*",
    "{",
    "it's",
    "\u{e9}",
    "invariant i {",
    "x",
];

/// A program, and what it means by construction.
#[derive(Default)]
struct Program {
    src: String,
    literals: Vec<Found>,
    comments: Vec<(usize, String)>,
    strings: Vec<std::ops::Range<usize>>,
    has_block: bool,
    /// The functions of all blocks: one name is declared one time.
    functions: usize,
}

impl Program {
    fn noise(&mut self, rng: &mut Rng) {
        for _ in 0..rng.below(4) {
            self.src += rng.pick(NOISE);
            self.src.push(' ');
        }
    }

    /// The end of a line, with or without a comment.
    fn line_end(&mut self, rng: &mut Rng) {
        if rng.below(2) == 0 {
            let start = self.src.len();
            self.src += rng.pick(&["//", "// ", "/// "]);
            self.noise(rng);
            self.src += rng.pick(&["", "}", "// *//"]);
            self.comments.push((start, self.src[start..].to_string()));
        }
        self.src.push('\n');
    }

    fn string(&mut self, rng: &mut Rng) -> String {
        let mut value = String::new();
        let start = self.src.len();
        self.src.push('"');
        for _ in 0..rng.below(7) {
            let (source, text) = BODY[rng.below(BODY.len())];
            self.src += source;
            value += text;
        }
        self.src.push('"');
        self.strings.push(start..self.src.len());
        value
    }

    fn literal(&mut self, rng: &mut Rng) {
        let start = self.src.len();
        let value = if rng.below(3) == 0 {
            let (source, code) = CHARS[rng.below(CHARS.len())];
            self.src += source;
            Int(code)
        } else {
            Str(self.string(rng))
        };
        self.literals.push((value, start, self.src.len()));
    }

    fn block(&mut self, rng: &mut Rng) {
        self.has_block = true;
        self.src += "invariant i ";
        if rng.below(4) == 0 {
            self.line_end(rng);
        }
        self.src.push('{');
        for _ in 0..rng.below(4) {
            match rng.below(5) {
                0 => {
                    self.src += "/* // ";
                    self.noise(rng);
                    self.src += rng.pick(&["*/", "\n\"// */"]);
                }
                1 => {
                    self.src += " d: ";
                    self.string(rng);
                    self.src.push(' ');
                }
                2 => {
                    self.src += " d: x";
                    let start = self.src.len();
                    self.noise(rng);
                    // Two quotes hide a `//`. One that nothing closes is text.
                    if self.src[start..].matches('"').count() % 2 == 1 {
                        self.src += rng.pick(&["\n", "// x \"\n", "// it's } {"]);
                        if self.src.ends_with('{') {
                            let at = self.src.len() - "// it's } {".len();
                            self.comments.push((at, self.src[at..].to_string()));
                            self.src.push('\n');
                        }
                    }
                }
                3 => {
                    self.src += " d: { { '\"' // } \" it's /* } \" // */ ";
                    self.string(rng);
                    self.line_end(rng);
                    self.src += "} }";
                }
                _ => {
                    self.functions += 1;
                    self.src += &format!(" p{}(a: i64): i64 {{ ", self.functions);
                    self.literal(rng);
                    self.line_end(rng);
                    self.src += "}";
                }
            }
            self.line_end(rng);
        }
        self.src.push('}');
    }

    fn generate(rng: &mut Rng) -> Self {
        let mut p = Self::default();
        for n in 0..1 + rng.below(6) {
            match rng.below(6) {
                0 => p.block(rng),
                1 => {
                    p.src += "f(";
                    p.literal(rng);
                    p.src += ", ";
                    p.line_end(rng);
                    p.literal(rng);
                    p.src += ")";
                }
                _ => {
                    p.src += &format!("let v{n} = ");
                    p.literal(rng);
                    p.src.push(';');
                }
            }
            p.line_end(rng);
        }
        p
    }
}

#[test]
fn generated_programs_are_read_as_they_were_written() {
    let mut rng = Rng(20_261_223);
    let (mut over_lines, mut comments, mut blocks) = (0, 0, 0);
    for _ in 0..6_000 {
        let p = Program::generate(&mut rng);
        let src = &p.src;
        assert_eq!(read(src).as_ref(), Ok(&p.literals), "{src}");

        let (_, trivia) = parse_with_trivia(src).expect(src);
        let mut found = Vec::new();
        for t in &trivia.0 {
            let inside = p.strings.iter().any(|s| s.contains(&t.byte_offset));
            assert!(!inside, "{t:?} is a part of a string\n{src}");
            if t.kind != TriviaKind::BlankLine {
                found.push((t.byte_offset, t.text.clone()));
            }
        }
        assert_eq!(found, p.comments, "{src}");

        over_lines += p
            .strings
            .iter()
            .filter(|s| src[(*s).clone()].contains('\n'))
            .count();
        comments += found.len();
        blocks += usize::from(p.has_block);
        assert_formatted(&p);
    }
    // The generator made what the test is about.
    assert!(over_lines > 3_000 && comments > 3_000 && blocks > 1_000);
}

/// The formatter keeps each value, writes a string over lines as the source has it, and
/// changes nothing on a second pass.
fn assert_formatted(p: &Program) {
    let cfg = MindcraftFormatConfig::default();
    let src = &p.src;
    let once = format_source(src, &cfg).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
    let want: Vec<Value> = p.literals.iter().map(|(v, _, _)| v.clone()).collect();
    assert_eq!(values(&once).as_ref(), Ok(&want), "{src}\n->\n{once}");
    for written in p.strings.iter().map(|s| &src[s.clone()]) {
        assert!(
            !written.contains('\n') || once.contains(written),
            "{src}\n->\n{once}"
        );
    }
    assert_eq!(format_source(&once, &cfg).expect(src), once, "{src}");
}

#[test]
fn the_formatter_keeps_a_string_over_lines() {
    let cfg = MindcraftFormatConfig::default();
    let src = "fn main() -> i64 {\n    // c\n    print(\"ab  \n\n// d\nhttp://x\\t\n\"); // e\n    \
               let m = match s {\n        \"a\n//b\" => 1,\n        _ => 2,\n    };\n    return 0;\n}\n";
    let out = format_source(src, &cfg).expect("formats");
    for kept in [
        "\"ab  \n\n// d\nhttp://x\\t\n\"",
        "\"a\n//b\" => 1",
        "// c\n",
        "// e\n",
    ] {
        assert_eq!(out.matches(kept).count(), 1, "{kept:?}\n{out}");
    }
    assert_eq!(out.matches("// d").count(), 1, "{out}");
    assert_eq!(format_source(&out, &cfg).expect("formats again"), out);
}
