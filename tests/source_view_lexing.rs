// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The comment pass and the parser must lex strings and char literals the same
//! way across lines, so the program a reader sees is the program that compiles.
//!
//! Gate: `cargo test --test source_view_lexing`

use libmind::ast::{Literal, Node};
use libmind::fmt::format_source;
use libmind::project::MindcraftFormatConfig;

fn main_body(src: &str) -> Vec<Node> {
    let module = libmind::parser::parse(src).unwrap_or_else(|e| panic!("parse failed: {e:?}"));
    for item in module.items {
        if let Node::FnDef(fd, _) = item {
            if fd.name == "main" {
                return fd.body;
            }
        }
    }
    panic!("no fn main");
}

fn first_return_int(body: &[Node]) -> Option<i64> {
    body.iter().find_map(|n| match n {
        Node::Return { value: Some(v), .. } => match v.as_ref() {
            Node::Lit(Literal::Int(i), _) => Some(*i),
            other => panic!("return of a non-int: {other:?}"),
        },
        _ => None,
    })
}

fn let_str(body: &[Node], name: &str) -> Option<String> {
    body.iter().find_map(|n| match n {
        Node::Let {
            name: n2, value, ..
        } if n2 == name => match value.as_ref() {
            Node::Lit(Literal::Str(s), _) => Some(s.clone()),
            _ => None,
        },
        _ => None,
    })
}

/// A `"` inside a char literal must not open a string for the comment pass.
#[test]
fn char_literal_quote_keeps_reader_view() {
    let src = "fn main() -> i64 {\n    let q = '\"'; let s = \"//\";\n    return 1\n    let e = '\\\"'; // \"\n    return 2\n}\n";
    let body = main_body(src);
    assert_eq!(
        first_return_int(&body),
        Some(1),
        "front end must return what a reader sees"
    );
    assert_eq!(let_str(&body, "s").as_deref(), Some("//"));
}

/// `//` on a later line of a multi-line string is string data, not a comment.
#[test]
fn slashes_inside_multiline_string_are_data() {
    let src = "fn main() -> i64 {\n    let s = \"line one\n  see http://example.com/x for details\"\n    return 0\n}\n";
    let body = main_body(src);
    let s = let_str(&body, "s").expect("let s must be a string literal");
    assert!(
        s.contains("http://example.com/x for details"),
        "string bytes lost: {s:?}"
    );
    assert_eq!(first_return_int(&body), Some(0));
}

/// The formatter keeps the bytes of a multi-line string that holds `//`.
#[test]
fn fmt_keeps_slashes_inside_multiline_string() {
    let src = "fn main() -> i64 {\n    let s = \"line one\n  see http://example.com/x for details\"\n    return 0\n}\n";
    let out = format_source(src, &MindcraftFormatConfig::default()).expect("fmt must accept");
    assert!(
        out.contains("http://example.com/x for details"),
        "fmt lost string bytes:\n{out}"
    );
}

/// A comment after a string on a line that closes a multi-line string is still stripped.
#[test]
fn comment_after_multiline_string_is_stripped() {
    let src = "fn main() -> i64 {\n    let s = \"a\nb\" // \"\n    return 3\n}\n";
    let body = main_body(src);
    assert_eq!(let_str(&body, "s").as_deref(), Some("a\nb"));
    assert_eq!(first_return_int(&body), Some(3));
}

/// Bidirectional control characters outside a string are refused (comment and code).
#[test]
fn bidi_control_outside_string_is_refused() {
    for bidi in ['\u{202A}', '\u{202E}', '\u{2066}', '\u{2069}'] {
        let in_comment = format!("fn main() -> i64 {{\n    // x {bidi} y\n    return 0\n}}\n");
        let err =
            libmind::parser::parse(&in_comment).expect_err("bidi in a comment must be refused");
        assert!(format!("{err:?}").contains("bidirectional"), "{err:?}");
        assert!(format_source(&in_comment, &MindcraftFormatConfig::default()).is_err());
        let in_code = format!("fn main() -> i64 {{\n    return {bidi}0\n}}\n");
        assert!(libmind::parser::parse(&in_code).is_err());
    }
}

/// A carriage return with no line feed behind it can show a new line that the program has not:
/// refused in a comment and in a string. CR LF, the escape and a blank of code stay.
#[test]
fn a_lone_carriage_return_in_a_comment_or_a_string_is_refused() {
    for src in [
        "fn main() -> i64 {\n    // note\r    text\n    return 1\n}\n",
        "fn main() -> i64 {\n    let s = \"a\rb\"\n    return 1\n}\n",
    ] {
        let err = libmind::parser::parse(src).expect_err("a lone carriage return is refused");
        assert_eq!(src.as_bytes()[err[0].offset], b'\r');
        assert!(err[0].message.contains("carriage return"), "{err:?}");
        assert!(format_source(src, &MindcraftFormatConfig::default()).is_err());
    }
    let good = "fn main() -> i64 {\r\n    // note\r\n    let s = \"a\\rb\"\r    return 1\r\n}\r\n";
    let body = main_body(good);
    assert_eq!(let_str(&body, "s").as_deref(), Some("a\rb"));
    assert_eq!(first_return_int(&body), Some(1));
}

/// Control: a bidi character inside a string literal is data and still parses.
#[test]
fn bidi_control_inside_string_is_data() {
    let src = "fn main() -> i64 {\n    let s = \"a\u{202E}b\"\n    return 0\n}\n";
    let body = main_body(src);
    assert_eq!(let_str(&body, "s").as_deref(), Some("a\u{202E}b"));
}
