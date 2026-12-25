// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The parser keeps the last `;` of a statement list beside the tree.

/// The tree has one node for `{ f(); }` and `{ f() }`: the parser records the first one.
#[test]
fn the_parser_records_the_last_semicolon_of_a_list() {
    let rows: &[(&str, &[&str])] = &[
        ("let a = { g(); };", &["{ g(); }"]),
        ("let a = { g() };", &[]),
        ("let a = { g(); b };", &[]),
        ("let a = { g()\n ;; // b\n };", &["{ g()\n ;; // b\n }"]),
        ("let a = { g() // b;\n };", &[]),
        ("let a = { g(\";}\") };", &[]),
        ("let a = { { g(); } };", &["{ g(); }"]),
        ("let a = { { g() }; };", &["{ { g() }; }"]),
        ("let a = if b { g(); } else { g() };", &["{ g(); }"]),
        (
            "let a = match b { 1 => { g(); } _ => { c } };",
            &["{ g(); }"],
        ),
        ("let a = region { g(); };", &["{ g(); }"]),
        ("fn f() { g(); }", &["{ g(); }"]),
    ];
    for (src, want) in rows {
        let module = libmind::parser::parse(src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
        let braces = module.spelling.semicolon_braces.iter();
        let found: Vec<&str> = braces.map(|b| &src[b.start()..b.end()]).collect();
        assert_eq!(&found, want, "{src}");
    }
}
