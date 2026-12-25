// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc fmt` keeps the program.
//!
//! 1. The formatted text parses to the same tree, positions and comments apart.
//! 2. A second pass changes nothing.
//! 3. No comment, token or literal spelling is lost.
//! 4. A source that cannot be printed so stays as it is, with exit status 1, file and position.
//!
//! The fault that this file holds: `x *= 3 + 4;` was printed as `x = x * 3 + 4;`, exit status
//! 0. A program that gave 14 gave 10 after its layout was "fixed". `format_source` compares the
//! program of its output with that of its input, so an `Ok` here has rules 1 to 3 checked by
//! `src/fmt/guard.rs`, which has its own tests. The rows below pin the text itself.

#![cfg(feature = "std-surface")]

#[path = "fmt_keeps_program/comments.rs"]
mod comments;
mod common;
#[path = "fmt_keeps_program/generated.rs"]
mod generated;
#[path = "fmt_keeps_program/split_names.rs"]
mod split_names;

use libmind::fmt::format_source;
use libmind::project::MindcraftFormatConfig;

fn fmt(src: &str) -> String {
    let format = |text: &str| {
        format_source(text, &MindcraftFormatConfig::default())
            .unwrap_or_else(|e| panic!("refused: {e}\n{text}"))
    };
    let once = format(src);
    assert_eq!(once, format(&once), "a second pass changes the text");
    once
}

/// The one statement `stmt` in a body, formatted.
fn stmt(text: &str) -> String {
    let out = fmt(&format!("fn f() {{ {text} }}"));
    let body = out.strip_prefix("fn f() {\n").expect("head");
    let body = body.strip_suffix("}\n").expect("tail");
    let lines: Vec<&str> = body
        .lines()
        .map(|l| l.strip_prefix("    ").unwrap_or(l))
        .collect();
    lines.join("\n")
}

/// Each statement stays as it is.
fn assert_statements_stay(rows: &[&str]) {
    for row in rows {
        assert_eq!(&stmt(row), row);
    }
}

/// Each `(source, output)`: the source is laid out as the output, which is a fixed point.
fn assert_items(rows: &[(&str, &str)]) {
    for (src, want) in rows {
        assert_eq!(&fmt(src), want, "{src}");
        assert_eq!(&fmt(want), want, "{want}");
    }
}

#[test]
fn a_compound_assignment_keeps_its_operator_and_its_right_side() {
    let assign = ["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"];
    let infix = [
        "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", "==", "!=", "<", "<=", ">", ">=", "&&",
        "||", "@", ".+", ".-", ".*", "./",
    ];
    // A call in a place has a name of its own in the tree, and prints where it stands.
    for target in [
        "x",
        "a[i + 1]",
        "s.t.u",
        "a[0].b",
        "a[f(x)]",
        "f(x).b",
        "a[i].b[f(-x) + 1][g(y)]",
    ] {
        for op in assign {
            for inner in infix {
                let text = format!("{target} {op}= 3 {inner} y;");
                assert_eq!(stmt(&text), text);
            }
            for right in ["-y", "!y", "~y", "-y as i8", "(3 + 4)", "x - x", "f(x) + 1"] {
                let text = format!("{target} {op}= {right};");
                assert_eq!(stmt(&text), text);
            }
        }
    }
    // A place in a place, a comment before it, and a statement that a `-` would continue.
    assert_statements_stay(&[
        "a[{\n    a[f(x)] += 1;\n    0\n}] += g(y);",
        "// first\na[-f(x)] += 1;\n\n// second\na[f(x)].b -= 1;",
        "f(x);\na[-f(x)] += 1;",
        // A function inside of a place names its own parts beside those of the place.
        "a[{\n    fn h(d: array<D>) -> i64 {\n        d[g()].xs[g()] += 1;\n        return 0;\n    }\n    0\n}].xs[g()] += 5;",
    ]);
    assert_eq!(stmt("f(q.x) .b += 1;"), "f(q.x).b += 1;");
    // A written `let` prints, with whatever name.
    assert_statements_stay(&["let __mind_operand_place_0 = f(x);\ny = __mind_operand_place_0;"]);
    // The long form is another spelling, and stays too.
    assert_statements_stay(&["x = x * (3 + 4);", "x = x * 3 + 4;"]);
}

#[test]
fn precedence_needs_no_new_parentheses() {
    assert_statements_stay(&[
        "let a = -b as i64 + !c * ~d;",
        "let a = -(b as i64) - (b - c) - d;",
        "let a = b < c < d == e;",
        "let a = b || c && d || !(e || f);",
        "let a = b - -c - (-d);",
        "let a = b & &c;",
        "let a = (b + c) as u8 as i64 * d;",
        "let a = (if b { 1 } else { 2 }) + 1;"
            .replace("{ 1 }", "{\n    1\n}")
            .replace("{ 2 }", "{\n    2\n}")
            .as_str(),
    ]);
}

#[test]
fn a_cast_stays_in_the_form_it_is_written_in() {
    assert_statements_stay(&[
        "let a = u8(b + c);",
        "let a = i64(b).max(3);",
        "let a = 5u8;",
        "let a = 0xFFu8;",
        "let a = 5i64.max(3);",
        "let a = b as u8;",
        "let a = 5 as u8;",
    ]);
}

#[test]
fn a_literal_keeps_its_spelling() {
    assert_statements_stay(&[
        "let a = [0x10, 0XFF, 0o17, 0b1010_1010, 1_000, 007, 18446744073709551615];",
        "let a = -9223372036854775808;",
        "let a = [1e3, 1.5e-10, 1.0E+5, 1e400, 0.1234567890123456789, 1.0];",
        r#"let a = ['a', '\n', '"', '\'', '\\', ' ', 'é'];"#,
        r#"let a = "\n\t\r\0\\\'\" ' // no /* no";"#,
        "let a = b\"xyz\";",
        "let a = b\"x\" + b\"y\";",
        "let a = [true, false];",
        "assert a == 1, \"say \\\"no\\\" // here\";",
        "assert (a == 1, \"message\");",
    ]);
}

#[test]
fn a_string_over_lines_keeps_each_byte() {
    let text = "fn f() {\n    let a = \"abc  \n  http://x.y/z\n\n  /* \\\" // \n  def\"; // c\n\n    a\n}\n";
    let want = "fn f() {\n    let a = \"abc  \n  http://x.y/z\n\n  /* \\\" // \n  def\";\n    // c\n\n    a\n}\n";
    assert_items(&[(text, want)]);
    // The compiler reads the same bytes: a `//` in the second line is no comment there.
    let module = libmind::parser::parse("let a = \"x\n//y\"").expect("parses");
    assert!(
        format!("{module:?}").contains(r#"Str("x\n//y")"#),
        "{module:?}"
    );
}

/// At the end of a block the `;` after a `let` of a tuple stays as it is written.
#[test]
fn a_let_of_a_tuple_keeps_its_end() {
    let text = "fn f() -> i64 {\n    if x {\n        let (a, b) = (1, 2);\n    }\n    let (c, d) = g();\n}\n";
    assert_eq!(fmt(text), text);
    let without = text.replace("(1, 2);", "(1, 2)").replace("g();", "g()");
    assert_eq!(fmt(&without), without);
}

/// Nothing reads the value of a statement, so its last `;` is layout.
#[test]
fn a_statement_has_no_last_semicolon() {
    for list in ["", "region ", "if a "] {
        let written = format!("{list}{{ let b = {{ c }}; f(b); }}");
        let want = format!("{list}{{\n    let b = {{c}};\n    f(b)\n}}");
        assert_eq!(stmt(&written), want);
    }
}

/// The block of an arm is an expression: `{ b(); }` is a block and `{ b() }` a set of one.
#[test]
fn a_single_statement_of_an_arm_keeps_its_semicolon() {
    let want = "match a {\n    1 => {\n        b();\n    },\n}";
    assert_eq!(stmt("match a { 1 => { b(); } }"), want);
}

#[test]
fn a_type_keeps_its_words() {
    for ty in [
        "extern \"C\" fn(i64, ...) -> i64",
        "extern \"C\" fn()",
        "Tensor[f32, (2, N)]",
        "Tensor<F32, [2, 3]>",
        "Tensor<f32, []>",
        "tensor<f32>",
        "tensor<f32[]>",
        "tensor<sparse[coo], f32[N]>",
        "diff tensor<f32[N, 3]>",
        "map<string, array<(i64, [u8; 4])>>",
        "&mut [u8]",
        "*const *mut m.T",
        "(i64,)",
        "bytes[32]",
    ] {
        let text = format!(
            "struct S {{\n    f: {ty},\n}}\n\nfn f(a: {ty}, b: i64) -> {ty} {{\n    let c: {ty} = a;\n    c as {ty}\n}}\n\ntype T = {ty}\nconst C: {ty} = 0\n"
        );
        assert_eq!(fmt(&text), text);
    }
}

#[test]
fn a_pattern_keeps_its_words() {
    let arms = "        E.V { a, b: (_, c), .. } => 1,\n        E.V { .. } => 2,\n        \
                E::W(-1, x) => 3,\n        Color.Red => 4,\n        true => 5,\n        \
                0x10 => 6,\n        5u8 => 7,\n        \"a\\n\" if x > 1 => 8,\n        \
                1.50 => 9,\n        (a, b) => x = a,\n        _ => return\n";
    let text =
        format!("enum Color {{\n    Red,\n}}\n\nfn f(x: E) {{\n    match x {{\n{arms}    }}\n}}\n");
    assert_eq!(fmt(&text), text);
}

#[test]
fn a_tensor_form_keeps_its_words() {
    assert_statements_stay(&[
        "let a = grad(1);",
        "let a = grad(loss(x) + 1, wrt=[x, y]);",
        "let a = tensor.sum(x) + x.sum() + x.mean();",
        "let a = tensor.sum(x, axes=[0, -1], keepdims=true);",
        "let a = tensor.mean(x, keepdims=false);",
        "let a = tensor.reshape(x, (2, N));",
        "let a = tensor.expand_dims(x, axis=-1);",
        "let a = tensor.squeeze(x, axes=[0]);",
        "let a = tensor.transpose(x, axes=[1, 0]) @ x.T;",
        "let a = tensor.index(x, axis=0, i=1);",
        "let a = tensor.slice(x, axis=0, start=1, end=2);",
        "let a = tensor.slice_stride(x, axis=0, start=1, end=9, step=2);",
        "let a = tensor.gather(x, axis=0, idx=i + 1);",
        "let a = tensor.gather(x, axis=0, i);",
        "let a = tensor.dot(x, y) + tensor.matmul(x, y);",
        "let a = tensor.relu(x) .+ tensor.rand(2, 3);",
        "let a = tensor.conv2d(x, w);",
        "let a = tensor.conv2d(x, w, stride_h=2, stride_w=2, padding=\"same\");",
    ]);
}

#[test]
fn a_call_and_a_loop_keep_their_words() {
    assert_statements_stay(&[
        "let a = f(x=1, y=g(z=2));",
        "let a = s.m(x=1);",
        "let a = b::c .d + tensor .sum() + tensor .T + 5 .0 + 5.max(1);",
        "let a = true .b + { b; import c; c };"
            .replace("{ b; ", "{\n    b;\n    ")
            .replace("; c }", ";\n    c\n}")
            .as_str(),
        "let a = map<string, array<i64>>.new();",
        "let (a, b) = p;\nlet mut (a, b) = p;\nlet (a) = p;",
        "let a = (1,);",
        "let a = {b,};",
        // The last `;` of a list whose value is read takes the value.
        "let a = {\n    c;\n    b()\n};",
        "let a = {\n    b();\n};",
        "let a = {\n    c;\n    print(b)\n};",
        "let a = {\n    print(b);\n};",
        "f({\n    c;\n    region {\n        b();\n    }\n})",
        "return if a {\n    b();\n} else if c {\n    d();\n} else {\n    e()\n};",
        "a = match b {\n    1 => {\n        c();\n    },\n    _ => 2,\n};",
        "loop {\n    break\n}",
        "while 1 {\n    break\n}",
        "for i in 0..=9 {\n}",
        "for i in 0..=-1 {\n}",
        "for i in a..b + 1 {\n}",
        "#[collapse]\nfor x in xs {\n}",
        "if a {\n} else if b {\n} else {\n}",
        "if a {\n} else {\n    if b {\n    }\n}",
        "let a = |b, c; d: i64| -> i64 {\n    b + d\n};\na",
        "match a {\n};\n-b",
        "{\n    a;\n};\n&b",
        "{a};\n&b",
        "{\n    match a {\n    };\n    let b: i64 = 1;\n}\nb",
        // Braces behind a name in a head (`parser::head`): the brackets stay, and so does the `;`
        // without which the empty body would be a record.
        "if (a) {\n}\n{\n    b;\n    c\n}",
        "if (a {  }) == b {\n}",
        "if a {\n};\n{\n    b;\n    c\n}",
        "match a {\n};\n{b, c}",
        "if a {\n};\n&&b",
        "if a {\n};\n-b",
        "while a {\n};\n[b]",
        "if (a) {\n}\n-b",
    ]);
    // An `else if` chain keeps its depth: the output is as readable as the source.
    let chain = "if a {\n}".to_string() + &" else if a {\n}".repeat(200);
    assert_eq!(stmt(&chain), chain);
}

#[test]
fn an_item_keeps_its_words() {
    let same = [
        "pub const A: i64 = 0x10\n",
        "pub type T = i64\n",
        "type R {\n    pub a: i64,\n}\n",
        "pub struct R {\n    a: i64,\n}\n",
        "fn f<T, U>(a: T) -> U {\n}\n",
        "extern const T: [i64; 4]\n",
        "export a, b\n",
        "export { a, b }\n",
        "module a.b\n\nfn f() {\n}\n",
        "module a {\n    module b {\n        pub const C: i64 = 1\n    }\n}\n",
        "extern \"C\" callconv(.c) bind(\"x{y}\") {\n    fn a(b: i64, ...) -> i64;\n    safe fn c(...);\n    unsafe fn d();\n}\n",
        "trait T {\n    fn m(self, a: i64) -> i64;\n}\n\nimpl T for S {\n    fn m(self: S, a: i64) -> i64 {\n        a\n    }\n}\n",
        "trait T {\n    fn m(self, a: i64) -> i64\n    fn n(self)\n}\n",
        "#[bimap]\nenum E {\n    A = \"a\\t\",\n    B = 1 + 2,\n    C(i64, T),\n    D { x: i64 },\n}\n",
        "#[target(cpu, 0.5, -1)]\n#[test]\npub fn f() {\n}\n",
        "invariant inv {\n  description: \"a // b\"  // c\n\n  /* it's */ check(x: i64): bool { x>1 }\n}\n\nfn f() -> i64 {\n    inv.check(1)\n}\n",
        "import a.b as c;\n\nfn f() {\n    c.K *= 1 + 2;\n    c.g(c.K) + c::h(1)\n}\n",
    ];
    for text in same {
        assert_eq!(fmt(text), text);
    }
    assert_items(&[
        ("use a::b as c", "import a.b as c;\n"),
        ("struct S { a: [u8] }", "struct S {\n    a: &[u8],\n}\n"),
        ("module m; { a; }", "module m;\n{\n    a;\n}\n"),
        ("module m; { a }", "module m;\n{a}\n"),
        ("const A: i64 = 1; -A", "const A: i64 = 1;\n-A\n"),
        (
            "let a = f(1, 2,); let b = [1,]",
            "let a = f(1, 2)\nlet b = [1]\n",
        ),
    ]);
}

/// Rule 4. `pub` before a `let` has no place in the tree, so the printer loses it.
#[test]
fn a_source_that_cannot_be_kept_stays_as_it_is() {
    let dir = common::scratch_dir("fmt_keeps_program_refusal");
    let file = dir.join("a.mind");
    let source = "fn f() {\n    let a=1;\n    pub let b = 2;\n}\n";
    for args in [vec!["fmt"], vec!["fmt", "--check"], vec!["fmt", "--diff"]] {
        std::fs::write(&file, source).expect("write");
        let out = std::process::Command::new(common::mindc_bin())
            .args(&args)
            .arg(&file)
            .output()
            .expect("run mindc");
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{args:?}: {err}");
        assert!(
            err.contains("a.mind: format error: 3:5: `pub`"),
            "{args:?}: {err}"
        );
        assert_eq!(std::fs::read_to_string(&file).expect("read"), source);
    }
}
