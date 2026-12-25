// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which literals get a record of their own, read from the rewritten IR.

use super::*;

/// How many calls of [`RECORD_FN`] the module of `source` gets.
fn records(source: &str) -> usize {
    fn count(instrs: &[Instr]) -> usize {
        let of = |i: &Instr| match i {
            Instr::Call { name, .. } if name == RECORD_FN => 1,
            _ => instr_bodies(i).into_iter().map(count).sum(),
        };
        instrs.iter().map(of).sum()
    }
    let parsed = crate::parser::parse(source).expect("parse");
    count(&own_records(&crate::eval::lower_to_ir(&parsed).expect("lower")).instrs)
}

fn main_of(body: &str) -> String {
    format!("fn main() -> i64 {{\n{body}\n}}\n")
}

#[test]
fn a_literal_that_is_only_read_stays_shared() {
    for body in [
        "return string_len(\"ab\");",
        "let s: String = \"ab\";\n let t: String = s;\n return string_len(t);",
        "let s: String = \"ab\";\n return s.len + __mind_load_i8(s.addr);",
        "let s: String = if string_len(\"a\") > 0 { \"ab\" } else { \"c\" };\n return string_len(s);",
        "let mut s: String = \"ab\";\n let mut i: i64 = 0;\n while i < 3 {\n s = \"cd\";\n i = i + 1;\n }\n return string_len(s);",
    ] {
        assert_eq!(records(&main_of(body)), 0, "{body}");
    }
    let callee = "fn size(s: String) -> i64 {\n return string_len(s);\n}\n";
    assert_eq!(
        records(&(callee.to_string() + &main_of("return size(\"ab\");"))),
        0
    );
}

/// A module that imports the standard library carries the signatures of its
/// functions and stands alone: a call that only reads allocates nothing. A
/// name that the module declares `extern` gets no such answer.
#[test]
fn a_call_into_the_library_that_only_reads_keeps_the_literal_shared() {
    let body = "return string_len(\"ab\") + string_eq(\"c\", \"d\") + string_get_byte(\"e\", 0);";
    let library = "import std.string;\n".to_string() + &main_of(body);
    assert_eq!(records(&library), 0);
    let foreign = "extern \"C\" {\n fn string_len(p: i64) -> i64;\n}\n".to_string();
    assert_eq!(
        records(&(foreign + &main_of("return string_len(\"ab\");"))),
        1
    );
}

#[test]
fn a_literal_that_a_change_can_reach_is_a_new_record() {
    for (body, want) in [
        ("string_push_byte(\"ab\", 99);\n return 0;", 1),
        (
            "let s: String = \"ab\";\n string_push_str(s, \"cd\");\n return string_len(\"ef\");",
            1,
        ),
        ("let s: String = \"ab\";\n s.len = 1;\n return s.len;", 1),
        ("return other(\"ab\");", 1),
        (
            "let s: String = if string_len(\"a\") > 0 { \"ab\" } else { \"c\" };\n string_push_byte(s, 99);\n return 0;",
            2,
        ),
        (
            "let mut s: String = \"ab\";\n let mut i: i64 = 0;\n while i < 3 {\n string_push_byte(s, 99);\n s = \"cd\";\n i = i + 1;\n }\n return string_len(s);",
            2,
        ),
        (
            "let mut s: String = \"ab\";\n while string_len(s) < 9 {\n s = \"cd\";\n if string_len(s) == 2 { break; }\n }\n string_push_byte(s, 99);\n return 0;",
            2,
        ),
    ] {
        assert_eq!(records(&main_of(body)), want, "{body}");
    }
}

#[test]
fn a_change_in_a_callee_and_a_result_reach_the_literal() {
    let callee = "fn grow(s: String) -> i64 {\n string_push_byte(s, 99);\n return 0;\n}\nfn next(s: String) -> i64 {\n return grow(s);\n}\nfn text() -> String {\n return \"ab\";\n}\n";
    // The result of `text`, and the argument that `next` hands on.
    assert_eq!(
        records(&(callee.to_string() + &main_of("return next(\"cd\");"))),
        2
    );
}

/// The pass changes a copy: the module that mic@3 and the trace hash are made
/// from stays as it is, and a module without a reached literal is not copied.
#[test]
fn the_canonical_module_does_not_move() {
    let source = main_of("string_push_byte(\"ab\", 99);\n return 0;");
    let module =
        crate::eval::lower_to_ir(&crate::parser::parse(&source).expect("parse")).expect("lower");
    let before = format!("{:?}", module.instrs);
    assert!(matches!(own_records(&module), Cow::Owned(_)));
    assert_eq!(before, format!("{:?}", module.instrs));
    let read = main_of("return string_len(\"ab\");");
    let module =
        crate::eval::lower_to_ir(&crate::parser::parse(&read).expect("parse")).expect("lower");
    assert!(matches!(own_records(&module), Cow::Borrowed(_)));
}
