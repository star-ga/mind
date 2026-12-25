// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `None` arm that would leave a wrong match open stays refused.

use super::{check, source};
use crate::common::require_mindc;
use std::process::Command;

/// A `None` arm that would leave a wrong match open stays refused: green before the repair too.
#[test]
fn a_none_arm_does_not_open_a_wrong_match() {
    let option = "let o: Option<i64> = Some(4);";
    let cases = [
        ("guarded_some", option, "None => 0, Some(x) if x > 9 => x,"),
        ("twice", option, "None => 0, None => 1, Some(x) => x,"),
        (
            "guarded_after",
            option,
            "None => 0, None if true => 1, Some(x) => x,",
        ),
        (
            "binding_after",
            option,
            "None => 0, rest => 1, Some(x) => x,",
        ),
        ("dead_last", option, "Some(x) => x, None => 0, _ => 1,"),
        ("bare_some", option, "None => 0, Some => 1,"),
        ("bare_some_first", option, "Some => 1, None => 0,"),
        ("two_parts", option, "None => 0, Some(a, b) => a,"),
        ("number", option, "None => 0, 5 => 1, _ => 2,"),
        ("other_family", option, "None => 0, Ok(x) => x, _ => 2,"),
        ("variant_last", option, "None => 0, Red => 1,"),
        ("variant_part", option, "None => 0, Some(Red) => 1,"),
        ("const_last", option, "None => 0, LIMIT => 1,"),
        ("const_part", option, "None => 0, Some(LIMIT) => 1,"),
        ("float_const", option, "None => 0, RATIO => 1,"),
        (
            "part_none",
            "let o: Option<Option<i64>> = None;",
            "None => 0, Some(None) => 1,",
        ),
        ("integer_wild", "let o: i64 = 4;", "None => 0, _ => 1,"),
        (
            "integer_some",
            "let o: i64 = 4;",
            "None => 0, Some(x) => x,",
        ),
        (
            "inner_name",
            option,
            "None => 0, Some(x) => match Color::Blue { Red => x, Blue => 2, },",
        ),
    ];
    for (name, scrutinee, arms) in cases {
        let src = format!(
            "enum Color {{ Red, Blue }}\nconst LIMIT: i64 = 1;\nconst RATIO = 1.5;\nfn main() -> i64 {{\n    \
             {scrutinee}\n    return match o {{ {arms} }};\n}}\n"
        );
        let path = source(name, &src);
        let out = check(&path);
        let text = String::from_utf8_lossy(&out.stdout);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{name} must be refused:\n{text}"
        );
        // Two rows meet an earlier check, which says what to write.
        let code = match name {
            "guarded_some" => "type_check::match::non_exhaustive",
            "two_parts" => "type_check::E2001",
            _ => "type_check::E2301",
        };
        assert!(text.contains(code), "{name}:\n{text}");
        let so = path.with_extension("so");
        let built = Command::new(require_mindc())
            .args([
                path.to_str().unwrap(),
                "--emit-shared",
                so.to_str().unwrap(),
            ])
            .output()
            .expect("run mindc");
        assert_eq!(
            built.status.code(),
            Some(1),
            "{name} must not build and not panic"
        );
        assert!(!so.exists(), "{name} left an artifact");
    }
}
