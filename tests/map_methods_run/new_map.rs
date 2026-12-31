// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A new map `{}` whose type nobody writes takes no value.

use crate::common::project_parity::{assert_build, assert_refused};

const NEW_MAP: &str = "import std.map;\nstruct P { x: i64, y: i64 }\nstruct Q { y: i64, x: i64 }\n\
    enum A { Full(i64), Empty }\nenum B { None2, Some2(i64) }\n\
    fn px(p: P) -> i64 { return p.x; }\n\
    fn other(b: B) -> i64 { return match b { B::None2 => 0 - 2, B::Some2(n) => n }; }\n";

/// Nobody can tell what goes into `{}`: a value of another type came out of it without a word.
/// Release 0.10.8 refused each of these, and a written type gives the value.
#[test]
fn a_new_map_takes_no_value_before_its_type_is_written() {
    let max = "let u: u64 = 18446744073709551615;";
    let own = "m.insert(1, P { x: 10, y: 20 });";
    for (name, before, ty, body) in [
        (
            "number",
            "",
            "i64, i64",
            "m.insert(1, 10); let n: i64 = m.get(1); return n;",
        ),
        (
            "text",
            "",
            "i64, String",
            "m.insert(1, \"0123456789\"); let s: String = m.get(1); return s.len();",
        ),
        (
            "half_of_u64",
            max,
            "i64, u64",
            "m.insert(1, u); let n = m.get(1) / 2; return (n >> 60) as i64 + 3;",
        ),
        (
            "record",
            "",
            "i64, P",
            &format!("{own} let p: P = m.get(1); return p.x;"),
        ),
        (
            "argument",
            "",
            "i64, P",
            &format!("{own} return px(m.get(1));"),
        ),
        (
            "count",
            "",
            "i64, i64",
            "m.insert(1, 7); return m.len() + 9;",
        ),
    ] {
        let program = |ty: &str| {
            format!("{NEW_MAP}fn score() -> i64 {{ {before} let mut m{ty} = {{}}; {body} }}\n")
        };
        assert_refused(&format!("new_map_{name}"), &program(""), &[], &["E6009"]);
        let typed = program(&format!(": map<{ty}>"));
        assert_build(&format!("new_map_{name}_typed"), &typed, &[], 10);
    }
    for (name, body) in [
        (
            "other_record",
            "m.insert(1, Q { x: 10, y: 20 }); let p: P = m.get(1); return p.x;",
        ),
        (
            "other_enum",
            "m.insert(1, A::Full(9)); return other(m.get(1));",
        ),
        (
            "number_as_record",
            "m.insert(1, 7); let p: P = m.get(1); return p.x;",
        ),
    ] {
        let program = format!("{NEW_MAP}fn score() -> i64 {{ let mut m = {{}}; {body} }}\n");
        assert_refused(&format!("new_map_{name}"), &program, &[], &["E6009"]);
    }
}
