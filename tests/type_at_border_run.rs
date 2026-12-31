// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Types at the border of a function. A place of a record type takes no value that a line surely reads
//! there as another word: a text, or a record with another layout. A record with the same layout and
//! another name, or one whose misread field no line surely uses, gets a warning until release 0.11. A list has one element type. The
//! declared type of a parameter is its type inside of the function, whatever the callers pass. The
//! rules for a list, a map or an `Option` of records stand in `records_in_a_list_run`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{
    Modules, assert_both, assert_build, assert_wrong_layout, assert_wrong_program, check,
};
use common::{require_mindc, scratch_dir};
use std::process::Command;

/// `Twin` has the fields of `Grant` in their order, and `Other` has them in another one.
const DECLS: &str = "struct Grant { a: i64, b: i64 }\nstruct Other { b: i64, a: i64 }\n\
    struct Twin { a: i64, b: i64 }\n\
    struct Hold { g: Grant }\nenum Box { Full(Grant), Empty }\n\
    fn sum(g: Grant) -> i64 { return g.a + g.b; }\n";

/// `(name, declarations, statements)`: `VALUE` stands at the place.
const PLACES: &[(&str, &str, &str)] = &[
    ("argument", "", "return sum(VALUE);"),
    (
        "field",
        "",
        "let h: Hold = Hold { g: VALUE }; return sum(h.g);",
    ),
    (
        "assigned_field",
        "",
        "let mut h: Hold = Hold { g: Grant { a: 1, b: 2 } }; h.g = VALUE; return sum(h.g);",
    ),
    ("name", "", "let g: Grant = VALUE; return sum(g);"),
    (
        "assignment",
        "",
        "let mut g: Grant = Grant { a: 1, b: 2 }; g = VALUE; return sum(g);",
    ),
    (
        "pushed_element",
        "",
        "let mut all: array<Grant> = []; all.push(VALUE); let g: Grant = all[0]; return sum(g);",
    ),
    (
        "stored_element",
        "",
        "let mut all: array<Grant> = [Grant { a: 1, b: 2 }]; all[0] = VALUE; \
         let g: Grant = all[0]; return sum(g);",
    ),
    (
        "element_of_a_literal",
        "",
        "let all: array<Grant> = [VALUE]; let g: Grant = all[0]; return sum(g);",
    ),
    (
        "value_of_a_map",
        "",
        "let mut all: map<i64, Grant> = {}; all.insert(1, VALUE); let g: Grant = all.get(1); \
         return sum(g);",
    ),
    (
        "payload",
        "",
        "let b: Box = Box::Full(VALUE); return match b { Box::Full(g) => sum(g), Box::Empty => 0 };",
    ),
    (
        "part_of_an_option",
        "fn open(o: Option<Grant>) -> i64 { return match o { Some(g) => sum(g), None => 0 }; }\n",
        "return open(Some(VALUE));",
    ),
    (
        "arm_of_an_if",
        "",
        "let n: i64 = 3; return sum(if n > 2 { VALUE } else { Grant { a: 1, b: 2 } });",
    ),
    (
        "function_in_a_function",
        "",
        "fn inner(g: Grant) -> i64 { return g.a + g.b; } return inner(VALUE);",
    ),
    (
        "reference",
        "fn read(g: &Grant) -> i64 { return g.a + g.b; }\n",
        "return read(&VALUE);",
    ),
];

/// What a warning says that is an error from the next release on.
const LATER: &str = "refused from 0.11 on";

/// The program is taken with the warning.
fn assert_later(name: &str, program: &str, modules: Modules) {
    let (status, log) = check(name, program, modules);
    assert_eq!(status, 0, "{name}:\n{log}");
    assert!(log.contains(LATER), "{name}:\n{log}");
}

/// `(name, what binds v)`: values that a `Grant` place reads as another word.
const OTHERS: &[(&str, &str)] = &[
    ("text", "let v: String = \"abcd\";"),
    ("record", "let v: Other = Other { a: 40, b: 2 };"),
];

fn program(decls: &str, bind: &str, place: &str) -> String {
    let place = place.replace("VALUE", "v");
    format!("{DECLS}{decls}fn score() -> i64 {{ {bind} {place} }}\n")
}

#[test]
fn a_place_of_a_record_type_takes_only_that_record() {
    for (place, decls, text) in PLACES {
        for (value, bind) in OTHERS {
            let name = format!("border_{place}_{value}");
            let source = program(decls, bind, text);
            // Only the run knows which arm it takes: a warning, and the sum is the same.
            if (*place, *value) == ("arm_of_an_if", "record") {
                assert_later(&format!("{name}_check"), &source, &[]);
                assert_build(&name, &source, &[], 42);
                continue;
            }
            match (*value, *place) {
                ("record", "value_of_a_map" | "function_in_a_function") | ("text", _) => {
                    assert_wrong_program(&name, &source, &[], "E2001")
                }
                _ => assert_wrong_layout(&name, &source, &[], 42),
            }
        }
        let twin = program(decls, "let v: Twin = Twin { a: 40, b: 2 };", text);
        assert_later(&format!("border_{place}_twin_check"), &twin, &[]);
        let right = program(decls, "let v: Grant = Grant { a: 40, b: 2 };", text);
        let (_, log) = check(&format!("border_{place}_silent"), &right, &[]);
        assert!(!log.contains(LATER), "{place}:\n{log}");
        for (value, source) in [("right", &right), ("twin", &twin)] {
            let name = format!("border_{place}_{value}");
            // `mindc test` runs no map and no function in a function.
            match *place {
                "value_of_a_map" | "function_in_a_function" => assert_build(&name, source, &[], 42),
                _ => assert_both(&name, source, &[], 42),
            }
        }
    }
}

/// A number may be the address of a record. A literal is none: also behind a name it is refused
/// where the function reads the record.
#[test]
fn a_number_at_a_record_is_judged_by_what_is_known_of_it() {
    let use_it = "return sum(VALUE);";
    let literal = program("", "let v: i64 = 7;", use_it);
    assert_wrong_program("border_literal_behind_a_name", &literal, &[], "E2026");
    let kept = "let g: Grant = Grant { a: 40, b: 2 }; let v: i64 = g as i64;";
    let address = program("", kept, use_it);
    assert_later("border_address_check", &address, &[]);
    assert_both("border_address", &address, &[], 42);
}

#[test]
fn a_result_of_a_record_type_is_that_record() {
    for (name, body) in [
        ("return", "return v;"),
        ("tail", "v"),
        (
            "branch",
            "if 1 == 1 { return v; } return Grant { a: 1, b: 2 };",
        ),
        // The value of the body is an arm that gives a local.
        ("arm", "if 1 == 1 { v } else { Grant { a: 1, b: 2 } }"),
    ] {
        let program = |bind: &str| {
            format!(
                "{DECLS}fn make() -> Grant {{ {bind} {body} }}\nfn score() -> i64 {{ return sum(make()); }}\n"
            )
        };
        for (value, bind) in OTHERS {
            let stem = format!("border_result_{name}_{value}");
            if *value == "record" && matches!(name, "branch" | "arm") {
                assert_later(&stem, &program(bind), &[]);
                continue;
            }
            match *value {
                "text" => assert_wrong_program(&stem, &program(bind), &[], "E2001"),
                _ => assert_wrong_layout(&stem, &program(bind), &[], 42),
            }
        }
        let right = program("let v: Grant = Grant { a: 40, b: 2 };");
        assert_both(&format!("border_result_{name}_right"), &right, &[], 42);
    }
}

/// The message names the place, both types and the form to write.
#[test]
fn the_message_says_what_to_write() {
    let number = "let g: Grant = Grant { a: 1, b: 2 }; let v: i64 = g as i64;";
    let (_, log) = check(
        "border_message",
        &program("", number, "return sum(VALUE);"),
        &[],
    );
    for part in [
        "main.mind:7:",
        "expected the type `Grant` here, and this is the type `i64`",
        "`Grant { a: .., b: .. }`",
        "`x as Grant`",
    ] {
        assert!(log.contains(part), "{part}:\n{log}");
    }
}

#[test]
fn a_cast_is_the_way_from_an_address() {
    for (name, text) in [
        ("address", "let n: i64 = v as i64; return sum(n as Grant);"),
        (
            "no_record",
            "let g: Grant = 0 as Grant; if g as i64 == 0 { return sum(v); } return 1;",
        ),
    ] {
        let right = program("", "let v: Grant = Grant { a: 40, b: 2 };", text);
        assert_both(&format!("border_cast_{name}"), &right, &[], 42);
    }
    let without =
        "let mut all: Vec = vec_new(); all = vec_push(all, v); return sum(vec_get(all, 0));";
    let plain = program("", "let v: Grant = Grant { a: 40, b: 2 };", without);
    assert_later("border_no_cast", &plain, &[]);
}

/// `(name, declared element, bound element, literal)`.
const LISTS: &[(&str, &str, &str, &str)] = &[
    ("text_of_numbers", "String", "i64", "[1, 2]"),
    ("numbers_of_texts", "i64", "String", "[\"a\", \"b\"]"),
    ("records", "Grant", "Other", "[Other { b: 1, a: 2 }]"),
    ("floats", "i64", "f64", "[1.5, 2.5]"),
    ("lists_of_lists", "array<i64>", "array<String>", "[[\"a\"]]"),
];

#[test]
fn a_list_has_one_element_type() {
    for (name, declared, bound, literal) in LISTS {
        let program = |element: &str, literal: &str| {
            format!(
                "{DECLS}fn count(all: array<{declared}>) -> i64 {{ return all.length; }}\n\
                 fn score() -> i64 {{ let v: array<{element}> = {literal}; return count(v); }}\n"
            )
        };
        let wrong = program(bound, literal);
        // Nobody reads a field of the records.
        if *name == "records" {
            assert_later("border_list_records", &wrong, &[]);
        } else {
            assert_wrong_program(&format!("border_list_{name}"), &wrong, &[], "E2001");
        }
        let right = program(declared, "[]");
        assert_both(&format!("border_list_{name}_right"), &right, &[], 0);
    }
    // Each whole number has a slot of one width, so a list of narrow ones is read rightly.
    for (name, element, literal) in [
        ("widths", "u8", "[1, 2]"),
        ("bools", "bool", "[true, false]"),
    ] {
        let source = format!(
            "fn count(all: array<i64>) -> i64 {{ return all.length; }}\n\
             fn score() -> i64 {{ let v: array<{element}> = {literal}; return count(v); }}\n"
        );
        let (status, log) = check(&format!("border_list_{name}_check"), &source, &[]);
        let warned = log.contains(" warn: ") && log.contains(&format!("array<{element}>"));
        assert!(status == 0 && warned, "{name}:\n{log}");
        assert_both(&format!("border_list_{name}"), &source, &[], 2);
    }
}

/// `words` holds texts for the body, also where one caller passes numbers.
const SORT: &str = "fn sort(words: array<String>) -> i64 { let mut n: i64 = 0; \
    for i in 1..words.length { if words[i - 1] > words[i] { n += 1; } } return n; }\n";

#[test]
fn a_call_does_not_change_the_type_of_a_parameter() {
    let right = "let w: array<String> = [\"b\", \"a\"]; ";
    let wrong = "let c: array<i64> = [2, 1]; sort(c); ";
    for (name, calls, codes) in [
        ("right", right.to_string(), vec!["E2005"]),
        ("wrong", format!("{right}{wrong}"), vec!["E2005", "E2001"]),
    ] {
        let program = format!("{SORT}fn score() -> i64 {{ {calls}return sort(w); }}\n");
        let (status, log) = check(&format!("border_inside_{name}"), &program, &[]);
        assert_eq!(status, 1, "{log}");
        for code in codes {
            assert!(log.contains(code), "{name}: {code}\n{log}");
        }
    }
    // A caller whose value has no known type hides nothing either.
    let open = "fn keep<T>(x: T) -> i64 { return sort(x); }\n";
    let program = format!("{SORT}{open}fn score() -> i64 {{ return 0; }}\n");
    let (status, log) = check("border_inside_open", &program, &[]);
    assert!(status == 1 && log.contains("E2005"), "{log}");
}

#[test]
fn a_type_name_that_nothing_declares_is_named() {
    for (name, function) in [
        ("parameter", "fn f(x: Nothing) -> i64 { return 1; }"),
        ("element", "fn f(x: array<Nothing>) -> i64 { return 1; }"),
        ("reference", "fn f(x: &Nothing) -> i64 { return 1; }"),
        ("result", "fn f(x: i64) -> Nothing { return x; }"),
    ] {
        let program = format!("{function}\nfn score() -> i64 {{ return 1; }}\n");
        assert_later(&format!("border_unknown_{name}"), &program, &[]);
        let known = format!("type Nothing = i64;\n{program}");
        assert_both(&format!("border_known_{name}"), &known, &[], 1);
    }
    let generic =
        "fn f<T>(x: T, all: array<T>) -> i64 { return 1; }\nfn score() -> i64 { return 1; }\n";
    assert_both("border_type_parameter", generic, &[], 1);
    // Each program sees the list and the map of std, and the types of a module of std that it
    // imports, also where only the trace is written.
    let ambient = "import std.rational;\nfn f(v: Vec, m: Map, r: Rat, n: BigInt) -> i64 { return 1; }\n\
        fn main() -> i64 { return 1; }\n";
    let dir = scratch_dir("type_at_border_ambient");
    std::fs::write(dir.join("main.mind"), ambient).expect("a program");
    for args in [
        &["check", "--no-fmt", "main.mind"][..],
        &["main.mind", "--emit-mic3", "m"],
    ] {
        let mut run = Command::new(require_mindc());
        let out = run.args(args).current_dir(&dir).output().expect("a run");
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{args:?}\n{log}");
    }
    // A type parameter is a type in its own function only, and `Nothing<i64>` is no type either.
    for (name, function) in [
        ("other_function", "fn g(x: T) -> i64 { return 1; }"),
        (
            "with_arguments",
            "fn g(x: Nothing<i64>) -> i64 { return 1; }",
        ),
        ("part", "fn g(x: Option<Nothing>) -> i64 { return 1; }"),
        ("no_part", "fn g(x: Option) -> i64 { return 1; }"),
    ] {
        let program = format!("{function}\n{generic}");
        assert_later(&format!("border_unknown_{name}"), &program, &[]);
    }
}

const MODULES: &[(&str, &str)] = &[
    (
        "base",
        "pub struct Grant { pub a: i64, pub b: i64 }\n\
         pub fn make() -> Grant { return Grant { a: 40, b: 2 }; }\n\
         pub fn sum(g: Grant) -> i64 { return g.a + g.b; }\n",
    ),
    (
        "other",
        "pub struct Grant { pub b: i64, pub a: i64 }\n\
         pub fn make_other() -> Grant { return Grant { a: 1, b: 2 }; }\n",
    ),
];

/// Two modules can have a record of one name: they are two types.
#[test]
fn a_record_of_another_module_is_another_type() {
    let right = "import base;\nfn score() -> i64 { let g: base.Grant = base.make(); return base.sum(g); }\n";
    assert_both("border_module_right", right, MODULES, 42);
    let through = "import base;\nfn again(g: base.Grant) -> i64 { return base.sum(g); }\n\
        fn score() -> i64 { return again(base.make()); }\n";
    assert_both("border_module_through", through, MODULES, 42);
    let wrong = "import base;\nfn score() -> i64 { return base.sum(\"ab\"); }\n";
    assert_wrong_program("border_module_text", wrong, MODULES, "E2001");
    let wrong = "import base;\nimport other;\n\
        fn score() -> i64 { return base.sum(other.make_other()); }\n";
    // The function of another module is not followed: a warning, and the sum is the same.
    assert_later("border_module_other_check", wrong, MODULES);
    assert_build("border_module_other", wrong, MODULES, 3);
    let own = "import base;\nstruct Own { a: i64, b: i64 }\n\
        fn score() -> i64 { let o: Own = Own { a: 40, b: 2 }; return base.sum(o); }\n";
    assert_later("border_module_own_check", own, MODULES);
    assert_both("border_module_own", own, MODULES, 42);
}
