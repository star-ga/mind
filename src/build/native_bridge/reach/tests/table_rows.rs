// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The rows of the table against their owners: the reference lowering, the parts of the compiler and
//! its trim.
//!
//! These tests go with the repair: the reader of reach in the self-hosted front end replaces it (`examples/mindc_mind/nb_std_trim.mind`).

use super::*;
use std::collections::{BTreeSet, HashMap};

/// The function that a lowering calls stays with all that it names, though no word of it stands in the
/// text of the program: the reference lowering of the program is asked what it calls.
// Mutants: a row of the table is missing; the table is not read.
#[test]
fn a_function_that_a_lowering_calls_stays_without_a_word_of_it() {
    let (modules, std) = shipped();
    let whole = std
        .iter()
        .map(|text| String::from_utf8(text.clone()).expect("text"));
    let of_std: BTreeSet<String> = functions(&whole.collect::<Vec<_>>()).into_iter().collect();
    let mut seen = BTreeSet::new();
    for program in [
        "fn main() -> i64 { let mut v: array<i64> = [1, 2]; v.push(5); v.set(0, 7); return v.pop() + v.get(0) + v.len(); }\n",
        "fn main() -> i64 { let mut v: array<i64> = array<i64>.new(); v.push(5); for x in v { print(x); } return v[0]; }\n",
        "fn main() -> i64 { print(\"text\"); return 0; }\n",
    ] {
        let stayed: BTreeSet<String> = functions(&left(&modules, &std, program))
            .into_iter()
            .collect();
        for name in calls_of(program) {
            if !of_std.contains(&name) {
                continue;
            }
            assert!(!program.contains(&name), "`{name}` stands in the text");
            assert!(
                stayed.contains(&name),
                "`{name}` is called and went: {program}"
            );
            seen.insert(name);
        }
    }
    let wanted = [
        "print_bytes",
        "vec_get",
        "vec_len",
        "vec_new",
        "vec_push",
        "vec_set",
    ];
    assert_eq!(seen.iter().collect::<Vec<_>>(), wanted, "the control");
    // What such a function calls stays too.
    assert_eq!(stay(&gives("a[0]")), OF_THE_COMPILER);
}

/// Each function that the reference lowering of `program` calls.
fn calls_of(program: &str) -> Vec<String> {
    use crate::ir::Instr;
    fn walk(body: &[Instr], found: &mut Vec<String>) {
        for instr in body {
            if let Instr::Call { name, .. } = instr {
                found.push(name.clone());
            }
            for inner in crate::ir::instr_bodies(instr) {
                walk(inner, found);
            }
        }
    }
    let module = crate::parser::parse(program).expect("the program parses");
    let lowered = crate::eval::string_equality::segments::lower_seeded_reference(&module).0;
    let mut found = Vec::new();
    walk(&lowered.expect("the program lowers").instrs, &mut found);
    found
}

/// The number that a name is in the text of a part of the compiler: eight bytes for each word.
fn word(bytes: &[u8]) -> u64 {
    let bytes = bytes.iter().take(8).rev();
    bytes.fold(0, |word, b| word << 8 | u64::from(*b))
}

/// A part of the compiler that knows a function of std has its name as one or two numbers near each
/// other. Each such name is in the table.
// Mutant: a row of the table is missing.
#[test]
fn the_table_has_each_name_that_a_part_of_the_compiler_spells() {
    let (_, std) = shipped();
    let whole = std
        .iter()
        .map(|text| String::from_utf8(text.clone()).expect("text"));
    let names = functions(&whole.collect::<Vec<_>>());
    let table: Vec<&str> = table::own_calls().collect();
    let parts = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/mindc_mind");
    let (mut spelled, mut files) = (BTreeSet::new(), 0);
    for part in std::fs::read_dir(parts).expect("the parts") {
        let path = part.expect("a part").path();
        if path.extension().is_none_or(|kind| kind != "mind") {
            continue;
        }
        files += 1;
        let text = String::from_utf8_lossy(&std::fs::read(&path).expect("a part")).into_owned();
        let mut places: HashMap<u64, Vec<usize>> = HashMap::new();
        for (line, text) in text.lines().enumerate() {
            let code = text.split("//").next().unwrap_or_default();
            for number in code
                .split(|c: char| !c.is_ascii_digit())
                .filter(|n| n.len() > 3)
            {
                let number = number.parse().unwrap_or(0);
                places.entry(number).or_default().push(line);
            }
        }
        for name in names.iter().filter(|name| name.len() > 3) {
            let first = places.get(&word(name.as_bytes())).into_iter().flatten();
            let near = |line: &usize| {
                let rest = name.as_bytes().get(8..).filter(|rest| !rest.is_empty());
                let rest = rest.map(|rest| places.get(&word(rest)).cloned().unwrap_or_default());
                rest.is_none_or(|rest| rest.iter().any(|other| other.abs_diff(*line) < 8))
            };
            if first.into_iter().any(near) {
                spelled.insert(name.as_str());
            }
        }
    }
    assert!(files > 300, "the control: {files} parts");
    let known = ["string_get_byte", "string_len", "vec_push"];
    assert!(
        known.iter().all(|name| spelled.contains(name)),
        "the control: {spelled:?}"
    );
    let missing: Vec<_> = spelled
        .iter()
        .filter(|name| !table.contains(name))
        .collect();
    assert!(missing.is_empty(), "{missing:?} are not in the table");
}

/// The words that keep a whole function are those of the trim of the compiler, and a function with one
/// of them stays with all that it names.
// Mutants: a word of the table is missing; a function with such a word can go.
#[test]
fn the_table_has_each_word_of_the_trim_of_the_compiler() {
    let trim = file("examples/mindc_mind/nb_std_trim_scan.mind");
    let part = |name: &str| {
        let from = trim.split(&format!("pub fn {name}(")).nth(1).expect(name);
        from.split("\npub fn ").next().expect(name).to_string()
    };
    let text = ["nbst_odd_word", "nbst_odd_word2", "nbst_u64_at"]
        .map(part)
        .concat();
    let numbers = text
        .split(|c: char| !c.is_ascii_digit())
        .filter(|n| n.len() > 3);
    let trim: BTreeSet<u64> = numbers.map(|n| n.parse().expect("a number")).collect();
    // `nbst_key`: the bytes of a short word and their count. The last three are kinds of the lexer.
    let key = |form: &&str| word(form.as_bytes()) + form.len() as u64;
    let forms = table::FORMS
        .iter()
        .filter(|form| !["fn", "import", "use"].contains(*form));
    assert_eq!(forms.map(|form| key(&form)).collect::<BTreeSet<_>>(), trim);
    let with = |odd: &str| {
        let std = [format!("{FIRST}{odd}"), SECOND.to_string()].map(String::into_bytes);
        left(&["first", "second"], &std, &gives("a[0]")).concat()
    };
    let forms = table::FORMS.map(|form| format!("fn odd(x: i64) -> i64 {{\n    {form} deep\n}}\n"));
    let more = [
        "fn odd(x: i64) -> i64 {\n    let (a, b) = deep(x);\n    a\n}\n",
        "fn odd(x: i64) -> i64 {\n    let Big = deep(x);\n    x\n}\n",
        "fn odd(x: i64) -> i64 {\n    let mut Big = deep(x);\n    x\n}\n",
        "fn odd(x: i64) -> Pair<i64> {\n    if deep(x) { x } else { 0 }\n}\n",
        "unsafe fn odd(x: i64) -> i64 {\n    deep(x)\n}\n",
    ];
    for odd in forms.into_iter().chain(more.map(str::to_string)) {
        let text = with(&odd);
        assert!(text.contains(&odd) && text.contains("fn deep("), "{odd}");
    }
    for plain in [
        "fn odd(x: i64) -> i64 {\n    deep(x as *const u8)\n}\n",
        "fn odd(x: i64) -> Pair<i64> {\n    deep(x)\n}\n",
    ] {
        let text = with(plain);
        assert!(
            !text.contains("fn odd(") && !text.contains("fn deep("),
            "{plain}"
        );
    }
}

/// The methods of the table are those that the lane admits: each other one is refused there.
// Mutant: a method of the table is missing, or one is there that std has to give.
#[test]
fn the_table_has_the_methods_that_the_compiler_lowers() {
    let admitted = |method: &str| {
        ["", "1", "0, 1"].iter().any(|args| {
            let text = format!(
                "fn main() -> i64 {{ let mut v: array<i64> = [1]; v.{method}({args}); return 0; }}\n"
            );
            let admits = crate::ir::native_lane_profile::profile_lane_admits_source;
            crate::parser::parse(&text).is_ok_and(|module| admits(&module, true).is_ok())
        })
    };
    for method in ["push", "set"] {
        assert!(admitted(method), "the control: {method}");
    }
    let (_, std) = shipped();
    let whole = std
        .iter()
        .map(|text| String::from_utf8(text.clone()).expect("text"));
    for name in functions(&whole.collect::<Vec<_>>()) {
        let method = name.rsplit('_').next().expect("a word");
        let known = table::is_own_method(method.as_bytes());
        assert!(
            known || !admitted(method),
            "`{method}` is no method of the table"
        );
    }
}
