// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A program that 0.10.8 built with no message, and that is right by its documents, keeps its
//! value: on both back ends and in `mindc test`. A form that release 0.11 refuses, or gives another
//! value, has one warning, and the form that the warning names has the same value and none.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test kept_values_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows;

const TABLE: &str = include_str!("fixtures/kept_values.tsv");
/// How each warning about a later release says so.
const LATER: &str = "0.11";
/// The warning at the place where a `bool` goes into an `i64`, which stands beside the one that is
/// asked for.
const TRUTH_AS_NUMBER: &str = "expected `i64`, and this is `bool`";

fn judge(row: &[&str]) {
    let [rule, name, want, warned, native, program] = row else {
        panic!("a row has six parts: {row:?}");
    };
    let (row, program) = (format!("{rule}_{name}"), program.replace("\\n", "\n"));
    // A line `--- util.mind` in a program starts another file.
    let mut texts = program.split("\n--- ");
    let own = texts.next().unwrap_or_default();
    let files = texts.filter_map(|text| text.split_once(".mind\n"));
    let files: Vec<(&str, &str)> = files.collect();
    let main = format!("{own}\nfn main() -> i64 {{ print(value()); return 0; }}\n");
    // No `print` in this one: its call alone brings a check of each place, also a missing one.
    let bare = format!("{own}\nfn main() -> i64 {{ return value(); }}\n");
    for (by, log) in name_rows::said(&row, &bare, &files) {
        let later = |line: &&str| line.contains(LATER) && !line.contains(TRUTH_AS_NUMBER);
        let told: Vec<&str> = log.lines().filter(later).collect();
        // A native build that refuses the program by name tells no more.
        if told.is_empty() && by == "native" && log.contains("error[backend-native]") {
            continue;
        }
        match *warned {
            "-" => assert!(told.is_empty(), "{row}: {by} warns\n{log}"),
            part => assert!(
                told.len() == 1 && told[0].contains(part),
                "{row}: {by}: one warning {part:?}\n{log}"
            ),
        }
    }
    let gives = match *native {
        "builds" => name_rows::both,
        _ => name_rows::gives,
    };
    gives(&row, &main, &files, want);
    let test = format!("{own}\n#[test]\nfn keeps() {{ assert(value() == {want}); }}\n");
    name_rows::tested(&format!("{row}_test"), &test, &files, 1);
}

fn assert_rule(rule: &str, count: usize) {
    let lines = TABLE.lines().filter(|line| !line.starts_with('#')).skip(1);
    let rows = lines.map(|line| line.split('\t').collect::<Vec<_>>());
    let rows: Vec<_> = rows.filter(|row| row[0] == rule).collect();
    assert_eq!(rows.len(), count, "the rows of {rule}");
    // A few programs at a time: each child needs open files.
    for few in rows.chunks(6) {
        std::thread::scope(|scope| {
            for row in few {
                scope.spawn(|| judge(row));
            }
        });
    }
}

macro_rules! rules {
    ($($rule:ident: $count:expr),* $(,)?) => {
        $(#[test]
        fn $rule() {
            assert_rule(stringify!($rule), $count);
        })*

        #[test]
        fn each_row_has_a_rule() {
            let rows = TABLE.lines().filter(|line| !line.starts_with('#')).skip(1).count();
            assert_eq!(rows, 0 $(+ $count)*, "a row that no test reads");
        }
    };
}

rules!(
    constant_without_a_type: 25,
    element_without_a_type: 10,
    number_in_the_place_of_a_bool: 16,
    value_of_a_test_run: 15,
    bits_in_a_calculation: 30,
    operator_behind_a_last_brace: 20,
    lent_number_that_comes_back: 4,
    number_outside_of_its_place: 60,
    number_beside_a_smaller_type: 35,
    number_below_zero_and_a_later_u64: 10,
    number_beside_a_float: 35,
    number_beside_an_integer_on_another_way: 20,
    payload_of_two_types: 26,
    minus_of_a_later_payload: 20,
    constant_below_zero_beside_an_unsigned_value: 22,
    exit_in_the_condition_of_a_loop: 25,
    tuple_with_more_parts: 9,
    truth_arms_on_zero_or_one: 11,
);
