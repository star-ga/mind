// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number, a name and a key have the type that the program gives them, in every place. The
//! programs and their answers stand in `tests/fixtures/own_type_values.tsv`. The build with MLIR
//! gives each answer; the native back end gives it too, or refuses the program by name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test own_type_values_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{gives, refused};

const TABLE: &str = include_str!("fixtures/own_type_values.tsv");

/// One program, in a thread of its own: a panic of it names the row.
fn run(rule: &str, row: &[&str]) {
    let [_, name, want, program] = row else {
        panic!("a row of {rule} has four parts");
    };
    let (name, program) = (format!("{rule}_{name}"), program.replace("\\n", "\n"));
    // A line `//// util.mind` starts the other file of the program.
    let (main, files) = match program.split_once("\n//// util.mind\n") {
        Some((main, util)) => (main, &[("util", util)][..]),
        None => (&*program, &[][..]),
    };
    if want.starts_with('E') || want.contains("::") {
        refused(&name, main, files, want, "");
    } else {
        gives(&name, main, files, want);
    }
}

fn assert_rule(rule: &str) {
    let rows = TABLE.lines().map(|line| line.split('\t').collect());
    let rows: Vec<Vec<&str>> = rows.filter(|row: &Vec<&str>| row[0] == rule).collect();
    assert!(rows.len() > 2, "{rule} has {} rows", rows.len());
    // A few programs at a time: each child needs open files.
    for few in rows.chunks(6) {
        std::thread::scope(|scope| {
            for row in few {
                scope.spawn(move || run(rule, row));
            }
        });
    }
}

macro_rules! rules {
    ($($rule:ident),* $(,)?) => {
        $(#[test]
        fn $rule() {
            assert_rule(stringify!($rule));
        })*

        #[test]
        fn each_row_has_a_rule() {
            let known = [$(stringify!($rule)),*];
            for row in TABLE.lines().filter(|line| line.contains('\t')).skip(1) {
                let rule = row.split('\t').next().unwrap_or_default();
                assert!(known.contains(&rule), "no test reads the rule {rule}");
            }
        }
    };
}

rules!(
    sign_of_a_constant,
    sum_of_two_widths,
    operand_of_a_generic_call,
    result_of_a_bit_operator,
    operator_on_two_arrays,
    part_behind_a_borrow,
    block_that_sets_its_own_local,
    store_of_a_region,
    key_by_its_type,
    own_method_first,
    function_under_a_local,
    cast_to_isize,
    element_below_zero,
    literal_for_a_list,
    name_of_an_arm,
    match_on_a_record,
    each_case_has_an_arm,
    bound_of_a_counter,
    numbers_alone,
    number_is_never_cut,
    base_of_a_compound_place,
    word_of_32_bits,
    names_of_a_block,
);
