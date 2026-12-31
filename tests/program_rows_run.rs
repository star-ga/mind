// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Tables of programs, one table for each rule: a program prints one answer on both back ends, or
//! it is refused by name. The programs and their answers stand in `tests/fixtures/program_rows/`.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test program_rows_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{said, table, test_prints, test_refused, tested};
use common::run_limit::{Awake, output_within};
use std::process::Command;
use std::time::Duration;

/// The programs of one rule; the test has the name of the table.
macro_rules! tables {
    ($($name:ident),* $(,)?) => {
        $(#[test]
        fn $name() {
            let text = include_str!(concat!("fixtures/program_rows/", stringify!($name), ".txt"));
            table(stringify!($name), text);
        })*
    };
}

tables!(
    inner_functions,
    enum_as_number,
    constant_stores,
    single_floats,
    constant_types,
    module_blocks,
    block_types,
    addresses,
    wider_places,
    wider_sources,
    wider_programs,
    block_values,
    print_arms,
    print_order,
    print_order_warning,
    narrow_casts,
    mixed_signs,
    constant_lists,
    tuple_lets,
    i32_parameters,
    cut_numbers,
    statement_exits,
    arm_names,
    record_order,
    run_order,
    number_steps,
    reaped_functions,
    same_returns,
    own_types,
    part_types,
    payload_names,
    one_arm_names,
    fixed_copies,
    fixed_names,
    second_names,
    compound_in_a_row,
    assigned_arrays,
    store_beside_a_value,
    number_class,
    float_lists,
    number_in_bool,
    bits_on_two_ways,
    number_methods,
    set_and_map,
    float_payloads,
    surplus_arguments,
    hidden_types,
    call_without_a_value,
    record_for_tuple,
    whole_sums,
    enum_in_a_number_place,
    main_return,
    open_ends,
    result_notes,
    type_gaps,
    own_variants,
    list_methods,
    passed_on_aliases,
    exits_in_a_test,
    constants_of_std_math,
    declared_twice,
    bytes_ends,
    bytes_texts,
    other_plain_enum,
    bytes_of_a_length,
    number_results,
    one_name_two_records,
);

/// The warning of a `print` that 0.10.8 wrote in another order stands one time in the check, in both
/// builds and in `mindc test`.
#[test]
fn a_print_in_another_order_is_told_on_each_way() {
    let program = "fn say(x: i64) -> i64 { print(x); return x; }\n\
                   fn main() -> i64 { print(\"b=\", say(9)); return 0; }\n";
    let mut told = said("print_order_ways", program, &[]).to_vec();
    let dir = common::scratch_dir("print_order_test");
    let tested = program
        .replace("fn main() -> i64", "#[test]\nfn one() -> bool")
        .replace("return 0;", "return true;");
    std::fs::write(dir.join("t.mind"), tested).expect("write the program");
    let mut command = Command::new(common::require_mindc());
    let out = command.args(["test", "t.mind"]).current_dir(&dir).output();
    let out = out.expect("spawn mindc test");
    let log = [out.stdout, out.stderr].concat();
    told.push(("test", String::from_utf8_lossy(&log).into_owned()));
    for (way, log) in told {
        let lines = log
            .lines()
            .filter(|l| l.contains("before the first byte of the `print`"));
        assert_eq!(lines.count(), 1, "{way}\n{log}");
        assert!(log.contains("print_order"), "{way}\n{log}");
    }
}

/// `mindc test` asks the rule of `one_name_two_records` too: a type is refused, a literal is not.
#[test]
fn a_name_of_two_records_in_a_test_run() {
    let pa = "pub struct R { x: i64, y: i64 }\npub fn p() -> R { return R { x: 3, y: 4 }; }\n";
    let qa = "pub struct R { y: i64, x: i64 }\npub fn q() -> R { return R { x: 1, y: 2 }; }\n";
    let files = &[("pa", pa), ("qa", qa)];
    let main = |body: &str| {
        let head = "use pa.R;\nimport qa;\nfn main() -> i64 { return 0; }\n";
        format!("{head}#[test]\nfn one() {{ {body} }}\n")
    };
    let row = "one_name_two_records";
    let typed = main("let r: R = qa.q(); assert r.x == 1;");
    test_refused(&format!("{row}_type"), &typed, files, "E2002");
    let ways = "let r = R { x: 3, y: 4 }; assert r.y == 4; let s: qa.R = qa.q(); assert s.x == 1;";
    tested(&format!("{row}_ways"), &main(ways), files, 1);
    // A text in a pattern is no code. No build takes such a pattern, `mindc test` does.
    let pa = "pub enum R { P(i64), T(String) }\npub fn p() -> R { return R::T(\"R::P\"); }\n";
    let qa = "pub enum R { T(String), P(i64) }\npub fn q() -> i64 { return 1; }\n";
    let arms = "pa.R::T(\"R::P\") => 6, pa.R::T(t) => 7, pa.R::P(k) => k";
    let text = main(&format!("assert match pa.p() {{ {arms} }} == 6;"));
    let text = text.replacen("use pa.R;", "use pa.R;\nimport pa;", 1);
    tested(&format!("{row}_text"), &text, &[("pa", pa), ("qa", qa)], 1);
}

/// `mindc test` prints what the image of each program of the table prints.
#[test]
fn float_lists_in_a_test_run() {
    let text = include_str!("fixtures/program_rows/float_lists.txt");
    let sections = text.split("\n=== ").skip(1);
    let rows = sections.filter_map(|section| {
        let (head, program) = section.split_once('\n')?;
        let (name, want) = head.split_once(" | prints ")?;
        Some((name, program, want))
    });
    // The test run has no `vec_push` of an `array<T>`, whatever its element is.
    let rows = rows.filter(|(_, program, _)| !program.contains("vec_push("));
    let rows: Vec<_> = rows.collect();
    assert!(rows.len() > 20, "{} programs", rows.len());
    for (name, program, want) in rows {
        test_prints(&format!("float_lists_test_{name}"), program, want);
    }
}

/// A name of a list of floats that also gets a fraction is no whole number: no build prints a part
/// of it.
#[test]
fn a_name_with_a_fraction_is_not_printed() {
    let main = "fn main() -> i64 { let v: array<f64> = [9, 5]; let mut a = v[0]; print(a); \
                a = a * 0.5; print(a); return 0; }";
    for (who, log) in said("float_lists_fraction", main, &[]) {
        assert!(who == "check" || log.contains("error"), "{who}\n{log}");
    }
}

/// A pause of the test and its image together, longer than the limit, takes one short look from it.
#[test]
fn a_pause_of_the_test_is_not_time_of_the_image() {
    let mut left = Awake::new(Duration::from_secs(20)).after(Duration::from_secs(30));
    let look = Duration::from_millis(100);
    let mut count = 0;
    while let Some(awake) = left {
        left = awake.after(look);
        count += 1;
    }
    assert_eq!(count, 199, "looks to the end of the limit");
}

/// An image that does not end is stopped at the limit, and what it wrote is kept.
#[test]
fn an_image_that_does_not_end_is_stopped() {
    let mut command = Command::new("sh");
    let command = command.args(["-c", "echo 7; exec sleep 60"]);
    let cut = output_within(command, Duration::from_secs(2)).expect_err("a stop");
    assert_eq!(cut.stdout, b"7\n");
    assert!(!cut.status.success());
}
