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
use common::name_rows::table;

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
    number_class,
    number_in_bool,
);
