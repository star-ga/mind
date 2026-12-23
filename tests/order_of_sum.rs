// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! "Order of a sum" of the language: every float sum is cut into blocks of 4096
//! elements, a block has 8 lanes from +0.0, their fold and the rest of the block,
//! and the blocks are joined in a fixed tree. The order decides the bits, so each
//! place that adds floats is compared with one reference, bit for bit.
//!
//! - `order_of_sum/reference.rs`: the reference, written as the recursion of the text;
//! - `order_of_sum/kernels.rs`: the f32 kernels of `std.blas`, C and MLIR form;
//! - `order_of_sum/tensors.rs`: `sum` and `mean` of tensors in f32 and f64.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!                   --test order_of_sum`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "order_of_sum/kernels.rs"]
mod kernels;
#[path = "order_of_sum/reference.rs"]
mod reference;
#[path = "order_of_sum/tensors.rs"]
mod tensors;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

/// Build `src` to a shared library, or `None` when the MLIR tools are absent
/// (a failure under `MIND_BENCH_REQUIRE=1`).
fn build(name: &str, src: &str) -> Option<PathBuf> {
    let dir = common::scratch_dir("order_of_sum");
    let (file, so) = (
        dir.join(format!("{name}.mind")),
        dir.join(format!("{name}.so")),
    );
    std::fs::write(&file, src).expect("write the source");
    let out = Command::new(common::require_mindc())
        .arg(&file)
        .arg("--emit-shared")
        .arg(&so)
        .output()
        .expect("run mindc");
    common::gate::compiled("order_of_sum", &out).then_some(so)
}

/// Fail with the number of wrong sums and the first one for each function (the
/// first word of a line), so one run shows each place that differs.
fn none_wrong(wrong: &[String], compared: usize) {
    assert!(compared > 0, "nothing was compared");
    let mut places: BTreeMap<&str, (usize, &str)> = BTreeMap::new();
    for line in wrong {
        let place = line.split(' ').next().unwrap_or(line);
        places.entry(place).or_insert((0, line)).0 += 1;
    }
    let shown: Vec<String> = places
        .values()
        .map(|(n, first)| format!("{n} wrong, the first: {first}"))
        .collect();
    assert!(
        wrong.is_empty(),
        "{} of {compared} sums differ:\n{}",
        wrong.len(),
        shown.join("\n")
    );
    println!("order_of_sum: {compared} sums equal the reference");
}
