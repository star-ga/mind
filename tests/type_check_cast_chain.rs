// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A chain of casts to a named type checks in linear time.
//!
//! `expr as T` infers its operand. When `T` is a name the checker does not
//! resolve, the operand must not be inferred a second time: each nested cast
//! would double the work.

use std::time::Duration;

#[test]
fn a_cast_chain_to_a_named_type_checks_in_linear_time() {
    // 64 casts to an unresolved name: 2^64 operand inferences if each cast infers twice.
    let src = format!(
        "fn main() -> i64 {{\n    let x: i64 = 1{} as i64;\n    return x;\n}}\n",
        " as Meters".repeat(64)
    );
    let (tx, rx) = std::sync::mpsc::channel();
    // The recursion is 64 frames deep either way; a large stack keeps the test about time only.
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            let opts = libmind::pipeline::CompileOptions::default();
            let _ = libmind::pipeline::compile_source(&src, &opts);
            let _ = tx.send(());
        })
        .expect("spawn the checker thread");
    assert!(
        rx.recv_timeout(Duration::from_secs(20)).is_ok(),
        "the cast chain did not finish type checking in 20 s"
    );
}
