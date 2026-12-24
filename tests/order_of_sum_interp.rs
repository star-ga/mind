// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! "Order of a sum" in the CPU interpreter: `sum`, `mean` and `dot` of tensors
//! with a buffer give the bits of the reference, below and above one block. The
//! built program is compared in `order_of_sum.rs`.
//!
//! Gate: `cargo test --features cpu-exec --test order_of_sum_interp`

#![cfg(feature = "cpu-exec")]

#[path = "order_of_sum/reference.rs"]
mod reference;

use libmind::eval::value::TensorVal;
use libmind::exec::cpu::{exec_dot, exec_mean_all, exec_sum_all};
use reference::{Rng, canon, sum};

fn tensor(x: &[f32]) -> TensorVal {
    TensorVal::from_materialized_f32(vec![x.len()], x.to_vec())
}

fn bits(t: &TensorVal) -> u32 {
    canon(t.as_f32().expect("materialized")[0])
}

/// A `Dot` of two matrices is a `MatMul`: 7.0 from left to right, not 14.0.
#[test]
fn a_dot_of_two_matrices_adds_from_left_to_right() {
    let row = reference::example_16(16_777_216.0_f32);
    let row = TensorVal::from_materialized_f32(vec![1, 16], row);
    let column = TensorVal::from_materialized_f32(vec![16, 1], vec![1.0; 16]);
    let product = exec_dot(&row, &column).expect("a value");
    assert_eq!(
        (product.shape.len(), bits(&product)),
        (2, 7.0_f32.to_bits())
    );
}

#[test]
fn the_interpreter_equals_the_recursion() {
    let mut rng = Rng(0x5eed_0006);
    let mut wrong = vec![];
    let long = [4095, 4096, 4097, 8192, 8193, 12288, 12289, 20481, 65536];
    let mut inputs: Vec<Vec<f32>> = (1..=40).chain(long).map(|n| rng.floats(n, 30)).collect();
    inputs.push(reference::example_16(16_777_216.0));
    inputs.push(reference::example_12289());
    inputs.push(vec![-0.0; 16]);
    // Seven blocks leave three open sums (4, 2 and 1 blocks): 2^24 + (1.0 + 1.0) is
    // 16777218.0, and each other order of these three gives 16777216.0.
    let mut seven = vec![0.0_f32; 28672];
    (seven[0], seven[16384], seven[24576]) = (16_777_216.0, 1.0, 1.0);
    assert_eq!(sum(&seven), 16_777_218.0);
    inputs.push(seven);
    for x in &inputs {
        let (n, y) = (x.len(), rng.floats(x.len(), 12));
        let products: Vec<f32> = x.iter().zip(&y).map(|(a, b)| a * b).collect();
        let got = [
            exec_sum_all(&tensor(x)),
            exec_mean_all(&tensor(x)),
            exec_dot(&tensor(x), &tensor(&y)),
        ]
        .map(|r| bits(&r.expect("a value")));
        let want = [sum(x), sum(x) / n as f32, sum(&products)].map(canon);
        if got != want {
            wrong.push(format!(
                "{n} elements: got {got:x?}, the text gives {want:x?}"
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {}:\n{}",
        wrong.len(),
        inputs.len(),
        wrong.join("\n")
    );
}
