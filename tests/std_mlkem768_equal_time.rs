// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! ML-KEM-768 decapsulation of `std.mlkem768`: in the release build no jump and
//! no address depends on the secret key, also not on whether the ciphertext
//! was right.

#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

#[path = "support/mind_program.rs"]
mod program;

#[path = "support/memcheck.rs"]
mod memcheck;

#[test]
fn no_secret_of_mlkem_decides_a_jump_or_an_address() {
    memcheck::check(
        "kem_secret",
        include_str!("crypto_ct/kem_secret.mind"),
        &[
            memcheck::Case {
                id: 30,
                what: "decaps, right ciphertext",
                places: &["jump program"],
            },
            memcheck::Case {
                id: 31,
                what: "decaps, changed ciphertext",
                places: &["jump program"],
            },
        ],
    );
}
