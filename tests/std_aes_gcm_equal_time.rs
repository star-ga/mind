// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! AES-128 and AES-128-GCM of `std.aes_gcm`: in the release build no jump and
//! no address depends on the key or on the text, but the one on "tag right?".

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
fn no_secret_of_aes_gcm_decides_a_jump_or_an_address() {
    memcheck::check(
        "gcm_secret",
        include_str!("crypto_ct/gcm_secret.mind"),
        &[
            memcheck::Case {
                id: 20,
                what: "one block",
                places: &["jump program"],
            },
            memcheck::Case {
                id: 21,
                what: "seal",
                places: &["jump program"],
            },
            memcheck::Case {
                id: 22,
                what: "open, right tag",
                places: &["jump mind.aes128_gcm_decrypt", "jump program"],
            },
            memcheck::Case {
                id: 23,
                what: "open, wrong tag",
                places: &["jump mind.aes128_gcm_decrypt"],
            },
        ],
    );
}
