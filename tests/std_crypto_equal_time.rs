// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! ChaCha20-Poly1305, X25519 and the compare of the TLS 1.3 Finished value: in
//! the release build no jump and no address depends on a secret, but the one on
//! "tag right?".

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
fn no_secret_decides_a_jump_or_an_address() {
    memcheck::check(
        "rest_secret",
        include_str!("crypto_ct/rest_secret.mind"),
        &[
            memcheck::Case {
                id: 40,
                what: "chacha seal",
                places: &["jump program", "jump program"],
            },
            memcheck::Case {
                id: 41,
                what: "chacha open, right tag",
                places: &["jump mind.chacha20_poly1305_decrypt", "jump program"],
            },
            memcheck::Case {
                id: 42,
                what: "chacha open, wrong tag",
                places: &["jump mind.chacha20_poly1305_decrypt"],
            },
            memcheck::Case {
                id: 43,
                what: "x25519",
                places: &["jump program"],
            },
            memcheck::Case {
                id: 44,
                what: "finished check, right value",
                places: &["jump program"],
            },
            memcheck::Case {
                id: 45,
                what: "finished check, wrong value",
                places: &["jump program"],
            },
            memcheck::Case {
                id: 46,
                what: "server finished",
                places: &["jump program"],
            },
        ],
    );
}
