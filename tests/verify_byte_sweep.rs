// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Every-byte integrity gate of `mindc verify`.
//!
//! For each artifact of a fixed set and each byte, the gate writes the artifact
//! with that byte XOR 0x01 and, separately, XOR 0xFF, runs the BUILT
//! `mindc verify` in the mode of the artifact's form, and judges the verdict:
//!
//! * plain (`--emit-mic3`): an accepted change must report `attested: no`;
//! * unsigned evidence (`--emit-evidence`, with a parent, with collapse
//!   receipts, with application keys): a change is refused, or the decoded body
//!   is unchanged and every changed MAP entry is in [`LISTED`] (the fields the
//!   verify note names as not authenticated), and the text or `--json` report
//!   shows the change;
//! * signed (`pqc-hybrid-ml-dsa-87-slh-dsa-256s`) and verified against both
//!   pinned keys: EVERY change is refused. No exception.
//!
//! The accepted counts per form and field class are pinned in a verdict table;
//! a change of any count fails until the table is edited in review.
//!
//! The gate proves in every run that it can fail: the unchanged artifacts pass
//! (positive controls), the pin is refused with another key pair, with one leg
//! only and on a stripped signature, the run count is `2 x bytes` with at least
//! one accepted change of each required listed class, and a planted strict
//! table (substrate removed from [`LISTED`]) MUST fail on the same rows.
//!
//! Test keys only: two seed pairs from the OS random source, per run, in a
//! temp dir that is removed. The changed-byte classifier is the test's own MAP
//! reader (`support/mic3_map.rs`), not the compiler's.

mod common;
#[path = "support/mic3_map.rs"]
mod mic3_map;

#[cfg(not(all(
    feature = "std-surface",
    feature = "evidence-mldsa",
    feature = "evidence-slhdsa"
)))]
#[test]
fn the_sweep_needs_both_signing_features() {
    assert!(
        std::env::var_os("MIND_TEST_REQUIRE_PQC").is_none(),
        "MIND_TEST_REQUIRE_PQC is set but std-surface + evidence-mldsa + evidence-slhdsa are \
         not all compiled in: the every-byte sweep did not run"
    );
}

#[cfg(all(
    feature = "std-surface",
    feature = "evidence-mldsa",
    feature = "evidence-slhdsa"
))]
mod sweep {
    use super::mic3_map::{Entry, emit, parse_map, scratch, verify, with_map};
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const P: [&str; 12] = [
        "tests/lang_conformance/expressions/op_mul.mind",
        "tests/lang_conformance/expressions/compound_bitshift.mind",
        "tests/lang_conformance/lexical/lex_int_sign_neg.mind",
        "tests/lang_conformance/items/fn_basic.mind",
        "tests/lang_conformance/control/return_early.mind",
        "tests/lang_conformance/control/block_arg.mind",
        "tests/lang_conformance/control/else_if.mind",
        "tests/lang_conformance/control/match_wildcard.mind",
        "tests/lang_conformance/types/array_index.mind",
        "tests/lang_conformance/types/const_array_ok.mind",
        "tests/lang_conformance/expressions/nan_ne.mind",
        "tests/lang_conformance/types/c_cast_i64_f64_inner.mind",
    ];
    const C: [&str; 2] = [
        "examples/gauss_collapse.mind",
        "examples/geometric_collapse.mind",
    ];

    /// Fields of an unsigned evidence artifact that no check authenticates.
    const LISTED: [&str; 5] = ["substrate", "toolchain", "parent", "app", "receipt"];

    /// Listed classes that must see at least one accepted change, per form.
    const REQUIRED: [(&str, &[&str]); 4] = [
        ("f2", &["substrate", "toolchain"]),
        ("f5", &["substrate", "toolchain", "parent"]),
        ("f6", &["substrate", "toolchain"]),
        ("f7", &["substrate", "toolchain", "app"]),
    ];

    /// Pinned verdict table of the per-pull-request set: (form, class, accepted).
    /// Measured on the head of this change (2026-11-27); signed forms: 0 accepted.
    const EXPECTED_PR: &[(&str, &str, usize)] = &[
        ("f1", "plain", 146),
        ("f2", "substrate", 18),
        ("f2", "toolchain", 36),
        ("f5", "parent", 384),
        ("f5", "substrate", 18),
        ("f5", "toolchain", 36),
        ("f6", "receipt", 1),
        ("f6", "substrate", 6),
        ("f6", "toolchain", 12),
        ("f7", "app", 176),
        ("f7", "substrate", 18),
        ("f7", "toolchain", 36),
    ];

    /// Pinned verdict table of the release set (`byte_sweep_full`).
    /// Measured 2026-11-27: 1,076,490 runs, 88 artifacts; signed forms: 0 accepted.
    const EXPECTED_FULL: &[(&str, &str, usize)] = &[
        ("f1", "plain", 276),
        ("f2", "substrate", 36),
        ("f2", "toolchain", 72),
        ("f5", "parent", 768),
        ("f5", "substrate", 36),
        ("f5", "toolchain", 72),
        ("f6", "receipt", 1),
        ("f6", "substrate", 6),
        ("f6", "toolchain", 12),
        ("f7", "app", 352),
        ("f7", "substrate", 36),
        ("f7", "toolchain", 72),
    ];

    struct Scope {
        p: Vec<usize>,
        signed_p: Vec<usize>,
        sup_p: Vec<usize>,
        sup_c: Vec<usize>,
    }

    struct Art {
        form: &'static str,
        prog: String,
        bytes: Vec<u8>,
        body_len: usize,
        args: Vec<String>,
        offsets: Vec<usize>,
    }

    struct Keys {
        env: Vec<(&'static str, String)>,
        mldsa: String,
        slhdsa: String,
    }

    #[derive(Debug)]
    struct Accepted {
        form: &'static str,
        prog: String,
        off: usize,
        xor: u8,
        classes: Vec<String>,
        same_report: bool,
        unattested: bool,
    }

    /// `n` random bytes as hex: the OS random source, else the std hasher seed.
    fn seed_hex(n: usize) -> String {
        use std::io::Read;
        let mut b = vec![0u8; n];
        let urandom = std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b));
        if urandom.is_err() {
            use std::hash::{BuildHasher, RandomState};
            b = (0..n)
                .map(|i| RandomState::new().hash_one(i) as u8)
                .collect();
        }
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    fn make_keys(dir: &Path, tag: &str) -> Keys {
        let env = vec![
            ("MIND_EVIDENCE_MLDSA87_KEY", seed_hex(32)),
            ("MIND_EVIDENCE_SLHDSA_KEY", seed_hex(96)),
        ];
        let out = dir.join(format!("keyprobe-{tag}.mic3"));
        emit(P[0], "--emit-evidence", &out, &[], &env);
        let v: serde_json::Value =
            serde_json::from_slice(&verify(&out, &["--json"]).stdout).expect("verify --json");
        let pk = |f: &str| {
            v[f].as_str()
                .unwrap_or_else(|| panic!("no {f}: {v}"))
                .to_string()
        };
        Keys {
            mldsa: pk("signature_mldsa87_pubkey"),
            slhdsa: pk("signature_slhdsa_pubkey"),
            env,
        }
    }

    fn pin(k: &Keys) -> Vec<String> {
        ["--signer-pubkey", &k.mldsa, "--signer-pubkey", &k.slhdsa]
            .map(String::from)
            .to_vec()
    }

    /// Every offset, or (`stride`) every offset outside the `signature.*`
    /// values plus every 16th byte inside them.
    fn offsets(bytes: &[u8], body_len: usize, stride: bool) -> Vec<usize> {
        if !stride {
            return (0..bytes.len()).collect();
        }
        let map = parse_map(bytes, body_len).expect("signed MAP parses");
        let blobs: Vec<(usize, usize)> = map
            .iter()
            .filter(|e| e.key.starts_with(b"signature."))
            .map(|e| e.span)
            .collect();
        (0..bytes.len())
            .filter(|o| {
                blobs
                    .iter()
                    .find(|(a, b)| a <= o && o < b)
                    .is_none_or(|(a, _)| (o - a) % 16 == 0)
            })
            .collect()
    }

    // The build, run, table and gate parts (moved unchanged, same module).
    include!("verify_byte_sweep/build_run.rs");
    include!("verify_byte_sweep/gate.rs");
}
