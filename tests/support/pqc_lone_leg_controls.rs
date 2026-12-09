// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A lone ML-DSA-65 leg is not a signature under a signed demand of `mindc verify`.
//!
//! Standalone ML-DSA-65 still signs and verifies, but it is outside the supported
//! profile, the ML-DSA-87 + SLH-DSA-SHAKE-256s hybrid (SECURITY.md). Before the
//! fix, `--require-signed`, `--signer-pubkey` and `MIND_EVIDENCE_VERIFY_PUBKEYS`
//! each accepted it with exit 0. Each must refuse it with exit 1 and its own label.

use std::process::Command;

use super::*;

/// Fixed TEST seed for the standalone ML-DSA-65 leg. Not a production key.
const TEST_MLDSA65_SEED: &str = "3333333333333333333333333333333333333333333333333333333333333333";

/// The label that the outside-profile refusal prints.
const LABEL: &str = "verify.outside_signed_profile";

/// The string value of `"key":"..."` in a `verify --json` report.
fn json_str(report: &str, key: &str) -> String {
    let tag = format!("\"{key}\":\"");
    let at = report
        .find(&tag)
        .unwrap_or_else(|| panic!("no {key}: {report}"))
        + tag.len();
    let len = report[at..].find('"').expect("closing quote");
    report[at..at + len].to_owned()
}

#[test]
fn a_lone_ml_dsa_65_leg_is_refused_under_a_signed_demand() {
    let c = Case::new();
    let seed = [("MIND_EVIDENCE_MLDSA_KEY", TEST_MLDSA65_SEED)];
    let (code, out) = c.emit("lone.mic3", &seed);
    assert_eq!(code, 0, "the lone leg must still sign: {out}");
    assert!(out.contains("ml-dsa-65-signed"), "lone-leg artifact: {out}");

    // Positive control: the artifact is attested and its lone leg verifies, so
    // the refusals below come from the profile policy, not from a broken input.
    let (plain, report) = c.verify("lone.mic3", &["--json"]);
    assert_eq!(plain, 0, "plain verify must still report it: {report}");
    assert!(report.contains("\"trace_hash_valid\":true"), "{report}");
    assert_eq!(json_str(&report, "signature"), "ml-dsa-65", "{report}");
    let key = json_str(&report, "signature_mldsa_pubkey");

    let pinned = ["--signer-pubkey", key.as_str()];
    let both = ["--require-signed", "--signer-pubkey", key.as_str()];
    for demand in [&["--require-signed"][..], &pinned[..], &both[..]] {
        let (code, out) = c.verify("lone.mic3", demand);
        assert_eq!(code, 1, "{demand:?} must refuse a lone leg: {out}");
        assert!(
            out.contains(LABEL),
            "{demand:?} must name the refusal: {out}"
        );
    }

    // The JSON verdict must agree with the refusal: a lone leg that a pin names is
    // refused, so it is not authenticated provenance either.
    let (code, out) = c.verify("lone.mic3", &["--json", "--signer-pubkey", key.as_str()]);
    assert_eq!(
        code, 1,
        "the pinned --json run must refuse a lone leg: {out}"
    );
    assert!(
        out.contains("\"provenance_authenticated\":false"),
        "the pinned --json run must not authenticate a lone leg: {out}"
    );

    let env_pin = Command::new(MINDC)
        .arg("verify")
        .arg(c.path("lone.mic3"))
        .envs_cleared_of_signing_state()
        .env("MIND_EVIDENCE_VERIFY_PUBKEYS", &key)
        .output()
        .expect("spawn mindc verify");
    let err = String::from_utf8_lossy(&env_pin.stderr);
    assert_eq!(env_pin.status.code(), Some(1), "env pin must refuse: {err}");
    assert!(err.contains(LABEL), "env pin must name the refusal: {err}");
}

#[test]
fn the_supported_hybrid_still_satisfies_a_signed_demand() {
    let c = Case::new();
    let (code, out) = c.emit("hybrid.mic3", &c.both_legs());
    assert_eq!(code, 0, "the hybrid must sign: {out}");
    let (plain, report) = c.verify("hybrid.mic3", &["--json"]);
    assert_eq!(plain, 0, "{report}");
    let k87 = json_str(&report, "signature_mldsa87_pubkey");
    let kslh = json_str(&report, "signature_slhdsa_pubkey");

    let pinned = [
        "--require-signed",
        "--signer-pubkey",
        &k87,
        "--signer-pubkey",
        &kslh,
    ];
    for demand in [&["--require-signed"][..], &pinned[..]] {
        let (code, out) = c.verify("hybrid.mic3", demand);
        assert_eq!(code, 0, "{demand:?} must accept the hybrid: {out}");
        assert!(!out.contains(LABEL), "{demand:?}: {out}");
    }
}
