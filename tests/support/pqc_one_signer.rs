// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A pinned signer owns both keys of the hybrid, and a build can demand a signature.

use super::*;
use crate::mic3_map::{Entry, body_len, parse_map, with_map};

const SECOND_MLDSA87_SEED: &str =
    "5555555555555555555555555555555555555555555555555555555555555555";
const SECOND_SLHDSA_SEED: &str = concat!(
    "666666666666666666666666666666666666666666666666",
    "666666666666666666666666666666666666666666666666",
    "666666666666666666666666666666666666666666666666",
    "666666666666666666666666666666666666666666666666",
);

/// The two public keys of `artifact`, ML-DSA-87 first.
fn keys(c: &Case, artifact: &str) -> [String; 2] {
    let (_, report) = c.verify(artifact, &[]);
    ["signature_mldsa87_pubkey:", "signature_slhdsa_pubkey:"].map(|name| {
        let line = report.lines().find_map(|l| l.trim().strip_prefix(name));
        line.unwrap_or_else(|| panic!("no {name} in {report}"))
            .trim()
            .to_string()
    })
}

fn entries(c: &Case, artifact: &str) -> (Vec<u8>, Vec<Entry>) {
    let bytes = std::fs::read(c.path(artifact)).expect("read artifact");
    let at = body_len(&bytes);
    let map = parse_map(&bytes, at).expect("MAP");
    (bytes[..at].to_vec(), map)
}

/// The verdict of `artifact` with `pins`: exit status, and the JSON trust answer.
fn verdict(c: &Case, artifact: &str, pins: &[&String]) -> (i32, bool, String) {
    let mut args = vec!["--json"];
    for pin in pins {
        args.extend(["--signer-pubkey", pin.as_str()]);
    }
    let (code, out) = c.verify(artifact, &args);
    let trusted = out.contains("\"provenance_authenticated\":true");
    (code, trusted, out)
}

#[test]
fn both_halves_of_a_trusted_signature_belong_to_one_signer() {
    let c = Case::new();
    let second = [
        ("MIND_EVIDENCE_MLDSA87_KEY", SECOND_MLDSA87_SEED),
        ("MIND_EVIDENCE_SLHDSA_KEY", SECOND_SLHDSA_SEED),
    ];
    for (name, seeds) in [("a.mic3", &c.both_legs()[..]), ("b.mic3", &second[..])] {
        let (code, out) = c.emit(name, seeds);
        assert_eq!(code, 0, "{name} must sign: {out}");
    }
    let ([am, a_slh], [bm, b_slh]) = (keys(&c, "a.mic3"), keys(&c, "b.mic3"));
    assert_ne!(am, bm, "the fixture has two signers");

    // One artifact with the ML-DSA-87 half of the first and the SLH-DSA half of the second.
    let ((body, first), (_, other)) = (entries(&c, "a.mic3"), entries(&c, "b.mic3"));
    let of_slhdsa = |e: &&Entry| e.key.starts_with(b"signature.slhdsa");
    let mut joined: Vec<Entry> = first.iter().filter(|e| !of_slhdsa(e)).cloned().collect();
    joined.extend(other.iter().filter(of_slhdsa).cloned());
    assert_eq!(joined.len(), first.len(), "each half is there once");
    std::fs::write(c.path("two.mic3"), with_map(&body, &joined)).expect("write");
    let (plain, out) = c.verify("two.mic3", &[]);
    assert_eq!(plain, 0, "each half verifies by itself: {out}");

    let both = [&am, &a_slh, &bm, &b_slh];
    for pins in [&both[..], &[&am, &bm, &a_slh, &b_slh], &both[..2]] {
        let (code, trusted, out) = verdict(&c, "two.mic3", pins);
        assert_eq!((code, trusted), (1, false), "{out}");
        assert!(out.contains("A signer is a pair of keys"), "{out}");
        let (code, trusted, out) = verdict(&c, "a.mic3", pins);
        assert_eq!((code, trusted), (0, true), "the first signer: {out}");
    }
    let (code, trusted, out) = verdict(&c, "b.mic3", &both);
    assert_eq!((code, trusted), (0, true), "the second signer: {out}");
    // One new half in a rotation: the kept key stands in both pairs.
    let (code, trusted, out) = verdict(&c, "a.mic3", &[&bm, &a_slh, &am, &a_slh]);
    assert_eq!((code, trusted), (0, true), "a key in two pairs: {out}");
}

/// `mindc p.mind <flags>` with only `seeds` set.
fn build(c: &Case, flags: &[&str], seeds: &[(&str, &str)]) -> (i32, String) {
    let mut cmd = Command::new(MINDC);
    cmd.arg("p.mind")
        .args(flags)
        .current_dir(c.dir.path())
        .envs_cleared_of_signing_state()
        .envs(seeds.iter().copied());
    let out = cmd.output().expect("spawn mindc");
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

#[test]
fn a_build_that_demands_a_signature_writes_no_unsigned_file() {
    let c = Case::new();
    let flags = ["--emit-evidence", "out.mic3", "--require-signature"];
    let lone = [("MIND_EVIDENCE_MLDSA_KEY", TEST_MLDSA87_SEED)];
    for seeds in [&[][..], &lone[..]] {
        let (code, out) = build(&c, &flags, seeds);
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("signing.signature_required"), "{out}");
        assert!(!c.exists("out.mic3"), "no file: {out}");
    }
    let (code, out) = build(&c, &flags, &c.both_legs());
    assert_eq!(code, 0, "{out}");
    assert_eq!(c.verify("out.mic3", &["--require-signed"]).0, 0);
    // The demand means nothing without an evidence file, so it is a usage error.
    let (code, out) = build(&c, &["--require-signature"], &c.both_legs());
    assert_eq!(code, 2, "{out}");
}
