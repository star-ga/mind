// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc verify --require-deterministic` on the evidence of one file of a project: a function of
//! the project is not in the file. The emitter judged it and wrote so, and `verify` passes the
//! file with a notice that names it. For every other code that the file does not hold, and for a
//! file that does not say it, the answer stays exit 1.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test evidence_project_word_run`

#![cfg(all(feature = "std-surface", feature = "cross-module-imports"))]

mod common;
#[path = "support/evidence_file.rs"]
mod evidence_file;
#[path = "support/mic3_map.rs"]
mod mic3_map;

use evidence_file::{File, KEY, emit};
use mic3_map::{Val, mindc, with_map};
#[cfg(all(feature = "evidence-mldsa", feature = "evidence-slhdsa"))]
use mic3_map::{body_len, parse_map};

const LABEL: &str = "evidence_chain.determinism";
const SIZES: &str = "pub fn width() -> i64 { return 8; }\npub fn depth() -> i64 { return 3; }\n";
const MAIN: &str = "import sizes;\n\npub fn f(p: i64) -> i64 {\n    return sizes.width() * sizes.depth() + p;\n}\n";
const CLOCK: &str = "import std.time;\n\npub fn width() -> i64 { return time.now_ns(); }\npub fn depth() -> i64 { return 3; }\n";
// The address of a buffer can be seen: the label says `nondeterministic`, the body holds no sign.
const SHOWN: &str = "pub fn width() -> i64 { let p: i64 = __mind_alloc(8); return p; }\npub fn depth() -> i64 { return 3; }\n";
const BOTH: &str = "depth project:crate.sizes,width project:crate.sizes";

fn made(name: &str, main: &str, sizes: &str) -> File {
    emit(name, &[("main.mind", main), ("sizes.mind", sizes)], None)
}

#[test]
fn a_judged_function_of_the_project_passes_with_a_notice() {
    let file = made("word-pass", MAIN, SIZES);
    assert_eq!(file.text(KEY), BOTH);
    assert_eq!(file.text(LABEL), "deterministic");
    let answer = file.verify();
    answer.outside("both", &BOTH.split(',').collect::<Vec<_>>());
    assert_eq!(answer.require, 0, "{answer:?}");
    let named = "depth (project:crate.sizes), width (project:crate.sizes)";
    assert!(answer.refusal.contains(named), "{answer:?}");
    let trust = "that word is worth what the maker of the file is worth";
    assert!(answer.refusal.contains(trust), "{answer:?}");
    assert!(answer.refusal.contains("--signer-pubkey"), "{answer:?}");
}

/// The status of `mindc verify --require-deterministic` with `flags` on `file`, and what it says.
fn demand(file: &File, flags: &[&str]) -> (i32, String) {
    let path = file.dir.join("demand.ev");
    std::fs::write(&path, with_map(&file.body, &file.map)).unwrap();
    let mut cmd = mindc();
    cmd.args(["verify", "--require-deterministic"]).args(flags);
    let out = cmd.arg(&path).output().expect("spawn mindc verify");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.code().expect("no signal"), err)
}

/// Catches a `verify` that takes the changed word of a project file under a signed demand.
#[test]
fn a_changed_word_of_an_unsigned_file_fails_a_signed_demand() {
    let file = made("word-changed", MAIN, SHOWN);
    assert_eq!(file.text(LABEL), "nondeterministic");
    let changed = file.with(LABEL, Some(Val::Str("deterministic".into())));
    let key = "00".repeat(1952);
    for flags in [&["--require-signed"][..], &["--signer-pubkey", &key]] {
        let (status, said) = demand(&changed, flags);
        assert_eq!(status, 1, "{flags:?}: {said}");
        // The file is refused for its missing signature and for nothing else.
        let errors: Vec<_> = said.lines().filter(|l| l.starts_with("error")).collect();
        assert!(!errors.is_empty(), "{flags:?}: {said}");
        assert!(
            errors.iter().all(|l| l.contains("sign")),
            "{flags:?}: {said}"
        );
    }
}

/// Catches a signature that does not cover the word: the file of an honest producer, changed by
/// another hand, fails the pin on that producer and the demand for a signature.
#[cfg(all(feature = "evidence-mldsa", feature = "evidence-slhdsa"))]
#[test]
fn a_changed_word_of_a_signed_file_fails_the_pin_on_its_producer() {
    let file = made("word-signed", MAIN, SHOWN);
    let out = mindc()
        .current_dir(&file.dir)
        .args(["main.mind", "--emit-evidence", "signed.ev"])
        .arg("--allow-nondeterministic")
        .env("MIND_EVIDENCE_MLDSA87_KEY", "11".repeat(32))
        .env("MIND_EVIDENCE_SLHDSA_KEY", "22".repeat(96))
        .output()
        .expect("spawn mindc");
    assert!(out.status.success(), "no signed file");
    let bytes = std::fs::read(file.dir.join("signed.ev")).unwrap();
    let body = bytes[..body_len(&bytes)].to_vec();
    let map = parse_map(&bytes, body.len()).expect("the MAP parses");
    let dir = file.dir.clone();
    let signed = File { dir, body, map };
    assert_eq!(signed.text(LABEL), "nondeterministic");
    let report = signed.verify().json;
    let key = |name: &str| report[name].as_str().expect("a signer key").to_string();
    let (mldsa, slhdsa) = (
        key("signature_mldsa87_pubkey"),
        key("signature_slhdsa_pubkey"),
    );
    let pin = ["--signer-pubkey", &mldsa, "--signer-pubkey", &slhdsa];
    // The pin holds for the file of the producer: it fails for its word, not for its signer.
    let honest = demand(&signed, &pin).1;
    assert!(honest.contains("signer key is trusted"), "{honest}");
    let changed = signed.with(LABEL, Some(Val::Str("deterministic".into())));
    for flags in [&pin[..], &["--require-signed"]] {
        let (status, said) = demand(&changed, flags);
        assert_eq!(status, 1, "{flags:?}: {said}");
    }
}

/// One function of the project beside each thing that the emitter did not judge.
#[test]
fn everything_else_keeps_exit_1() {
    let file = made("word-stay", MAIN, SIZES);
    let depth = |origin: &str| BOTH.replace("depth project:crate.sizes", origin);
    let mut other_body = file.with(LABEL, Some(Val::Str("deterministic".into())));
    let last = other_body.body.len() - 1;
    other_body.body[last] ^= 1;
    let raw = "import sizes;\n\n#[raw_memory(sealed)]\npub fn f(p: i64) -> i64 {\n    return sizes.width() + __mind_load_i64(p);\n}\n";
    let rows = [
        ("unknown", file.origins(&depth("depth unknown"))),
        ("other std", file.origins(&depth("depth other:std.vec"))),
        (
            "linked files",
            file.origins(&format!("+native_sources linked:1,{BOTH}")),
        ),
        ("no origins", file.with(KEY, None)),
        (
            "another name",
            file.origins(&depth("deptH project:crate.sizes")),
        ),
        ("no module", file.origins(&depth("depth project:"))),
        (
            "label",
            file.with(LABEL, Some(Val::Str("nondeterministic".into()))),
        ),
        ("another body", other_body),
        ("open place", made("word-raw", raw, SIZES).stated()),
    ];
    for (tag, file) in &rows {
        let answer = file.verify();
        assert_eq!(answer.require, 1, "{tag}: {answer:?}");
        assert!(
            !answer.refusal.contains("the word of the producer"),
            "{tag}: {answer:?}"
        );
    }
    let clock = made("word-clock", MAIN, CLOCK);
    assert_eq!(clock.text(LABEL), "nondeterministic");
    assert_eq!(clock.verify().require, 1);
}
