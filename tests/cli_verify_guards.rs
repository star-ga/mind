// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Guards of `mindc verify` and `mindc inspect` on operator and artifact input:
//! a signer pin that holds no key, artifact strings in the text report, the
//! verdict of `inspect` on a body that fails its hash, and the `scope` line.
//!
//! Each row drives the built binary on a real `--emit-evidence` artifact (or a
//! canonical re-encoding of its MAP) next to a positive control.

mod common;
#[path = "support/mic3_map.rs"]
mod mic3_map;

use mic3_map::{Entry, Val, emit, entry, parse_map, scratch, verify, with_map};
use std::path::{Path, PathBuf};
use std::process::Output;

const PROGRAM: &str = "tests/lang_conformance/expressions/op_mul.mind";
const PIN_ENV: &str = "MIND_EVIDENCE_VERIFY_PUBKEYS";

struct Evidence {
    dir: PathBuf,
    body: Vec<u8>,
    map: Vec<Entry>,
    path: PathBuf,
}

fn evidence(name: &str) -> Evidence {
    let dir = scratch(name);
    let body = emit(PROGRAM, "--emit-mic3", &dir.join("plain.mic3"), &[], &[]);
    let path = dir.join("ev.mic3");
    let ev = emit(PROGRAM, "--emit-evidence", &path, &[], &[]);
    let map = parse_map(&ev, body.len()).expect("the test reader parses the MAP");
    Evidence {
        dir,
        body,
        map,
        path,
    }
}

impl Evidence {
    /// The artifact with `key` set to `val`, re-encoded canonically.
    fn with(&self, name: &str, key: &str, val: Val) -> PathBuf {
        let mut map = self.map.clone();
        map.retain(|e| e.key != key.as_bytes());
        map.push(entry(key, val));
        let p = self.dir.join(name);
        std::fs::write(&p, with_map(&self.body, &map)).expect("write artifact");
        p
    }
}

fn text(o: &Output) -> String {
    format!(
        "status {:?}\nstdout:\n{}\nstderr:\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

fn verify_env(artifact: &Path, args: &[&str], env: &std::ffi::OsStr) -> Output {
    mic3_map::mindc()
        .arg("verify")
        .args(args)
        .arg(artifact)
        .env(PIN_ENV, env)
        .output()
        .expect("spawn mindc verify")
}

#[test]
fn a_pin_that_holds_no_usable_key_is_refused() {
    let ev = evidence("guards-pin");
    let plain = verify(&ev.path, &[]);
    assert_eq!(plain.status.code(), Some(0), "control: {}", text(&plain));
    // Control: a pin of a real key size reaches the pin rule (no signature: 1).
    let slh_sized = "ab".repeat(64);
    let pinned = verify(&ev.path, &["--signer-pubkey", &slh_sized]);
    assert_eq!(pinned.status.code(), Some(1), "control: {}", text(&pinned));

    let short = "ab".repeat(32);
    for (row, pin) in [
        ("flag empty", ""),
        ("flag blank", "  "),
        ("flag not ASCII", "a\u{e9}1"),
        ("flag sign digits", "+f+f"),
        ("flag of 32 bytes", short.as_str()),
    ] {
        for extra in [&[][..], &["--require-signed"][..]] {
            let mut args = vec!["--signer-pubkey", pin];
            args.extend_from_slice(extra);
            let out = verify(&ev.path, &args);
            assert_eq!(
                out.status.code(),
                Some(2),
                "{row} {extra:?}: {}",
                text(&out)
            );
        }
    }
    let mut envs: Vec<(&str, std::ffi::OsString)> = vec![
        ("env empty", "".into()),
        ("env comma", " , ".into()),
        ("env trailing comma", format!("{slh_sized},").into()),
    ];
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let raw = std::ffi::OsStr::from_bytes(&[0xff, 0xfe]).to_os_string();
        envs.push(("env not UTF-8", raw));
    }
    for (row, val) in &envs {
        let out = verify_env(&ev.path, &[], val);
        assert_eq!(out.status.code(), Some(2), "{row}: {}", text(&out));
    }
    let good = verify_env(&ev.path, &[], std::ffi::OsStr::new(&slh_sized));
    assert_eq!(
        good.status.code(),
        Some(1),
        "control env pin: {}",
        text(&good)
    );
}

#[test]
fn artifact_strings_cannot_add_lines_to_the_report() {
    let ev = evidence("guards-text");
    let forged = "cpu\nsignature:        FORGED\u{1b}[8m";
    let p = ev.with(
        "subst.mic3",
        "evidence_chain.substrate",
        Val::Str(forged.as_bytes().to_vec()),
    );
    let out = verify(&p, &[]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !stdout.contains('\u{1b}'),
        "an ESC byte reached the report: {}",
        text(&out)
    );
    let sig_lines = stdout
        .lines()
        .filter(|l| l.starts_with("signature:"))
        .count();
    assert_eq!(
        sig_lines,
        1,
        "a forged line reached the report: {}",
        text(&out)
    );
    // Control: the JSON report still carries the exact value.
    let json = verify(&p, &["--json"]);
    let v: serde_json::Value =
        serde_json::from_slice(&json.stdout).expect("the JSON report parses");
    assert_eq!(v["substrate"], forged, "{}", text(&json));

    let bad = "x\nsignature:        FORGED";
    let p = ev.with(
        "det.mic3",
        "evidence_chain.determinism",
        Val::Str(bad.as_bytes().to_vec()),
    );
    for cmd in ["verify", "inspect"] {
        let out = mic3_map::mindc().arg(cmd).arg(&p).output().expect("spawn");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("unknown determinism"), "{cmd}: {}", text(&out));
        assert!(
            !err.lines().any(|l| l.starts_with("signature:")),
            "{cmd}: a forged line reached stderr: {}",
            text(&out)
        );
    }
}

#[test]
fn inspect_does_not_call_a_body_that_fails_its_hash_attested() {
    let ev = evidence("guards-inspect");
    let ok = mic3_map::mindc()
        .arg("inspect")
        .arg(&ev.path)
        .output()
        .expect("spawn");
    assert_eq!(ok.status.code(), Some(0), "control: {}", text(&ok));
    assert!(String::from_utf8_lossy(&ok.stdout).contains("attested:         YES"));

    let p = ev.with(
        "hash.mic3",
        "evidence_chain.trace_hash",
        Val::Bytes(vec![0xab; 32]),
    );
    let control = verify(&p, &[]);
    assert_eq!(
        control.status.code(),
        Some(1),
        "control: {}",
        text(&control)
    );
    let out = mic3_map::mindc()
        .arg("inspect")
        .arg(&p)
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    assert!(
        !String::from_utf8_lossy(&out.stdout).contains("YES"),
        "{}",
        text(&out)
    );
    let json = mic3_map::mindc()
        .args(["inspect", "--json"])
        .arg(&p)
        .output()
        .expect("spawn");
    assert_eq!(json.status.code(), Some(1), "{}", text(&json));
    let v: serde_json::Value =
        serde_json::from_slice(&json.stdout).expect("the JSON report parses");
    assert_eq!(v["attested"], false, "{}", text(&json));
    assert_eq!(v["trace_hash_valid"], false, "{}", text(&json));
}

#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
#[test]
fn the_text_report_names_the_scope() {
    let ev = evidence("guards-scope");
    let out = verify(&ev.path, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout
            .lines()
            .any(|l| l == "scope:            whole_program"),
        "{}",
        text(&out)
    );
    let src = common::scratch_src_in(
        &ev.dir,
        "std_call.mind",
        "import std.entropy;\n\npub fn f() -> i64 {\n    entropy.entropy_max_len()\n}\n",
    );
    let art = ev.dir.join("std_call.mic3");
    let built = mic3_map::mindc()
        .arg(&src)
        .arg("--emit-evidence")
        .arg(&art)
        .output()
        .expect("spawn");
    assert_eq!(built.status.code(), Some(0), "{}", text(&built));
    let out = verify(&art, &["--require-deterministic"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.lines().any(|l| l == "scope:            partial"),
        "{}",
        text(&out)
    );
}
