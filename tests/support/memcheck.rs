// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Run a program of tests/crypto_ct/secret.mind under `valgrind` and compare
//! the places where a secret decides a jump or an address.

use std::io::Write;
use std::process::{Command, Stdio};

/// One case of the program and each place that memcheck has to name, as
/// "jump <function>" or "address <function>". `program` is the branch of the
/// program itself on the result: it shows that the secret reached the result.
pub struct Case {
    pub id: u8,
    pub what: &'static str,
    pub places: &'static [&'static str],
}

/// The two controls of secret.mind.
const CONTROLS: [Case; 2] = [
    Case {
        id: 1,
        what: "control: a jump on a secret",
        places: &["jump program"],
    },
    Case {
        id: 2,
        what: "control: a load from a secret address",
        places: &["address program"],
    },
];

/// Build `source` after secret.mind and run the controls and `cases`. A
/// missing valgrind is a gap that the shared gate names.
pub fn check(name: &str, source: &str, cases: &[Case]) {
    if Command::new("valgrind").arg("--version").output().is_err() {
        let gate = crate::common::gate::enforce_real_backend();
        crate::common::gate::skipped_because(
            &format!("{name} under memcheck"),
            "valgrind is not installed",
            crate::common::gate::Absent::OptionalInput,
            gate,
        );
        return;
    }
    let all = format!("{}\n{source}", include_str!("../crypto_ct/secret.mind"));
    let Some(exe) = crate::program::build(name, &all, &["--release"]) else {
        return;
    };
    assert!(!cases.is_empty(), "{name}: no case to run");
    let mut wrong = Vec::new();
    for case in CONTROLS.iter().chain(cases) {
        let mut child = Command::new("valgrind")
            .args(["-q", "--error-limit=no", "--num-callers=4"])
            .arg("--malloc-fill=0x00")
            .arg(&exe)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn valgrind");
        let mut stdin = child.stdin.take().expect("stdin");
        stdin.write_all(&[case.id]).expect("the case");
        drop(stdin);
        let out = child.wait_with_output().expect("wait");
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && out.stdout.ends_with(b"."),
            "{name}: {} did not run to its end: {:?} {log}",
            case.what,
            out.status
        );
        let found = places(&log);
        let mut wanted: Vec<String> = case.places.iter().map(|p| p.to_string()).collect();
        wanted.sort();
        if found != wanted {
            wrong.push(format!("{}: wanted {wanted:?}, got {found:?}", case.what));
        }
    }
    assert!(wrong.is_empty(), "{name}: {wrong:#?}");
}

/// Each place of the log once, by the address of its instruction.
fn places(log: &str) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut kind = None;
    for line in log.lines() {
        let text = line.splitn(3, "==").nth(2).unwrap_or("").trim();
        if let Some(at) = text.strip_prefix("at ") {
            if let Some(kind) = kind.take() {
                let (address, rest) = at.split_once(": ").unwrap_or((at, ""));
                let function = rest.split(' ').next().unwrap_or("");
                let own = function == "main" || function.starts_with("mind.ct_");
                let function = if own { "program" } else { function };
                seen.insert((format!("{kind} {function}"), address.to_string()));
            }
        } else if text.starts_with("Conditional jump") {
            kind = Some("jump");
        } else if text.starts_with("Use of uninitialised") {
            kind = Some("address");
        } else if text.starts_with("Invalid") || text.starts_with("Syscall param") {
            kind = Some("fault");
        }
    }
    seen.into_iter().map(|(place, _)| place).collect()
}
