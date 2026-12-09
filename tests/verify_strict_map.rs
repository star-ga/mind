// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `mindc verify` reads the `evidence_chain.*` MAP of an unsigned evidence
//! artifact strictly: it accepts what the emitter writes and refuses the rest.
//!
//! Each case edits the MAP of a real `--emit-evidence` artifact, re-encodes it
//! canonically (so the canonical-form gate is not what refuses it), and drives
//! the built binary. Every refusal is asserted on the exit status AND on the
//! named line, next to a positive control that the unchanged artifact passes.

mod common;
#[path = "support/mic3_map.rs"]
mod mic3_map;

use mic3_map::{Entry, Val, emit, entry, parse_map, scratch, verify, with_map};
use std::path::{Path, PathBuf};

const PROGRAM: &str = "tests/lang_conformance/expressions/op_mul.mind";

struct Case {
    dir: PathBuf,
    body: Vec<u8>,
    map: Vec<Entry>,
}

fn case(name: &str, extra: &[&str]) -> Case {
    let dir = scratch(name);
    let body = emit(PROGRAM, "--emit-mic3", &dir.join("plain.mic3"), &[], &[]);
    let ev = emit(PROGRAM, "--emit-evidence", &dir.join("ev.mic3"), extra, &[]);
    assert_eq!(
        &ev[..body.len()],
        &body[..],
        "the evidence body is the plain twin"
    );
    let map = parse_map(&ev, body.len()).expect("the test reader parses the MAP");
    assert!(map.iter().any(|e| e.key == b"evidence_chain.schema"));
    Case { dir, body, map }
}

impl Case {
    fn write(&self, name: &str, map: &[Entry]) -> PathBuf {
        let p = self.dir.join(name);
        std::fs::write(&p, with_map(&self.body, map)).unwrap();
        p
    }
    fn edited(&self, name: &str, f: impl FnOnce(&mut Vec<Entry>)) -> PathBuf {
        let mut map = self.map.clone();
        f(&mut map);
        self.write(name, &map)
    }
}

fn set(map: &mut Vec<Entry>, key: &str, val: Val) {
    map.retain(|e| e.key != key.as_bytes());
    map.push(entry(key, val));
}

fn drop_key(map: &mut Vec<Entry>, key: &str) {
    let n = map.len();
    map.retain(|e| e.key != key.as_bytes());
    assert_eq!(map.len() + 1, n, "{key} was present");
}

/// verify must exit 1 and name `want` on stderr.
fn refused(p: &Path, want: &str) {
    let out = verify(p, &[]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "{}: must be refused\n{err}",
        p.display()
    );
    assert!(
        err.contains(want),
        "{}: stderr lacks `{want}`\n{err}",
        p.display()
    );
}

/// The text report (stdout) of 0.10.4 has no `application_key:` and no
/// `collapse_receipts:` line. Both stay in the `--json` report only.
fn no_extras_in_text(p: &Path) {
    let out = verify(p, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!stdout.is_empty(), "the text report is not empty");
    for l in stdout.lines() {
        assert!(
            !l.starts_with("application_key:") && !l.starts_with("collapse_receipts:"),
            "text report line `{l}` is not in the 0.10.4 report\n{stdout}"
        );
    }
}

fn accepted(p: &Path) -> String {
    let out = verify(p, &[]);
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}: must verify\n{all}",
        p.display()
    );
    all
}

#[test]
fn schema_is_required_and_has_one_value() {
    let c = case("strict-schema", &[]);
    accepted(&c.write("same.mic3", &c.map));
    let k = "evidence_chain.schema";
    refused(
        &c.edited("absent.mic3", |m| drop_key(m, k)),
        "missing required key 'evidence_chain.schema'",
    );
    for (name, v) in [
        ("int0.mic3", Val::Int(0)),
        ("int2.mic3", Val::Int(2)),
        ("str1.mic3", Val::Str(b"1".to_vec())),
    ] {
        refused(
            &c.edited(name, |m| set(m, k, v)),
            "evidence chain key 'evidence_chain.schema' is malformed",
        );
    }
}

#[test]
fn trace_hash_kind_is_required() {
    let c = case("strict-kind", &[]);
    let k = "evidence_chain.trace_hash_kind";
    let want = "missing required key 'evidence_chain.trace_hash_kind'";
    refused(&c.edited("absent.mic3", |m| drop_key(m, k)), want);
    // One changed key byte turns the key into a (well-formed) application key.
    let renamed = c.edited("renamed.mic3", |m| {
        for e in m.iter_mut().filter(|e| e.key == k.as_bytes()) {
            e.key[1] = b'w';
        }
    });
    refused(&renamed, want);
}

#[test]
fn a_kind_that_is_not_recomputed_is_refused_by_name() {
    let c = case("strict-mic1", &[]);
    let p = c.edited("mic1.mic3", |m| {
        set(
            m,
            "evidence_chain.trace_hash_kind",
            Val::Str(b"mic1-text".to_vec()),
        )
    });
    refused(&p, "trace_hash_kind is mic1-text, a legacy anchor");
    let inspect = mic3_map::mindc().arg("inspect").arg(&p).output().unwrap();
    let err = String::from_utf8_lossy(&inspect.stderr);
    assert!(
        err.contains("error[inspect]: trace_hash_kind is mic1-text"),
        "inspect must print the refusal line\n{err}"
    );
}

#[test]
fn application_entries_follow_the_emit_rule() {
    let c = case("strict-app", &[]);
    for (name, key, val) in [
        ("bytes.mic3", "org.example.x", Val::Bytes(vec![1, 2])),
        ("int.mic3", "org.example.x", Val::Int(7)),
        ("nodot.mic3", "foo", Val::Str(b"v".to_vec())),
        ("empty.mic3", "", Val::Str(b"v".to_vec())),
    ] {
        refused(
            &c.edited(name, |m| m.push(entry(key, val))),
            "an evidence artifact carries only the application entries",
        );
    }
    // Control: a MAP with NO evidence key (a std.evidence record) is untouched.
    let rec = c.write("record.mic3", &[entry("org.example.n", Val::Int(3))]);
    assert!(accepted(&rec).contains("attested:         no"));
}

/// A `#[collapse]` program (its loop lowers with the std surface).
#[cfg(feature = "std-surface")]
fn case_receipts() -> Case {
    let dir = scratch("strict-receipt");
    let src = "examples/gauss_collapse.mind";
    let body = emit(src, "--emit-mic3", &dir.join("plain.mic3"), &[], &[]);
    let ev = emit(src, "--emit-evidence", &dir.join("ev.mic3"), &[], &[]);
    let map = parse_map(&ev, body.len()).expect("receipt MAP parses");
    assert!(
        map.iter()
            .any(|e| e.key == b"evidence_chain.collapse_receipts")
    );
    Case { dir, body, map }
}

#[test]
fn the_report_names_every_unauthenticated_field() {
    let c = case(
        "strict-notes",
        &[
            "--evidence-attr",
            "org.example.a=1",
            "--evidence-attr",
            "org.example.b=two",
        ],
    );
    let p = c.write("same.mic3", &c.map);
    let text = accepted(&p);
    no_extras_in_text(&p);
    for want in [
        "note: this artifact is unsigned, so no field in it is authenticated",
        "note: trace_hash has no key: it detects a body change only if trace_hash was not also rewritten",
        "note: checked against the hashed body: determinism, fp_mode",
        "note: checked for the one accepted value: schema (1), trace_hash_kind (mic3-bytes)",
        "note: NOT checked: substrate, toolchain, parent, application keys (2), collapse-receipt loop parameters",
        "note: NOT detected: removal of parent, of collapse_receipts or of an application key",
        "note: to authenticate every field, sign the artifact and verify with --signer-pubkey for both keys",
    ] {
        assert!(text.contains(want), "report lacks `{want}`\n{text}");
    }
    let json = verify(&p, &["--json"]);
    let v: serde_json::Value = serde_json::from_slice(&json.stdout).expect("one JSON object");
    assert_eq!(v["application_keys"]["org.example.a"], "1");
    assert_eq!(v["application_keys"]["org.example.b"], "two");
    assert_eq!(v["collapse_receipts"], 0);
    let plain = accepted(&c.dir.join("plain.mic3"));
    assert!(plain.contains("trace_hash not checked, nothing in it is authenticated"));
}

#[cfg(feature = "std-surface")]
#[test]
fn receipts_are_counted_and_a_renamed_receipt_key_is_refused() {
    let g = case_receipts();
    let receipts = verify(&g.write("r.mic3", &g.map), &["--json"]);
    let r: serde_json::Value = serde_json::from_slice(&receipts.stdout).expect("JSON");
    assert_eq!(r["collapse_receipts"], 1, "{r}");
    no_extras_in_text(&g.write("r-text.mic3", &g.map));
    // One changed key byte keeps the Bytes value under an application key.
    let renamed = g.edited("receipt-renamed.mic3", |m| {
        for e in m
            .iter_mut()
            .filter(|e| e.key == b"evidence_chain.collapse_receipts")
        {
            e.key[0] = b'd';
        }
    });
    refused(&renamed, "does not carry a string value");
}

#[test]
fn an_unknown_reserved_key_names_its_own_namespace() {
    let c = case("strict-ns", &[]);
    for (i, (key, ns)) in [
        ("evidence_chain.rubstrate", "`evidence_chain.` namespace"),
        ("signature.foo", "`signature.` namespace"),
    ]
    .into_iter()
    .enumerate()
    {
        let p = c.edited(&format!("ns{i}.mic3"), |m| {
            m.push(entry(key, Val::Str(b"x".to_vec())))
        });
        refused(&p, ns);
        refused(&p, "the reader does not know this key");
    }
}

/// `doc` (a repo path) with its whitespace runs folded to one space.
fn flat_doc(doc: &str) -> String {
    let text = std::fs::read_to_string(mic3_map::repo().join(doc)).expect("read the page");
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The backticked names in `text` between `open` and the next `close`.
fn ticked_after(text: &str, open: &str, close: char) -> Vec<String> {
    let at = text
        .find(open)
        .unwrap_or_else(|| panic!("page lacks `{open}`\n{text}"));
    let rest = &text[at + open.len()..];
    let part = &rest[..rest.find(close).expect("closing mark")];
    part.split('`')
        .skip(1)
        .step_by(2)
        .map(str::to_owned)
        .collect()
}

#[test]
fn the_pages_never_say_that_trace_hash_authenticates() {
    for doc in [
        "SECURITY.md",
        "docs/rfcs/0016-evidence-chain-emission.md",
        "docs/rfcs/0017-mindc-verify.md",
    ] {
        let text = flat_doc(doc);
        assert!(
            text.contains("trace_hash"),
            "{doc}: the page names trace_hash"
        );
        assert!(
            !text.contains("`trace_hash` authenticates"),
            "{doc}: `trace_hash` is an unkeyed hash; it authenticates nothing"
        );
    }
    assert!(flat_doc("SECURITY.md").contains("`trace_hash` has no key"));
}

/// Every `evidence_chain.*` key whose removal verify refuses is listed as a
/// required key on the security page, and every other one is named as a
/// removal that verify does not detect.
#[test]
fn the_security_page_lists_what_an_unsigned_artifact_refuses() {
    let page = flat_doc("SECURITY.md");
    let start = page
        .find("- **Unsigned evidence artifact**")
        .expect("the unsigned bullet");
    let bullet = &page[start..start + page[start..].find("- **Signed artifact").unwrap()];
    let required = ticked_after(bullet, "a missing required key (", ')');
    let unnoticed = ticked_after(bullet, "does not detect the removal of", ';');
    let dir = scratch("strict-page");
    let parent = dir.join("parent.mic3");
    emit(PROGRAM, "--emit-evidence", &parent, &[], &[]);
    let child = case(
        "strict-page",
        &["--evidence-parent", parent.to_str().unwrap()],
    );
    #[allow(unused_mut)]
    let mut cases = vec![child];
    #[cfg(feature = "std-surface")]
    cases.push(case_receipts());
    let (mut refused_keys, mut accepted_keys) = (Vec::new(), Vec::new());
    for c in &cases {
        accepted(&c.write("same.mic3", &c.map));
        for key in c
            .map
            .iter()
            .map(|e| String::from_utf8(e.key.clone()).unwrap())
        {
            let Some(short) = key.strip_prefix("evidence_chain.") else {
                continue;
            };
            let p = c.edited(&format!("no-{short}.mic3"), |m| drop_key(m, &key));
            let into = match verify(&p, &[]).status.code() {
                Some(1) => &mut refused_keys,
                Some(0) => &mut accepted_keys,
                other => panic!("{}: verify exit {other:?}", p.display()),
            };
            if !into.contains(&short.to_owned()) {
                into.push(short.to_owned());
            }
        }
    }
    let sorted = |mut v: Vec<String>| {
        v.sort();
        v
    };
    assert_eq!(sorted(required), sorted(refused_keys), "required keys");
    assert!(accepted_keys.contains(&"parent".to_owned()));
    for k in &accepted_keys {
        assert!(unnoticed.contains(k), "page must name the removal of `{k}`");
    }
    #[cfg(feature = "std-surface")]
    assert_eq!(
        sorted(unnoticed),
        sorted(accepted_keys),
        "unnoticed removals"
    );
    assert!(bullet.contains("or of an application key"));
}
