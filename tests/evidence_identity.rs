// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The evidence `toolchain` names the version and the commit under
//! `evidence_chain.schema` Int 2 (RFC 0016); the schema follows the content.
//!
//! * T1: a real `--emit-evidence` run holds `<version>+<id>` of line 1 of `--version`
//!   and Int 2; `verify --json` prints it.
//! * T2: the library writes Int 1 for any other string and changes no other entry.
//! * T3: the reader accepts the two forms and refuses every mismatch of the pair.
//! * T4 (signing features): one hex digit of the id of a signed artifact breaks it.
//! * T5: on an unsigned artifact the id is unauthenticated, and the report says so.
//!
//! Every verdict is read from the BUILT `mindc`; the grammar and the MAP reader are the
//! test's own (`support/mic3_map.rs`), so a defect of the compiler's predicate cannot hide.

mod common;
#[path = "support/mic3_map.rs"]
mod mic3_map;

use libmind::ir::compact::{Determinism, emit_mic3, emit_mic3_with_evidence};
use libmind::ir::{IRModule, Instr, ValueId};
use mic3_map::{Entry, Val, emit, entry, identity_of, is_identity, parse_map, scratch};
use mic3_map::{verify, with_map};
use std::path::{Path, PathBuf};

const SRC: &str = "tests/lang_conformance/items/fn_basic.mind";
const SCHEMA: &str = "evidence_chain.schema";
const TOOLCHAIN: &str = "evidence_chain.toolchain";
const HEX: &str = "0123456789abcdef0123456789abcdef01234567";

fn exe() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_mindc"))
}

/// A real artifact: its path, the plain body it follows and its MAP entries.
fn real(dir: &Path, name: &str) -> (PathBuf, Vec<u8>, Vec<Entry>) {
    let path = dir.join(name);
    let bytes = emit(SRC, "--emit-evidence", &path, &[], &[]);
    let body = emit(
        SRC,
        "--emit-mic3",
        &dir.join(format!("{name}.body")),
        &[],
        &[],
    );
    let map = parse_map(&bytes, body.len()).expect("the MAP parses");
    assert_eq!(
        with_map(&body, &map),
        bytes,
        "control: the MAP re-encodes to itself"
    );
    (path, body, map)
}

fn get<'a>(map: &'a [Entry], key: &str) -> &'a Val {
    &map.iter()
        .find(|e| e.key == key.as_bytes())
        .expect("entry present")
        .val
}

/// `map` with `key` set to `val`, or removed when `val` is `None`.
fn with(map: &[Entry], key: &str, val: Option<Val>) -> Vec<Entry> {
    let mut out: Vec<Entry> = map
        .iter()
        .filter(|e| e.key != key.as_bytes())
        .cloned()
        .collect();
    out.extend(val.map(|v| entry(key, v)));
    out
}

fn text(v: &std::process::Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&v.stdout),
        String::from_utf8_lossy(&v.stderr)
    )
}

fn s(x: &str) -> Val {
    Val::Str(x.as_bytes().to_vec())
}

#[test]
fn t1_the_toolchain_is_the_version_and_the_id_of_line_one() {
    let dir = scratch("evid-t1");
    let (path, _, map) = real(&dir, "t1.mic3");
    let ident = identity_of(exe());
    assert!(
        is_identity(ident.as_bytes()),
        "line 1 of --version gives {ident:?}"
    );
    assert_eq!(get(&map, TOOLCHAIN), &s(&ident), "the written toolchain");
    assert_eq!(get(&map, SCHEMA), &Val::Int(2), "the written schema");
    let out = verify(&path, &["--json"]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("one JSON object");
    assert_eq!(json["toolchain"], ident.as_str(), "{json}");
    let out = verify(&path, &[]);
    assert!(
        text(&out).contains(&format!("toolchain:        {ident}")),
        "{}",
        text(&out)
    );
    assert!(
        text(&out).contains("schema (2), trace_hash_kind"),
        "{}",
        text(&out)
    );
}

fn module() -> IRModule {
    let mut m = IRModule::new();
    m.instrs.push(Instr::ConstI64(ValueId(0), 7));
    m.instrs.push(Instr::Output(ValueId(0)));
    m.next_id = 1;
    m
}

#[test]
fn t2_the_library_writes_the_schema_of_the_string_and_changes_no_other_entry() {
    let ir = module();
    let n = emit_mic3(&ir).len();
    let at =
        |tc: &str| emit_mic3_with_evidence(&ir, "x86_avx2", None, Determinism::Deterministic, tc);
    let old = at("0.8.0");
    let ident = format!("0.10.6+{HEX}");
    assert!(
        is_identity(ident.as_bytes()),
        "control: the string is an identity"
    );
    let new = at(&ident);
    let short = at(&format!("0.10.6+{}", &HEX[1..]));
    assert_eq!(old[..n], new[..n], "the body is equal");
    let (m_old, m_new) = (parse_map(&old, n).unwrap(), parse_map(&new, n).unwrap());
    assert_eq!(m_old.len(), m_new.len(), "the entry count");
    for e in &m_old {
        let key = String::from_utf8_lossy(&e.key).into_owned();
        if key != SCHEMA && key != TOOLCHAIN {
            assert_eq!(&e.val, get(&m_new, &key), "entry {key} moved");
        }
    }
    assert_eq!(get(&m_old, SCHEMA), &Val::Int(1));
    assert_eq!(get(&m_new, SCHEMA), &Val::Int(2));
    assert_eq!(get(&m_new, TOOLCHAIN), &s(&ident));
    let m_short = parse_map(&short, n).unwrap();
    assert_eq!(
        get(&m_short, SCHEMA),
        &Val::Int(1),
        "a string that is no identity keeps schema 1"
    );
}

/// `(label, schema, toolchain, rc, needle)`: the verdict of `mindc verify` on an
/// unsigned artifact whose two entries are forged to these values.
type Case = (&'static str, Option<Val>, Val, i32, &'static str);

fn cases() -> Vec<Case> {
    let bad_tc = "'evidence_chain.toolchain' is malformed";
    let bad_schema = "'evidence_chain.schema' is malformed";
    let (i2, i1) = (Some(Val::Int(2)), Some(Val::Int(1)));
    let id = |t: String| (i2.clone(), s(&t), 1, bad_tc);
    let long = "1".repeat(33);
    let mut v = vec![
        ("2 + clean", i2.clone(), s(&format!("0.10.6+{HEX}")), 0, ""),
        (
            "2 + dirty",
            i2.clone(),
            s(&format!("0.10.6+{HEX}-dirty")),
            0,
            "",
        ),
        ("2 + unknown", i2.clone(), s("0.10.6+unknown"), 0, ""),
        (
            "2 + 32-byte version",
            i2.clone(),
            s(&format!("{}+{HEX}", &long[..32])),
            0,
            "",
        ),
        ("1 + bare version", i1.clone(), s("0.10.5"), 0, ""),
        ("1 + test string", i1.clone(), s("0.8.0"), 0, ""),
        (
            "1 + 39 hex",
            i1.clone(),
            s(&format!("0.10.6+{}", &HEX[1..])),
            0,
            "",
        ),
        (
            "1 + identity",
            i1.clone(),
            s(&format!("0.10.6+{HEX}")),
            1,
            bad_schema,
        ),
        (
            "1 + unknown",
            i1.clone(),
            s("0.10.6+unknown"),
            1,
            bad_schema,
        ),
        ("0 + bare", Some(Val::Int(0)), s("0.10.5"), 1, bad_schema),
        (
            "3 + identity",
            Some(Val::Int(3)),
            s(&format!("0.10.6+{HEX}")),
            1,
            bad_schema,
        ),
        (
            "-1 + identity",
            Some(Val::Int(-1)),
            s(&format!("0.10.6+{HEX}")),
            1,
            bad_schema,
        ),
        (
            "str + identity",
            Some(s("2")),
            s(&format!("0.10.6+{HEX}")),
            1,
            bad_schema,
        ),
        (
            "bytes + bare",
            Some(Val::Bytes(vec![1])),
            s("0.10.5"),
            1,
            bad_schema,
        ),
        (
            "absent + bare",
            None,
            s("0.10.5"),
            1,
            "missing required key 'evidence_chain.schema'",
        ),
    ];
    let refused: [(&str, String); 16] = [
        ("2 + bare version", "0.10.6".into()),
        ("2 + empty", String::new()),
        ("2 + empty id", "0.10.6+".into()),
        ("2 + empty version", format!("+{HEX}")),
        ("2 + 39 hex", format!("0.10.6+{}", &HEX[1..])),
        ("2 + 41 hex", format!("0.10.6+{HEX}0")),
        ("2 + upper hex", format!("0.10.6+{}", HEX.to_uppercase())),
        ("2 + -DIRTY", format!("0.10.6+{HEX}-DIRTY")),
        ("2 + two dirty", format!("0.10.6+{HEX}-dirty-dirty")),
        ("2 + unknown-dirty", "0.10.6+unknown-dirty".into()),
        ("2 + UNKNOWN", "0.10.6+UNKNOWN".into()),
        ("2 + byte after unknown", "0.10.6+unknown\n".into()),
        ("2 + byte after id", format!("0.10.6+{HEX}x")),
        ("2 + two plus", format!("0.10.6+a+{HEX}")),
        ("2 + 33-byte version", format!("{long}+{HEX}")),
        ("2 + letter first", format!("v0.10.6+{HEX}")),
    ];
    for (label, t) in refused {
        let (sc, tc, rc, n) = id(t);
        v.push((label, sc, tc, rc, n));
    }
    v.push((
        "2 + underscore",
        i2.clone(),
        s(&format!("0.10_6+{HEX}")),
        1,
        bad_tc,
    ));
    v
}

#[test]
fn t3_the_reader_accepts_the_two_forms_and_refuses_every_mismatch() {
    let dir = scratch("evid-t3");
    let (_, body, map) = real(&dir, "t3.mic3");
    for (n, (label, schema, tc, rc, needle)) in cases().into_iter().enumerate() {
        let forged = with(&with(&map, SCHEMA, schema), TOOLCHAIN, Some(tc));
        let path = dir.join(format!("case-{n}.mic3"));
        std::fs::write(&path, with_map(&body, &forged)).expect("write the forged artifact");
        let out = verify(&path, &[]);
        assert_eq!(out.status.code(), Some(rc), "{label}: {}", text(&out));
        assert!(text(&out).contains(needle), "{label}: {}", text(&out));
    }
}

#[cfg(all(feature = "evidence-mldsa", feature = "evidence-slhdsa"))]
fn signed(dir: &Path) -> (PathBuf, Vec<u8>, Vec<Entry>, Vec<String>) {
    let env = [
        ("MIND_EVIDENCE_MLDSA87_KEY", "11".repeat(32)),
        ("MIND_EVIDENCE_SLHDSA_KEY", "22".repeat(96)),
    ];
    let path = dir.join("signed.mic3");
    let bytes = emit(SRC, "--emit-evidence", &path, &[], &env);
    let body = emit(SRC, "--emit-mic3", &dir.join("signed.body"), &[], &[]);
    let json: serde_json::Value =
        serde_json::from_slice(&verify(&path, &["--json"]).stdout).expect("verify --json");
    let pk = |f: &str| json[f].as_str().expect("pubkey field").to_string();
    let pin = vec!["--signer-pubkey".into(), pk("signature_mldsa87_pubkey")];
    let pin = [
        pin,
        vec!["--signer-pubkey".into(), pk("signature_slhdsa_pubkey")],
    ]
    .concat();
    let map = parse_map(&bytes, body.len()).expect("MAP");
    (path, body, map, pin)
}

#[cfg(all(feature = "evidence-mldsa", feature = "evidence-slhdsa"))]
#[test]
fn t4_one_hex_digit_of_the_id_breaks_a_signed_artifact() {
    let dir = scratch("evid-t4");
    let (path, body, map, pin) = signed(&dir);
    let pin: Vec<&str> = pin.iter().map(String::as_str).collect();
    let ok = verify(&path, &pin);
    assert_eq!(
        ok.status.code(),
        Some(0),
        "control: the signed artifact verifies: {}",
        text(&ok)
    );
    assert!(
        text(&ok).contains("signature is valid and signer key is trusted"),
        "{}",
        text(&ok)
    );
    let Val::Str(tc) = get(&map, TOOLCHAIN).clone() else {
        panic!("toolchain is a string")
    };
    let tc = String::from_utf8(tc).unwrap();
    let (version, id) = tc.split_once('+').unwrap();
    // One digit of a hex id; an `unknown` id is replaced by a valid one of another value.
    let forged_id = match id.as_bytes().first() {
        Some(c) if id != "unknown" => format!("{}{}", if *c == b'0' { '1' } else { '0' }, &id[1..]),
        _ => "0".repeat(40),
    };
    let forged = format!("{version}+{forged_id}");
    assert!(
        is_identity(forged.as_bytes()) && forged != tc,
        "{forged} vs {tc}"
    );
    let path = dir.join("signed-forged.mic3");
    std::fs::write(
        &path,
        with_map(&body, &with(&map, TOOLCHAIN, Some(s(&forged)))),
    )
    .unwrap();
    let out = verify(&path, &pin);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    let t = text(&out);
    assert!(
        t.contains("signature:        invalid") || t.contains("signature is invalid"),
        "{t}"
    );
}

#[test]
fn t5_an_unsigned_id_is_not_authenticated_and_the_report_says_so() {
    let dir = scratch("evid-t5");
    let (_, body, map) = real(&dir, "t5.mic3");
    let Val::Str(tc) = get(&map, TOOLCHAIN).clone() else {
        panic!("toolchain is a string")
    };
    let tc = String::from_utf8(tc).unwrap();
    let version = tc.split_once('+').expect("an identity").0;
    let other = if tc.ends_with(&"f".repeat(40)) {
        "e".repeat(40)
    } else {
        "f".repeat(40)
    };
    let forged = format!("{version}+{other}");
    let path = dir.join("t5-forged.mic3");
    std::fs::write(
        &path,
        with_map(&body, &with(&map, TOOLCHAIN, Some(s(&forged)))),
    )
    .unwrap();
    let out = verify(&path, &["--json"]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("one JSON object");
    assert_eq!(
        json["toolchain"],
        forged.as_str(),
        "positive control: the edit landed: {json}"
    );
    assert_eq!(json["provenance_authenticated"], false, "{json}");
    assert_eq!(json["trace_hash_valid"], true, "{json}");
    let out = verify(&path, &[]);
    assert!(
        text(&out).contains("note: this artifact is unsigned, so no field in it is authenticated")
    );
    assert!(
        text(&out).contains("NOT checked: substrate, toolchain, parent"),
        "{}",
        text(&out)
    );
}
