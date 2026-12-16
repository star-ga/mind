// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A small, independent reader and writer of the mic@3 MAP epilogue for the
//! verify tests: `0x4D` sentinel, ULEB128 entry count, then per entry a ULEB
//! key length, the key bytes, a tag (`0x00` string, `0x01` zigzag Int, `0x02`
//! bytes) and the value. It shares no code with the compiler on purpose, so a
//! defect of the compiler's reader cannot hide in the test's view of the bytes.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

pub const SENTINEL: u8 = 0x4D;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Val {
    Str(Vec<u8>),
    Int(i64),
    Bytes(Vec<u8>),
}

/// One entry, with the byte span of its value in the artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub key: Vec<u8>,
    pub val: Val,
    pub span: (usize, usize),
}

fn uleb(b: &[u8], at: &mut usize) -> Option<u64> {
    let (mut v, mut shift) = (0u64, 0u32);
    loop {
        let byte = *b.get(*at)?;
        *at += 1;
        if shift > 63 {
            return None;
        }
        v |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(v);
        }
        shift += 7;
    }
}

fn put_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn take(b: &[u8], at: &mut usize, n: u64) -> Option<(Vec<u8>, (usize, usize))> {
    let n = usize::try_from(n).ok()?;
    let end = at.checked_add(n)?;
    let v = b.get(*at..end)?.to_vec();
    let span = (*at, end);
    *at = end;
    Some((v, span))
}

/// Parse the MAP that starts at `start` and must end at the end of `b`.
pub fn parse_map(b: &[u8], start: usize) -> Option<Vec<Entry>> {
    if b.get(start) != Some(&SENTINEL) {
        return None;
    }
    let mut at = start + 1;
    let count = uleb(b, &mut at)?;
    let mut out = Vec::new();
    for _ in 0..count {
        let klen = uleb(b, &mut at)?;
        let (key, _) = take(b, &mut at, klen)?;
        let tag = *b.get(at)?;
        at += 1;
        let begin = at;
        let val = match tag {
            0 => {
                let n = uleb(b, &mut at)?;
                Val::Str(take(b, &mut at, n)?.0)
            }
            1 => {
                let z = uleb(b, &mut at)?;
                Val::Int(((z >> 1) as i64) ^ -((z & 1) as i64))
            }
            2 => {
                let n = uleb(b, &mut at)?;
                Val::Bytes(take(b, &mut at, n)?.0)
            }
            _ => return None,
        };
        out.push(Entry {
            key,
            val,
            span: (begin, at),
        });
    }
    (at == b.len()).then_some(out)
}

/// Canonical MAP bytes (sorted keys, minimal ULEB) for `entries`.
pub fn encode_map(entries: &[Entry]) -> Vec<u8> {
    let mut sorted: Vec<&Entry> = entries.iter().collect();
    sorted.sort_by(|a, b| a.key.cmp(&b.key));
    let mut out = vec![SENTINEL];
    put_uleb(&mut out, sorted.len() as u64);
    for e in sorted {
        put_uleb(&mut out, e.key.len() as u64);
        out.extend_from_slice(&e.key);
        match &e.val {
            Val::Str(s) => {
                out.push(0);
                put_uleb(&mut out, s.len() as u64);
                out.extend_from_slice(s);
            }
            Val::Int(i) => {
                out.push(1);
                put_uleb(&mut out, ((i << 1) ^ (i >> 63)) as u64);
            }
            Val::Bytes(v) => {
                out.push(2);
                put_uleb(&mut out, v.len() as u64);
                out.extend_from_slice(v);
            }
        }
    }
    out
}

pub fn entry(key: &str, val: Val) -> Entry {
    Entry {
        key: key.as_bytes().to_vec(),
        val,
        span: (0, 0),
    }
}

/// `body` followed by the canonical MAP of `entries`.
pub fn with_map(body: &[u8], entries: &[Entry]) -> Vec<u8> {
    let mut out = body.to_vec();
    out.extend(encode_map(entries));
    out
}

pub fn repo() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// The built compiler with every signing and trust variable cleared.
pub fn mindc() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mindc"));
    for key in [
        "MIND_EVIDENCE_ED25519_KEY",
        "MIND_EVIDENCE_MLDSA_KEY",
        "MIND_EVIDENCE_MLDSA87_KEY",
        "MIND_EVIDENCE_SLHDSA_KEY",
        "MIND_EVIDENCE_VERIFY_PUBKEYS",
    ] {
        cmd.env_remove(key);
    }
    cmd
}

/// Compile in-tree `src` with `flag` (`--emit-mic3` / `--emit-evidence`) plus
/// `extra` arguments and `env`; panics unless the compiler exits 0.
pub fn emit(src: &str, flag: &str, out: &Path, extra: &[&str], env: &[(&str, String)]) -> Vec<u8> {
    let mut cmd = mindc();
    cmd.arg(repo().join(src)).arg(flag).arg(out).args(extra);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let res = cmd.output().expect("spawn mindc");
    assert!(
        res.status.success(),
        "{src} {flag} failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    std::fs::read(out).expect("read emitted artifact")
}

/// `mindc verify <args> <artifact>`.
pub fn verify(artifact: &Path, args: &[&str]) -> Output {
    mindc()
        .arg("verify")
        .args(args)
        .arg(artifact)
        .output()
        .expect("spawn mindc verify")
}

/// A fresh directory, unique per call (tests of one binary share a process id).
/// The including test crate declares `mod common;`.
pub fn scratch(name: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    crate::common::scratch_dir(&format!("{name}-{n}"))
}

/// The grammar of an evidence `toolchain` of schema 2, written from the ruling and
/// not from the compiler: 1 to 32 bytes of `[0-9A-Za-z.-]` starting with a digit,
/// one `+`, then 40 lowercase hex (with `-dirty` or not) or the word `unknown`.
pub fn is_identity(s: &[u8]) -> bool {
    let Some(plus) = s.iter().position(|b| *b == b'+') else {
        return false;
    };
    let (v, id) = (&s[..plus], &s[plus + 1..]);
    let hex40 =
        |h: &[u8]| h.len() == 40 && h.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    let id_ok =
        id == b"unknown" || hex40(id) || (id.ends_with(b"-dirty") && hex40(&id[..id.len() - 6]));
    let v_ok = (1..=32).contains(&v.len())
        && v[0].is_ascii_digit()
        && v.iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'.' || *b == b'-');
    v_ok && id_ok
}

/// `<version>+<id>` from line 1 of `<exe> --version` (`mind <version> (<id>)`).
pub fn identity_of(exe: &Path) -> String {
    let out = Command::new(exe)
        .arg("--version")
        .output()
        .expect("spawn --version");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let line = text.lines().next().unwrap_or_default();
    let inner = line.strip_prefix("mind ").and_then(|r| r.strip_suffix(')'));
    let (version, id) = inner
        .and_then(|r| r.split_once(" ("))
        .unwrap_or_else(|| panic!("line 1 of --version is not `mind <v> (<id>)`: {line:?}"));
    format!("{version}+{id}")
}

/// Length of the mic@3 body that a MAP follows.
pub fn body_len(artifact: &[u8]) -> usize {
    libmind::ir::compact::parse_mic3_prefix(artifact)
        .expect("artifact body decodes")
        .consumed
}

/// An artifact of `ident` is the schema-1 `reference` with two entries changed and no
/// byte else: the body, `trace_hash` and every other entry are equal; the reference
/// holds Int 1 and a string that is not the identity form; the candidate holds Int 2
/// and `ident`. Compared by parsed entry, never by offset.
pub fn assert_identity_twin(candidate: &[u8], reference: &[u8], ident: &str) {
    assert!(is_identity(ident.as_bytes()), "not an identity: {ident:?}");
    let (cb, rb) = (body_len(candidate), body_len(reference));
    assert_eq!(candidate[..cb], reference[..rb], "the mic@3 body moved");
    let c = parse_map(candidate, cb).expect("candidate MAP parses");
    let r = parse_map(reference, rb).expect("reference MAP parses");
    assert_eq!(c.len(), r.len(), "the entry count moved");
    let (mut schema, mut toolchain) = (0, 0);
    for old in &r {
        let new = c.iter().find(|e| e.key == old.key).expect("same keys");
        match old.key.as_slice() {
            b"evidence_chain.schema" => {
                assert_eq!((&old.val, &new.val), (&Val::Int(1), &Val::Int(2)));
                schema += 1;
            }
            b"evidence_chain.toolchain" => {
                let Val::Str(o) = &old.val else {
                    panic!("reference toolchain is not a string")
                };
                assert!(!is_identity(o), "the reference already holds an identity");
                assert_eq!(new.val, Val::Str(ident.as_bytes().to_vec()));
                toolchain += 1;
            }
            k => assert_eq!(
                old.val,
                new.val,
                "entry {} moved",
                String::from_utf8_lossy(k)
            ),
        }
    }
    assert_eq!(
        (schema, toolchain),
        (1, 1),
        "both changed entries are present"
    );
}

/// Accepted `toolchain` changes of an unsigned schema-2 artifact under the byte sweep
/// (each byte of the value XOR 0x01 and XOR 0xFF), by `is_identity`: the artifact stays
/// accepted exactly when the changed string is still an identity.
pub fn toolchain_accepts(artifact: &[u8], body_len: usize) -> usize {
    let map = parse_map(artifact, body_len).expect("MAP parses");
    let tc = map.iter().find(|e| e.key == b"evidence_chain.toolchain");
    let Some(Val::Str(tc)) = tc.map(|e| &e.val) else {
        panic!("toolchain is a string")
    };
    let changed = |i: usize, x: u8| {
        let mut t = tc.clone();
        t[i] ^= x;
        is_identity(&t)
    };
    [0x01u8, 0xFF]
        .iter()
        .map(|&x| (0..tc.len()).filter(|&i| changed(i, x)).count())
        .sum()
}
