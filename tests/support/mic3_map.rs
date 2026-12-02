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
