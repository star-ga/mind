// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Runtime half of tests/std_crypto_scratch_release.rs: many calls of a std
//! crypto primitive must not grow the process, and the known answers hold.
//!
//! - ChaCha20-Poly1305: RFC 8439 §2.8.2 seal, then 72 seal/open calls on a
//!   16 KiB message.
//! - ECDSA P-256: the RFC 6979 A.2.5 vector ("sample", SHA-256) is accepted,
//!   a changed message is refused, over 24 calls.
//!
//! Gated: `cargo test --features "mlir-build std-surface cross-module-imports"
//!         --test std_crypto_scratch_runtime -- --test-threads=1`.

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]
#![cfg(target_os = "linux")]

mod common;
use common::mindc_bin;

use libloading::{Library, Symbol};
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

type AeadFn = unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) -> i64;
type VerifyFn = unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64;

/// Growth bound for one measured loop. Unreleased scratch grows the AEAD loop
/// by several MiB and the ECDSA loop by tens of MiB.
const MAX_GROWTH_BYTES: i64 = 2 * 1024 * 1024;

const TARGET: &str = "std_crypto_scratch_runtime";

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

fn addr(b: &[u8]) -> i64 {
    b.as_ptr() as i64
}

fn toolchain_present() -> bool {
    for tool in ["mlir-opt", "mlir-translate", "clang"] {
        if which::which(tool).is_err() {
            common::gate::skipped(TARGET, &format!("{TARGET}: {tool} not on PATH; skipping"));
            return false;
        }
    }
    true
}

/// Build one shared object from std modules joined with their imports removed.
fn build(name: &str, modules: &[&str]) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("std");
    let mut joined = String::new();
    for m in modules {
        let src = std::fs::read_to_string(root.join(format!("{m}.mind"))).expect("read std module");
        // std.arena holds the range checks and is no module of the set: its import stays.
        let keep = |l: &&str| !l.starts_with("import ") || *l == "import std.arena;";
        for line in src.lines().filter(keep) {
            joined.push_str(line);
            joined.push('\n');
        }
    }
    let dir = common::scratch_dir(TARGET);
    let src = dir.join(format!("{name}.mind"));
    std::fs::write(&src, joined).expect("write joined source");
    let so = dir.join(format!("{name}.so"));
    let out = Command::new(mindc_bin())
        .arg(&src)
        .arg("--emit-shared")
        .arg(&so)
        .env("MINDC_BUILD_TOOL_TIMEOUT_SECS", "900")
        .output()
        .expect("spawn mindc");
    assert!(
        out.status.success(),
        "mindc --emit-shared {name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    so
}

fn lib(
    cell: &'static OnceLock<Option<Library>>,
    name: &str,
    modules: &[&str],
) -> Option<&'static Library> {
    cell.get_or_init(|| {
        if !toolchain_present() {
            return None;
        }
        let so = build(name, modules);
        // SAFETY: the library is the module this test just built; it runs no init code.
        Some(unsafe { Library::new(&so) }.expect("dlopen"))
    })
    .as_ref()
}

fn sym<'a, T>(lib: &'a Library, name: &[u8]) -> Symbol<'a, T> {
    // SAFETY: the caller names the exported signature of the symbol.
    unsafe { lib.get(name) }.expect("symbol")
}

fn resident_bytes() -> i64 {
    let statm = std::fs::read_to_string("/proc/self/statm").expect("read /proc/self/statm");
    let pages: i64 = statm
        .split_whitespace()
        .nth(1)
        .expect("statm rss")
        .parse()
        .expect("rss");
    pages * 4096
}

fn assert_bounded(what: &str, calls: usize, before: i64) {
    let growth = resident_bytes() - before;
    println!("STD_CRYPTO_RSS {what} growth_bytes={growth} calls={calls}");
    assert!(
        growth < MAX_GROWTH_BYTES,
        "{what}: resident set grew {growth} bytes over {calls} calls"
    );
}

// ---- ChaCha20-Poly1305 --------------------------------------------------------

fn seal(f: &AeadFn, key: &[u8], nonce: &[u8], pt: &[u8], aad: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut ct = vec![0u8; pt.len().max(1)];
    let mut tag = vec![0u8; 16];
    let (n, an) = (pt.len() as i64, aad.len() as i64);
    let (ctp, tagp) = (ct.as_mut_ptr() as i64, tag.as_mut_ptr() as i64);
    // SAFETY: every pointer covers the length passed with it.
    let rc = unsafe {
        f(
            addr(key),
            addr(nonce),
            addr(pt),
            n,
            addr(aad),
            an,
            ctp,
            tagp,
        )
    };
    assert_eq!(rc, 0, "chacha20_poly1305_encrypt rc");
    ct.truncate(pt.len());
    (ct, tag)
}

fn open(f: &AeadFn, key: &[u8], nonce: &[u8], ct: &[u8], aad: &[u8], tag: &[u8]) -> i64 {
    let mut pt = vec![0u8; ct.len().max(1)];
    let (n, an, ptp) = (ct.len() as i64, aad.len() as i64, pt.as_mut_ptr() as i64);
    // SAFETY: every pointer covers the length passed with it.
    unsafe {
        f(
            addr(key),
            addr(nonce),
            addr(ct),
            n,
            addr(aad),
            an,
            addr(tag),
            ptp,
        )
    }
}

#[test]
fn chacha20_poly1305_known_answer_and_bounded_growth() {
    static CELL: OnceLock<Option<Library>> = OnceLock::new();
    let Some(lib) = lib(&CELL, "chacha", &["chacha20_poly1305"]) else {
        return;
    };
    let enc: Symbol<AeadFn> = sym(lib, b"chacha20_poly1305_encrypt");
    let dec: Symbol<AeadFn> = sym(lib, b"chacha20_poly1305_decrypt");
    let key: Vec<u8> = (0x80..=0x9fu8).collect();
    let nonce = unhex("070000004041424344454647");
    let aad = unhex("50515253c0c1c2c3c4c5c6c7");
    let rfc_pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    let (_, tag) = seal(&enc, &key, &nonce, rfc_pt, &aad);
    assert_eq!(
        tag,
        unhex("1ae10b594f09e26a7e902ecbd0600691"),
        "RFC 8439 2.8.2 tag"
    );

    let pt: Vec<u8> = (0..16384u32).map(|i| (i * 7 + 3) as u8).collect();
    let (ct, tag) = seal(&enc, &key, &nonce, &pt, &aad);
    let mut bad = tag.clone();
    bad[0] ^= 1;
    for _ in 0..3 {
        seal(&enc, &key, &nonce, &pt, &aad);
        open(&dec, &key, &nonce, &ct, &aad, &tag);
    }
    let before = resident_bytes();
    for _ in 0..24 {
        assert_eq!(seal(&enc, &key, &nonce, &pt, &aad).1, tag, "seal is stable");
        assert_eq!(open(&dec, &key, &nonce, &ct, &aad, &tag), 0, "open ok");
        assert_eq!(open(&dec, &key, &nonce, &ct, &aad, &bad), 1, "open refuses");
    }
    assert_bounded("chacha20_poly1305 16KiB", 72, before);
}

// ---- ECDSA P-256 ----------------------------------------------------------------

const QX: &str = "60fed4ba255a9d31c961eb74c6356d68c049b8923b61fa6ce669622e60f29fb6";
const QY: &str = "7903fe1008b8bc99a41ae9e95628bc64f2f1b20c2d7e9f5177a3c294d4462299";
const R: &str = "efd48b2aacb6a8fd1140dd9cd45e81d69d2c877b56aaf991c34d0ea84eaf3716";
const S: &str = "f7cb1c942d657c41d436c7a1b6e29f65f3e900dbb9aff4064dc4ab2f843acda8";

#[test]
fn ecdsa_p256_known_answer_and_bounded_growth() {
    static CELL: OnceLock<Option<Library>> = OnceLock::new();
    let Some(lib) = lib(&CELL, "p256", &["sha256", "sha512", "ecdsa_p256"]) else {
        return;
    };
    let verify: Symbol<VerifyFn> = sym(lib, b"ecdsa_p256_verify");
    let (qx, qy, r, s) = (unhex(QX), unhex(QY), unhex(R), unhex(S));
    let call = |msg: &[u8]| {
        // SAFETY: each key and signature buffer is 32 bytes; msg covers its length.
        unsafe {
            verify(
                addr(&qx),
                addr(&qy),
                addr(&r),
                addr(&s),
                addr(msg),
                msg.len() as i64,
            )
        }
    };
    assert_eq!(call(b"sample"), 1, "RFC 6979 A.2.5 vector accepted");
    assert_eq!(call(b"samplf"), 0, "a changed message is refused");
    let before = resident_bytes();
    for _ in 0..12 {
        assert_eq!(call(b"sample"), 1, "accept is stable");
        assert_eq!(call(b"samplf"), 0, "refuse is stable");
    }
    assert_bounded("ecdsa_p256_verify", 24, before);
}
