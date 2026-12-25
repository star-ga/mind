// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! std.aes_gcm runtime checks: NIST GCM test case 4 (seal, open, a flipped tag
//! fails closed) and bounded resident-set growth over repeated seal and open
//! calls. Every scratch buffer of the module is released before it returns, so
//! many calls on a 16 KiB message must not grow the process.
//!
//! Gated: `cargo test --features "mlir-build std-surface cross-module-imports"
//!         --test std_aes_gcm_runtime -- --test-threads=1`.
//! Set MIND_BENCH_REQUIRE=1 to turn a missing MLIR toolchain into a failure.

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

// aes128_gcm_encrypt(key,iv,pt,pt_len,aad,aad_len,ct_out,tag_out) and
// aes128_gcm_decrypt(key,iv,ct,ct_len,aad,aad_len,tag,pt_out).
type GcmFn = unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) -> i64;

const KEY: &str = "feffe9928665731c6d6a8f9467308308";
const IV: &str = "cafebabefacedbaddecaf888";
const PT: &str = "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39";
const AAD: &str = "feedfacedeadbeeffeedfacedeadbeefabaddad2";
const CT: &str = "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e\
21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091";
const TAG: &str = "5bc94fbc3221a5db94fae95ae7121a47";

/// Growth bound for a whole measured loop. The unreleased-scratch defect grows
/// the process by about 26 bytes per processed byte (over 25 MiB here).
const MAX_GROWTH_BYTES: i64 = 2 * 1024 * 1024;

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

fn build_so() -> Option<&'static PathBuf> {
    static SO: OnceLock<Option<PathBuf>> = OnceLock::new();
    SO.get_or_init(|| {
        for tool in ["mlir-opt", "mlir-translate", "clang"] {
            if which::which(tool).is_err() {
                crate::common::gate::skipped(
                    "std_aes_gcm_runtime",
                    &format!("std_aes_gcm_runtime: {tool} not on PATH; skipping"),
                );
                return None;
            }
        }
        let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("std/aes_gcm.mind");
        let so = crate::common::scratch_dir("std_aes_gcm_runtime").join("aes_gcm.so");
        let status = Command::new(mindc_bin())
            .arg(&src)
            .arg("--emit-shared")
            .arg(&so)
            .status()
            .expect("spawn mindc for std/aes_gcm.mind");
        assert!(
            status.success(),
            "mindc --emit-shared failed for std/aes_gcm.mind"
        );
        Some(so)
    })
    .as_ref()
}

fn lib() -> Option<Library> {
    let so = build_so()?;
    // SAFETY: the library is the module this test just built; it runs no init code.
    Some(unsafe { Library::new(so) }.expect("dlopen aes_gcm.so"))
}

fn sym<'a>(lib: &'a Library, name: &[u8]) -> Symbol<'a, GcmFn> {
    // SAFETY: both exported functions take eight i64 and return i64.
    unsafe { lib.get(name) }.expect("aes_gcm symbol")
}

fn addr(b: &[u8]) -> i64 {
    b.as_ptr() as i64
}

fn seal(f: &GcmFn, key: &[u8], iv: &[u8], pt: &[u8], aad: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut ct = vec![0u8; pt.len().max(1)];
    let mut tag = vec![0u8; 16];
    let (n, an) = (pt.len() as i64, aad.len() as i64);
    let (ctp, tagp) = (ct.as_mut_ptr() as i64, tag.as_mut_ptr() as i64);
    // SAFETY: every pointer covers the length passed with it.
    let rc = unsafe { f(addr(key), addr(iv), addr(pt), n, addr(aad), an, ctp, tagp) };
    assert_eq!(rc, 0, "aes128_gcm_encrypt rc");
    ct.truncate(pt.len());
    (ct, tag)
}

fn open(f: &GcmFn, key: &[u8], iv: &[u8], ct: &[u8], aad: &[u8], tag: &[u8]) -> (i64, Vec<u8>) {
    let mut pt = vec![0x5au8; ct.len().max(1)];
    let (n, an) = (ct.len() as i64, aad.len() as i64);
    let ptp = pt.as_mut_ptr() as i64;
    // SAFETY: every pointer covers the length passed with it.
    let rc = unsafe {
        f(
            addr(key),
            addr(iv),
            addr(ct),
            n,
            addr(aad),
            an,
            addr(tag),
            ptp,
        )
    };
    pt.truncate(ct.len());
    (rc, pt)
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

#[test]
fn nist_gcm_test_case_4_seal_open_and_fail_closed() {
    let Some(lib) = lib() else { return };
    let (enc, dec) = (
        sym(&lib, b"aes128_gcm_encrypt"),
        sym(&lib, b"aes128_gcm_decrypt"),
    );
    let (key, iv, pt, aad) = (unhex(KEY), unhex(IV), unhex(PT), unhex(AAD));
    let (ct, tag) = seal(&enc, &key, &iv, &pt, &aad);
    assert_eq!(ct, unhex(CT), "TC4 ciphertext");
    assert_eq!(tag, unhex(TAG), "TC4 tag");

    let (rc, got) = open(&dec, &key, &iv, &ct, &aad, &tag);
    assert_eq!((rc, got), (0, pt.clone()), "TC4 open");

    let mut bad = tag.clone();
    bad[15] ^= 0x80;
    let (rc, got) = open(&dec, &key, &iv, &ct, &aad, &bad);
    assert_eq!(rc, 1, "a flipped tag bit must fail");
    assert!(got.iter().all(|&b| b == 0), "fail closed: output zeroed");
}

#[test]
fn repeated_calls_do_not_grow_the_process() {
    let Some(lib) = lib() else { return };
    let (enc, dec) = (
        sym(&lib, b"aes128_gcm_encrypt"),
        sym(&lib, b"aes128_gcm_decrypt"),
    );
    let (key, iv, aad) = (unhex(KEY), unhex(IV), unhex(AAD));
    let pt: Vec<u8> = (0..16384u32).map(|i| (i * 7 + 3) as u8).collect();
    let (ct, tag) = seal(&enc, &key, &iv, &pt, &aad);
    let mut bad = tag.clone();
    bad[0] ^= 1;
    // Warm the allocator before the first reading.
    for _ in 0..3 {
        seal(&enc, &key, &iv, &pt, &aad);
        open(&dec, &key, &iv, &ct, &aad, &tag);
    }
    let before = resident_bytes();
    for _ in 0..24 {
        assert_eq!(seal(&enc, &key, &iv, &pt, &aad).1, tag, "seal is stable");
        assert_eq!(open(&dec, &key, &iv, &ct, &aad, &tag).0, 0, "open ok");
        assert_eq!(open(&dec, &key, &iv, &ct, &aad, &bad).0, 1, "open refuses");
    }
    let growth = resident_bytes() - before;
    println!("STD_AES_GCM_RSS growth_bytes={growth} calls=72 msg_bytes=16384");
    assert!(
        growth < MAX_GROWTH_BYTES,
        "resident set grew {growth} bytes over 72 calls on a 16 KiB message"
    );
}
