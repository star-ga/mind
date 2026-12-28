// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! RSASSA-PKCS1-v1_5 encoded-message check of std/x509_sig.mind
//! (`pkcs1_v15_check_len`, RFC 8017 §8.2.2 step 4).
//!
//! An EM whose padding string fills the whole block (`00 01 FF .. FF`, no
//! separator byte) is refused, and the check reads only the `em_len` bytes it
//! was given. The bound is proved with a guard page: the EM ends exactly at a
//! PROT_NONE page, so one byte read past it faults. The guarded call runs in
//! a child copy of this test binary, so a fault is a red test, not a dead run.
//!
//! The end-to-end vector uses e = 3 and a chosen modulus: with
//! `sig = 3 * 2^681`, `sig^3 = 0xD8 * 2^2040`, and `n = sig^3 - EM` gives
//! `sig^3 mod n = EM` for any EM below n. A well-formed EM verifies under the
//! same construction (positive control), so the refusal is the padding check.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!        --test x509_pkcs1_padding`.

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]
#![cfg(not(windows))]

mod common;
use common::x509_so::{Lib, build_x509_so};

use libloading::{Library, Symbol};
use sha2::{Digest, Sha256};
use std::os::unix::process::ExitStatusExt;
use std::process::Command;

type CheckFn = unsafe extern "C" fn(i64, i64, i64, i64) -> i64;
type Pkcs1Fn = unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, i64) -> i64;

/// Set in the child copy of the test binary: the path of the built x509 .so.
const CHILD_SO: &str = "MIND_X509_PKCS1_GUARD_SO";
const GUARD_TEST: &str = "pkcs1_full_padding_is_refused_inside_the_buffer";

/// DER prefix of the SHA-256 DigestInfo (RFC 8017 §9.2 note 1).
const SHA256_PREFIX: [u8; 19] = [
    0x30, 0x31, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01, 0x05,
    0x00, 0x04, 0x20,
];

/// `00 01 FF .. FF` of `len` bytes: the padding string fills the block.
fn full_padding_em(len: usize) -> Vec<u8> {
    let mut em = vec![0xFFu8; len];
    em[0] = 0;
    em[1] = 1;
    em
}

/// `00 01 FF .. FF 00 || DigestInfo(SHA-256(msg))` of `len` bytes.
fn valid_em(len: usize, msg: &[u8]) -> Vec<u8> {
    let mut em = full_padding_em(len);
    let t0 = len - 51;
    em[t0 - 1] = 0;
    em[t0..t0 + 19].copy_from_slice(&SHA256_PREFIX);
    em[t0 + 19..].copy_from_slice(&Sha256::digest(msg));
    em
}

/// Child side: each EM ends at a PROT_NONE page; a read past it faults.
fn guarded_checks(so: &str) {
    let lib = unsafe { Library::new(so).expect("dlopen x509 .so") };
    let check: Symbol<CheckFn> = unsafe { lib.get(b"pkcs1_v15_check_len\0").unwrap() };
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let msg = [7u8; 32];
    for len in [256usize, 384, 512] {
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                2 * page,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(base, libc::MAP_FAILED, "mmap");
        let guard = unsafe { (base as *mut u8).add(page) };
        let rc = unsafe { libc::mprotect(guard.cast(), page, libc::PROT_NONE) };
        assert_eq!(rc, 0, "mprotect guard page");
        let em = unsafe { guard.sub(len) };
        let bytes = full_padding_em(len);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), em, len) };
        let got = unsafe { check(em as i64, len as i64, msg.as_ptr() as i64, 32) };
        assert_eq!(got, 0, "{len}-byte EM with no separator must be refused");
        unsafe { libc::munmap(base, 2 * page) };
    }
}

/// The padding scan never reads past `em_len`, and a block of only padding
/// is refused.
#[test]
fn pkcs1_full_padding_is_refused_inside_the_buffer() {
    match std::env::var(CHILD_SO) {
        Ok(so) => guarded_checks(&so),
        Err(_) => run_guarded_child(),
    }
}

/// Parent side: run the guard-page checks in a child copy of this test binary.
fn run_guarded_child() {
    let Some(so) = build_x509_so() else { return };
    let out = Command::new(std::env::current_exe().expect("test binary path"))
        .args([GUARD_TEST, "--exact", "--test-threads=1", "--nocapture"])
        .env(CHILD_SO, so)
        .output()
        .expect("spawn guarded child");
    assert!(
        out.status.success(),
        "guarded PKCS#1 check failed: status {:?} signal {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        out.status.signal(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("1 passed"),
        "the child ran no test:\n{stdout}"
    );
}

/// `n = sig^3 - em` for `sig = 3 * 2^681` (big-endian, 256 bytes).
fn modulus_for(em: &[u8]) -> Vec<u8> {
    let mut n = vec![0u8; 256];
    n[0] = 0xD8;
    let mut borrow = 0i32;
    for k in (0..256).rev() {
        let d = n[k] as i32 - em[k] as i32 - borrow;
        borrow = i32::from(d < 0);
        n[k] = d.rem_euclid(256) as u8;
    }
    assert_eq!(borrow, 0, "sig^3 above EM");
    assert!(n[0] & 0x80 != 0, "2048-bit modulus");
    n
}

/// Through `rsa_pkcs1_sha256_verify`: an all-padding EM is refused, and a
/// well-formed EM under the same construction verifies.
#[test]
fn pkcs1_verify_refuses_full_padding_em() {
    let Some(lib) = Lib::get() else { return };
    let verify: Symbol<Pkcs1Fn> = unsafe { lib.0.get(b"rsa_pkcs1_sha256_verify\0").unwrap() };
    let mut sig = vec![0u8; 256];
    sig[170] = 0x06;
    let msg = [9u8; 32];
    let call = |em: &[u8]| {
        let n = modulus_for(em);
        let (np, sp, mp) = (n.as_ptr() as i64, sig.as_ptr() as i64, msg.as_ptr() as i64);
        unsafe { verify(np, 256, 3, sp, 256, mp, 32) }
    };
    assert_eq!(call(&valid_em(256, &msg)), 1, "positive control");
    assert_eq!(call(&full_padding_em(256)), 0, "EM = 00 01 FF..FF");
}

type SearchFn = unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64;
type RecordsFn = unsafe extern "C" fn(i64, i64) -> i64;

/// A certificate record (36 words, the slot map of std/x509_path.mind) over `base`: an RSA CA key
/// with a modulus of 256 bytes at 0 and the exponent at 256, and a signature of zeros at 272.
fn rsa_record(base: &[u8], exponent: &[u8]) -> [i64; 36] {
    let mut rec = [0i64; 36];
    rec[0] = base.as_ptr() as i64;
    rec[1] = base.len() as i64;
    rec[3] = 1; // one byte is signed
    (rec[5], rec[7]) = (1, 1); // issuer and subject: the first byte of `base`
    rec[8] = 1; // RSA PKCS#1 v1.5 with SHA-256
    rec[11] = i64::MAX;
    (rec[12], rec[14], rec[15], rec[16]) = (1, 256, 256, exponent.len() as i64);
    (rec[19], rec[20]) = (272, 256);
    (rec[21], rec[22], rec[23]) = (1, 1, -1); // a CA with no path length
    rec
}

fn rsa_bytes(exponent: &[u8]) -> Vec<u8> {
    let mut base = vec![0u8; 528];
    base[..256].fill(0xFF);
    base[256..256 + exponent.len()].copy_from_slice(exponent);
    base
}

/// The holder of a key selects its exponent. One above 2^31 - 1 is a key refusal (-14) and no
/// check; the largest one below it is checked (-3, the signature is of zeros).
#[test]
fn an_rsa_exponent_above_31_bits_is_a_key_refusal() {
    let Some(so) = build_x509_so() else { return };
    let lib = unsafe { Library::new(so).expect("dlopen x509 .so") };
    let verify: Symbol<RecordsFn> = unsafe { lib.get(b"x509_verify_cert_sig\0").unwrap() };
    for (exponent, want) in [
        (&[0x01u8, 0x00, 0x01][..], -3),
        (&[0x7F, 0xFF, 0xFF, 0xFF], -3),
        (&[0x01, 0x00, 0x00, 0x00, 0x01], -14),
        (&[0x7F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF], -14),
    ] {
        let base = rsa_bytes(exponent);
        for algorithm in [1, 2] {
            let mut rec = rsa_record(&base, exponent);
            (rec[8], rec[9]) = (algorithm, 32);
            let at = rec.as_ptr() as i64;
            let got = unsafe { verify(at, at) };
            assert_eq!(got, want, "exponent {exponent:02x?}, algorithm {algorithm}");
        }
    }
}

/// The search has one bound for the work of its RSA checks: the multiplications of 64 checks with
/// the exponent 65537 (17 each). An exponent of 31 one bits costs 60, so 18 checks spend it. The
/// bound is no word of the caller: his path has 8 positions, and the word behind them stays.
#[test]
fn the_rsa_work_of_one_path_search_has_a_bound() {
    let Some(so) = build_x509_so() else { return };
    let lib = unsafe { Library::new(so).expect("dlopen x509 .so") };
    let search: Symbol<SearchFn> = unsafe { lib.get(b"x509_path_search\0").unwrap() };
    for (exponent, want) in [
        (&[0x01u8, 0x00, 0x01][..], (-3, 20)),
        (&[0x7F, 0xFF, 0xFF, 0xFF], (-13, 18)),
    ] {
        let base = rsa_bytes(exponent);
        let leaf = rsa_record(&base, exponent);
        let anchors = [leaf; 20];
        for behind in [0, 1 << 40] {
            let mut path = [0i64; 9];
            (path[0], path[8]) = (leaf.as_ptr() as i64, behind);
            let mut left = 64i64;
            let (recs, anchors) = (leaf.as_ptr() as i64, anchors.as_ptr() as i64);
            let (at, budget) = (path.as_mut_ptr() as i64, &mut left as *mut i64 as i64);
            let got = unsafe { search(recs, 1, anchors, 20, at, 1, 1, 0, budget) };
            assert_eq!((got, 64 - left), want, "exponent {exponent:02x?}");
            assert_eq!(path[8], behind, "the word behind the path");
            for depth in [0, 9] {
                let got = unsafe { search(recs, 1, anchors, 20, at, depth, 1, 0, budget) };
                assert_eq!(got, -13, "a path of {depth} certificates");
            }
        }
    }
}

/// The path of the caller holds the certificates that the search tried last: an intermediate that
/// does not lead to an anchor is at its second position.
#[test]
fn the_path_of_the_caller_holds_what_was_tried() {
    let Some(so) = build_x509_so() else { return };
    let lib = unsafe { Library::new(so).expect("dlopen x509 .so") };
    let search: Symbol<SearchFn> = unsafe { lib.get(b"x509_path_search\0").unwrap() };
    let mut em = valid_em(256, &[0]);
    let n = modulus_for(&em);
    em[..256].copy_from_slice(&n);
    // One byte is signed, the exponent is 3 and the signature is 3 * 2^681: the check is good.
    let mut base = [&em[..], &[3], &[0; 271]].concat();
    base[272 + 170] = 0x06;
    base[260] = 0;
    let mut rec = rsa_record(&base, &[3]);
    rec[2] = 260;
    let recs = [rec, rec];
    let mut path = [recs[0].as_ptr() as i64, 0, 0, 0, 0, 0, 0, 0];
    let mut left = 64i64;
    let (at, budget) = (path.as_mut_ptr() as i64, &mut left as *mut i64 as i64);
    let got = unsafe { search(recs.as_ptr() as i64, 2, at, 0, at, 1, 1, 0, budget) };
    assert_eq!((got, 64 - left), (-7, 1));
    assert_eq!(path[1], recs[1].as_ptr() as i64);
}
