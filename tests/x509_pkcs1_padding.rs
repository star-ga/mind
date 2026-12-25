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
