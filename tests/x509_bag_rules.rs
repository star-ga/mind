// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The certificate bag of `x509_verify_server_chain` (RFC 8446 §4.4.2): a bag
//! certificate that breaks a rule is never used and does not stop the search;
//! the leaf and every certificate of the path keep each rule.

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]
#![cfg(not(windows))]

mod common;
use common::x509_so::{ChainFn, Lib, blob, blob_of, now_unix, read_der};

use libloading::Symbol;

fn at(der: &[u8], pat: &[u8]) -> usize {
    der.windows(pat.len())
        .position(|w| w == pat)
        .expect("pattern in fixture")
}

/// notBefore in month 13: the subject can still be read.
fn bad_date(mut der: Vec<u8>) -> Vec<u8> {
    let i = at(&der, &[0x17, 0x0d]) + 4;
    der[i..i + 2].copy_from_slice(b"13");
    der
}

/// The critical keyUsage renamed to an unknown extension.
fn unknown_critical(mut der: Vec<u8>) -> Vec<u8> {
    let i = at(&der, &[0x06, 0x03, 0x55, 0x1d, 0x0f]) + 4;
    der[i] = 0x7f;
    der
}

/// One byte short: nothing of it can be read.
fn cut(mut der: Vec<u8>) -> Vec<u8> {
    der.pop();
    der
}

fn verify(lib: &Lib, chain: &[Vec<u8>]) -> i64 {
    let chain = blob_of(chain);
    let anchors = blob(&["path_ec_root"]);
    let dns = b"path.example.com\0";
    let f: Symbol<ChainFn> = unsafe { lib.0.get(b"x509_verify_server_chain\0").unwrap() };
    unsafe {
        f(
            chain.as_ptr() as i64,
            anchors.as_ptr() as i64,
            dns.as_ptr() as i64,
            now_unix(),
        )
    }
}

#[test]
fn a_broken_bag_certificate_is_skipped_and_never_used() {
    let Some(lib) = Lib::get() else { return };
    let leaf = read_der("path_ec_leaf");
    let good = read_der("path_ec_inter");
    let broken = [
        (bad_date(good.clone()), -1),
        (unknown_critical(good.clone()), -12),
        (cut(good.clone()), -1),
    ];
    assert_eq!(verify(lib, &[leaf.clone(), good.clone()]), 0);
    for (bad, error) in &broken {
        let (l, g, b) = (leaf.clone(), good.clone(), bad.clone());
        assert_eq!(verify(lib, &[l.clone(), b.clone(), g.clone()]), 0);
        assert_eq!(verify(lib, &[l.clone(), g.clone(), b.clone()]), 0);
        assert_eq!(verify(lib, &[l.clone(), b.clone(), g, b.clone()]), 0);
        assert_eq!(verify(lib, &[l, b]), *error, "the only issuer");
    }
    assert_eq!(verify(lib, &[bad_date(leaf.clone()), good.clone()]), -1);
    assert_eq!(
        verify(lib, &[unknown_critical(leaf.clone()), good.clone()]),
        -12
    );
    assert_eq!(verify(lib, &[leaf.clone()]), -7, "no issuer at all");
    let mut many = vec![leaf, good.clone()];
    many.resize(9, good);
    assert_eq!(verify(lib, &many), -13);
}
