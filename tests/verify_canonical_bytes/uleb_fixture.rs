// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The minimal ULEB reader case and the retired fixture case (moved part).

#[cfg(not(feature = "std-surface"))]
use super::*;

#[test]
fn minimal_uleb_reader_rejects_zero_padding() {
    // Guards the belt-and-braces half directly: `[0x89, 0x00]` and `[0x09]` must
    // not both decode. Non-minimality is what let a length be re-encoded in place.
    use libmind::ir::compact::v2::{uleb128_read, uleb128_read_minimal};
    let padded: &[u8] = &[0x89, 0x00];
    assert_eq!(
        uleb128_read(&mut std::io::Cursor::new(padded)).unwrap(),
        9,
        "the lenient reader is what accepted the padding (documents the gap)"
    );
    assert!(
        uleb128_read_minimal(&mut std::io::Cursor::new(padded)).is_err(),
        "minimal reader must reject a zero-padded encoding"
    );
    // Canonical forms still read.
    assert_eq!(
        uleb128_read_minimal(&mut std::io::Cursor::new(&[0x09u8][..])).unwrap(),
        9
    );
    assert_eq!(
        uleb128_read_minimal(&mut std::io::Cursor::new(&[0x00u8][..])).unwrap(),
        0
    );
    assert_eq!(
        uleb128_read_minimal(&mut std::io::Cursor::new(&[0x80u8, 0x01][..])).unwrap(),
        128
    );
}

/// RFC 0017 §1, defined behaviour of a `--no-default-features` build: it reads
/// only the low-level mic@3 subset, so it refuses the committed retired-Ed25519
/// fixture (emitted by a default build) at the canonical-form gate, before the
/// signature is read. Exit 1, and never the unsigned `absent` verdict.
#[cfg(not(feature = "std-surface"))]
#[test]
fn low_level_build_refuses_the_retired_ed25519_fixture_fail_closed() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/evidence/historical_ed25519_signed.mic3");
    let out = mindc()
        .arg("verify")
        .arg(&fixture)
        .output()
        .expect("run mindc verify");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stdout}{stderr}");
    assert!(stderr.contains("not in canonical mic@3 form"), "{stderr}");
    assert!(!stdout.contains("signature:        absent"), "{stdout}");
}
