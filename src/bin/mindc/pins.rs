// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The signer-key allowlist of `mindc verify`: `--signer-pubkey` flags and the
//! `MIND_EVIDENCE_VERIFY_PUBKEYS` variable (comma or space separated hex).

use libmind::ir::compact::VerifiedScheme;

const ENV: &str = "MIND_EVIDENCE_VERIFY_PUBKEYS";

/// Public key sizes a pin can hold: ML-DSA-87, SLH-DSA-SHAKE-256s, ML-DSA-65.
const PIN_LENS: [usize; 3] = [MLDSA87_LEN, SLHDSA_LEN, 1952];
const MLDSA87_LEN: usize = 2592;
const SLHDSA_LEN: usize = 64;

/// The pairing rule of [`one_signer`], for the refusal text.
pub(super) const ONE_SIGNER: &str = "A signer is a pair of keys: the first ML-DSA-87 pin goes \
     with the first SLH-DSA pin, the second with the second, and so on";

/// True when ONE pinned signer owns both keys of `v`. Pins of one kind keep their
/// order, and the pins at the same place are one signer, so two halves of two
/// signers are not a signature of either. A pin with no partner trusts nothing.
pub(super) fn one_signer(pins: &[Vec<u8>], v: &VerifiedScheme) -> bool {
    let (Some(mldsa), Some(slhdsa)) = (&v.mldsa87_pubkey, &v.slhdsa_pubkey) else {
        return false;
    };
    let of_len = |len: usize| pins.iter().filter(move |pin| pin.len() == len);
    of_len(MLDSA87_LEN)
        .zip(of_len(SLHDSA_LEN))
        .any(|(m, s)| m == mldsa && s == slhdsa)
}

/// Decode a hex string (optional `0x` prefix, case-insensitive) into bytes.
/// Returns `None` on odd length or on any byte that is not a hex digit.
fn hex_decode(s: &str) -> Option<Vec<u8>> {
    let s = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    if s.is_empty() || s.len() % 2 != 0 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok())
        .collect()
}

/// One pin from `src`. An empty token, bad hex or a key of no signer size is an
/// error: a pin that holds no key must never turn pinning off.
fn add(tok: &str, src: &str, out: &mut Vec<Vec<u8>>) -> Result<(), String> {
    let tok = tok.trim();
    if tok.is_empty() {
        return Err(format!(
            "{src} holds an empty signer key; an empty pin is refused (fail-closed)"
        ));
    }
    let key = hex_decode(tok).ok_or_else(|| {
        format!("invalid --signer-pubkey / trusted-pubkey hex in {src} (fail-closed)")
    })?;
    if !PIN_LENS.contains(&key.len()) {
        return Err(format!(
            "{src} holds a key of {} bytes; a signer key has 2592, 64 or 1952 bytes (fail-closed)",
            key.len()
        ));
    }
    out.push(key);
    Ok(())
}

/// Build the signer-key trust allowlist for `mindc verify`. Every flag and every
/// comma-separated part of a SET variable must hold a key: a set but empty,
/// blank or non-UTF-8 variable is an error (the caller exits 2), never "no pin".
/// Keys are compared verbatim against the artifact's embedded signer keys.
pub(super) fn collect_trusted_pubkeys(flags: &[String]) -> Result<Vec<Vec<u8>>, String> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    for f in flags {
        add(f, "--signer-pubkey", &mut out)?;
    }
    let from_flags = out.len();
    if let Some(raw) = std::env::var_os(ENV) {
        let env = raw
            .to_str()
            .ok_or_else(|| format!("{ENV} is set but is not valid UTF-8 (fail-closed)"))?;
        for part in env.split(',') {
            if part.trim().is_empty() {
                return Err(format!(
                    "{ENV} is set but holds an empty entry; an empty pin is refused (fail-closed)"
                ));
            }
            for tok in part.split_whitespace() {
                add(tok, ENV, &mut out)?;
            }
        }
    }
    if !out.is_empty() {
        eprintln!(
            "pinned signer keys: {} (flag: {from_flags}, env: {})",
            out.len(),
            out.len() - from_flags
        );
    }
    Ok(out)
}
