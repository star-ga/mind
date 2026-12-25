// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The signer-key allowlist of `mindc verify`: `--signer-pubkey` flags and the
//! `MIND_EVIDENCE_VERIFY_PUBKEYS` variable (comma or space separated hex).

const ENV: &str = "MIND_EVIDENCE_VERIFY_PUBKEYS";

/// Public key sizes a pin can hold: ML-DSA-87, SLH-DSA-SHAKE-256s, ML-DSA-65.
const PIN_LENS: [usize; 3] = [2592, 64, 1952];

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
