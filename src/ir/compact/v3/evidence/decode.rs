// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Evidence decode + verify. The reader accepts what the emitter writes and
//! refuses the rest (RFC 0016 §3.3).

use super::{Determinism, EvidenceError, EvidenceReport, TraceHashKind};
use super::{
    KEY_DETERMINISM, KEY_ORIGINS, KEY_PARENT, KEY_SCHEMA, KEY_SUBSTRATE, KEY_TOOLCHAIN,
    KEY_TRACE_HASH, KEY_TRACE_HASH_KIND, ParsedEntry, ParsedValue, RESERVED_KEY_PREFIXES,
    find_bytes32, find_entry, find_str_opt, ir_trace_hash_checked, validate_app_entries,
};
use crate::ir::IRModule;
use crate::version_id::evidence_schema;

/// Decode and verify an evidence report from parsed MAP entries against `ir`.
///
/// Recomputes `trace_hash = SHA-256(canonical mic@3 bytes)` and compares it to
/// the stored value.  A single flipped byte in the IR body yields a mismatched
/// hash and `trace_hash_valid = false`.
pub(super) fn decode_evidence_report(
    ir: &IRModule,
    entries: &[ParsedEntry],
) -> Result<EvidenceReport, EvidenceError> {
    let has_ec = entries.iter().any(|e| e.key.starts_with("evidence_chain."));
    if !has_ec {
        // A signature layer with no evidence chain signs nothing: malformed, not unattested.
        if entries.iter().any(|e| e.key.starts_with("signature.")) {
            return Err(EvidenceError::Malformed("signature"));
        }
        return Err(EvidenceError::Missing);
    }

    let substrate = find_str(entries, KEY_SUBSTRATE)?;
    let toolchain = find_str(entries, KEY_TOOLCHAIN)?;
    let determinism = {
        let s = find_str(entries, KEY_DETERMINISM)?;
        match s.as_str() {
            "deterministic" => Determinism::Deterministic,
            "nondeterministic" => Determinism::Nondeterministic,
            other => return Err(EvidenceError::UnknownDeterminism(other.to_owned())),
        }
    };

    // Required. The schema follows the toolchain: Int 2 with the `<version>+<id>`
    // form, else Int 1 (every emitter from v0.7.1 on; RFC 0016 versioned semantics).
    match find_entry(entries, KEY_SCHEMA) {
        Some(ParsedValue::Int(v)) if *v == evidence_schema(&toolchain) => {}
        Some(ParsedValue::Int(2)) => return Err(EvidenceError::Malformed(KEY_TOOLCHAIN)),
        Some(_) => return Err(EvidenceError::Malformed(KEY_SCHEMA)),
        None => return Err(EvidenceError::MissingKey(KEY_SCHEMA)),
    }

    let parent = find_bytes_opt(entries, KEY_PARENT)?;

    let stored_hash = find_bytes32(entries, KEY_TRACE_HASH)?;

    // Required since v0.8.0 (v0.7.1 wrote wire 0x01, refused by the canonical
    // gate). A kind that is not recomputed is refused: it was never checked.
    let trace_hash_kind = match find_str_opt(entries, KEY_TRACE_HASH_KIND)? {
        Some(s) => {
            TraceHashKind::from_str(&s).ok_or(EvidenceError::Malformed(KEY_TRACE_HASH_KIND))?
        }
        None => return Err(EvidenceError::MissingKey(KEY_TRACE_HASH_KIND)),
    };
    if trace_hash_kind != TraceHashKind::Mic3Bytes {
        return Err(EvidenceError::UnverifiableAnchor(trace_hash_kind));
    }

    check_app_entries(entries)?;

    // Recompute via the same FIPS-180-4 seam as ir_trace_hash.
    let recomputed =
        ir_trace_hash_checked(ir).map_err(|_| EvidenceError::Malformed(KEY_TRACE_HASH))?;
    let trace_hash_valid = recomputed == stored_hash;

    // Strict-FP mode re-derived from the SAME re-parsed body the hash attests:
    // a hidden taint op can't sit in a "strict" body without breaking the hash,
    // so this is as trustworthy as trace_hash_valid and needs no wire field.
    let fp_mode = crate::ir::fp_contract_mode(ir);

    Ok(EvidenceReport {
        substrate,
        determinism,
        toolchain,
        parent,
        trace_hash: stored_hash,
        trace_hash_kind,
        trace_hash_valid,
        fp_mode,
        origins: find_str_opt(entries, KEY_ORIGINS)?,
    })
}

/// In an evidence artifact the emit rule of application entries is the read rule.
fn check_app_entries(entries: &[ParsedEntry]) -> Result<(), EvidenceError> {
    let mut app: Vec<(String, String)> = Vec::new();
    for e in entries
        .iter()
        .filter(|e| !RESERVED_KEY_PREFIXES.iter().any(|p| e.key.starts_with(p)))
    {
        match &e.value {
            ParsedValue::Str(s) => app.push((e.key.clone(), s.clone())),
            _ => {
                return Err(EvidenceError::BadApplicationKey(format!(
                    "application evidence key `{}` does not carry a string value",
                    e.key
                )));
            }
        }
    }
    validate_app_entries(&app).map_err(EvidenceError::BadApplicationKey)
}

fn find_str(entries: &[ParsedEntry], key: &'static str) -> Result<String, EvidenceError> {
    match find_entry(entries, key) {
        Some(ParsedValue::Str(s)) => Ok(s.clone()),
        Some(_) => Err(EvidenceError::Malformed(key)),
        None => Err(EvidenceError::MissingKey(key)),
    }
}

fn find_bytes_opt(
    entries: &[ParsedEntry],
    key: &'static str,
) -> Result<Option<[u8; 32]>, EvidenceError> {
    match find_entry(entries, key) {
        Some(ParsedValue::Bytes(b)) => {
            let arr: [u8; 32] = b
                .as_slice()
                .try_into()
                .map_err(|_| EvidenceError::Malformed(key))?;
            Ok(Some(arr))
        }
        Some(_) => Err(EvidenceError::Malformed(key)),
        None => Ok(None),
    }
}
