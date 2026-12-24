// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Signature policy of `mindc verify`. Rust repair: `mindc verify` has no MIND
//! implementation yet. MIND replacement: the self-hosted `mindc verify`.

use crate::hex_encode as hex;
use libmind::ir::compact::{SignatureStatus, SigningKey, VerifiedScheme};

/// The one scheme that a signed demand accepts: ML-DSA-87 AND SLH-DSA-SHAKE-256s
/// (SECURITY.md, RFC 0020 §5.3). A lone leg, standalone ML-DSA-65 included, is not it.
pub(crate) const SIGNED_PROFILE: &str = "pqc-hybrid-ml-dsa-87-slh-dsa-256s";

/// True, after its error line, when a build demands a signature (`--require-signature`)
/// and `key` does not give one of the profile.
pub(crate) fn demand_unmet(demanded: bool, key: Option<&SigningKey>) -> bool {
    if !demanded || matches!(key, Some(SigningKey::PqcHybrid { .. })) {
        return false;
    }
    eprintln!(
        "error[emit-evidence]: --require-signature needs both keys of `{SIGNED_PROFILE}`, \
         MIND_EVIDENCE_MLDSA87_KEY and MIND_EVIDENCE_SLHDSA_KEY; no evidence file is \
         written (signing.signature_required)"
    );
    true
}

/// True, after its error line, when the signature layer refuses the artifact: a retired
/// scheme (never read as `Absent`, a quiet downgrade), a failed or unusable signature, or
/// a valid signature outside the profile under `--require-signed` or a pinned signer.
pub(crate) fn refused(st: &SignatureStatus, label: &str, req: bool, pins: &[Vec<u8>]) -> bool {
    match st {
        SignatureStatus::Absent => return false,
        SignatureStatus::Valid(v) if v.scheme == SIGNED_PROFILE || (!req && pins.is_empty()) => {
            return false;
        }
        SignatureStatus::Valid(v) => eprintln!(
            "error[verify]: signature scheme `{}` verifies, but it is outside the supported \
             signing profile `{SIGNED_PROFILE}`; --require-signed and --signer-pubkey do not \
             count it as signed (verify.outside_signed_profile)",
            v.scheme
        ),
        // A retired scheme is not a failed signature, and saying so would misdescribe it.
        SignatureStatus::Retired(scheme) => eprintln!(
            "error[verify]: signature scheme `{scheme}` is PERMANENTLY RETIRED \
             from trust verification — the artifact is structurally intact and \
             remains inspectable, but a retired scheme can never verify as \
             trusted. Supported signing is the post-quantum hybrid \
             ML-DSA-87 + SLH-DSA-SHAKE-256s. (verify.retired_scheme)"
        ),
        _ => eprintln!(
            "error[verify]: signature is {label} — artifact signature does not verify over the trace_hash (fail-closed)"
        ),
    }
    true
}

/// Print each signer key on stderr as `  {who} <scheme> pubkey: <hex>`.
pub(crate) fn print_signer_keys(who: &str, v: &VerifiedScheme) {
    let line = |name: &str, key: Option<String>| {
        if let Some(hex) = key {
            eprintln!("  {who} {name} {hex}");
        }
    };
    line("ed25519 pubkey:  ", v.ed25519_pubkey.map(|pk| hex(&pk)));
    line("ml-dsa-65 pubkey:", v.mldsa_pubkey.as_deref().map(hex));
    line("ml-dsa-87 pubkey:", v.mldsa87_pubkey.as_deref().map(hex));
    line("slh-dsa pubkey:  ", v.slhdsa_pubkey.as_deref().map(hex));
}
