// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The rules for application keys in the evidence MAP.

/// Reserved MAP key prefixes an application namespace may NOT use. `org.example.*`
/// is fine; `evidence_chain.*` and `signature.*` are the compiler's own.
pub(super) const RESERVED_KEY_PREFIXES: [&str; 2] = ["evidence_chain.", "signature."];

/// Validate application-namespace MAP entries (Phase 17.8). Fail-closed: an empty
/// key, a key colliding with a reserved namespace, or an un-namespaced key (no
/// `.`) is rejected so an app attribute can never shadow or be mistaken for a
/// compiler-reserved provenance field. Duplicate keys are also rejected (the MAP
/// is a set; a duplicate would make the encoding non-injective).
pub fn validate_app_entries(app_entries: &[(String, String)]) -> Result<(), String> {
    super::map_limits::check_app_entries(app_entries)?;
    let mut seen: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for (k, _) in app_entries {
        if k.is_empty() {
            return Err("application evidence key must not be empty".to_string());
        }
        for reserved in RESERVED_KEY_PREFIXES {
            if k.starts_with(reserved) {
                return Err(format!(
                    "application evidence key `{k}` uses the reserved `{reserved}` namespace"
                ));
            }
        }
        if !k.contains('.') {
            return Err(format!(
                "application evidence key `{k}` must be namespaced (e.g. `org.example.{k}`)"
            ));
        }
        if !seen.insert(k.as_str()) {
            return Err(format!("duplicate application evidence key `{k}`"));
        }
    }
    Ok(())
}
