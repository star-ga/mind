// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Caps and ascending key order of the MAP epilogue: one compare per entry
//! (which also refuses a duplicate), shared by the reader and the emitter.

use std::cmp::Ordering;

use super::{EVIDENCE_CHAIN_KEYS, ParseMapError, SIGNATURE_KEYS};

/// The most entries one MAP may hold, and its longest key in bytes. Releases 0.10.4 to 0.10.6 had
/// no bound of their own, so both lie above what a command line of `--evidence-attr` can hold (6 MB
/// in all, 128 KiB for one argument), and each file of those releases is read.
const MAX_MAP_ENTRIES: usize = 1 << 18;
const MAX_MAP_KEY_BYTES: usize = 1 << 17;

pub(super) fn check_count(count: usize) -> Result<(), ParseMapError> {
    if count > MAX_MAP_ENTRIES {
        return Err(ParseMapError::TooManyEntries(count));
    }
    Ok(())
}

pub(super) fn check_key_len(len: usize) -> Result<(), ParseMapError> {
    if len > MAX_MAP_KEY_BYTES {
        return Err(ParseMapError::KeyTooLong(len));
    }
    Ok(())
}

/// `key` must sort strictly after `prev` (byte order).
pub(super) fn check_order(prev: Option<&str>, key: &str) -> Result<(), ParseMapError> {
    match prev.map(|p| p.as_bytes().cmp(key.as_bytes())) {
        Some(Ordering::Equal) => Err(ParseMapError::DuplicateKey(key.to_owned())),
        Some(Ordering::Greater) => Err(ParseMapError::UnsortedKey(key.to_owned())),
        Some(Ordering::Less) | None => Ok(()),
    }
}

/// Emit side: refuse an application set the reader would refuse.
pub(super) fn check_app_entries(entries: &[(String, String)]) -> Result<(), String> {
    let room = MAX_MAP_ENTRIES - EVIDENCE_CHAIN_KEYS.len() - SIGNATURE_KEYS.len();
    if entries.len() > room {
        return Err(format!(
            "{} application evidence entries exceed the limit of {room}",
            entries.len()
        ));
    }
    match entries.iter().find(|(k, _)| k.len() > MAX_MAP_KEY_BYTES) {
        Some((k, _)) => Err(format!(
            "application evidence key of {} bytes exceeds the limit of {MAX_MAP_KEY_BYTES}",
            k.len()
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_refuses_equal_and_descending_keys() {
        assert_eq!(check_order(None, "a"), Ok(()));
        assert_eq!(check_order(Some("a"), "b"), Ok(()));
        assert_eq!(
            check_order(Some("b"), "b"),
            Err(ParseMapError::DuplicateKey("b".into()))
        );
        assert_eq!(
            check_order(Some("b"), "a"),
            Err(ParseMapError::UnsortedKey("a".into()))
        );
    }

    #[test]
    fn caps_hold_at_and_refuse_past_the_limit() {
        assert_eq!(check_count(MAX_MAP_ENTRIES), Ok(()));
        assert!(check_count(MAX_MAP_ENTRIES + 1).is_err());
        assert_eq!(check_key_len(MAX_MAP_KEY_BYTES), Ok(()));
        assert!(check_key_len(MAX_MAP_KEY_BYTES + 1).is_err());
    }
}
