// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Refusal lines and note lists of `mindc verify` / `inspect` (`verify_text.txt`).

use libmind::ir::compact::{
    CollapseVerifyStatus, EvidenceError, mic3_app_metadata, mic3_collapse_verify,
};

const TEXT: &str = include_str!("verify_text.txt");

/// The text of `key`. Every key the code names is checked by a unit test.
pub(super) fn line(key: &str) -> &'static str {
    TEXT.lines()
        .find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('\t')))
        .unwrap_or_else(|| panic!("verify_text.txt has no line `{key}`"))
}

/// The refusal line of `err`, with the command tag (`verify` / `inspect`).
pub(super) fn evidence_error_line(tag: &str, err: &EvidenceError) -> String {
    let (key, arg) = match err {
        EvidenceError::Missing => ("err.missing", String::new()),
        EvidenceError::MissingKey(k) => ("err.missing_key", (*k).to_string()),
        EvidenceError::Malformed(k) => ("err.malformed", (*k).to_string()),
        EvidenceError::UnknownDeterminism(d) => ("err.unknown_determinism", d.clone()),
        EvidenceError::UnverifiableAnchor(k) => ("err.unverifiable_anchor", k.as_str().into()),
        EvidenceError::BadApplicationKey(m) => ("err.bad_application_key", m.clone()),
    };
    line(key).replace("{tag}", tag).replace("{arg}", &arg)
}

/// Print the refusal line of `err`, unless the MAP simply has no evidence key.
pub(super) fn print_refusal(tag: &str, err: &EvidenceError) {
    if *err != EvidenceError::Missing {
        eprintln!("{}", evidence_error_line(tag, err));
    }
}

/// The note list of an unsigned evidence artifact (`n` application keys).
pub(super) fn print_unsigned_notes(n: usize) {
    let n = n.to_string();
    for i in 1..=7 {
        eprintln!("{}", line(&format!("note.unsigned.{i}")).replace("{n}", &n));
    }
}

/// Application entries and re-derived collapse receipts, shown in the report.
pub(super) struct MapExtras {
    pub app: Vec<(String, String)>,
    pub receipts: usize,
}

pub(super) fn map_extras(bytes: &[u8]) -> MapExtras {
    let verified = mic3_collapse_verify(bytes);
    MapExtras {
        app: mic3_app_metadata(bytes).unwrap_or_default(),
        receipts: if let Ok(CollapseVerifyStatus::Verified(n)) = verified {
            n
        } else {
            0
        },
    }
}

impl MapExtras {
    /// `,"application_keys":{..},"collapse_receipts":n` for the JSON report.
    pub(super) fn json(&self) -> String {
        let esc = super::json_escape;
        let app: Vec<String> = self
            .app
            .iter()
            .map(|(k, v)| format!("\"{}\":\"{}\"", esc(k), esc(v)))
            .collect();
        let n = self.receipts;
        format!(
            ",\"application_keys\":{{{}}},\"collapse_receipts\":{n}",
            app.join(",")
        )
    }

    /// Text report lines. Debug quoting keeps a value from forging a line.
    pub(super) fn print_text(&self) {
        for (k, v) in &self.app {
            println!("application_key:  {k:?} = {v:?}");
        }
        println!("collapse_receipts: {}", self.receipts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libmind::ir::compact::TraceHashKind;

    #[test]
    fn every_named_line_exists_and_keeps_its_text() {
        for key in ["note.signed_unpinned", "note.plain", "err.missing"] {
            assert!(line(key).starts_with("note: ") || line(key).starts_with("error["));
        }
        for i in 1..=7 {
            assert!(line(&format!("note.unsigned.{i}")).starts_with("note: "));
        }
        let cases = [
            (
                EvidenceError::MissingKey("k"),
                "evidence chain is missing required key 'k'",
            ),
            (
                EvidenceError::Malformed("k"),
                "evidence chain key 'k' is malformed",
            ),
            (
                EvidenceError::UnknownDeterminism("x".into()),
                "evidence chain has unknown determinism value 'x'",
            ),
            (
                EvidenceError::UnverifiableAnchor(TraceHashKind::Mic1Text),
                "trace_hash_kind is mic1-text, a legacy anchor",
            ),
            (
                EvidenceError::BadApplicationKey("m".into()),
                "error[verify]: m; ",
            ),
        ];
        for (err, want) in cases {
            let got = evidence_error_line("verify", &err);
            assert!(
                got.starts_with("error[verify]: ") && got.contains(want),
                "{got}"
            );
        }
    }

    #[test]
    fn json_extras_escape_keys_and_values() {
        let x = MapExtras {
            app: vec![("org.a".into(), "q\"\n".into())],
            receipts: 2,
        };
        assert_eq!(
            x.json(),
            ",\"application_keys\":{\"org.a\":\"q\\\"\\n\"},\"collapse_receipts\":2"
        );
    }
}
