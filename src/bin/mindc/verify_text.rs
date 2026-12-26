// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Refusal lines and note lists of `mindc verify` / `inspect` (`verify_text.txt`).

use libmind::ir::compact::{
    CollapseVerifyStatus, EvidenceError, mic3_app_metadata, mic3_collapse_verify,
    parse_mic3_envelope,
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
    line(key)
        .replace("{tag}", tag)
        .replace("{arg}", &printable(&arg))
}

/// `s` with each control or bidi-override character escaped as `\u{..}`:
/// a string from an artifact cannot add a line to a report or drive a terminal.
pub(super) fn printable(s: &str) -> String {
    let hidden = |c: char| {
        c.is_control()
            || matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
    };
    s.chars()
        .map(|c| {
            if hidden(c) {
                c.escape_unicode().to_string()
            } else {
                c.to_string()
            }
        })
        .collect()
}

/// `<name> (<origin>)` on one line; a long name is cut.
pub(super) fn shown((name, origin): (&String, &String)) -> String {
    format!("{} ({})", shown_name(name), shown_name(origin))
}

pub(super) fn shown_name(name: &str) -> String {
    let cut: String = name.chars().take(80).collect();
    cut.escape_debug().to_string()
}

/// A function of the completed module as text; the walk names one of std `std.vec/vec_push`.
pub(super) fn place(function: &str) -> String {
    let cut: String = function.chars().take(80).collect();
    match cut.escape_debug().to_string() {
        cut if cut.is_empty() => "the top level".into(),
        cut => format!("function `{}`", cut.replace('/', ".")),
    }
}

/// Print the refusal line of `err`, unless the MAP simply has no evidence key.
pub(super) fn print_refusal(tag: &str, err: &EvidenceError) {
    if *err != EvidenceError::Missing {
        eprintln!("{}", evidence_error_line(tag, err));
    }
}

/// The note list of an unsigned evidence artifact (`n` application keys). The
/// schema that note 4 names is the one the `toolchain` string selects. Without `proven`
/// the label depends on code outside of the body, and note 3 does not name it.
pub(super) fn print_unsigned_notes(n: usize, toolchain: &str, proven: bool) {
    let n = n.to_string();
    let schema = libmind::version_id::evidence_schema(toolchain).to_string();
    for i in 1..=7 {
        let mut text = line(&format!("note.unsigned.{i}")).replace("{n}", &n);
        if !proven {
            text = text.replace("body: determinism, ", "body: ");
        }
        eprintln!("{}", text.replace("{schema}", &schema));
    }
}

/// The reason for a body that did not decode: a refused type record is named.
pub(super) fn not_decoded(error: &str) -> String {
    let named = ["the types of `", "type record `"];
    match named.iter().find_map(|start| error.find(start)) {
        Some(at) => error[at..].to_string(),
        None => "mic@3 body did not parse for SSA check".to_string(),
    }
}

/// The functions of the body whose signature types are not in the bytes.
pub(super) fn signatures_without_types(bytes: &[u8]) -> usize {
    parse_mic3_envelope(bytes).map_or(0, |m| m.signatures_without_types())
}

/// The line of a well-formed body and, when a signature has no type record, the
/// line that says so.
pub(super) fn print_ssa_verified(bytes: &[u8]) {
    eprintln!("verified: IR body is SSA well-formed");
    let n = signatures_without_types(bytes);
    if n > 0 {
        eprintln!(
            "{}",
            line("note.signature_types").replace("{n}", &n.to_string())
        );
    }
}

/// The two lines of an artifact with no evidence chain.
pub(super) fn print_plain(bytes: &[u8], artifact: &str) {
    print_ssa_verified(bytes);
    eprintln!("{}", line("note.plain").replace("{artifact}", artifact));
}

/// Application entries and re-derived collapse receipts, shown in the JSON report.
pub(super) struct MapExtras {
    pub app: Vec<(String, String)>,
    pub receipts: usize,
    pub untyped: usize,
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
        untyped: signatures_without_types(bytes),
    }
}

impl MapExtras {
    /// `,"application_keys":{..},"collapse_receipts":n,"signatures_without_types":n`
    /// for the JSON report.
    pub(super) fn json(&self) -> String {
        let esc = super::json_escape;
        let app: Vec<String> = self
            .app
            .iter()
            .map(|(k, v)| format!("\"{}\":\"{}\"", esc(k), esc(v)))
            .collect();
        let (n, u) = (self.receipts, self.untyped);
        format!(
            ",\"application_keys\":{{{}}},\"collapse_receipts\":{n},\"signatures_without_types\":{u}",
            app.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libmind::ir::compact::TraceHashKind;

    #[test]
    fn every_named_line_exists_and_keeps_its_text() {
        for key in [
            "note.signed_unpinned",
            "note.plain",
            "note.signature_types",
            "err.missing",
            "err.address",
        ] {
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
            untyped: 3,
        };
        assert_eq!(
            x.json(),
            ",\"application_keys\":{\"org.a\":\"q\\\"\\n\"},\"collapse_receipts\":2,\"signatures_without_types\":3"
        );
    }
}
