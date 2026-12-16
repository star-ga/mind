// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The three-line identity that `mindc --version` and
//! `mind --version` print.
//!
//! ```text
//! mind 0.10.5 (<40-hex commit>[-dirty])
//! config: profile=<release|debug> features=<sorted, comma separated> target=<triple>
//! digest: sha256:<64 hex of the running executable file>
//! ```
//!
//! The commit, profile, features and target are fixed at build time by
//! `build.rs` (git, else `MIND_BUILD_COMMIT`, else the word `unknown`). The
//! digest is computed at run time from the executable file, so it cannot name
//! any file but the one that ran. No build time, host name or build path is
//! stored in the binary, so two release builds of one commit give one digest.
//!
//! The evidence `toolchain` field of a schema-2 artifact is `<version>+<id>`, the
//! version and the id of line 1 (`evidence_toolchain`). The config and the digest
//! stay out of the artifact: it is a function of source, flags and compiler commit.

use crate::deps::mini_sha256;

/// Render the three lines (no trailing newline). `digest` is the full third
/// line after `digest: `, so a read failure can say why without a hash.
fn render(
    version: &str,
    commit: &str,
    dirty: bool,
    profile: &str,
    features: &str,
    target: &str,
    digest: &str,
) -> String {
    let dirty = if dirty { "-dirty" } else { "" };
    format!(
        "mind {version} ({commit}{dirty})\n\
         config: profile={profile} features={features} target={target}\n\
         digest: {digest}"
    )
}

/// `sha256:<hex>` of the file this process is running, or
/// `unavailable (<reason>)` on one line when it cannot be read.
fn running_digest() -> String {
    let read = std::env::current_exe().and_then(std::fs::read);
    match read {
        Ok(bytes) => {
            let hex: String = mini_sha256(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            format!("sha256:{hex}")
        }
        Err(e) => format!("unavailable ({})", e.to_string().replace(['\r', '\n'], " ")),
    }
}

/// 40 lowercase hex, with `-dirty` after them or not, or the word `unknown`.
fn is_id(id: &[u8]) -> bool {
    let hex = |h: &[u8]| h.len() == 40 && h.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    id == b"unknown" || hex(id) || id.strip_suffix(b"-dirty").is_some_and(hex)
}

/// The grammar of an evidence `toolchain` of schema 2, one predicate for the writer and the
/// reader: 1 to 32 bytes of `[0-9A-Za-z.-]` that start with a digit, one `+`, then `is_id`.
pub fn is_evidence_toolchain(s: &str) -> bool {
    let (version, id) = s.split_once('+').unwrap_or_default();
    let v = version.as_bytes();
    (1..=32).contains(&v.len())
        && v[0].is_ascii_digit()
        && v.iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        && is_id(id.as_bytes())
}

/// The `evidence_chain.schema` that `toolchain` selects: 2 for `<version>+<id>`, else 1.
pub fn evidence_schema(toolchain: &str) -> i64 {
    1 + i64::from(is_evidence_toolchain(toolchain))
}

/// `<version>+<id>`: the version and the id that line 1 of `--version` prints.
fn render_toolchain(version: &str, commit: &str, dirty: bool) -> String {
    format!("{version}+{commit}{}", if dirty { "-dirty" } else { "" })
}

/// The evidence `toolchain` of the running binary (`--emit-evidence`).
pub fn evidence_toolchain() -> String {
    let commit = option_env!("MIND_VID_COMMIT").unwrap_or("unknown");
    let dirty = option_env!("MIND_VID_DIRTY") == Some("1");
    render_toolchain(env!("CARGO_PKG_VERSION"), commit, dirty)
}

/// The three-line identity of the running binary. The `MIND_VID_*` values are
/// set by `build.rs` for every build; the `unknown` fallbacks only name a build
/// that did not run it, and never invent a commit.
pub fn version_text() -> String {
    render(
        env!("CARGO_PKG_VERSION"),
        option_env!("MIND_VID_COMMIT").unwrap_or("unknown"),
        option_env!("MIND_VID_DIRTY") == Some("1"),
        option_env!("MIND_VID_PROFILE").unwrap_or("unknown"),
        option_env!("MIND_VID_FEATURES").unwrap_or("unknown"),
        option_env!("MIND_VID_TARGET").unwrap_or("unknown"),
        &running_digest(),
    )
}

/// The `-V, --version` line of `mind --help`. Help text only: `parse_or_print` is
/// the one print site, so a parsed flag never prints the identity.
#[derive(clap::Args)]
pub struct HelpFlag {
    #[arg(short = 'V', long = "version", action = clap::ArgAction::SetTrue, help = "Print version")]
    pub version: bool,
}

/// `mind`: when the FIRST argument is `--version` or `-V` (the place the clap
/// flag had), print the identity and exit 0 whatever follows it (a back-end
/// selector, a subcommand); else run `parse`. The digest is computed only here.
pub fn parse_or_print<T>(parse: impl FnOnce() -> T) -> T {
    if matches!(std::env::args_os().nth(1), Some(a) if a == "--version" || a == "-V") {
        println!("{}", version_text());
        std::process::exit(0);
    }
    parse()
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    #[test]
    fn render_is_exactly_three_lines_in_the_ruled_form() {
        let text = render(
            "0.10.5",
            COMMIT,
            false,
            "release",
            "a,b",
            "x86_64-unknown-linux-gnu",
            "sha256:00",
        );
        assert_eq!(
            text,
            format!(
                "mind 0.10.5 ({COMMIT})\n\
                 config: profile=release features=a,b target=x86_64-unknown-linux-gnu\n\
                 digest: sha256:00"
            )
        );
        assert_eq!(text.lines().count(), 3);
    }

    #[test]
    fn a_dirty_tree_adds_the_dirty_suffix_inside_the_parentheses() {
        let text = render("0.10.5", COMMIT, true, "debug", "", "t", "sha256:00");
        assert_eq!(
            text.lines().next(),
            Some(&*format!("mind 0.10.5 ({COMMIT}-dirty)"))
        );
    }

    #[test]
    fn the_toolchain_is_the_version_and_the_id_of_line_one() {
        let clean = render_toolchain("0.10.6", COMMIT, false);
        assert_eq!(clean, format!("0.10.6+{COMMIT}"));
        let dirty = render_toolchain("0.10.6", COMMIT, true);
        assert_eq!(dirty, format!("0.10.6+{COMMIT}-dirty"));
        let unknown = render_toolchain("0.10.6", "unknown", false);
        assert_eq!(unknown, "0.10.6+unknown");
        for t in [&clean, &dirty, &unknown] {
            assert!(is_evidence_toolchain(t), "{t}");
            assert_eq!(evidence_schema(t), 2, "{t}");
        }
        // Line 1 of `render` carries the same two parts.
        let line = render("0.10.6", COMMIT, true, "release", "", "t", "sha256:00");
        assert_eq!(
            line.lines().next(),
            Some(format!("mind 0.10.6 ({COMMIT}-dirty)").as_str())
        );
        assert!(is_evidence_toolchain(&evidence_toolchain()));
    }

    #[test]
    fn the_grammar_refuses_each_near_miss_and_the_schema_follows() {
        let long = "1".repeat(33);
        let refused = [
            "0.10.5".to_string(),
            String::new(),
            format!("+{COMMIT}"),
            format!("0.10.6+{}", &COMMIT[..39]),
            format!("0.10.6+{COMMIT}0"),
            format!("0.10.6+{}", COMMIT.to_uppercase()),
            format!("0.10.6+{COMMIT}-DIRTY"),
            format!("0.10.6+{COMMIT}-dirty-dirty"),
            "0.10.6+unknown-dirty".to_string(),
            "0.10.6+UNKNOWN".to_string(),
            "0.10.6+unknown\n".to_string(),
            "0.10.6+".to_string(),
            format!("0.10.6+a+{COMMIT}"),
            format!("{long}+{COMMIT}"),
            format!("v0.10.6+{COMMIT}"),
            format!("0.10_6+{COMMIT}"),
        ];
        for t in &refused {
            assert!(!is_evidence_toolchain(t), "{t:?}");
            assert_eq!(evidence_schema(t), 1, "{t:?}");
        }
        assert!(is_evidence_toolchain(&format!("{}+{COMMIT}", &long[..32])));
    }

    #[test]
    fn the_running_digest_is_the_sha256_of_this_test_executable() {
        let exe = std::fs::read(std::env::current_exe().expect("exe path")).expect("read exe");
        let want: String = mini_sha256(&exe)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(running_digest(), format!("sha256:{want}"));
    }
}
