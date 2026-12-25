// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Every mic@1, mic@3 and MAP file that release 0.10.4, 0.10.5 or 0.10.6 writes is still read.
//!
//! `tests/fixtures/release_artifacts/<release>/` holds the output of `--emit-mic` (`.mic`),
//! `--emit-mic3` (`.mic3`) and `--emit-evidence` (`.map.mic3`, with two attributes given in
//! descending order and a parent) of 0.10.4 and 0.10.6. `tests/fixtures/mic3_literal_corpus_0105`
//! holds mic@3 files of 0.10.5.

use std::path::{Path, PathBuf};
#[cfg(feature = "std-surface")]
use std::process::Command;

#[cfg(feature = "std-surface")]
use libmind::ir::compact::{
    mic3_app_metadata, mic3_evidence_report, parse_mic3, parse_mic3_prefix,
};
use libmind::ir::compact::{parse_mic, validate_app_entries};

/// The files of `dir` whose name ends in `suffix`, sorted.
fn files(dir: &str, suffix: &str) -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(dir);
    let mut found: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with(suffix))
        .collect();
    found.sort();
    found
}

const RELEASES: [&str; 2] = ["release_artifacts/0104", "release_artifacts/0106"];

#[test]
fn each_mic1_file_of_a_release_is_read() {
    for dir in RELEASES {
        let found = files(dir, ".mic");
        assert_eq!(found.len(), 4, "{dir}");
        for path in found {
            let text = std::fs::read_to_string(&path).unwrap();
            parse_mic(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
    }
}

// The mic@3 files hold records that only a build with `std-surface` reads.
#[cfg(feature = "std-surface")]
#[test]
fn each_mic3_file_of_a_release_is_read() {
    let mut read = 0;
    for dir in [RELEASES[0], RELEASES[1], "mic3_literal_corpus_0105"] {
        for path in files(dir, ".mic3") {
            if path.to_string_lossy().ends_with(".map.mic3") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            parse_mic3(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            read += 1;
        }
    }
    assert!(read >= 28, "only {read} files");
}

#[cfg(feature = "std-surface")]
#[test]
fn each_map_file_of_a_release_is_read_and_verified() {
    for dir in RELEASES {
        let found = files(dir, ".map.mic3");
        assert_eq!(found.len(), 5, "{dir}");
        for path in found {
            let place = path.display();
            let bytes = std::fs::read(&path).unwrap();
            parse_mic3_prefix(&bytes).unwrap_or_else(|e| panic!("{place}: {e}"));
            let report = mic3_evidence_report(&bytes).unwrap_or_else(|e| panic!("{place}: {e:?}"));
            assert!(report.trace_hash_valid, "{place}");
            assert!(!mic3_app_metadata(&bytes).unwrap().is_empty(), "{place}");
            let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
                .arg("verify")
                .arg(&path)
                .output()
                .unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.code(), Some(0), "{place}: {err}");
        }
    }
}

/// The releases bound neither the length of an attribute key nor the number of attributes, so the
/// command line was the bound: 128 KiB for one argument.
#[test]
fn an_attribute_that_a_command_line_can_hold_is_written() {
    let pair = |key: String| (key, "1".to_string());
    assert_eq!(
        validate_app_entries(&[pair(format!("o.{}", "k".repeat(130_000)))]),
        Ok(())
    );
    let many: Vec<_> = (0..100_000).map(|i| pair(format!("o.k{i}"))).collect();
    assert_eq!(validate_app_entries(&many), Ok(()));
}

#[cfg(feature = "std-surface")]
mod older_address {
    use super::*;
    use libmind::ir::compact::{Determinism, emit_mic3_with_evidence_and_receipts};
    use libmind::ir::origin::{bare_origins, origins_text};
    use libmind::ir::{IRModule, Instr};

    /// The releases before the rule on memory addresses wrote `deterministic` for this program.
    const SHOWS_ADDRESS: &str = "cnn_classifier.map.mic3";
    const WHY: &str =
        "the body can show a memory address (reason: address), in function `train_step`";

    /// Exit status, standard output and standard error of `mindc verify path flags`.
    fn verify(path: &Path, flags: &[&str]) -> (Option<i32>, String, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
            .arg("verify")
            .arg(path)
            .args(flags)
            .output()
            .unwrap();
        let text = |b: Vec<u8>| String::from_utf8_lossy(&b).into_owned();
        (out.status.code(), text(out.stdout), text(out.stderr))
    }

    /// A released file whose body can show an address: its module and its bytes.
    fn older_file(dir: &str) -> (PathBuf, Vec<u8>) {
        let path = files(dir, SHOWS_ADDRESS).remove(0);
        let bytes = std::fs::read(&path).unwrap();
        (path, bytes)
    }

    /// An artifact that states `deterministic` for `module`, with the key `origins` unless it is
    /// empty. No mindc with the rule on addresses writes this label for such a body.
    fn stated_deterministic(name: &str, module: &IRModule, origins: &str) -> PathBuf {
        let toolchain = libmind::version_id::evidence_toolchain();
        let bytes = emit_mic3_with_evidence_and_receipts(
            module,
            "cpu",
            None,
            Determinism::Deterministic,
            &toolchain,
            None,
            &[],
            &[],
            origins,
        )
        .unwrap();
        written(name, &bytes)
    }

    fn written(name: &str, bytes: &[u8]) -> PathBuf {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("release-read-{name}.mic3"));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn an_older_file_that_can_show_an_address_is_verified_as_not_proven() {
        for dir in RELEASES {
            let (path, _) = older_file(dir);
            let (code, out, err) = verify(&path, &[]);
            assert_eq!(code, Some(0), "{dir}: {err}");
            let line = format!("determinism:      not proven, {WHY}; the producer states: ");
            assert!(out.contains(&line), "{dir}: {out}");
            let notice = format!("note: the label `deterministic` is not proven: {WHY}");
            assert!(err.contains(&notice), "{dir}: {err}");

            let (code, out, err) = verify(&path, &["--json"]);
            assert_eq!(code, Some(0), "{dir}: {err}");
            let word = "\"determinism\":\"not_proven\",\"determinism_stated\":\"deterministic\",\"determinism_reason\":\"address\",";
            assert!(out.contains(word), "{dir}: {out}");

            let refusal = format!("error[verify]: the label `deterministic` is not proven: {WHY}");
            for flags in [
                &["--require-deterministic"][..],
                &["--require-deterministic", "--json"],
            ] {
                let (code, _, err) = verify(&path, flags);
                assert_eq!(code, Some(1), "{dir}: {err}");
                assert!(err.contains(&refusal), "{dir}: {err}");
            }
        }
    }

    #[test]
    fn a_file_with_the_origins_key_is_refused_for_the_same_body() {
        let (_, old) = older_file(RELEASES[1]);
        let module = parse_mic3_prefix(&old).unwrap().module;
        let origins = origins_text(&bare_origins(&module));
        assert!(!origins.is_empty(), "the key would not be written");
        let path = stated_deterministic("with-key", &module, &origins);
        for flags in [&[][..], &["--json"]] {
            let (code, _, err) = verify(&path, flags);
            assert_eq!(code, Some(1), "{err}");
            let refusal = format!("error[verify]: the label `deterministic` is not proven: {WHY}");
            assert!(err.contains(&refusal), "{err}");
        }
    }

    #[test]
    fn a_stripped_key_does_not_make_a_changed_body_pass() {
        let (_, old) = older_file(RELEASES[1]);
        let parts = parse_mic3_prefix(&old).unwrap();
        // The key stripped and the body unchanged: the file of an older release.
        let stripped = stated_deterministic("stripped", &parts.module, "");
        let (code, out, err) = verify(&stripped, &[]);
        assert_eq!(code, Some(0), "{err}");
        assert!(out.contains("determinism:      not proven, "), "{out}");

        let mut changed = std::fs::read(&stripped).unwrap();
        let body = parse_mic3_prefix(&changed).unwrap().consumed;
        let at = changed[..body]
            .windows(10)
            .position(|w| w == b"train_step")
            .unwrap();
        assert_eq!(changed[..body], old[..body], "the released body");
        changed[at + 9] = b'q';
        for bytes in [changed, {
            let mut released = old.clone();
            released[at + 9] = b'q';
            released
        }] {
            let (code, _, err) = verify(&written("changed", &bytes), &[]);
            assert_eq!(code, Some(1), "{err}");
            assert!(err.contains("trace_hash MISMATCH"), "{err}");
        }
    }

    /// Only the address is read as an older release read it: a call that 0.10.6 already refused
    /// under the word `deterministic` stays refused.
    #[test]
    fn an_older_file_that_also_reads_the_clock_stays_refused() {
        let (_, old) = older_file(RELEASES[1]);
        let mut module = parse_mic3_prefix(&old).unwrap().module;
        let dst = module.fresh();
        module.instrs.push(Instr::Call {
            dst,
            name: "__mind_now_ns".into(),
            args: Vec::new(),
            resolved_callee: None,
        });
        let path = stated_deterministic("clock", &module, "");
        let (code, _, err) = verify(&path, &[]);
        assert_eq!(code, Some(1), "{err}");
        assert!(err.contains("determinism label TAMPERED"), "{err}");
    }
}
