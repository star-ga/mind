// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Runs the committed seed behind a private shim carrying the lane marker, as
//! `native_lane_bridge_controls.rs` does, so the candidate profile is selected.
//! An extern row's shim also carries `nbextc01`, so the extern block reaches
//! the closed-table admission; the row's control removes the block, so the
//! committed seed (which cannot lower an extern) never sees one. The
//! `lane.extern.compiler_unmarked` row keeps the lane marker alone. The row of the
//! payload of an `Option` has `nbsums01` in the same way, and the row of the ambiguous
//! call, whose control builds an `array`, has `nblist01`.

#![cfg(unix)]

use super::repo;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

const MARK: &[u8] = b"\x48\xb8nblane02";
const EXTERN_MARK: &[u8] = b"\x48\xb8nbextc01";
const LISTS_MARK: &[u8] = b"\x48\xb8nblist01";
const SUMS_MARK: &[u8] = b"\x48\xb8nbsums01";

/// The mark that the compiler of the row `key` has beside the lane marker.
pub fn mark_of(key: &str) -> Option<&'static [u8]> {
    match key {
        "lane.call.ambiguous" => Some(LISTS_MARK),
        "lane.extern.compiler_unmarked" => None,
        "lane.source.sum_payload" => Some(SUMS_MARK),
        _ => key.starts_with("lane.extern.").then_some(EXTERN_MARK),
    }
}

pub struct Built {
    pub code: Option<i32>,
    pub stderr: String,
    pub artifact: Option<Vec<u8>>,
}

pub fn build(source: &str, mark: Option<&[u8]>) -> Built {
    let dir = tempfile::tempdir().unwrap();
    let compiler = dir.path().join("marked-compiler.sh");
    let mut shim = b"#!/bin/sh\nexec \"$MIND_NATIVE_TEST_SEED\"\n# ".to_vec();
    shim.extend_from_slice(MARK);
    shim.extend_from_slice(mark.unwrap_or_default());
    shim.push(b'\n');
    std::fs::write(&compiler, shim).unwrap();
    std::fs::set_permissions(&compiler, std::fs::Permissions::from_mode(0o700)).unwrap();
    let source_path = dir.path().join("main.mind");
    let artifact = dir.path().join("program");
    std::fs::write(&source_path, source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .arg("build")
        .arg(&source_path)
        .args(["--backend", "native", "--emit", "binary", "--out"])
        .arg(&artifact)
        .env("MINDC_NATIVE_ELF", &compiler)
        .env("MINDC_STD_DIR", repo().join("std"))
        .env(
            "MIND_NATIVE_TEST_SEED",
            repo().join("examples/mindc_mind/testdata/selfhost_loop/stage1.elf"),
        )
        .env_remove("MINDC_SO")
        .current_dir(dir.path())
        .output()
        .unwrap();
    Built {
        code: out.status.code(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        artifact: std::fs::read(&artifact).ok(),
    }
}

/// What is wrong with the refusal of the lane for the program of `key`, if anything is.
pub fn lane_fault(key: &str, refused: &Built) -> Option<String> {
    let exact = format!("outside candidate native-lane-v1 ({key})");
    let texts = [exact.as_str(), "No artifact written."];
    let named = texts.iter().all(|text| refused.stderr.contains(text));
    let right = named && refused.artifact.is_none() && refused.code == Some(3);
    (!right).then(|| {
        let (artifact, text) = (refused.artifact.is_some(), refused.stderr.trim());
        format!(
            "row `{key}`: want exit 3 with {texts:?}, got exit {:?}, an artifact: {artifact}: {text}",
            refused.code
        )
    })
}
