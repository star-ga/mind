// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the seam tests share: a build, a pin row, a script in the place of an image.

use libmind::build::native_bridge::tool::{Answer, Tool};
use sha2::Digest as _;
use std::path::Path;
use std::process::Command;
use std::sync::{Mutex, MutexGuard};

pub const MINDC: &str = env!("CARGO_BIN_EXE_mindc");
pub const ROOT: &str = env!("CARGO_MANIFEST_DIR");

/// One test at a time: a `fork` in another thread while an image is open for writing makes
/// its `execve` fail with ETXTBSY.
pub fn alone() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn row(file: &str, image: &[u8]) -> String {
    let sha: String = sha2::Sha256::digest(image)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("{file}\t{}\t{sha}\n", image.len())
}

/// Build `source` natively in a new folder, as docs/mind-tools.md says.
pub fn build(source: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("tool.mind"), source).expect("write the source");
    let args = "build tool.mind --backend native --out tool.elf";
    let out = Command::new(MINDC)
        .args(args.split(' '))
        .current_dir(dir.path())
        .output()
        .expect("start mindc");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::read(dir.path().join("tool.elf")).expect("the image")
}

pub fn tool_source(name: &str) -> String {
    std::fs::read_to_string(Path::new(ROOT).join("tools/mind").join(name)).expect("a tool source")
}

/// Run a shell script as the image of a tool, pinned by its own row.
pub fn script(text: &str, seconds: u32, answer_bytes: u64) -> Result<Answer, String> {
    let image = format!("#!/bin/sh\n{text}\n");
    let manifest = row("script", image.as_bytes());
    let tool = Tool {
        file: "script",
        image: image.as_bytes(),
        manifest: &manifest,
        seconds,
        answer_bytes,
    };
    tool.run(&[b"arg"], &[(b"p", &[b'x'; 1 << 20])])
}

/// The records of `body`. A cut body panics.
pub fn records(mut body: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    while let Some((len, rest)) = body.split_first_chunk::<8>() {
        let (record, tail) = rest.split_at(u64::from_le_bytes(*len) as usize);
        out.push(record);
        body = tail;
    }
    out
}
