// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The one bounded read of an artifact that `verify`, `inspect` and
//! `--evidence-parent` take.

use std::io::Read;

use libmind::ir::compact::MAX_MIC3_INPUT;

/// The bytes of `path`, at most `MAX_MIC3_INPUT`. The read stops after the cap
/// plus one byte: a stat size is 0 for a FIFO or a device and can change after
/// the stat, so only a capped read bounds the memory a path can take.
pub(super) fn read_artifact(path: &str) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(MAX_MIC3_INPUT as u64 + 1).read_to_end(&mut buf))
        .map_err(|err| format!("cannot read artifact {path}: {err}"))?;
    if buf.len() > MAX_MIC3_INPUT {
        return Err(format!(
            "artifact {path} exceeds the mic@3 input cap of {MAX_MIC3_INPUT} bytes"
        ));
    }
    Ok(buf)
}
