// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The one bounded read of an artifact that `verify`, `inspect` and
//! `--evidence-parent` take, and the canonical-form verdict of `verify`.

use std::io::Read;

use libmind::ir::compact::{MAX_MIC3_INPUT, Mic3NonCanonical};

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

/// The canonical-form fault that ends `verify`. Only a body that does not decode
/// (`decodes` is false) goes on, to the step that names its fault.
pub(super) fn not_canonical(
    check: Result<(), Mic3NonCanonical>,
    decodes: impl FnOnce() -> bool,
) -> Option<Mic3NonCanonical> {
    check
        .err()
        .filter(|fault| *fault != Mic3NonCanonical::Unparseable || decodes())
}

#[cfg(test)]
mod tests {
    use super::{Mic3NonCanonical, not_canonical};

    #[test]
    fn a_body_that_decodes_must_have_a_canonical_form() {
        let unparseable = || Err(Mic3NonCanonical::Unparseable);
        assert_eq!(not_canonical(Ok(()), || true), None);
        assert_eq!(not_canonical(unparseable(), || false), None);
        assert_eq!(
            not_canonical(unparseable(), || true),
            Some(Mic3NonCanonical::Unparseable)
        );
        assert_eq!(
            not_canonical(Err(Mic3NonCanonical::Oversize), || false),
            Some(Mic3NonCanonical::Oversize)
        );
    }
}
