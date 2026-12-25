// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `;` that ends a signature in a `trait`.

use super::{P, ParseError};

/// What the signatures read so far of one `trait` have shown.
#[derive(Default)]
pub(super) struct SignatureEnds {
    ended: bool,
    missing: Option<ParseError>,
}

impl P<'_> {
    /// Read the `;` after the signature of `name`, which ends before the cursor. A `trait` with
    /// no `;` at all is still read; where one signature has it, one without it is `E1103`.
    pub(super) fn end_trait_signature(
        &mut self,
        name: &str,
        ends: &mut SignatureEnds,
    ) -> Result<(), ParseError> {
        let offset = self.src[..self.pos].trim_ascii_end().len();
        self.skip_ws_and_newlines();
        // Level 1 is an item of the file. A `trait` in a body is none, and its `;` stays refused.
        if self.depth == 1 && self.eat(b';') {
            ends.ended = true;
        } else if self.at(b'}') || self.at_keyword(b"fn") {
            let found = self.render_cur_token();
            ends.missing.get_or_insert_with(|| ParseError {
                offset,
                message: format!("insert `;` after the signature of `{name}`; found `{found}`"),
                cause_code: Some("E1103"),
            });
        }
        match ends.missing.take_if(|_| ends.ended) {
            Some(missing) => Err(missing),
            None => Ok(()),
        }
    }
}
