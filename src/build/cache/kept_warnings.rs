// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warnings of the build that wrote an object. A build that finds the object says them again.
//
// Rust today; the MIND replacement is the build driver of the self-hosted compiler.

use std::io::IsTerminal;

use colored::Colorize;
use serde::{Deserialize, Serialize};

use crate::diagnostics::build_warnings;

/// The words that a build printed for its warnings, and what they depend on beside the inputs. A path
/// in them is a full one, and the key of the object holds the folder of the project.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeptWarnings {
    coloured: bool,
    words: Vec<String>,
}

impl KeptWarnings {
    /// `words` of a build; `None` for a build without a warning.
    pub(crate) fn of(words: Vec<String>) -> Option<Self> {
        (!words.is_empty()).then(|| Self {
            coloured: coloured(),
            words,
        })
    }

    /// Would a build print these words now?
    pub(crate) fn fits(&self) -> bool {
        self.coloured == coloured()
    }

    /// Give the warnings again.
    pub(crate) fn say(&self) {
        for words in &self.words {
            build_warnings::note();
            build_warnings::print(words.clone());
        }
    }
}

/// Does a warning on stderr have colours: a terminal, and no variable that forbids them?
fn coloured() -> bool {
    std::io::stderr().is_terminal() && "w".yellow().to_string() != "w"
}
