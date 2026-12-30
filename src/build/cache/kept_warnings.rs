// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warnings of the build that wrote an object. A build that finds the object says them again.
//
// Rust today; the MIND replacement is the build driver of the self-hosted compiler.

use std::io::IsTerminal;
use std::path::Path;

use colored::Colorize;
use serde::{Deserialize, Serialize};

use crate::diagnostics::build_warnings;

/// The words that a build printed for its warnings, and what they depend on beside the inputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeptWarnings {
    /// The folder of the project and the one where `mindc` ran: a path stands in the words.
    places: [String; 2],
    coloured: bool,
    words: Vec<String>,
}

impl KeptWarnings {
    /// `words` of a build of `project`; `None` for a build without a warning.
    pub(crate) fn of(words: Vec<String>, project: &Path) -> Option<Self> {
        (!words.is_empty()).then(|| Self {
            places: places(project),
            coloured: coloured(),
            words,
        })
    }

    /// Would a build of `project` print these words now?
    pub(crate) fn fits(&self, project: &Path) -> bool {
        self.coloured == coloured() && self.places == places(project)
    }

    /// Give the warnings again.
    pub(crate) fn say(&self) {
        for words in &self.words {
            build_warnings::note();
            build_warnings::print(words.clone());
        }
    }
}

fn places(project: &Path) -> [String; 2] {
    let here = std::env::current_dir().unwrap_or_default();
    // The debug form keeps two paths apart that are no UTF-8.
    [format!("{project:?}"), format!("{here:?}")]
}

/// Does a warning on stderr have colours: a terminal, and no variable that forbids them?
fn coloured() -> bool {
    std::io::stderr().is_terminal() && "w".yellow().to_string() != "w"
}
