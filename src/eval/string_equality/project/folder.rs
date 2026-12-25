// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The files of `mindc check <folder>`.

use super::ProjectModules;

impl ProjectModules {
    /// Each file of a folder can be a program of its own, so a text that one keeps in memory is no
    /// doubt about a number that another one reads there. A build knows its program and has the doubt.
    pub(crate) fn are_programs_of_their_own(&self) {
        // Nothing has asked before: the guard of the check is not installed yet.
        let _ = self.summary.set(None);
    }
}
