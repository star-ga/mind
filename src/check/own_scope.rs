// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The second check of a file that the shared table of several files does not judge rightly.

use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::lint::rule::RuleRegistry;
use crate::project::MindcraftConfig;
use crate::project::single_file_scope::ProjectTableGuard;
use crate::project::single_file_scope::dependents::{Dependents, imports_nothing};

use super::{CheckDiagnostic, CheckOptions, CheckPhase, check_file};

/// `found` has the findings of each of `files` with the `shared` table. A file with a type error
/// gets the findings that a check of it alone has, when that takes an error away or says it better.
/// Alone, a file without an `import` does not see the functions of the files beside it: an error at a
/// new place is the fault of that scope, and the file keeps its answer.
pub(super) fn check_again(
    shared: ProjectTableGuard,
    files: &[(PathBuf, String)],
    found: Vec<Vec<CheckDiagnostic>>,
    config: &MindcraftConfig,
    registry: &RuleRegistry,
    opts: &CheckOptions,
) -> Vec<Vec<CheckDiagnostic>> {
    // An own scope is built and used with nothing of the shared one installed.
    drop(shared);
    if files.len() < 2 {
        return found; // The table of one file is its own scope.
    }
    let mut dependents = Dependents::default();
    let is_refusal =
        |d: &CheckDiagnostic| d.phase == CheckPhase::TypeCheck && d.severity.is_error();
    let no_fmt = CheckOptions {
        run_fmt: false,
        ..opts.clone()
    };
    let again = files.iter().zip(found).map(|((path, source), found)| {
        if !found.iter().any(is_refusal) {
            return found;
        }
        let Some(_own) = dependents.own_scope(path, source) else {
            return found;
        };
        let own = check_file(path, source, config, registry, &no_fmt);
        let refused = |all: &[CheckDiagnostic]| -> BTreeSet<_> {
            let refusals = all.iter().filter(|d| is_refusal(d));
            refusals.map(|d| (d.line, d.col)).collect()
        };
        if imports_nothing(path, source) && !refused(&own).is_subset(&refused(&found)) {
            return found;
        }
        let fmt = found.into_iter().filter(|d| d.phase == CheckPhase::Fmt);
        fmt.chain(own).collect()
    });
    again.collect()
}
