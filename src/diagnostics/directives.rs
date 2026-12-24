// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warning for a `// mind: …` line that has no effect. It changes no image and no exit status.

use crate::parser::directives::{Directive, directives};

use super::{ColorChoice, Diagnostic, DiagnosticEmitter, DiagnosticFormat, Severity, Span};

/// One warning for each `// mind: …` line of `source` that is not active.
pub(crate) fn inactive_directives(source: &str, file: Option<&str>) -> Vec<Diagnostic> {
    warnings(source, file, None)
}

/// Print the warnings for a source of a build. `imported` says that a native image takes the
/// file as an imported module.
pub(crate) fn warn_inactive_directives(source: &str, file: &std::path::Path, imported: bool) {
    let emitter = DiagnosticEmitter::new(DiagnosticFormat::Human, ColorChoice::Auto);
    let import = imported.then_some("a native build reads such lines in its entry file only");
    emitter.emit_all(&warnings(source, file.to_str(), import), Some(source));
}

fn warnings(source: &str, file: Option<&str>, import: Option<&str>) -> Vec<Diagnostic> {
    let lines = directives(source);
    if !lines.is_empty() {
        super::reset_line_index_cache(); // another source may have stood at this address
    }
    let warning = |line: Directive<'_>| {
        let text = line.text.trim_end();
        let end = line.at + text.len();
        Some(Diagnostic {
            severity: Severity::Warning,
            ..Diagnostic::error(
                "source",
                "inactive_directive",
                format!(
                    "the line `{text}` has no effect: {}",
                    line.inactive.or(import)?
                ),
            )
            .with_span(Span::from_offsets(source, line.at, end, file))
        })
    };
    lines.into_iter().filter_map(warning).collect()
}

impl DiagnosticEmitter {
    /// Read the source at `path` and print the warnings for its text.
    pub fn read_source(&self, path: &str) -> std::io::Result<String> {
        let source = std::fs::read_to_string(path)?;
        self.emit_all(&inactive_directives(&source, Some(path)), Some(&source));
        Ok(source)
    }
}
