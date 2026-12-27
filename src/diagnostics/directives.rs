// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warnings for the text of a source: a `// mind: …` line that has no effect, a constant
//! count that a shift of literals does not take as it is written, mixed operators with no parentheses, an argument of a method that no
//! code reads, and a constant whose value may print or store. They change no image and no exit status.

use crate::parser::directives::{Directive, directives};

use super::{ColorChoice, Diagnostic, DiagnosticEmitter, DiagnosticFormat, Severity, Span};

/// The warnings for `source`.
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
    #[cfg_attr(not(feature = "std-surface"), allow(unused_mut))]
    let mut found: Vec<Diagnostic> = lines.into_iter().filter_map(warning).collect();
    #[cfg(feature = "std-surface")]
    found.extend(typed_notes(source, file));
    found.extend(constants_that_act(source, file));
    super::reset_line_index_cache();
    found.extend(crate::parser::mixed_warnings(source, file));
    found
}

/// One warning for each constant whose value may print, or store into memory it did not make.
fn constants_that_act(source: &str, file: Option<&str>) -> Vec<Diagnostic> {
    let found = crate::parser::lost::const_runs::warnings(source);
    if !found.is_empty() {
        super::reset_line_index_cache();
    }
    let warning = |(at, message): (crate::ast::Span, String)| Diagnostic {
        severity: Severity::Warning,
        ..Diagnostic::error("type-check", "const_runs_at_each_read", message)
            .with_span(Span::from_offsets(source, at.start(), at.end(), file))
    };
    found.into_iter().map(warning).collect()
}

/// One warning for each constant count at or above the width that the place gives (the text
/// takes the count modulo that width), and one for each surplus argument that no code reads.
#[cfg(feature = "std-surface")]
fn typed_notes(source: &str, file: Option<&str>) -> Vec<Diagnostic> {
    let notes = crate::eval::int_types::source_notes(source, file);
    let found = notes.wide;
    if !found.is_empty() || !notes.unread.is_empty() {
        super::reset_line_index_cache();
    }
    let warning = |wide: crate::eval::int_types::WideCount| {
        let (count, bits, place) = (wide.count, wide.bits, wide.place);
        let used = count % i64::from(bits);
        // A place of 64 bits, and a count of 64 or more, have no such form.
        let way = if bits < 64 && count < 64 {
            format!(
                "; to shift at 64 bits cast the whole value, as in `((1 << {bits}) - 1) as {place}`"
            )
        } else {
            String::new()
        };
        Diagnostic {
            severity: Severity::Warning,
            ..Diagnostic::error(
                "type-check",
                "wide_shift_count",
                format!(
                    "the count {count} is not below {bits}, the width of the place of type \
                     `{place}`: the shift takes it modulo {bits}, as {used}{way}"
                ),
            )
            .with_span(Span::from_offsets(source, wide.at.0, wide.at.1, file))
        }
    };
    let unread = notes.unread.into_iter().map(|note| Diagnostic {
        severity: Severity::Warning,
        ..Diagnostic::error("type-check", "unread_argument", note.message)
            .with_span(Span::from_offsets(source, note.at.0, note.at.1, file))
    });
    found.into_iter().map(warning).chain(unread).collect()
}

impl DiagnosticEmitter {
    /// Read the source at `path` and print the warnings for its text.
    pub fn read_source(&self, path: &str) -> std::io::Result<String> {
        let source = std::fs::read_to_string(path)?;
        self.emit_all(&inactive_directives(&source, Some(path)), Some(&source));
        Ok(source)
    }
}
