// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Rule `lint::unused_import` — detect `use`/`import` declarations where no
//! symbol from the imported module is referenced in the module body.
//!
//! ## Detection strategy (conservative)
//!
//! The MIND AST does not carry resolved import bindings at the lint layer.
//! This rule uses a text-scan heuristic:
//!
//! 1. Collect all `Node::Import` items (which represent both `import` and
//!    `use` statements, since `parse_use` also produces `Node::Import`).
//! 2. For each import, derive the "local name" from the **last segment** of
//!    the dotted path (e.g. `use std.vec` → `"vec"`).
//! 3. Scan the raw `source` text for any occurrence of the local name as a
//!    word boundary match (i.e. surrounded by non-alphanumeric / non-`_`
//!    characters, or at start/end of file).
//! 4. The import span itself contains the local name, so subtract one
//!    occurrence to avoid counting the declaration itself.
//! 5. If the count after subtracting the declaration's occurrence is zero,
//!    the import is unused.
//!
//! This is intentionally conservative: any ambiguous or partial match is
//! treated as "used" to avoid false positives.
//!
//! A `pub import` re-exports the module to this module's importers, so it is
//! never reported: a facade module imports what its callers use, not what it uses.

use crate::ast::Node;
use crate::lint::rule::{LintCtx, LintRule};
use crate::lint::{Diagnostic, SourceSpan};
use crate::parser::{Region, scan_regions};
use crate::project::RuleSeverity;

/// Lint rule: unused `use`/`import` declaration.
pub struct UnusedImport;

impl LintRule for UnusedImport {
    fn id(&self) -> &'static str {
        "lint::unused_import"
    }

    fn default_severity(&self) -> RuleSeverity {
        RuleSeverity::Warn
    }

    fn description(&self) -> &'static str {
        "unused import — the imported module is never referenced in this file"
    }

    fn check(&self, ctx: &LintCtx<'_>) -> Vec<Diagnostic> {
        let mut diagnostics = Vec::new();
        let mut code = ctx.source.as_bytes().to_vec();
        scan_regions(ctx.source.as_bytes(), |region| {
            if let Region::Comment(start, end) | Region::Range(start, end) = region {
                code[start..end].fill(b' ');
            }
        });

        let words = Words::of(&code);
        #[cfg(feature = "cross-module-imports")]
        let called = std::cell::OnceCell::new();

        for item in &ctx.module.items {
            let Node::Import {
                path,
                alias,
                public,
                span,
            } = item
            else {
                continue;
            };
            // `pub import` declares the import part of this module's interface (a facade
            // such as `std.x509`), so its own file need not reference it.
            if *public {
                continue;
            }
            // The name a USE SITE writes is the alias when the import was renamed
            // (`use app_config as config` → call sites say `config.…`). Checking the last
            // path segment instead would report every aliased import as unused, and — worse —
            // would miss a genuinely unused one whose path segment happens to appear elsewhere
            // in the file.
            let local_name = match alias.as_deref().or_else(|| path.last().map(|n| n.as_str())) {
                Some(n) => n,
                None => continue,
            };

            // Count word-boundary occurrences of `local_name` in the source,
            // excluding comment text (// ... to end of line).
            // The import declaration itself contributes exactly 1 occurrence
            // (the last path segment in `use std.vec`). If total non-comment
            // count is only 1, nothing outside the declaration references it.
            let non_comment_count = words.starting_with(local_name);

            if non_comment_count <= 1 {
                #[cfg(feature = "cross-module-imports")]
                if crate::type_checker::cm_imported_export_names(path)
                    .iter()
                    .any(|name| words.starting_with(name) > 0)
                    || gives_on(called.get_or_init(|| callees(ctx.module)), &path.join("."))
                {
                    continue;
                }
                diagnostics.push(Diagnostic {
                    rule_id: self.id().to_string(),
                    severity: self.default_severity(),
                    message: format!("unused import `{}`", path.join(".")),
                    file: ctx.file.to_path_buf(),
                    span: SourceSpan {
                        start: span.start(),
                        end: span.end(),
                    },
                    help: Some(
                        "remove the `use` declaration or use the imported symbol".to_string(),
                    ),
                    auto_fix: None,
                });
            }
        }

        diagnostics
    }
}

/// The names of the calls of a file, each one time: a file asks for each of them behind each of
/// its imports.
#[cfg(feature = "cross-module-imports")]
fn callees(module: &crate::ast::Module) -> std::collections::BTreeSet<&str> {
    let mut found = std::collections::BTreeSet::new();
    for item in &module.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            if let Node::Call { callee, .. } = node {
                found.insert(callee.as_str());
            }
        });
    }
    found
}

/// Is one of the `called` functions one that the module `path` gives on with `pub import`?
#[cfg(feature = "cross-module-imports")]
fn gives_on(called: &std::collections::BTreeSet<&str>, path: &str) -> bool {
    let given =
        |callee: &&str| !crate::project::module_table::members::given_by(path, callee).is_empty();
    called.iter().any(given)
}

/// The words of a source with its comments blanked, sorted: a file with many imports asks for
/// every exported name of each of them, so the text is read one time.
struct Words<'a>(Vec<&'a [u8]>);

impl<'a> Words<'a> {
    fn of(code: &'a [u8]) -> Self {
        let words = code.split(|b| !is_word_char(*b));
        let mut words: Vec<&[u8]> = words.filter(|word| !word.is_empty()).collect();
        words.sort_unstable();
        Self(words)
    }

    /// How many words start with `name`: `vec_new` is a use of `vec`, `xvec` is none.
    ///
    /// The import declaration itself contributes one occurrence (the last path
    /// segment in `use std.vec`), so callers compare the result against `<= 1`
    /// to detect truly unused imports.
    fn starting_with(&self, name: &str) -> usize {
        let name = name.as_bytes();
        if name.is_empty() {
            return 0;
        }
        let from = self.0.partition_point(|word| *word < name);
        self.0[from..].partition_point(|word| word.starts_with(name))
    }
}

#[inline]
fn is_word_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[cfg(test)]
mod tests {
    use super::Words;

    #[test]
    fn a_word_counts_for_each_name_that_it_starts_with() {
        let words = Words::of(b"import std.vec;\nlet v = vec_new(xvec, vec.len, _vec2, vecs);\n");
        let count = |name| words.starting_with(name);
        assert_eq!([count("vec"), count("vec_new"), count("v")], [4, 1, 5]);
        assert_eq!([count("xvec"), count("_vec"), count("std")], [1, 1, 1]);
        assert_eq!([count("vec_newer"), count("z"), count("")], [0, 0, 0]);
    }
}
