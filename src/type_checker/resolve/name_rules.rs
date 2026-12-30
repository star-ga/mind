// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Names that were accepted and gave a wrong value or stopped a build: a `::` path that names
//! nothing, a type where a value stands, a store in a constant, a dimension with no declaration.
//!
//! Where an imported module can hold the name and cannot be seen, nothing is refused.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use super::file_names::{self, FileNames};
use super::{Resolver, UNDECLARED_ASSIGN_CODE, UNKNOWN_CALL_CODE, UNKNOWN_IDENT_CODE};
use super::{UNKNOWN_VARIANT_CODE, Unresolved, cse, qvalue, std_names};
use crate::ast::{Module, Node, Pattern, Span};
use crate::diagnostics::Diagnostic;
use crate::type_checker::qualified_imports::{Member, imported};

const NOTHING: &str = "names nothing";
const NOT_A_VALUE: &str = "not a value: write one of its values";
const CONSTANT: &str = "is a constant, and a constant does not change";

/// Heads of paths that the language brings.
const BUILT_IN_HEADS: [&str; 11] = [
    "Vec", "String", "Map", "HashMap", "Set", "array", "map", "set", "string", "bytes", "tensor",
];
const SCALARS: [&str; 13] = [
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "usize", "isize", "f32", "f64", "bool",
];

/// How a program writes the empty value of the collection or the text `head`.
fn empty_form(head: &str) -> Option<&'static str> {
    Some(match head {
        "Vec" | "array" => "`vec_new()`, or `[]` where the type `array<T>` is written",
        "String" | "string" => "`\"\"` or the text in quotes",
        "Map" | "HashMap" | "map" => "`map_new()`, or `{}` where the type `map<K, V>` is written",
        "Set" | "set" => "`{}` where the type `set<T>` is written",
        _ => return None,
    })
}

/// Does a module of the project that is not of std give a type with the name `head`?
#[cfg(feature = "cross-module-imports")]
fn given_by_project(head: &str) -> bool {
    of_enum(head)
        || crate::project::active_module_table::with(|table| {
            table.is_some_and(|table| {
                let all = table.all_exported_symbol_refs();
                all.iter()
                    .any(|(module, name)| *name == head && !module.starts_with("std."))
            })
        })
}

#[cfg(not(feature = "cross-module-imports"))]
fn given_by_project(_head: &str) -> bool {
    false
}

/// What a path is wrong by.
pub(super) enum Fault {
    /// The head names an enum, which has no such variant.
    Variant(String),
    Nothing,
}

/// Is there an `enum` with the name `head` beside the built-in ones?
#[cfg(feature = "cross-module-imports")]
fn of_enum(head: &str) -> bool {
    crate::ir::with_global_enums(|global| {
        global.qualified.variant_tags.keys().any(|key| {
            let owner = key.rsplit_once("::").map_or("", |(owner, _)| owner);
            owner.rsplit(['.', ':']).next() == Some(head)
        })
    })
}

#[cfg(not(feature = "cross-module-imports"))]
fn of_enum(_head: &str) -> bool {
    false
}

/// Does the file import a module of which nothing is known?
#[cfg(feature = "cross-module-imports")]
fn unseen(file: &FileNames) -> bool {
    file.outside && crate::project::active_module_table::with(|table| table.is_none())
}

#[cfg(not(feature = "cross-module-imports"))]
fn unseen(file: &FileNames) -> bool {
    file.outside
}

/// Does a module of the project give something with the name `head`, as far as it is known?
#[cfg(feature = "cross-module-imports")]
fn of_project(head: &str, file: &FileNames, module: &Module) -> bool {
    let imports = crate::qualified_enums::module_imports(module);
    let current = crate::qualified_enums::current_module_path();
    // An imported enum, or a type or an alias that an imported module gives.
    of_enum(head)
        || crate::ir::with_global_enums(|global| {
            imports.iter().any(|from| {
                let spelled = format!("{from}.{head}");
                let known = &global.qualified;
                known.source_type_is_visible(&spelled, &imports, current.as_deref())
            })
        })
        || crate::project::active_module_table::with(|table| match table {
            Some(table) => table
                .all_exported_symbol_refs()
                .iter()
                .any(|(module, name)| *name == head || module.split('.').any(|part| part == head)),
            None => file.outside,
        })
}

#[cfg(not(feature = "cross-module-imports"))]
fn of_project(_head: &str, file: &FileNames, _module: &Module) -> bool {
    file.outside
}

impl Resolver<'_> {
    /// Judge the path `path`; `value` where it stands as a value or a pattern, not as a call.
    pub(super) fn path_fault(&self, path: &str, value: bool) -> Option<Fault> {
        let (head, rest) = path.split_once("::")?;
        let file = file_names::current()?;
        if head.contains('.')
            || matches!(head, "crate" | "std" | "self" | "super" | "Self")
            || self.scopes.contains(head)
            || file.imports(head)
        {
            return None;
        }
        let flat = !rest.contains("::");
        if let Some((of, has)) = flat.then(|| file.variant(head, rest)).flatten() {
            return (!has).then(|| Fault::Variant(of.to_string()));
        }
        // A collection of the language has no functions behind its name, and no build knew one.
        if !value && empty_form(head).is_some() {
            return (!file.declares(head) && !given_by_project(head) && !unseen(&file))
                .then_some(Fault::Nothing);
        }
        // A type that is no enum has associated functions and no member that is a value.
        // A struct of the file is the type of that name: only an `enum` could give it members,
        // one that is known or one of an import that cannot be seen.
        if value && file.structure(head) && !file.block(head) {
            return (!of_enum(head) && !unseen(&file)).then_some(Fault::Nothing);
        }
        if value && (file.structure(head) || SCALARS.contains(&head)) {
            return (!of_project(head, &file, self.module)).then_some(Fault::Nothing);
        }
        let seen = file.declares(head)
            || BUILT_IN_HEADS.contains(&head)
            || SCALARS.contains(&head)
            || self.syms.knows(head)
            || std_names::implicit().names.names.contains(head)
            || cse(head)
            || of_project(head, &file, self.module);
        (!seen).then_some(Fault::Nothing)
    }

    /// Is `name`, which stands as a value, the name of a type only?
    pub(super) fn type_as_value(&self, name: &str, span: Span) -> bool {
        file_names::current().is_some_and(|file| {
            file.only_a_type(name).is_some()
                && !self.scopes.contains(name)
                && !self.syms.variants.is_variant(name)
                && !imported(name, Member::Constant)
                && !qvalue(span, name)
        })
    }

    /// Is `name`, the place of an assignment, a constant of the file or of an import?
    pub(super) fn constant_place(&self, name: &str) -> bool {
        !self.scopes.contains(name)
            && file_names::current()
                .is_some_and(|file| file.constant(name) || imported(name, Member::Constant))
    }

    /// Refuse a store in a part of a constant: `A[0] = 9`, `A.f = 9`. Each read of a constant
    /// makes a value, so the store changed one that nothing else reads. A method that changes one
    /// is refused where the types are known (`eval::string_equality`).
    pub(super) fn check_change(&mut self, node: &Node) {
        let (place, span) = match node {
            Node::IndexAssign { receiver, span, .. } | Node::FieldAssign { receiver, span, .. } => {
                (receiver, *span)
            }
            _ => return,
        };
        if let Some(name) =
            crate::parser::unit_variants::root(place).filter(|name| self.constant_place(name))
        {
            self.report_place(name, span, None);
        }
    }

    /// Report the place `name` of an assignment, which is no variable.
    pub(super) fn report_place(&mut self, name: &str, span: Span, suggestion: Option<String>) {
        self.report(name, span, false, Fault::Nothing);
        if let Some(last) = self.out.last_mut() {
            (last.undeclared_assign, last.suggestion) = (true, suggestion);
        }
    }

    pub(super) fn report(&mut self, name: &str, span: Span, is_call: bool, fault: Fault) {
        self.out.push(Unresolved {
            name: name.to_string(),
            span,
            is_call,
            suggestion: None,
            variant_of: match fault {
                Fault::Variant(of) => Some(of),
                Fault::Nothing => None,
            },
            undeclared_assign: false,
            fn_value_call: false,
            non_fn_call: false,
            closure: false,
        });
    }

    /// The paths of a pattern. A pattern has no span: the report stands at its arm.
    pub(super) fn check_pattern_paths(&mut self, pattern: &Pattern, arm: Span) {
        let path = match pattern {
            Pattern::EnumVariant { path, args } => {
                args.iter().for_each(|p| self.check_pattern_paths(p, arm));
                path
            }
            Pattern::EnumStruct { path, fields } => {
                fields
                    .iter()
                    .for_each(|(_, p)| self.check_pattern_paths(p, arm));
                path
            }
            Pattern::Tuple(parts) => {
                parts.iter().for_each(|p| self.check_pattern_paths(p, arm));
                return;
            }
            Pattern::Ident(_) | Pattern::Literal(_) | Pattern::Wildcard => return,
        };
        // A missing variant of a known enum in a pattern is refused by the parser.
        if let Some(Fault::Nothing) = self.path_fault(path, true) {
            self.report(path, arm, false, Fault::Nothing);
        }
    }

    /// The names that stand in the shape of a tensor constructor: each is a value of the
    /// function or a dimension that a type annotation declares.
    pub(super) fn check_shape(&mut self, shape: &Node) {
        match shape {
            Node::Tuple { elements, .. } | Node::ArrayLit { elements, .. } => {
                elements.iter().for_each(|e| self.check_shape(e));
            }
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.check_shape(inner),
            Node::Binary { left, right, .. } => {
                self.check_shape(left);
                self.check_shape(right);
            }
            Node::Lit(crate::ast::Literal::Ident(name), span) => {
                let declared = file_names::current().is_none_or(|file| file.dimension(name));
                if !declared && !self.ident_resolvable(name) && !qvalue(*span, name) {
                    self.report(name, *span, false, Fault::Nothing);
                }
            }
            _ => {}
        }
    }
}

/// The message for a store in the constant `name`.
pub(crate) fn constant_changes(name: &str) -> String {
    format!(
        "cannot assign to `{name}`: `{name}` {CONSTANT}; write its value in a `let mut` with \
         another name and change that"
    )
}

/// Say what is wrong and what to write, in the place of the general text of the name pass.
pub(super) fn explain(mut report: Diagnostic, name: &str, module: &Module) -> Diagnostic {
    let Some(file) = file_names::current() else {
        return report;
    };
    if report.code == UNDECLARED_ASSIGN_CODE
        && (file.constant(name) || imported(name, Member::Constant))
    {
        report.message = constant_changes(name);
        #[cfg(feature = "std-surface")]
        {
            let kept = super::constant_stores::are_seen(module, name);
            (report.message, report.code) =
                crate::diagnostics::judged(!kept, report.message, report.code);
            report.severity = crate::diagnostics::severity_of(report.code);
        }
        #[cfg(not(feature = "std-surface"))]
        let _ = module;
    } else if matches!(report.code, UNKNOWN_IDENT_CODE | UNKNOWN_CALL_CODE) {
        if let Some((head, _)) = name.split_once("::") {
            report.message = match empty_form(head) {
                Some(form) => format!(
                    "`{name}` {NOTHING}: `{head}` has no functions behind `::`; write {form}"
                ),
                None => format!(
                    "`{name}` {NOTHING}: `{head}` is no enum and no module that this file \
                     declares or imports"
                ),
            };
        } else if let Some(kind) = file.only_a_type(name) {
            report.message =
                format!("`{name}` is {kind}, {NOT_A_VALUE}, `{name} {{ .. }}` or `{name}::..`");
        } else if let Some(module) = std_names::private_of(name) {
            report.message = format!(
                "`{name}` {NOTHING} here: it is a function without `pub` of `{module}`, and only \
                 that module can call it; call a `pub fn` of `{module}` or write your own function"
            );
        }
    }
    report
}

/// Is `report` one of these refusals? `mindc test` fails on them as `mindc check` does: each
/// such program printed another value or stopped a build.
#[cfg_attr(not(feature = "cross-module-imports"), allow(dead_code))]
pub(crate) fn is_refusal(report: &Diagnostic) -> bool {
    let has = |word: &str| report.message.contains(word);
    match report.code {
        UNDECLARED_ASSIGN_CODE => has(CONSTANT),
        UNKNOWN_VARIANT_CODE => {
            report.message.starts_with("unknown variant ") || has("which has no variant")
        }
        UNKNOWN_IDENT_CODE | UNKNOWN_CALL_CODE => has(NOTHING) || has(NOT_A_VALUE),
        _ => false,
    }
}
