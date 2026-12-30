// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare name that is the name of an enum variant.
//!
//! The variants of an enum have their own list: they are not names of the module, and
//! `E::A` names one. So a constant or a binding that has the name of a variant is the meaning
//! of the bare name, and a function of that name is the meaning of a call (the type of the
//! place can still give the variant, see `eval::int_types::variants`). A bare name that only
//! variants have, and variants of more than one enum, has no owner that the compiler can
//! decide: it is refused with `UNKNOWN_IDENT_CODE` as a value, as a call and as a pattern, and
//! the report names the enums. The bare name of a variant is never the name of a record.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use super::file_names::Scope as Names;
use super::module_lets::Scope;
use super::{BARE_BUILTINS, FxMap, FxSet, UNKNOWN_IDENT_CODE, cse, std_names};
use super::{Resolver, Unresolved, collect_enum_variants, collect_non_fn_decl_names};
#[cfg(feature = "std-surface")]
use crate::ast::Pattern;
use crate::ast::{Module, Node, Span};
use crate::diagnostics::Diagnostic;
use crate::parser::forms::Forms;

/// The variants that a program names bare, with the enum of each.
pub(super) const PREDECLARED: [(&str, [&str; 2]); 2] =
    [("Option", ["Some", "None"]), ("Result", ["Ok", "Err"])];

/// What a name of a variant means beside it.
#[derive(Default)]
struct Variant {
    /// Each `Enum::Variant` with this name that the file sees.
    owners: BTreeSet<String>,
    /// A function has the name too, own, imported, std or builtin: a call names it.
    function: bool,
    /// A constant or a type of the file has the name too.
    item: bool,
    /// The item is a type, which is no value.
    is_type: bool,
    /// A type of the file or of std has the name: `X { .. }` can be its literal.
    record: bool,
}

/// The variant names that a file sees, by their bare name.
#[derive(Default)]
pub(super) struct Variants(FxMap<Variant>);

thread_local! {
    static FILE: RefCell<Rc<Variants>> = RefCell::default();
    /// Those of a file that sees no variant: most files.
    static NONE: Rc<Variants> = Rc::default();
}

/// The variants of a file while it is checked; the ones before come back on drop.
pub(in crate::type_checker) struct FileScope(Rc<Variants>, #[allow(dead_code)] Names);

impl Drop for FileScope {
    fn drop(&mut self) {
        FILE.with(|file| file.replace(Rc::clone(&self.0)));
    }
}

/// The names of `file`, its variants and no module `let` yet, until the guards drop.
pub(in crate::type_checker) fn enter_file(file: &Module, forms: Forms) -> (Scope, FileScope) {
    let variants = match Variants::of(file, forms) {
        Variants(found) if found.is_empty() => NONE.with(Rc::clone),
        found => Rc::new(found),
    };
    let outer = FILE.with(|cell| cell.replace(variants));
    let scope = FileScope(outer, super::file_names::enter(file, forms));
    (super::module_lets::enter_file(), scope)
}

/// The variants that a function under check sees.
pub(super) fn current() -> Rc<Variants> {
    FILE.with(|file| file.borrow().clone())
}

/// `module` with the enum of each bare pattern that the matched value decides, and of each bare
/// `Some(..)`, `Ok(..)` or `Err(..)` that its place decides, where one would be refused without it.
#[cfg(feature = "std-surface")]
pub(in crate::type_checker) fn qualified(module: &Module) -> Option<Module> {
    let known = current();
    let refused = |node: &Node| match node {
        Node::Match { arms, .. } => arms.iter().any(|arm| refused_below(&arm.pattern)),
        Node::Call { callee, .. } => is_predeclared(callee) && known.undecided(callee),
        _ => false,
    };
    let mut items = module.items.iter();
    items
        .any(|item| crate::type_checker::nerve_walk::any(item, &refused))
        .then(|| crate::eval::int_types::with_qualified_patterns(module))?
}

/// Is `pattern`, or a pattern below it, refused while no enum is written? A bare variant can be
/// one of another enum than the value: the type of the value says it.
#[cfg(feature = "std-surface")]
fn refused_below(pattern: &Pattern) -> bool {
    let own_enums = || super::file_names::current().is_some_and(|names| names.has_enum());
    // A variant that the file does not see has the report of its name.
    let of_user = |path: &str| match is_predeclared(path) {
        true => own_enums(),
        false => current().0.contains_key(path),
    };
    match pattern {
        Pattern::EnumVariant { path, args } => {
            of_user(path)
                || pattern_problem(path, false).is_some()
                || args.iter().any(refused_below)
        }
        Pattern::EnumStruct { fields, .. } => fields.iter().any(|(_, p)| refused_below(p)),
        Pattern::Tuple(parts) => parts.iter().any(refused_below),
        Pattern::Ident(_) | Pattern::Literal(_) | Pattern::Wildcard => false,
    }
}

/// The report of a pattern `X(..)` whose bare name several enums have, or of a pattern
/// `X { .. }` (`record`) with the bare name of a variant.
pub(in crate::type_checker) fn pattern_problem(name: &str, record: bool) -> Option<String> {
    if let Some((owner, variant)) = name.rsplit_once("::") {
        return no_variant(owner, variant);
    }
    let known = current();
    let refused = record || known.0.get(name)?.owners.len() > 1;
    (known.message(name)).filter(|_| refused && !is_predeclared(name))
}

/// The code of the report of [`pattern_problem`].
pub(in crate::type_checker) fn pattern_code(name: &str) -> &'static str {
    match name.contains("::") {
        true => super::UNKNOWN_VARIANT_CODE,
        false => UNKNOWN_IDENT_CODE,
    }
}

/// The report of a pattern `E::X` where the enum `E`, of the file or of the project, has no `X`.
fn no_variant(owner: &str, variant: &str) -> Option<String> {
    let names = super::file_names::current()?;
    let of_file = names.variant(owner, variant).map(|(_, has)| has);
    let has = of_file.or_else(|| of_project(owner, variant))?;
    (!has).then(|| {
        format!(
            "the matched value is of the enum `{owner}`, which has no variant `{variant}`; name a \
             variant of `{owner}`"
        )
    })
}

/// Has the enum `owner` of the project the variant? `None` for an enum that no table holds.
#[cfg(feature = "std-surface")]
fn of_project(owner: &str, variant: &str) -> Option<bool> {
    let head = format!("{owner}::");
    let is_own = |key: &&String| key.strip_prefix(&head).is_some_and(|v| !v.contains(':'));
    crate::ir::with_global_enums(|g| {
        #[cfg(feature = "cross-module-imports")]
        let tags = &g.qualified.variant_tags;
        #[cfg(not(feature = "cross-module-imports"))]
        let tags = &g.variant_tags;
        let mut own = tags.keys().filter(is_own).peekable();
        own.peek()?;
        Some(own.any(|key| key[head.len()..] == *variant))
    })
}

#[cfg(not(feature = "std-surface"))]
fn of_project(_owner: &str, _variant: &str) -> Option<bool> {
    None
}

/// Has an enum of the file the variant `name`?
#[cfg(feature = "std-surface")]
#[cfg(feature = "cross-module-imports")]
pub(in crate::type_checker) fn is_of_the_file(name: &str) -> bool {
    super::file_names::current().is_some_and(|names| names.has_variant(name))
}

/// Is the bare call `name` refused as ambiguous? Its number of parts then says nothing.
#[cfg(feature = "std-surface")]
pub(in crate::type_checker) fn ambiguous_call(name: &str) -> bool {
    current().undecided(name)
}

/// Is `name` a function that the compiler brings, without a declaration in a source file?
pub(crate) fn is_builtin_fn(name: &str) -> bool {
    #[cfg(feature = "std-surface")]
    if super::super::std_surface_intrinsic_arity(name).is_some() {
        return true;
    }
    name.starts_with("__mind_") || BARE_BUILTINS.binary_search(&name).is_ok()
}

/// Does the compiler answer a bare call of `name` that means no function of the program? The one
/// question of the check, of the selection of a function and of its linkage: a call that one of them
/// gives to the built-in and another one to a function of the program has no symbol, or two.
pub(crate) fn compiler_answers(name: &str) -> bool {
    is_builtin_fn(name) || crate::number_fns::find(name).is_some() || super::io_calls::is_name(name)
}

/// Is `name` a function that each file sees, of the compiler or of a std module?
pub(crate) fn is_fn_without_import(name: &str) -> bool {
    is_builtin_fn(name) || std_names::implicit().fn_only.contains(name)
}

/// Does the file see a function `name` of another module of the project?
fn imported_fn(name: &str) -> bool {
    #[cfg(feature = "cross-module-imports")]
    return super::super::cm_lookup_fn(name).is_some();
    #[cfg(not(feature = "cross-module-imports"))]
    {
        let _ = name;
        false
    }
}

/// Name the module `let` or the enums in the report of an unresolved name that they have.
pub(in crate::type_checker) fn explain(
    report: Diagnostic,
    name: &str,
    module: &Module,
) -> Diagnostic {
    let mut report = super::module_lets::help(report, name);
    if report.code == UNKNOWN_IDENT_CODE {
        if let Some(message) = current().message(name) {
            report.message = message;
            return report;
        }
    }
    let report = super::name_rules::explain(report, name, module);
    #[cfg(feature = "cross-module-imports")]
    let report = super::std_names::home::explain(report, name, module);
    report
}

fn is_predeclared(name: &str) -> bool {
    PREDECLARED.iter().any(|(_, names)| names.contains(&name))
}

fn is_type(items: &[Node], wanted: &str) -> bool {
    items.iter().any(|item| match item {
        Node::StructDef { name, .. }
        | Node::EnumDef { name, .. }
        | Node::TypeAlias { name, .. } => name == wanted,
        Node::Block { stmts, .. } => is_type(stmts, wanted),
        _ => false,
    })
}

/// `crate.lib::E::A`, the key of an enum whose name two modules have, is `lib.E::A` in source.
fn spelling(key: &str) -> String {
    match key.split("::").collect::<Vec<_>>()[..] {
        [module, owner, variant] => {
            let qualifier = module.rsplit('.').next().unwrap_or(module);
            format!("{qualifier}.{owner}::{variant}")
        }
        _ => key.to_string(),
    }
}

impl Resolver<'_> {
    /// The name before the braces of `X { .. }`: the bare name of a variant is no record.
    pub(super) fn check_record_name(&mut self, name: &str, span: Span) {
        if self.syms.variants.no_record(name) {
            self.out.push(Unresolved {
                name: name.to_string(),
                span,
                is_call: false,
                suggestion: None,
                variant_of: None,
                undeclared_assign: false,
                fn_value_call: false,
                non_fn_call: false,
                closure: false,
            });
        }
    }
}

impl Variants {
    fn of(file: &Module, forms: Forms) -> Self {
        let mut enums: FxMap<FxSet> = FxMap::default();
        if forms.enums {
            collect_enum_variants(file, &mut enums);
        }
        let mut found: FxMap<Variant> = FxMap::default();
        let mut add = |variant: &str, owner: String| {
            found
                .entry(variant.to_string())
                .or_default()
                .owners
                .insert(owner);
        };
        for (name, variants) in &enums {
            for variant in variants {
                add(variant, format!("{name}::{variant}"));
            }
        }
        #[cfg(feature = "cross-module-imports")]
        {
            let imports = crate::qualified_enums::module_imports(file);
            crate::ir::with_global_enums(|global| {
                let visible = global.qualified.visible_enum_keys(&imports, None);
                let keys = global.qualified.variant_tags.keys();
                for (key, (owner, variant)) in keys.filter_map(|k| Some((k, k.rsplit_once("::")?)))
                {
                    // A bare `Ok` or `None` beside a `Result` or `Option` of a file is built in.
                    let built_in = |(name, all): &(&str, [&str; 2])| {
                        owner.rsplit("::").next() == Some(name) && all.contains(&variant)
                    };
                    if visible.contains(owner) && !PREDECLARED.iter().any(built_in) {
                        add(variant, key.clone());
                    }
                }
            });
        }
        if found.is_empty() {
            return Self::default();
        }
        for (name, variants) in PREDECLARED {
            for variant in variants {
                if let Some(entry) = found.get_mut(variant) {
                    entry.owners.insert(format!("{name}::{variant}"));
                }
            }
        }
        let (mut items, mut fns) = (FxSet::default(), FxSet::default());
        collect_non_fn_decl_names(file, &mut items, &mut fns);
        let std = std_names::imported(file);
        for (name, entry) in &mut found {
            let std_fn = || {
                std_names::implicit().fn_only.contains(name)
                    || std
                        .as_ref()
                        .is_some_and(|s| s.fns_and_values().0.contains(name))
            };
            let std_value = std_names::implicit().names.values.contains(name)
                || std.as_ref().is_some_and(|s| s.values.contains(name));
            entry.item = items.contains(name);
            entry.is_type = is_type(&file.items, name);
            entry.record = entry.is_type || std_value || (cse(name) && !imported_fn(name));
            entry.function =
                fns.contains(name) || is_builtin_fn(name) || imported_fn(name) || std_fn();
        }
        Self(found)
    }

    pub(super) fn is_variant(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// Is `name` the name of a variant and of no function, constant or type?
    pub(super) fn no_item(&self, name: &str) -> bool {
        self.0.get(name).is_some_and(|v| !v.function && !v.item)
    }

    /// Has `name` no meaning but the variants of several enums?
    pub(super) fn undecided(&self, name: &str) -> bool {
        self.no_item(name) && self.0[name].owners.len() > 1
    }

    /// The same question for a value: a type of that name gives none.
    pub(super) fn undecided_value(&self, name: &str) -> bool {
        let entry = self.0.get(name);
        entry.is_some_and(|v| v.owners.len() > 1 && !v.function && (!v.item || v.is_type))
    }

    /// Is `name` the name of a function and of variants of several enums? As a value it has no
    /// meaning: a function is none, and no enum owns the name.
    pub(super) fn function_of_several(&self, name: &str) -> bool {
        let entry = self.0.get(name);
        entry.is_some_and(|v| v.function && v.owners.len() > 1)
    }

    /// Is `name`, before the braces of a record, the name of a variant and of no type?
    pub(super) fn no_record(&self, name: &str) -> bool {
        self.0.get(name).is_some_and(|v| !v.record)
    }

    fn message(&self, name: &str) -> Option<String> {
        let owners = &self.0.get(name)?.owners;
        let paths: Vec<String> = owners
            .iter()
            .map(|key| format!("`{}`", spelling(key)))
            .collect();
        let paths = paths.join(" or ");
        if owners.len() == 1 {
            return Some(format!(
                "`{name}` is a variant of an enum; write the enum: {paths}"
            ));
        }
        Some(if is_predeclared(name) {
            format!(
                "ambiguous bare enum variant `{name}`: {paths}; `{name}` is a predeclared \
                 variant, rename the other one"
            )
        } else {
            format!("ambiguous bare enum variant `{name}`; write the enum: {paths}")
        })
    }
}
