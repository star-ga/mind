// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The desugar steps that need the enums: `E::V { }`, the checks of `patterns`, and the module
//! `let`s of `own_lets`.
//!
//! The text `E::V { }` parses as a record literal, and each route read it as a record with no
//! field: the value was a new record and not the variant. These steps run where the other
//! expansions of the parser run, so `mindc check`, `mindc test` and every build share them;
//! `fmt`, `doc` and `lint` parse with trivia and keep the text as it is written.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::{BTreeMap, BTreeSet};

use super::forms::Forms;
use super::{P, expand_bimap, lost};
use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::diagnostics::{Diagnostic, Span as DiagnosticSpan};
use crate::eval::closures::node_children_mut;

mod alias_heads;
mod decl_names;
pub(super) use decl_names::names_a_built_in_type;
#[cfg(feature = "cross-module-imports")]
mod imported_sums;
mod one_element;
mod own_lets;
#[cfg(feature = "std-surface")]
mod own_type_params;
mod patterns;
pub(crate) mod place;
mod record_let;
mod scoped_names;
#[allow(unused_imports)] // `is_inner` is a question of the native lane
pub(crate) use scoped_names::{as_written, is_inner, root};

/// For each variant: the number of values, and the names of its fields when it has named ones.
type Variants = BTreeMap<String, (usize, Vec<String>)>;

/// A refusal, with the place of the literal.
type Refusal = (Span, &'static str, String);

const BUILT_IN: [(&str, &str, usize); 4] = [
    ("Option", "None", 0),
    ("Option", "Some", 1),
    ("Result", "Ok", 1),
    ("Result", "Err", 1),
];

/// The expansions of a parsed module, in order. What they refuse comes back.
pub(super) fn desugar(
    module: &mut Module,
    p: &P<'_>,
    src: &str,
    file: Option<&str>,
) -> Vec<Diagnostic> {
    desugar_by(Forms::of, module, p, src, file).1
}

/// `forms_of` says which passes have something to do in a module. The forms come back with what is
/// refused: no pass adds one that a later reader asks for.
pub(super) fn desugar_by(
    forms_of: impl Fn(&Module) -> Forms,
    module: &mut Module,
    p: &P<'_>,
    src: &str,
    file: Option<&str>,
) -> (Forms, Vec<Diagnostic>) {
    let mut forms = forms_of(module);
    // Asked before the expansions, for they add functions that have no written text, and
    // told last: a refusal of a variant names the place better.
    let lost = lost::refusals(module, forms, src, file);
    let mut refused = Vec::new();
    if forms.built_in_types {
        decl_names::check(&module.items, &mut refused);
    }
    #[cfg(feature = "std-surface")]
    own_type_params::apply(&mut module.items);
    alias_heads::apply(&mut module.items, p);
    #[cfg(feature = "cross-module-imports")]
    imported_sums::write_enum(module, p);
    // The enums of the project have any name, so each name can mean a variant of them.
    let project = !p.enum_scope.is_empty();
    let known = |forms: Forms, module: &Module| {
        let asked = project || forms.variants || forms.functions && forms.file_lets;
        asked.then(|| Enums::of(module, p))
    };
    let mut enums = known(forms, module);
    if let Some(enums) = enums.as_ref().filter(|_| forms.matches) {
        record_let::expand(&mut module.items, enums, src, &mut refused);
    }
    one_element::decide(module, &p.one_elements, &mut refused);
    let items = module.items.len();
    let mut diags = match forms.attributes {
        true => expand_bimap::expand_bimap(module, src, file),
        false => Vec::new(),
    };
    // Only `#[bimap]` adds items; without new items the declarations are the ones above.
    if module.items.len() != items {
        forms = forms_of(module);
        enums = known(forms, module);
    }
    if let Some(enums) = enums.as_ref().filter(|_| project || forms.variants) {
        let names = patterns::Names::of(&mut module.items, &module.spelling.argument_names);
        for item in &mut module.items {
            walk(item, &mut |node| {
                enums.rewrite(node, &mut refused);
                patterns::check(enums, &names, src, node, &mut refused);
            });
        }
        #[cfg(feature = "std-surface")]
        patterns::record_calls(module, enums, &mut refused);
        let braces = &module.spelling.semicolon_braces;
        patterns::numbers(&module.items, enums, src, braces, &mut refused);
    }
    // Behind the patterns: a bare name in a pattern is still told that it is a constant.
    if forms.own_names {
        let (inner, on_const, outer_types) = scoped_names::apply(
            &mut module.items,
            &module.spelling.call_qualifiers,
            &mut refused,
        );
        module.spelling.inner_functions = inner;
        module.spelling.on_const = on_const;
        module.spelling.outer_types = outer_types;
    }
    if let Some(enums) = enums
        .as_ref()
        .filter(|_| forms.functions && forms.file_lets)
    {
        own_lets::own(&mut module.items, &BTreeMap::new(), enums, src);
    }
    if refused.is_empty() && lost.is_empty() {
        return (forms, diags);
    }
    refused.sort_by_key(|(span, ..)| span.start());
    diags.extend(refused.into_iter().map(|(span, code, message)| {
        let at = DiagnosticSpan::from_offsets(src, span.start(), span.end(), file);
        Diagnostic::error("type-check", code, message).with_span(at)
    }));
    diags.extend(lost);
    (forms, diags)
}

/// Each node below `node` and then `node`, also in the bodies of functions.
fn walk(node: &mut Node, visit: &mut impl FnMut(&mut Node)) {
    match node {
        Node::FnDef(function, _) => function.body.iter_mut().for_each(|n| walk(n, visit)),
        Node::Closure(closure, _) => closure.body.iter_mut().for_each(|n| walk(n, visit)),
        Node::ImplBlock { methods, .. } => methods.iter_mut().for_each(|n| walk(n, visit)),
        _ => node_children_mut(node)
            .into_iter()
            .for_each(|n| walk(n, visit)),
    }
    visit(node);
}

/// The enums that the parser knows: of this file, of the project, and the built-in two.
struct Enums<'p, 'a> {
    p: &'p P<'a>,
    /// `None`: two declarations of this name in the file differ.
    owners: BTreeMap<String, Option<Variants>>,
    /// The enums of this file, also as `module::Enum`.
    local: BTreeSet<String>,
    /// The structs and enums of this file; one hides a built-in name.
    types: BTreeSet<String>,
    aliases: BTreeMap<String, String>,
    /// Every variant name. A bare name in this set counts as a variant.
    names: BTreeSet<String>,
}

impl<'p, 'a> Enums<'p, 'a> {
    fn of(module: &Module, p: &'p P<'a>) -> Self {
        let mut this = Enums {
            p,
            owners: BTreeMap::new(),
            local: BTreeSet::new(),
            types: BTreeSet::new(),
            aliases: BTreeMap::new(),
            names: BTreeSet::new(),
        };
        let mut project = Variants::new();
        p.enum_scope.add_variants(&mut project);
        let built_in = BUILT_IN.map(|(e, v, n)| (format!("{e}::{v}"), (n, Vec::new())));
        // Made into the set at the end, in one pass: a variant costs no search of its own.
        let mut names = Vec::new();
        for (key, shape) in built_in.into_iter().chain(project) {
            if let Some((owner, variant)) = key.rsplit_once("::") {
                names.push(variant.to_string());
                let variants = this.owners.entry(owner.to_string()).or_default();
                variants
                    .get_or_insert_default()
                    .insert(variant.to_string(), shape);
            }
        }
        this.collect(
            &module.items,
            "",
            &module.spelling.module_headers,
            &mut names,
        );
        this.names = names.into_iter().collect();
        this
    }

    /// The declarations of this file, also those of its `module` blocks.
    fn collect(
        &mut self,
        items: &[Node],
        path: &str,
        headers: &[(Span, String)],
        names: &mut Vec<String>,
    ) {
        for item in items {
            match item {
                Node::EnumDef { name, variants, .. } => {
                    let own = variants.iter().map(|v| {
                        let shape = (v.payload.len(), v.field_names.clone());
                        (v.name.clone(), shape)
                    });
                    let own: Variants = own.collect();
                    names.extend(own.keys().cloned());
                    self.types.insert(name.clone());
                    if !path.is_empty() {
                        self.declare(format!("{path}::{name}"), own.clone());
                    }
                    self.declare(name.clone(), own);
                }
                Node::StructDef { name, .. } => {
                    self.types.insert(name.clone());
                }
                Node::TypeAlias {
                    name,
                    target: TypeAnn::Named(target),
                    ..
                } => {
                    self.aliases.insert(name.clone(), target.clone());
                }
                Node::Block { stmts, span } => {
                    let header = headers.iter().find(|(at, _)| at == span);
                    let inner = match header {
                        Some((_, name)) if path.is_empty() => name.replace('.', "::"),
                        Some((_, name)) => format!("{path}::{name}"),
                        None => path.to_string(),
                    };
                    self.collect(stmts, &inner, headers, names);
                }
                _ => {}
            }
        }
    }

    fn declare(&mut self, owner: String, own: Variants) {
        let first = self.local.insert(owner.clone());
        let slot = self.owners.entry(owner).or_default();
        if first {
            *slot = Some(own);
        } else if slot.as_ref() != Some(&own) {
            *slot = None;
        }
    }

    /// The enum and the variant of a spelling with an owner, and whether the project names it.
    fn split(&self, spelled: &str) -> Option<(String, String, bool)> {
        let key = self.p.module_variant_key(spelled);
        let spelled = key.as_deref().unwrap_or(spelled);
        let parts = spelled
            .rsplit_once("::")
            .or_else(|| spelled.rsplit_once('.'));
        let (owner, variant) = parts?;
        // The key of the project names the enum already, also as `crate.model::Color`, which a
        // pattern has when the parser has read its path.
        if key.is_some() || owner.contains('.') && self.owners.contains_key(owner) {
            return Some((owner.to_string(), variant.to_string(), true));
        }
        let imported = self.p.module_type_key(owner);
        let named = imported.is_some();
        let owner = imported.or_else(|| self.aliases.get(owner).cloned());
        let owner = owner.unwrap_or_else(|| parts.map_or("", |p| p.0).replace('.', "::"));
        Some((owner, variant.to_string(), named))
    }

    fn variants(&self, owner: &str) -> Option<&Variants> {
        self.owners.get(owner)?.as_ref()
    }

    /// May `owner`, a built-in name, be an enum of an imported file? The parser of one file does not
    /// know its variants; the check that knows the imports refuses an unknown one.
    fn imported(&self, owner: &str) -> bool {
        let outside = |path: &String| !path.starts_with("std.");
        BUILT_IN.iter().any(|(e, ..)| *e == owner)
            && !self.local.contains(owner)
            && self.p.import_paths.iter().any(outside)
    }

    /// May `spelled` name a variant?
    fn is_variant(&self, spelled: &str) -> bool {
        match self.split(spelled) {
            Some((owner, variant, _)) => {
                matches!(self.variants(&owner), Some(all) if all.contains_key(&variant))
            }
            None => self.names.contains(spelled),
        }
    }

    /// The literal with braces that names a variant.
    fn rewrite(&self, node: &mut Node, refused: &mut Vec<Refusal>) {
        let Node::StructLit { name, fields, span } = node else {
            return;
        };
        let span = *span;
        let (key, shape) = if let Some((owner, variant, named)) = self.split(name) {
            // A head that is no enum may be a module with a record.
            let Some(all) = self.variants(&owner) else {
                return;
            };
            match all.get(&variant) {
                Some(shape) => {
                    // `module::Enum::V` does not lower; `Enum::V` does, when it is the same enum.
                    let short = owner.rsplit("::").next().unwrap_or(&owner);
                    let same = self.variants(short) == Some(all);
                    let owner = if same { short } else { owner.as_str() };
                    (format!("{owner}::{variant}"), shape.clone())
                }
                None => {
                    let built_in = BUILT_IN.iter().any(|(e, ..)| *e == owner);
                    let known = named || built_in || self.local.contains(&owner);
                    if !self.imported(&owner) && (known || self.p.is_enum_name(&owner)) {
                        let message = format!("unknown variant `{variant}` of enum `{owner}`");
                        refused.push((span, "E2008", message));
                    }
                    return;
                }
            }
        } else {
            // `None { }`, unless the file has a declaration of its own with that name.
            let found = BUILT_IN.iter().find(|(_, v, _)| *v == name.as_str());
            let Some(&(owner, _, values)) = found else {
                return;
            };
            let shape = (values, Vec::new());
            let mut declared = self.local.iter().filter_map(|e| self.variants(e));
            if self.types.contains(name.as_str())
                || self.types.contains(owner)
                || declared.any(|all| all.get(name.as_str()).is_some_and(|own| *own != shape))
            {
                return;
            }
            (name.clone(), shape)
        };
        let takes = match (shape.0, shape.1.is_empty()) {
            (0, _) if fields.is_empty() => {
                *node = Node::Lit(Literal::Ident(key), span);
                return;
            }
            (0, _) => format!("takes no value; write `{key}`"),
            (count, true) => format!(
                "takes {count} value(s); write `{key}({})`",
                vec!["value"; count].join(", ")
            ),
            // A variant with named fields stays as it was written.
            (_, false) => return,
        };
        refused.push((span, "E2005", format!("`{key}` {takes}")));
    }
}
