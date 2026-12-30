// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001 for a form with no value where a value is needed.
//!
//! A block has the value of its final expression. One that ends in a statement (an expression
//! with `;` is one) or in a call of a function with no result, and an `if` with no `else`,
//! have the type unit. A form that does not come to its end (`return`, `break`, an endless
//! loop) has every type, and a branch form has a value when each branch that comes to its end
//! has one.
//!
//! Not judged: a place whose written type is unit and a comparison of two units. The end of a
//! function body is judged by `open_ends`: a warning there, and E2001 where such a result is
//! read. A plain call of a function with no result is judged
//! by an operator, `print`, an index, a compared `match` value and a container store, and
//! where the type of the place is written.
//!
//! `let u = { print(1); };` with no written type binds unit: valid while no place that needs a
//! value reads `u`.

#[cfg(feature = "std-surface")]
mod bare_returns;
#[cfg(feature = "std-surface")]
pub(crate) mod closed_ends;
#[cfg(feature = "std-surface")]
pub(crate) mod empty_ends;
mod open_ends;
mod undeclared;
mod walk;
pub(crate) use undeclared::unbuilt;
#[cfg(feature = "cross-module-imports")]
pub(crate) use undeclared::whole_powers;

use std::collections::{BTreeMap, BTreeSet};

use super::super::{Pretty, TYPE_ERR_CODE, diag_from_span, nerve_walk};
use crate::ast::{EnumVariant, FnDefData, Module, Node, Span, TypeAnn};
use walk::Walk;

/// The part of [`units`] that says of a function: it declares no result and gives a value.
#[cfg(feature = "cross-module-imports")]
const UNDECLARED: &str = "=";
/// The part that says it where no line shows the type of that value.
#[cfg(feature = "cross-module-imports")]
const UNSEEN: &str = "~";
/// The part that says: it gives no value, and each run of it comes back.
#[cfg(feature = "cross-module-imports")]
const COMES_BACK: &str = ".";

/// The type of a parameter `x: T` of a generic function: it takes a value and unit.
const ANY: &str = "<any>";

const NO_VALUE: &str = "type mismatch: this has no value (its type is unit)";

/// Is `message` a report of this rule?
#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
pub(crate) fn is_no_value(message: &str) -> bool {
    message.starts_with(NO_VALUE)
}

/// How a form ends. Branches join by `max`: one with no value decides.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum End {
    Never,
    Value,
    Unit,
}

/// The declarations of the file, and what the tree of its forms does not hold.
#[derive(Default)]
struct Facts<'a> {
    /// The functions by the type of their `impl` (`""` with none) and their name.
    fns: BTreeMap<(&'a str, &'a str), Vec<&'a FnDefData>>,
    /// The functions that have no result and give no value.
    unit: BTreeSet<(&'a str, &'a str)>,
    aliases: BTreeMap<&'a str, &'a TypeAnn>,
    /// The type of each field, by the struct and the field.
    fields: BTreeMap<(&'a str, &'a str), &'a TypeAnn>,
    /// The variants with their enum.
    variants: Vec<(&'a str, &'a EnumVariant)>,
    /// The calls `q.f(x)`: `f` is a function of the module `q`.
    foreign: BTreeSet<(usize, usize)>,
    /// The names that an `extern "C"` block of the file declares.
    externs: BTreeSet<&'a str>,
    /// The functions of the file that never come back to their caller.
    never: BTreeSet<&'a str>,
    /// The closures that became functions: the lowering wraps the end of such a body in a
    /// `return` with the span of the closure, which no `return` of the source has.
    lifted: BTreeSet<(usize, usize)>,
    /// `SourceSpelling::semicolon_braces`, in the order of their ends.
    braces: Vec<Span>,
}

impl<'a> Facts<'a> {
    /// The facts of a file. No `;` counts while they are made, and at the end of a function.
    fn of(module: &'a Module) -> Self {
        let mut facts = Facts::default();
        facts.read(&module.items, "");
        let qualified = module.spelling.call_qualifiers.iter();
        facts.foreign.extend(qualified.map(|(span, _)| at(*span)));
        facts.read_never();
        facts.read_unit();
        facts
    }

    fn read(&mut self, items: &'a [Node], owner: &'a str) {
        for item in items {
            match item {
                Node::FnDef(def, span) => {
                    self.fns.entry((owner, &def.name)).or_default().push(def);
                    if is_lifted(def, *span) {
                        self.lifted.insert((span.start(), span.end()));
                    }
                    self.read(&def.body, "");
                }
                Node::ImplBlock {
                    type_name, methods, ..
                } => self.read(methods, type_name),
                Node::Block { stmts, .. } => self.read(stmts, owner),
                Node::TypeAlias { name, target, .. } => {
                    self.aliases.insert(name, target);
                }
                Node::StructDef { name, fields, .. } => {
                    let fields = fields.iter().map(|f| ((&**name, &*f.name), &f.ty));
                    self.fields.extend(fields);
                }
                Node::EnumDef { name, variants, .. } => {
                    self.variants.extend(variants.iter().map(|v| (&**name, v)));
                }
                Node::ExternBlock { fns, .. } => {
                    self.externs.extend(fns.iter().map(|f| &*f.name));
                    let unit = fns.iter().filter(|f| f.ret_type.is_none());
                    self.unit.extend(unit.map(|f| ("", &*f.name)));
                }
                _ => {}
            }
        }
    }

    /// The type that `ann` stands for: an alias of the file is followed.
    fn resolve<'t>(&self, mut ann: &'t TypeAnn) -> &'t TypeAnn
    where
        'a: 't,
    {
        for _ in 0..=self.aliases.len() {
            match ann {
                TypeAnn::Named(name) if self.aliases.contains_key(&**name) => {
                    ann = self.aliases[&**name];
                }
                _ => break,
            }
        }
        ann
    }

    /// Does this written type stand for a value? `()` and `unit` are the forms of no result.
    fn has_value(&self, ann: &TypeAnn) -> bool {
        match self.resolve(ann) {
            TypeAnn::Tuple { elements } => !elements.is_empty(),
            TypeAnn::Named(name) => !matches!(name.as_str(), "unit" | ANY),
            _ => true,
        }
    }

    /// Find the functions that give no value: those that end in a call of one need it first.
    fn read_unit(&mut self) {
        loop {
            let is_unit = |(key, defs): (&(&'a str, &'a str), &Vec<&'a FnDefData>)| {
                let nothing = |d: &&'a FnDefData| {
                    Walk::gives_none(self, d.ret_type.as_ref(), &d.params, &d.body)
                };
                (!self.unit.contains(key) && defs.iter().all(nothing)).then_some(*key)
            };
            let more: Vec<_> = self.fns.iter().filter_map(is_unit).collect();
            if more.is_empty() {
                break;
            }
            self.unit.extend(more);
        }
    }

    /// Find the functions of which no path comes back. One that is on a cycle, and one that
    /// calls a function whose declaration is not known, is taken to come back.
    fn read_never(&mut self) {
        loop {
            let more: Vec<&'a str> = (self.fns.iter())
                .filter(|((owner, name), defs)| {
                    owner.is_empty()
                        && !self.never.contains(name)
                        && defs.iter().all(|def| Walk::never_returns(self, def))
                })
                .map(|((_, name), _)| *name)
                .collect();
            if more.is_empty() {
                break;
            }
            self.never.extend(more);
        }
    }

    /// The variant that `path` (`E::A`, `E.A`, `A`) names.
    fn variant(&self, path: &str) -> Option<&'a EnumVariant> {
        let mut parts = path.rsplit(['.', ':']).filter(|part| !part.is_empty());
        let (name, owner) = (parts.next()?, parts.next());
        let is_it =
            |(of, v): &&(&str, &EnumVariant)| v.name == name && owner.is_none_or(|o| o == *of);
        self.variants.iter().find(is_it).map(|(_, v)| *v)
    }

    /// See [`crate::ast::ends_in_semicolon`].
    fn ends_in_semicolon(&self, last: &Node, form: Span) -> bool {
        crate::ast::ends_in_semicolon(&self.braces, last, form)
    }
}

/// The place of a form, as the sets of places hold it.
fn at(span: Span) -> (usize, usize) {
    (span.start(), span.end())
}

/// Is `def` a closure that ends in the `return` of the lowering? A binding there has no value,
/// so it stays a returned one: the lowering has nothing to return for it.
fn is_lifted(def: &FnDefData, span: Span) -> bool {
    let Some(Node::Return {
        value: Some(value),
        span: at,
    }) = def.body.last()
    else {
        return false;
    };
    self::at(*at) == self::at(span) && !binds(value)
}

/// Is `node` a binding? It leaves the lowering nothing to return at the end of a closure.
fn binds(node: &Node) -> bool {
    matches!(
        node,
        Node::Let { .. } | Node::LetTuple { .. } | Node::Assign { .. } | Node::Const { .. }
    )
}

/// What the importers of the module have to know: `(f, "")` for a function that gives no value,
/// `(S, field)` or `(V, position)` for a part of a struct or a variant whose type is unit, and
/// `(m, position)` for such an argument of a method.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn units(items: &[Node]) -> Vec<(String, String)> {
    let mut facts = Facts::default();
    facts.read(items, "");
    facts.read_unit();
    let fns = facts.unit.iter().filter(|(owner, _)| owner.is_empty());
    let mut units: Vec<_> = fns.map(|(_, f)| (f.to_string(), String::new())).collect();
    units.extend(undeclared::marks(&facts, items));
    for ((owner, field), ann) in &facts.fields {
        if !facts.has_value(ann) {
            units.push((owner.to_string(), field.to_string()));
        }
    }
    let methods = facts.fns.iter().filter(|((owner, _), _)| !owner.is_empty());
    for ((_, method), defs) in methods {
        for (at, param) in defs
            .iter()
            .flat_map(|d| d.params.iter().skip(1).enumerate())
        {
            if !facts.has_value(&param.ty) {
                units.push((method.to_string(), at.to_string()));
            }
        }
    }
    for (_, variant) in &facts.variants {
        for (at, ann) in variant.payload.iter().enumerate() {
            if !facts.has_value(ann) {
                let field = variant.field_names.get(at).cloned();
                units.push((
                    variant.name.clone(),
                    field.unwrap_or_else(|| at.to_string()),
                ));
            }
        }
    }
    units
}

pub(in crate::type_checker) fn check(
    module: &Module,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) -> Vec<Span> {
    let mut facts = Facts::of(module);
    let judged = open_ends::judged(&facts, module);
    undeclared::check(&facts, module, src, file, errs);
    facts.braces.clone_from(&module.spelling.semicolon_braces);
    facts.braces.sort_unstable_by_key(|b| b.end());
    open_ends::open_ends(&mut facts, module, src, file, errs);
    open_ends::reads(module, &judged, src, file, errs);
    open_ends::brace_ends(module, src, file, errs);
    let found = Walk::find(&facts, &module.items);
    for &span in &found {
        let text = format!(
            "{NO_VALUE}, but a value is needed here; end the block, and each of its branches, \
             with an expression that has no `;` after it, or write the type unit at the place"
        );
        errs.push(diag_from_span(src, file, text, span, TYPE_ERR_CODE));
    }
    found
}
