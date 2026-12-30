// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations of a module that lowers, with the owner that the import resolver selects.

#[cfg(feature = "cross-module-imports")]
use std::cell::LazyCell;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::built_in_sums;
use super::const_sign::{self, Variants, imported_below_zero};
use super::imported_sums::{self, ImportedSum};
use super::variants::Shared;
#[cfg(feature = "cross-module-imports")]
use super::variants::enum_of;
use super::{Declared, Decls, Engine, LowRead, NamesAt, Schemas, Typer, elaborate};
use super::{decls::constant_types, ty::int_of};
use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::eval::callees;

pub(in crate::eval) struct Table<'m> {
    schemas: Schemas,
    /// The constants of the module; `None` for one without a declared type.
    constants: BTreeMap<String, Option<TypeAnn>>,
    numbers: BTreeMap<String, i64>,
    /// The lengths of the constants that are a literal of numbers.
    literals: BTreeMap<String, usize>,
    /// The constants of the module with a number below 0, and how 0.10.8 read each of them.
    low: BTreeMap<String, LowRead>,
    /// Code that must not lower, and why.
    pub(in crate::eval) refused: Cell<Option<(Span, &'static str)>>,
    pub(super) names_at: Option<&'m RefCell<NamesAt>>,
    shared: Shared,
    doubled: BTreeSet<&'static str>,
    imported_sums: Vec<ImportedSum>,
    /// Another type at the place of a boxed enum (`variants`): it must not lower, it is no address.
    pub(in crate::eval) enum_wanted: Cell<Option<Span>>,
}

pub(super) type Const<'a> = (&'a String, &'a Option<TypeAnn>, &'a Node);

pub(super) fn constants<'a>(items: &'a [Node], out: &mut Vec<Const<'a>>) {
    for item in items {
        match item {
            Node::Const {
                name, ty, value, ..
            } => out.push((name, ty, value)),
            Node::Block { stmts, .. } => constants(stmts, out),
            _ => {}
        }
    }
}

/// The length of `value` when it is a literal of numbers, which the build holds as one value.
fn literal_length(value: &Node) -> Option<usize> {
    match value {
        Node::Paren(inner, _) => literal_length(inner),
        Node::ArrayLit { elements, .. } if !elements.is_empty() => {
            let number = |part: &Node| crate::opt::fold::const_int(part).is_some();
            elements.iter().all(number).then_some(elements.len())
        }
        _ => None,
    }
}

/// How 0.10.8 read the constant `name` of `all`, a number below 0, beside an unsigned value.
fn low_read(name: &str, all: &[Const<'_>]) -> LowRead {
    let of = |name: &str| all.iter().find(|(own, ..)| *own == name);
    let value = |name: &str| of(name).map(|(_, _, value)| (*value).clone());
    if const_sign::written_below_zero(name, false, &value) {
        return LowRead::Refused;
    }
    let typed = of(name).is_some_and(|(_, ty, _)| ty.is_some());
    match typed || const_sign::written_below_zero(name, true, &value) {
        true => LowRead::Number,
        false => LowRead::Bits,
    }
}

/// The table of `module`, whose callees are installed (`callees::install`).
pub(in crate::eval) fn table<'m>(module: &Module) -> Table<'m> {
    let schemas = Schemas::new(module);
    let variants = Variants::of(&schemas.numbers);
    let mut all = Vec::new();
    constants(&module.items, &mut all);
    all.extend(variants.constants());
    let numbers = all.iter().filter_map(|(name, _, value)| match value {
        Node::Lit(Literal::Int(number), _) => Some(((*name).clone(), *number)),
        _ => None,
    });
    let literals = all.iter().filter_map(|(name, _, value)| {
        let length = literal_length(value)?;
        Some(((*name).clone(), length))
    });
    let of_other = |name: &str| {
        let number = || imported_constant(name, true).filter(|ty| int_of(ty).is_some());
        imported_constant(name, false).or_else(number)
    };
    let entries = all
        .iter()
        .map(|(name, ty, value)| ((*name).clone(), (*ty, *value)));
    let low = const_sign::below_zero(&entries.collect(), &of_other).into_iter();
    let low = low.map(|name| (name.clone(), low_read(&name, &all)));
    let declared = declared(module, &schemas);
    Table {
        schemas,
        numbers: numbers.collect(),
        literals: literals.collect(),
        low: low.collect(),
        constants: constant_types(all.into_iter(), &|_, name| name.to_string(), &of_other),
        refused: Cell::new(None),
        names_at: None,
        shared: shared(&declared),
        doubled: built_in_sums::doubled(&declared),
        imported_sums: imported_sums::of_module(),
        enum_wanted: Cell::new(None),
    }
}

impl Table<'_> {
    /// A variant written for `id(X(3))`, `X` a function of `returns`: its value is an address.
    pub(in crate::eval) fn boxed_calls(&self, returns: &mut HashMap<String, TypeAnn>) {
        for (name, owners) in &self.shared {
            if returns.contains_key(name) {
                returns.extend(owners.iter().map(|key| (key.clone(), TypeAnn::ScalarI64)));
            }
        }
    }
}

/// The variants that `module` sees, `E::X`, of its own enums and of those of its imports.
fn declared(module: &Module, schemas: &Schemas) -> BTreeSet<String> {
    let own = schemas.variants().filter_map(|v| v.rsplit_once("::"));
    let own = own.map(|(owner, variant)| format!("{}::{variant}", enum_key(owner)));
    #[cfg_attr(not(feature = "cross-module-imports"), allow(unused_mut))]
    let mut found: BTreeSet<String> = own.collect();
    #[cfg(feature = "cross-module-imports")]
    crate::ir::with_global_enums(|g| {
        if g.qualified.variant_tags.is_empty() {
            return;
        }
        let imports = crate::qualified_enums::module_imports(module);
        let owner = crate::qualified_enums::current_module_path();
        let visible = g.qualified.visible_enum_keys(&imports, owner.as_deref());
        let keys = g.qualified.variant_tags.keys();
        found.extend(keys.filter(|v| visible.contains(enum_of(v))).cloned());
    });
    #[cfg(not(feature = "cross-module-imports"))]
    let _ = module;
    found
}

/// The variants of `declared` and of the built-in enums that a function has the name of.
fn shared(declared: &BTreeSet<String>) -> Shared {
    let mut found = Shared::new();
    let built_in = ["Option::Some", "Option::None", "Result::Ok", "Result::Err"];
    for key in declared.iter().map(String::as_str).chain(built_in) {
        let variant = key.rsplit("::").next().unwrap_or(key);
        if callees::names_fn(variant, Span::new(0, 0)) {
            let owners = found.entry(variant.to_string()).or_default();
            owners.insert(key.to_string());
        }
    }
    found
}

fn enum_key(name: &str) -> String {
    #[cfg(feature = "cross-module-imports")]
    return crate::qualified_enums::current_enum_key(name);
    #[cfg(not(feature = "cross-module-imports"))]
    name.to_string()
}

impl Table<'_> {
    /// See [`elaborate`].
    pub(in crate::eval) fn elaborate(&self, module: &Module) -> (Option<Module>, bool) {
        elaborate(module, Typer::new(self, Engine::Lowering))
    }

    /// Write the types in the constant expressions of the project: a reader lowers the value of
    /// an imported constant in its own code.
    pub(in crate::eval) fn type_project_consts(&self) {
        crate::ir::map_project_consts(&|value| Typer::new(self, Engine::Lowering).item(value));
    }
}

/// [`elaborate`] for one function, the instance of a generic template.
pub(in crate::eval) fn elaborate_instance(item: Node, decls: &dyn Decls) -> Node {
    let typed = Typer::new(decls, Engine::Lowering).item(&item);
    typed.unwrap_or(item)
}

/// The type of the constant `name` that the module imports: an inlined constant has a bare
/// name, so several modules may declare it, and then only an imported one counts. `read` says
/// that the name is read at a place; a question about a name of a pattern is no read, and a
/// constant without a written type does not turn such a name from a binding into a constant.
#[cfg(feature = "cross-module-imports")]
pub(super) fn imported_constant(name: &str, read: bool) -> Option<TypeAnn> {
    // A complete name (`qualified_consts`) has one owner.
    let (module, bare) = name
        .rsplit_once('.')
        .map_or((None, name), |(module, bare)| (Some(module), bare));
    let imports = crate::ir::with_global_enums(|g| {
        let owner = crate::qualified_enums::current_module_path()?;
        g.qualified.module_imports.get(&owner).cloned()
    });
    let imported = |owner: &str| {
        let of = |import: &String| owner == import || owner.strip_prefix("crate.") == Some(import);
        imports.as_ref().is_some_and(|list| list.iter().any(of))
    };
    let (mut found, unwritten) = crate::qualified_enums::const_type_entries(module, bare);
    // A constant without a written type has the one that its own module gives it: the only
    // module that declares the name so, else one that is named or imported here (`use m.K`
    // stands as the import `m.K`).
    let alone = unwritten.len() == 1;
    let targets = LazyCell::new(crate::project::active_module_table::owned_consts::import_targets);
    found.extend(unwritten.into_iter().filter(|(owner, _)| {
        read && (alone
            || module.is_some()
            || imported(owner)
            || imported(&format!("{owner}.{bare}"))
            || targets.contains(owner))
    }));
    // An import that is written otherwise than the path of its module: the module it names.
    if !found.iter().any(|(owner, _)| imported(owner))
        && found.iter().any(|(owner, _)| targets.contains(owner))
    {
        found.retain(|(owner, _)| targets.contains(owner));
    }
    let mut types = found.iter().filter(|(owner, _)| imported(owner));
    let first = types.next().or_else(|| found.first())?;
    let read =
        |(owner, ty): &(String, TypeAnn)| crate::qualified_enums::canonical_type_from(ty, owner);
    let ty = read(first);
    types.all(|other| read(other) == ty).then_some(ty)
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn imported_constant(_name: &str, _read: bool) -> Option<TypeAnn> {
    None
}

/// `found` with the module of its declaration. Without a project's module table (a single-file
/// emit) a bundled signature has no module; `std_params` answers for a function of std alone.
fn owned(name: &str, span: Span, mut found: Declared) -> Declared {
    let bare = name.rsplit(['.', ':']).next().unwrap_or(name);
    if found.owner.is_none() && callees::std_params(name, span).is_some() {
        let owner = crate::type_checker::std_owner(bare, &found.params, &found.ret);
        found.owner = owner.map(str::to_string);
    }
    found
}

impl Decls for Table<'_> {
    fn callee(&self, name: &str, span: Span) -> Option<Declared> {
        callees::signature(name, span).map(|found| owned(name, span, found))
    }

    fn std_params(&self, name: &str, span: Span) -> Option<Vec<TypeAnn>> {
        callees::std_params(name, span)
    }

    fn method(&self, function: &str, std: bool) -> Option<Declared> {
        // A build gives the std function of a method a symbol of its own beside an own one.
        let linked = std.then(|| crate::project::link_names::runtime_call(function.to_string()));
        let function = linked.as_deref().unwrap_or(function);
        callees::signature_of(function).map(|found| owned(function, Span::new(0, 0), found))
    }

    fn of_impl(&self, function: &str) -> bool {
        callees::is_impl(function)
    }

    fn hides_field(&self, (owner, name): (&str, &str), _found: &Declared) -> bool {
        callees::method_over_field(owner, name).is_some()
    }

    fn constant(&self, name: &str, span: Span) -> Option<TypeAnn> {
        let own = self.constants.get(name).cloned();
        let read = span.end() > 0;
        let below = || (read && imported_below_zero(name)).then_some(TypeAnn::ScalarI64);
        own.unwrap_or_else(|| imported_constant(name, read).or_else(below))
    }

    fn high_constant(&self, name: &str) -> bool {
        // A signed type reads such a word as a number below 0.
        self.numbers.get(name).is_some_and(|number| *number < 0) && !self.low.contains_key(name)
    }

    fn low_constant(&self, name: &str) -> bool {
        self.low.contains_key(name) || (!self.is_constant(name) && imported_below_zero(name))
    }

    fn compares_bits(&self, name: &str) -> bool {
        self.low_constant(name) && self.low_read(name) == LowRead::Bits
    }

    fn low_read(&self, name: &str) -> LowRead {
        let bare = name.rsplit('.').next().unwrap_or(name);
        let upper = bare.starts_with(|first: char| first.is_ascii_uppercase());
        let read = self.low.get(name).copied().unwrap_or_else(|| {
            let value = |name: &str| crate::ir::module_const_value(name);
            match const_sign::written_below_zero(name, true, &value) {
                true => LowRead::Refused,
                false if crate::ir::module_const_type(name).is_some() => LowRead::Number,
                false => LowRead::Bits,
            }
        });
        match read {
            LowRead::Refused if !upper => LowRead::Unseen,
            read => read,
        }
    }

    fn is_constant(&self, name: &str) -> bool {
        self.constants.contains_key(name)
    }

    fn refuse(&self, span: Span, what: &'static str) {
        self.refused.set(Some((span, what)));
    }

    fn shared(&self) -> Option<&Shared> {
        Some(&self.shared).filter(|shared| !shared.is_empty())
    }

    fn doubled(&self) -> &BTreeSet<&'static str> {
        &self.doubled
    }

    fn imported_sums(&self) -> &[ImportedSum] {
        &self.imported_sums
    }

    fn enum_key(&self, name: &str) -> String {
        enum_key(name)
    }

    fn returned_enum(&self, callee: &str, span: Span) -> Option<String> {
        callees::returned_enum(callee, span)
    }

    fn names_module(&self, callee: &str, span: Span) -> bool {
        callees::names_module(callee, span)
    }

    fn enum_wanted(&self, span: Span) {
        self.enum_wanted.set(Some(span));
    }

    fn literal(&self, name: &str) -> Option<usize> {
        let other = || crate::ir::project_consts::project_const_value(name);
        match self.is_constant(name) {
            true => self.literals.get(name).copied(),
            false => literal_length(&other()?),
        }
    }

    fn number(&self, name: &str) -> Option<i64> {
        self.numbers.get(name).copied()
    }

    fn owner(&self) -> Option<String> {
        #[cfg(feature = "cross-module-imports")]
        return crate::qualified_enums::current_module_path();
        #[cfg(not(feature = "cross-module-imports"))]
        None
    }

    fn schemas(&self) -> &Schemas {
        &self.schemas
    }

    fn names_at(&self) -> Option<&RefCell<NamesAt>> {
        self.names_at
    }
}
