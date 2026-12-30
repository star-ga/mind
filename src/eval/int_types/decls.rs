// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations that the integer pass reads, one source per engine.

use std::any::Any;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use super::cut_numbers::named;
use super::imported_sums::ImportedSum;
use super::ty::{Ty, generic, int_of};
use super::variants::Shared;
use super::{NamesAt, const_sign, generics};
use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::eval::callees::is_method;
use crate::eval::declared_width::{apply_narrow_kind, narrow_scalar_kind};
use crate::eval::string_equality::std_string_fields;
use crate::eval::string_record::std_method::merged_records;
use crate::eval::type_aliases::resolve_active;
use crate::project::std_struct_schema::bundled_struct_schema;

/// The declared type of a constant. A literal that its narrow type cannot hold stays the plain
/// number that both back ends read: the program is wrong, and a wrap would give it a new value.
pub(super) fn constant_type(ty: &Option<TypeAnn>, value: &Node) -> Option<TypeAnn> {
    let Some(ty) = ty else {
        let int = matches!(value, Node::Lit(Literal::Int(_), _)).then_some(TypeAnn::ScalarI64);
        return int.or_else(|| variant_type(value));
    };
    let declared = resolve_active(ty);
    let holds = match (narrow_scalar_kind(&declared), value) {
        (Some(kind), Node::Lit(Literal::Int(n), _)) => apply_narrow_kind(*n, kind) == *n,
        _ => true,
    };
    holds.then_some(declared)
}

/// The type of each constant of `all`, its name with its declared type and its value. One without
/// a type that only names another constant has the type or enum of that one, which `other` gives by
/// key of the reader and the name; a constant of another module has it from `imported`, and a
/// number of one gives only its sign.
pub(crate) fn constant_types<'a>(
    all: impl Iterator<Item = (&'a String, &'a Option<TypeAnn>, &'a Node)>,
    other: &dyn Fn(&str, &str) -> String,
    imported: &dyn Fn(&str) -> Option<TypeAnn>,
) -> BTreeMap<String, Option<TypeAnn>> {
    let all: BTreeMap<_, _> = all
        .map(|(name, ty, value)| (name.clone(), (ty, value)))
        .collect();
    let mut found = BTreeMap::new();
    for (name, (ty, value)) in all.iter().filter(|(name, _)| !const_sign::is_variant(name)) {
        let mut of = constant_type(ty, value);
        let (mut reader, mut at) = (name.clone(), (*ty, *value));
        // A chain is at most as long as the list: a circle ends here, and the check refuses it.
        for _ in 0..all.len() {
            let (None, None, Some(next)) = (&of, at.0, named(at.1)) else {
                break;
            };
            reader = other(&reader, next);
            let Some(next_one) = all.get(&reader) else {
                of = imported(next).filter(|ty| int_of(ty).is_none());
                break;
            };
            at = *next_one;
            of = constant_type(at.0, at.1).filter(|ty| at.0.is_some() || int_of(ty).is_none());
        }
        let of_number = || const_sign::type_of(value, name, &all, other, imported);
        let of = of.or_else(|| ty.is_none().then(of_number).flatten());
        found.insert(name.clone(), of);
    }
    found
}

/// The enum of a constant that is a variant.
pub(crate) fn variant_type(value: &Node) -> Option<TypeAnn> {
    match value {
        Node::Paren(inner, _) => variant_type(inner),
        Node::Lit(Literal::Ident(path), _) => {
            let (owner, _) = path.rsplit_once("::")?;
            Some(TypeAnn::Named(owner.to_string()))
        }
        _ => None,
    }
}

/// The signature of a callee, as declared.
#[derive(Clone, Default)]
pub(in crate::eval) struct Declared {
    pub(crate) type_params: Vec<String>,
    pub(crate) params: Vec<TypeAnn>,
    pub(crate) ret: Option<TypeAnn>,
    /// A C function: `params` is empty, its arguments keep their own types.
    pub(crate) foreign: bool,
    /// The module of the declaration, where the engine knows it.
    pub(crate) owner: Option<String>,
}

impl Declared {
    /// Can a value of the type `owner` be the first argument, when this function is a generic
    /// one? One with another first parameter is not the method of a record of an import.
    pub(super) fn generic_takes(&self, owner: &str) -> bool {
        let of = match self.params.first() {
            Some(TypeAnn::Ref { target, .. }) => Some(&**target),
            of => of,
        };
        let bare = |name: &str| name.rsplit('.').next() == owner.rsplit('.').next();
        self.type_params.is_empty()
            || matches!(of, Some(TypeAnn::Named(n)) if self.type_params.contains(n) || bare(n))
    }

    /// The result of a call with arguments of `types`.
    pub(super) fn at(&self, types: &[Ty]) -> Ty {
        match &self.ret {
            Some(ret) if !self.type_params.is_empty() => {
                let given = generics::given(&self.type_params, &self.params, types);
                let _type_params = crate::eval::open_params::enter(&self.type_params);
                let ret = generics::replace(&resolve_active(ret), &self.type_params, &given);
                Ty::of(&ret)
            }
            Some(ret) => Ty::Is(resolve_active(ret)),
            None => Ty::No,
        }
    }
}

/// What 0.10.8 did with `u == LOW`, a constant below 0 beside an unsigned value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LowRead {
    /// It refused the comparison.
    Refused,
    /// It compared the numbers: no unsigned value is equal.
    Number,
    /// The same, for its check took a name for a constant by the first letter: it refused the comparison
    /// only in a function that another number below 0 brought to the check.
    Unseen,
    /// It compared the 64 bits: the largest `u64` is equal to -1.
    Bits,
}

/// The names of one engine. A lookup that finds no single declaration gives `None`.
pub(in crate::eval) trait Decls {
    fn callee(&self, name: &str, span: Span) -> Option<Declared>;
    /// The parameters of the callee, when it is a function of std and not one of the program.
    fn std_params(&self, name: &str, span: Span) -> Option<Vec<TypeAnn>>;
    /// `mindc test`, before the operands are ordered: the appends of std alone.
    fn appends_only(&self) -> bool {
        false
    }
    /// The free function of a method call (`h_find`); with `std` the one that a build links.
    fn method(&self, function: &str, std: bool) -> Option<Declared>;
    /// Is `function` a method of an `impl` of the program?
    fn of_impl(&self, _function: &str) -> bool {
        false
    }
    /// Is `found` the method `name` of the record `owner`, which has a field `name` too?
    fn hides_field(&self, (owner, _name): (&str, &str), found: &Declared) -> bool {
        is_method(&found.params, owner)
    }
    fn constant(&self, name: &str, span: Span) -> Option<TypeAnn>;
    /// Is the constant `name` written without a type and above `i64::MAX`?
    fn high_constant(&self, _name: &str) -> bool {
        false
    }
    /// Is the constant `name`, of this module or of an imported one, written below 0?
    fn low_constant(&self, _name: &str) -> bool {
        false
    }
    /// How release 0.10.8 read the constant `name`, a number below 0, beside an unsigned value.
    fn low_read(&self, _name: &str) -> LowRead {
        LowRead::Refused
    }
    /// Is the constant `name` a calculated number below 0 without a type? `u == NONE` compares its bits.
    fn compares_bits(&self, _name: &str) -> bool {
        false
    }
    /// Is `name` a constant of the module, with or without a declared type?
    fn is_constant(&self, _name: &str) -> bool {
        false
    }
    /// Is the name at `span` written with its module (`lib.K`)? The lowering has the complete name
    /// of such a constant in the AST already (`qualified_consts`).
    fn qualified(&self, _span: Span) -> bool {
        false
    }
    /// The number that a constant of the module is written with.
    fn number(&self, _name: &str) -> Option<i64> {
        None
    }
    /// The length of the literal of numbers that the constant `name` is written with: no list.
    fn literal(&self, _name: &str) -> Option<usize> {
        None
    }
    /// The code at `span` has no right lowering: `what` says why.
    fn refuse(&self, _span: Span, _what: &'static str) {}
    /// The variants that share their name with a function, when there is one (`variants`).
    fn shared(&self) -> Option<&Shared> {
        None
    }
    /// The constructors of the built-in enums that an enum of the program has too
    /// (`built_in_sums`). The evaluator reads such a bare name as the built-in one.
    fn doubled(&self) -> &BTreeSet<&'static str> {
        const { &BTreeSet::new() }
    }
    /// The enums of the program with the name of a built-in one here (`imported_sums`).
    fn imported_sums(&self) -> &[ImportedSum] {
        &[]
    }
    /// The complete name of the enum `name` of the module.
    fn enum_key(&self, name: &str) -> String {
        name.to_string()
    }
    /// The complete name of the enum that the call at `span` gives.
    fn returned_enum(&self, _callee: &str, _span: Span) -> Option<String> {
        None
    }
    /// Does the call at `span` name the module of its callee?
    fn names_module(&self, _callee: &str, _span: Span) -> bool {
        false
    }
    /// A value of another type stands at `span` where a boxed enum is wanted.
    fn enum_wanted(&self, _span: Span) {}
    /// The function that a generic callee is at arguments of `types`, in an engine that does not
    /// make one itself.
    fn instance(&self, _callee: &str, _span: Span, _types: &[Ty]) -> Option<String> {
        None
    }
    /// The module of the code that is typed now.
    fn owner(&self) -> Option<String>;
    fn schemas(&self) -> &Schemas;
    /// The sink for the types of the names at a loop, when a caller asks for them.
    fn names_at(&self) -> Option<&RefCell<NamesAt>> {
        None
    }

    /// Enter the scope of the function `name`, until the value drops.
    fn enter(&self, _name: &str) -> Option<Box<dyn Any>> {
        None
    }

    fn resolve(&self, ty: &TypeAnn) -> TypeAnn {
        resolve_active(ty)
    }

    fn field(&self, owner: &str, field: &str) -> Option<TypeAnn> {
        let (names, types) = self.schemas().fields(owner, self.owner().as_deref())?;
        let at = names.iter().position(|name| name == field)?;
        types.get(at).cloned()
    }

    /// Is `name` the struct `of` of std (`std.map.Map`), and not one of the program?
    fn is_std(&self, name: &str, of: &str) -> bool {
        let bare = of.rsplit('.').next().unwrap_or(of);
        let bundled = || bundled_struct_schema(bare).map(|(names, _)| names);
        let known = self.schemas().fields(bare, self.owner().as_deref());
        name == of
            || name == bare
                && self.schemas().is_open(bare)
                && known.is_none_or(|(names, _)| Some(&names) == bundled())
    }

    /// Is `name` a struct of the program? A string has its own methods in each engine.
    fn has_fields(&self, name: &str) -> bool {
        let schema = self.schemas().fields(name, self.owner().as_deref());
        // A `String` with other fields than the std record is the program's own struct.
        name != "string"
            && schema.is_some_and(|(names, types)| {
                let fields = names.iter().map(String::as_str).zip(&types);
                name != "String" || !std_string_fields(fields)
            })
    }

    fn payload(&self, path: &str) -> Option<(Vec<TypeAnn>, Vec<String>)> {
        let (types, names) = self.schemas().payload(path)?;
        Some((super::owners_types(path, &types), names))
    }

    /// Has an enum of the program a number that is not the tag of its variant?
    fn has_numbers(&self) -> bool {
        #[cfg(feature = "cross-module-imports")]
        if crate::ir::with_global_enums(|g| !g.qualified.numbers.is_empty()) {
            return true;
        }
        !self.schemas().numbers.is_empty()
    }

    /// The numbers of the variants of the enum `name`; empty when they are the tags.
    fn numbers(&self, name: &str) -> Numbers {
        #[cfg(feature = "cross-module-imports")]
        if let Some(scope) = self.owner() {
            let found = crate::ir::with_global_enums(|g| g.qualified.numbers_of(name, &scope));
            return found.unwrap_or_default();
        }
        numbers_of(&self.schemas().numbers, name)
    }

    /// The enum of the variant `bare`, written without its enum.
    fn enum_of(&self, bare: &str) -> Option<String> {
        #[cfg(feature = "cross-module-imports")]
        if let Some(scope) = self.owner() {
            return crate::ir::with_global_enums(|g| g.qualified.enum_of(bare, &scope));
        }
        let mut keys = self.schemas().numbers.keys();
        let owner = keys.find_map(|key| key.strip_suffix(bare)?.strip_suffix("::"))?;
        Some(owner.to_string())
    }

    /// The type of `path(args)` when `path` is the constructor of a variant.
    fn variant(&self, path: &str, types: &[Ty]) -> Ty {
        let first = || types.first().cloned().unwrap_or(Ty::No).ann();
        // A variant of a declared enum is that enum's, also when it is named `Ok` or `Some`.
        let own = path.rsplit_once("::");
        if let Some((name, _)) = own.filter(|_| self.schemas().declares(path)) {
            return Ty::Is(TypeAnn::Named(name.to_string()));
        }
        match path.rsplit("::").next() {
            Some("Some") => generic("Option", vec![first()]),
            Some("Ok") => generic("Result", vec![first(), Ty::No.ann()]),
            Some("Err") => generic("Result", vec![Ty::No.ann(), first()]),
            _ => match path.rsplit_once("::") {
                Some((name, _)) if self.payload(path).is_some() => {
                    Ty::Is(TypeAnn::Named(name.to_string()))
                }
                _ => Ty::No,
            },
        }
    }
}

/// The key of a variant -> its tag and its number, for the variants of an enum that has a number
/// other than the tag. An enum with a value in a variant has no cast (E2016) and stands not here.
pub(crate) type Numbers = BTreeMap<String, (i64, i64)>;

/// The variants of every enum of the bare name `name`: a type keeps the spelling of the module
/// that wrote it, and the tags of two enums of one name differ.
pub(crate) fn numbers_of(all: &Numbers, name: &str) -> Numbers {
    let mut found = all.clone();
    found.retain(|key, _| key.rsplit("::").nth(1) == Some(name));
    found
}

/// The numbers of the variants of `module`.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn numbers_in(module: &Module) -> Numbers {
    Schemas::new(module).numbers
}

type Fields = (Vec<String>, Vec<TypeAnn>);

/// The struct and enum declarations of a module, then those of its project.
pub(in crate::eval) struct Schemas {
    /// `None` when two declarations of the name disagree.
    structs: BTreeMap<String, Option<Fields>>,
    pub(super) payloads: BTreeMap<String, Fields>,
    pub(super) numbers: Numbers,
    /// The records that a merged module of std brings into the module of a test run.
    of_std: BTreeSet<String>,
}

impl Schemas {
    pub(crate) fn new(module: &Module) -> Self {
        let mut found = Schemas {
            structs: BTreeMap::new(),
            payloads: BTreeMap::new(),
            numbers: Numbers::new(),
            of_std: merged_records(&module.items),
        };
        found.add(&module.items);
        found
    }

    /// Does the program leave the record `name` to std?
    fn is_open(&self, name: &str) -> bool {
        !self.structs.contains_key(name) || self.of_std.contains(name)
    }

    fn add(&mut self, items: &[Node]) {
        for item in items {
            match item {
                Node::StructDef { name, fields, .. } => {
                    let names = fields.iter().map(|f| f.name.clone()).collect();
                    let schema = (names, fields.iter().map(|f| f.ty.clone()).collect());
                    let known = self.structs.entry(name.clone());
                    known
                        .and_modify(|old| {
                            if old.as_ref() != Some(&schema) {
                                *old = None;
                            }
                        })
                        .or_insert(Some(schema));
                }
                Node::EnumDef { name, variants, .. } => {
                    let numbered = (0..).zip(variants).any(|(tag, v)| v.number != tag)
                        && variants.iter().all(|v| v.payload.is_empty());
                    for (tag, variant) in (0..).zip(variants) {
                        let key = format!("{name}::{}", variant.name);
                        if numbered {
                            self.numbers.insert(key.clone(), (tag, variant.number));
                        }
                        let payload = (variant.field_names.clone(), variant.payload.clone());
                        self.payloads.insert(key, payload);
                    }
                }
                Node::Block { stmts, .. } => self.add(stmts),
                _ => {}
            }
        }
    }

    /// Does an enum of the program have a variant `name`?
    pub(in crate::eval) fn is_variant(&self, name: &str) -> bool {
        let short = |key: &String| key.rsplit("::").next() == Some(name);
        matches!(name, "None" | "Some" | "Ok" | "Err")
            || self.payloads.keys().any(short)
            || crate::ir::with_global_enums(|g| g.variant_tags.keys().any(short))
    }

    /// The variants `E::X` of the module.
    pub(super) fn variants(&self) -> impl Iterator<Item = &String> {
        self.payloads.keys()
    }

    /// The schema of `name`: the one that the module `owner` means, for a name with several layouts.
    pub(in crate::eval) fn fields(&self, name: &str, owner: Option<&str>) -> Option<Fields> {
        crate::ir::with_global_enums(|g| {
            let qualified = |key: &str| g.qualified_structs.get(key).cloned();
            let own = owner.map(|owner| crate::project::std_struct_schema::meant(g, owner, name));
            let own = own.as_deref().and_then(qualified);
            let found = own.or_else(|| qualified(name));
            let found = found.or_else(|| qualified(&format!("crate.{name}")));
            found
                .or_else(|| self.structs.get(name).cloned().flatten())
                .or_else(|| g.structs.get(name).cloned())
        })
    }

    /// Is `path` a variant of an enum of the module, or of the project without a built-in name?
    fn declares(&self, path: &str) -> bool {
        let built_in = path.starts_with("Result::") || path.starts_with("Option::");
        self.payloads.contains_key(path) || (!built_in && self.payload(path).is_some())
    }

    /// Is `name` a variant of an enum of the module or of its project?
    pub(super) fn names_variant(&self, name: &str) -> bool {
        let is = |key: &String| key.rsplit("::").next() == Some(name);
        self.payloads.keys().any(is)
            || crate::ir::with_global_enums(|g| {
                #[cfg(feature = "cross-module-imports")]
                if g.qualified.variant_tags.keys().any(is) {
                    return true;
                }
                g.variant_tags.keys().any(is)
            })
    }

    pub(in crate::eval) fn payload(&self, path: &str) -> Option<(Vec<TypeAnn>, Vec<String>)> {
        if let Some((names, types)) = self.payloads.get(path) {
            return Some((types.clone(), names.clone()));
        }
        crate::ir::with_global_enums(|g| {
            #[cfg(feature = "cross-module-imports")]
            if let Some(types) = g.qualified.payload_types.get(path) {
                let names = g.qualified.struct_field_names.get(path);
                return Some((types.clone(), names.cloned().unwrap_or_default()));
            }
            let types = g.payload_types.get(path)?;
            let names = g.struct_field_names.get(path).cloned();
            Some((types.clone(), names.unwrap_or_default()))
        })
    }
}
