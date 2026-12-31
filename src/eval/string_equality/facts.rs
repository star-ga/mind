// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Declaration facts for typed string equality.
//!
//! A value is a string when its declared type says so: a `string`/`String`
//! literal, parameter, annotated binding, constant, call result, field or
//! element. A value whose type the pass cannot establish is [`Fact::Unknown`]:
//! it is never assumed not to be a string, because a string compared as an
//! integer compares handles and reports equal text as unequal. The
//! interpreter and every lowering read the same facts, so a comparison is
//! byte-wise on every backend or refused on every backend.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::ast::{EnumVariant, FnDefData, Module, Node, Param, TypeAnn};
use crate::eval::type_aliases::LocalTypeAliases;

use super::borders::plain;
use super::kinds::{Aside, By, Family, Num};
use super::slots::{
    Contradicted, contradicts, holds_local, holds_str, is_null, is_record, may_be_str,
    stores_nothing,
};
use super::written_numbers::note_number_given;

use imported::Imported;

mod closures;
mod constants;
pub(super) mod enums;
mod imported;
mod payloads;
pub(super) mod typed;

/// What the pass knows about one value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Fact {
    /// A `string`/`String` record.
    Str(Aside<By>),
    /// A record of the named struct.
    Record(String),
    /// A value of the named enum with a value in a variant: the address of a record, also
    /// where another path gives a number.
    Boxed(String),
    /// An `array<T>`, `[T; N]`, `&[T]`, `set<T>` or tensor; the fact is what one element is (`Never`
    /// for a tensor and `bytes`), beside it whether the type has no length: `+` adds two addresses.
    Elems(Box<Fact>, Aside<bool>),
    /// A `map<K, V>`; the fact is what one value is, and beside it what one key is.
    Map(Box<Fact>, Aside<Box<Fact>>),
    /// A tuple: one fact per position.
    Tuple(Vec<Fact>, Aside<By>),
    /// An `Option<T>` or `Result<T, E>`: the fact of the `Some` / `Ok`
    /// payload, then of the `Err` payload ([`Fact::Never`] where there is
    /// none).
    Sum(Box<Fact>, Box<Fact>, Aside<(Family, By)>),
    /// A value of an enum, none of whose variants holds a value.
    Enum(Units, Aside<By>),
    /// A `Vec<T>`: the record of `std.vec`, and what one element is.
    Vec(Box<Fact>),
    /// A pointer or a function value; the fact is what a call of it gives.
    Pointer(Box<Fact>),
    /// A number, a bool or unit.
    NotStr(Aside<(Num, By)>),
    /// A value of a type parameter that the calls give two enums. It is refused as [`Fact::Mixed`]
    /// is, but for `==` and `!=` with a value of one enum: its variant is that one or it is not.
    Enums,
    /// A value that has one type on one path and another type on another one, no string: the names
    /// of the records among them.
    Mixed(BTreeSet<String>),
    /// An expression that produces no value (`return`, `break`, `continue`).
    Never,
    /// A value whose type the pass did not establish: it may be a string,
    /// so it compares as one may, and storing it stores one that may be.
    Unknown,
    /// A value of a type parameter: it may be anything, a string included. It
    /// compares like [`Fact::Unknown`], and storing it stores a value that may
    /// be a string. Its operators are decided by what the calls give it (see
    /// [`super::slots::Contradicted::learned`]).
    Any,
    /// A value that holds a string on some path: one branch or assignment is
    /// a string, or a string is stored into its declared non-string slot. It
    /// compares like [`Fact::Unknown`], and storing it stores a string.
    MaybeStr,
}

/// An enum, none of whose variants holds a value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Units {
    pub(super) name: String,
    /// The number that the first variant runs as, and how many variants there are; `None` when a
    /// written number is not the place of its variant. The first one runs as 0, but in a project
    /// where two modules declare an enum of this name.
    pub(super) run: Option<(i64, i64)>,
}

/// The equality class of one operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Class {
    Str,
    /// An integer literal: a handle compared with it is a null or sentinel test.
    IntLiteral,
    /// A value whose type is known and is not a string.
    NotStr,
    /// A value whose type is not known.
    Unknown,
}

/// The equality class of a value with fact `fact`.
pub(super) fn fact_class(fact: &Fact) -> Class {
    match fact {
        Fact::Str(_) => Class::Str,
        Fact::Unknown | Fact::MaybeStr | Fact::Any => Class::Unknown,
        // Two tuples of one element are equal when their elements are.
        Fact::Tuple(parts, _) if parts.len() == 1 => fact_class(&parts[0]),
        Fact::Record(_)
        | Fact::Boxed(_)
        | Fact::Elems(_, _)
        | Fact::Map(..)
        | Fact::Tuple(..)
        | Fact::Sum(..)
        | Fact::Enum(..)
        | Fact::Vec(_)
        | Fact::Pointer(_)
        | Fact::Enums
        | Fact::Mixed(_)
        | Fact::NotStr(_)
        | Fact::Never => Class::NotStr,
    }
}

/// Is `fact` the handle of a `Vec`: with a written element type, or the record that std gives?
pub(super) fn is_vec(fact: &Fact) -> bool {
    match fact {
        Fact::Vec(_) => true,
        Fact::Record(owner) => owner.rsplit('.').next() == Some("Vec"),
        _ => false,
    }
}

/// The fact of a value that is either `a` or `b`, joined part by part. Two
/// facts of different shapes prove nothing, except that the value may hold
/// a string when either may hold one.
pub(super) fn join(a: Fact, b: Fact) -> Fact {
    let (a, b) = if a.is_elsewhere() { (b, a) } else { (a, b) };
    if b.is_elsewhere() && a != Fact::Never {
        return a;
    }
    let none = |fact: &Fact| matches!(fact.num(), Num::NoValue(_));
    let path = none(&a) != none(&b) && a != Fact::Never && b != Fact::Never;
    let by = (a.by().join(b.by())).max(if path { By::Path } else { By::Itself });
    let parts = |a: Box<Fact>, b: Box<Fact>| Box::new(join(*a, *b));
    match (a, b) {
        (Fact::Never, other) | (other, Fact::Never) => other,
        (Fact::NotStr(a), Fact::NotStr(b)) => Fact::number(a.0.0.join(b.0.0)),
        (Fact::Elems(a, l), Fact::Elems(b, m)) => Fact::Elems(parts(a, b), Aside(l.0 || m.0)),
        (Fact::Map(a, k), Fact::Map(b, l)) => Fact::Map(parts(a, b), Aside(parts(k.0, l.0))),
        (Fact::Vec(a), Fact::Vec(b)) => Fact::Vec(parts(a, b)),
        (Fact::Pointer(a), Fact::Pointer(b)) => Fact::Pointer(parts(a, b)),
        (Fact::Tuple(a, _), Fact::Tuple(b, _)) if a.len() == b.len() => {
            Fact::tuple(a.into_iter().zip(b).map(|(a, b)| join(a, b)))
        }
        (Fact::Sum(a, e, family), Fact::Sum(b, f, other)) => {
            Fact::sum(join(*a, *b), join(*e, *f), family.0.0.join(other.0.0))
        }
        (a, b) if a == b => a,
        // The number 0 beside a `Vec` handle is "no Vec".
        (Fact::NotStr(zero), list) | (list, Fact::NotStr(zero))
            if zero.0.0 == Num::Literal(0, 0) && is_vec(&list) =>
        {
            list
        }
        // A path without a value, or with a written unit, takes nothing away from the other one.
        (Fact::Tuple(p, _), v) | (v, Fact::Tuple(p, _)) if p.is_empty() => join(Fact::UNIT, v),
        (Fact::NotStr(_), one) | (one, Fact::NotStr(_)) if path && is_record(&one) => one,
        // On one path the value is the address of the record: it is no number.
        (Fact::NotStr(_), boxed @ Fact::Boxed(_)) | (boxed @ Fact::Boxed(_), Fact::NotStr(_)) => {
            boxed
        }
        (a, b) if may_be_str(&a) || may_be_str(&b) => Fact::MaybeStr,
        (a, b) if holds_str(&a) || holds_str(&b) => Fact::Unknown,
        // An address that a program counts on, or its null.
        (Fact::NotStr(_), address) | (address, Fact::NotStr(_)) if !is_record(&address) => {
            match address {
                Fact::Enum(..) if path => address,
                Fact::Enum(..) if plain(&address).is_none() => Fact::Mixed(BTreeSet::new()),
                _ => Fact::NUMBER,
            }
        }
        (Fact::Enums, Fact::Enum(..)) | (Fact::Enum(..), Fact::Enums) => Fact::Enums,
        // Two plain enums are two numbers.
        (a, b) if plain(&a).is_some() && plain(&b).is_some() => Fact::NUMBER,
        (a, b) => super::elements::unseen::of_two(a, b),
    }
    .marked(by)
}

/// The facts of the `n` parts of a value with `fact` destructured as a tuple
/// (`let (a, b) = v`, a tuple pattern). A part of a value that may hold a
/// string may be one; a part of a value whose shape is not known is unknown.
pub(super) fn tuple_parts(fact: Fact, n: usize) -> Vec<Fact> {
    match fact {
        Fact::Tuple(facts, _) if facts.len() == n => facts,
        Fact::MaybeStr | Fact::Any => vec![fact; n],
        _ => vec![Fact::Unknown; n],
    }
}

/// One name in scope: the fact of its value and, for a local binding, where it is bound.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Bound {
    pub(super) fact: Fact,
    /// The binding site ([`site`]) and whether its type is declared (an
    /// annotated `let` or a parameter); `None` for a name an assignment
    /// cannot store into here (a capture or a module-level binding).
    pub(super) site: Option<(usize, bool)>,
    /// For a parameter, the fact of its declared type, whatever is stored into it: lowering picks
    /// a method on it by that type. For another name, see [`Decls::let_says`].
    pub(super) shape: Option<Fact>,
}

/// Facts in scope, shared copy-on-write: a statement's sub-walks clone the
/// pointer, and only a binding that changes a fact copies the map.
pub(super) type Env = Rc<BTreeMap<String, Bound>>;

/// The identity of the binding whose name is `name`: the address of the
/// name in the analysed AST (a `let`, a tuple `let` position, a parameter, a
/// loop variable or a pattern binding), stable while the module is analysed.
pub(super) fn site(name: &String) -> usize {
    name as *const String as usize
}

/// The prefix of the record of the names that a closure keeps (`closures`).
pub(super) const CLOSURE_RECORD: &str = "__clenv_";

/// The key of what the calls give the type parameter `name` of the function `owner`, in
/// [`Contradicted::learned`], and with no owner the name that the body binds it to.
pub(super) fn generic(owner: &str, name: &str) -> String {
    format!("{owner}<{name}>")
}

/// The name a declaration is keyed by: its source name, without the owner
/// `mindc test` qualifies the items of its merged module with, so calls and
/// the project summary, which use source names, find it.
pub(super) fn fn_key(name: &str) -> &str {
    crate::eval::module_bindings::symbol_display_name(name)
}

/// Record `value` for `name`; two declarations that disagree prove nothing.
fn merge<T: PartialEq>(map: &mut BTreeMap<String, Option<T>>, name: &str, value: Option<T>) {
    match map.get_mut(name) {
        Some(slot) if *slot != value => *slot = None,
        Some(_) => {}
        None => {
            map.insert(name.to_string(), value);
        }
    }
}

/// The payload of one enum variant.
pub(super) struct Payload {
    /// `Enum::Variant`, the key of [`Contradicted::payloads`].
    pub(super) key: String,
    pub(super) types: Vec<TypeAnn>,
    /// The field names of a struct variant, by position.
    pub(super) names: Vec<String>,
}

/// A callee's declared result.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Ret {
    /// No declared result type and no value returned.
    Unit,
    Ty(TypeAnn),
    /// The result type is this type parameter.
    Generic(String),
    /// No declared result type, but the body returns a value (`mindc check`
    /// accepts `return <value>` with no `->`).
    Undeclared,
    /// No declared result type and no visible body (an imported
    /// declaration): the result may be anything.
    Invisible,
    /// The body returns a string through a non-string result type, or with no result type.
    Stored(Box<Ret>),
}

impl Ret {
    pub(super) fn of(ret: Option<&TypeAnn>, type_params: &[String]) -> Self {
        match ret {
            None => Ret::Unit,
            Some(TypeAnn::Named(n)) if type_params.contains(n) => Ret::Generic(generic("", n)),
            Some(ty) => Ret::Ty(typed::opened(ty, type_params)),
        }
    }
}

/// Function name → declared parameter types (`None` when two declarations disagree).
pub(super) type Fns = BTreeMap<String, Option<Vec<TypeAnn>>>;

/// Declarations visible to the comparisons of one module, collected once.
pub(super) struct Decls {
    pub(super) aliases: LocalTypeAliases,
    /// Callee name → declared result; `None` when two declarations disagree.
    pub(super) returns: BTreeMap<String, Option<Ret>>,
    /// Function → its name with its module in front.
    owners: BTreeMap<String, String>,
    /// Local function → declared parameter types; `None` when two declarations disagree.
    pub(super) params: BTreeMap<String, Option<Vec<TypeAnn>>>,
    /// Extern function → declared parameter types ([`Self::opaque`] knows every callee whose body
    /// this module does not analyse).
    pub(super) opaque_params: BTreeMap<String, Vec<TypeAnn>>,
    /// Imported and bundled std callees, after local ones, as lowering
    /// registers `IRModule::fn_signatures`: a local definition shadows them.
    imported: Imported,
    /// Slots whose declaration a stored value contradicts (empty until the
    /// first walk has recorded them, except for the slots the other modules
    /// of a project build store into).
    pub(super) contradicted: Contradicted,
    /// Every function the modules of the active project build declare (see
    /// [`super::project`]); empty outside a project build of several modules.
    pub(super) project_fns: std::sync::Arc<Fns>,
    /// The functions of an import with the name of one of std (see `methods`).
    pub(super) shown_std: BTreeSet<String>,
    pub(super) impls: BTreeSet<String>,
    /// The project functions whose own module refuses something in them, and its code.
    pub(super) project_refusing: std::sync::Arc<BTreeMap<String, &'static str>>,
    /// The fact of each `const` the modules of the project build declare, for a name this module
    /// reads but does not declare (see [`super::project`]).
    pub(super) project_consts: std::sync::Arc<BTreeMap<String, Fact>>,
    /// The span of each `lib.K` -> `lib`: the parser folds it to the name `K`.
    pub(super) qualifiers: BTreeMap<(usize, usize), String>,
    /// The span of each `true` and `false` (1 and 0 in the tree), and `kinds::fixed_numbers`.
    pub(super) bools: BTreeSet<(usize, usize)>,
    pub(super) fixed: super::kinds::fixed_numbers::Fixed,
    /// The arms of a `match` on 0 or 1 (see `kinds::bits`).
    pub(super) bits: BTreeSet<usize>,
    /// The constants of the module and of its functions (see [`constants`]).
    constants: constants::Constants,
    /// The records of the closures (see [`closures::environments`]).
    closures: BTreeSet<String>,
    /// Values at a place of another type (see [`super::borders`]), by their span.
    pub(super) misplaced: std::cell::RefCell<BTreeMap<(usize, usize), super::Refused>>,
    /// Records of another layout (see `elements::element_reads`).
    pub(super) records: super::elements::element_reads::Records,
    /// The numbers beside a float whose place may be a float (`kinds::two_kinds`).
    pub(super) beside_floats: std::cell::RefCell<super::kinds::two_kinds::BesideFloats>,
    /// The nodes that are the address of a load, a store or a free (see [`super::borders`]).
    pub(super) addresses: std::cell::RefCell<BTreeSet<usize>>,
    /// The locals whose first value is an array of literals: with a number above `i64::MAX`, and cut.
    pub(super) tables: std::cell::RefCell<BTreeMap<usize, super::tables::Known>>,
    /// The parameters whose type has another name than its number (see [`super::members`]).
    pub(super) written: std::cell::RefCell<BTreeMap<usize, String>>,
    /// The stores of a number into a local that starts as an enum value (`Contradicted::number_ways`).
    pub(super) sure_numbers: std::cell::RefCell<BTreeSet<(usize, usize, bool)>>,
    /// What this walk finds for [`Contradicted::unfit`].
    pub(super) unfit: std::cell::RefCell<BTreeSet<String>>,
    /// What this walk finds for [`Contradicted::kept`].
    pub(super) kept: std::cell::RefCell<BTreeSet<(String, bool)>>,
    /// The numbers of the variants in patterns for an integer (see [`super::written_numbers`]).
    pub(super) pattern_numbers: std::cell::RefCell<super::written_numbers::Numbers>,
    /// Every function the interpreter's merged module defines, by source name (empty for a build):
    /// a method on a string desugars to the `string_<method>` call only where one runs.
    pub(super) supplied: Rc<BTreeSet<String>>,
    pub(super) structs: BTreeMap<String, Option<Vec<(String, TypeAnn)>>>,
    /// `Some`, `Ok` and `Err` where the module sees a function of that name (see [`Self::sum_fns`]).
    pub(super) variant_fns: BTreeSet<&'static str>,
    /// Module-local enum name → its variants.
    pub(super) enums: BTreeMap<String, Vec<EnumVariant>>,
    /// Module-level `const` and `let` names → the fact of their value.
    consts: BTreeMap<String, Option<Fact>>,
    /// The `const` names with an integer that the source gives → that number.
    numbers: BTreeMap<String, i64>,
}

impl Decls {
    /// The declarations of `items`, the items of `module` one analysis
    /// decides, starting from the stores the other modules of its project
    /// build make (see [`super::project`]).
    pub(super) fn new(module: &Module, items: &[&Node]) -> Self {
        #[cfg(feature = "cross-module-imports")]
        if let Some(project) = super::project::current() {
            let fns = project.fns.clone();
            let mut decls = Self::seeded_items(module, items, fns, project.current_seed());
            decls.project_refusing = project.refusing.clone();
            decls.project_consts = project.consts.clone();
            return decls;
        }
        Self::seeded_items(module, items, Default::default(), Contradicted::default())
    }

    /// The declarations of `module`, with `contradicted` already recorded
    /// and the functions of the other modules of its project build.
    pub(super) fn seeded(
        module: &Module,
        project_fns: std::sync::Arc<Fns>,
        contradicted: Contradicted,
    ) -> Self {
        let items: Vec<&Node> = module.items.iter().collect();
        Self::seeded_items(module, &items, project_fns, contradicted)
    }

    /// As [`Self::seeded`], for the `items` of `module` only: its imports
    /// and type aliases still come from the whole module.
    pub(super) fn seeded_items(
        module: &Module,
        items: &[&Node],
        project_fns: std::sync::Arc<Fns>,
        contradicted: Contradicted,
    ) -> Self {
        let mut decls = Self {
            aliases: LocalTypeAliases::new(&module.items),
            returns: BTreeMap::new(),
            owners: BTreeMap::new(),
            params: BTreeMap::new(),
            opaque_params: BTreeMap::new(),
            imported: Imported::of(module),
            contradicted,
            project_fns,
            shown_std: super::methods::shown_std(module),
            impls: crate::eval::callees::impls_for_std(module),
            project_refusing: Default::default(),
            project_consts: Default::default(),
            qualifiers: enums::qualifiers(module),
            bools: enums::bools(module),
            fixed: super::kinds::fixed_numbers::of(module),
            bits: super::kinds::bits::arms(module),
            constants: constants::Constants::of(module),
            closures: closures::environments(module),
            misplaced: Default::default(),
            records: Default::default(),
            beside_floats: Default::default(),
            unfit: Default::default(),
            sure_numbers: Default::default(),
            kept: Default::default(),
            pattern_numbers: Default::default(),
            tables: Default::default(),
            written: Default::default(),
            addresses: Default::default(),
            supplied: Default::default(),
            structs: BTreeMap::new(),
            variant_fns: BTreeSet::new(),
            enums: BTreeMap::new(),
            consts: BTreeMap::new(),
            numbers: enums::const_numbers(module),
        };
        let here = super::segments::entry_owner().unwrap_or_default();
        let mut globals = Vec::new();
        let mut pending: Vec<&Node> = items.to_vec();
        while let Some(item) = pending.pop() {
            match item {
                Node::FnDef(fd, _) => {
                    let ret = match &fd.ret_type {
                        None if typed::returns_value(&fd.body) => Ret::Undeclared,
                        ret => Ret::of(ret.as_ref(), &fd.type_params),
                    };
                    let name = fn_key(&fd.name);
                    merge(&mut decls.returns, name, Some(ret));
                    decls.owners.insert(name.into(), format!("{here}.{name}"));
                    let open = |p: &Param| typed::opened(&p.ty, &fd.type_params);
                    let types = fd.params.iter().map(open).collect();
                    merge(&mut decls.params, name, Some(types));
                }
                Node::ExternBlock { fns, .. } => {
                    for f in fns {
                        merge(
                            &mut decls.returns,
                            &f.name,
                            Some(Ret::of(f.ret_type.as_ref(), &[])),
                        );
                        let types = f.params.iter().map(|p| p.ty.clone()).collect();
                        decls.opaque_params.insert(f.name.clone(), types);
                    }
                }
                Node::StructDef { name, fields, .. } => {
                    let fields = fields.iter().map(|f| (f.name.clone(), f.ty.clone()));
                    merge(&mut decls.structs, name, Some(fields.collect()));
                }
                Node::EnumDef { name, variants, .. } => {
                    payloads::also(decls.enums.entry(name.clone()).or_default(), variants);
                }
                Node::Const { .. } | Node::Let { .. } | Node::ExternConst { .. } => {
                    globals.push(item);
                }
                Node::Block { stmts, .. } => pending.extend(stmts),
                _ => {}
            }
        }
        decls.linked_fns();
        // A module-level binding is visible in every function body; its fact
        // is computed once every type it may name is registered.
        // A constant may read one below it: read all of them again until no fact changes.
        let empty = Env::default();
        for _ in 0..=globals.len() {
            let before = std::mem::take(&mut decls.consts);
            let consts = decls.const_facts(&globals, before.clone(), &empty);
            decls.consts = consts;
            if decls.consts == before {
                break;
            }
        }
        decls.variant_fns = decls.sum_fns(module);
        decls
    }

    pub(super) fn field_ty(&self, owner: &str, field: &str) -> Option<TypeAnn> {
        let find = |fields: &[(String, TypeAnn)]| {
            fields
                .iter()
                .find(|(name, _)| name == field)
                .map(|(_, ty)| ty.clone())
        };
        match self.structs.get(owner) {
            Some(local) => local.as_deref().and_then(find),
            None => {
                let ty = crate::ir::with_global_enums(|g| {
                    let (names, types) = g
                        .structs
                        .get(owner)
                        .or_else(|| g.qualified_structs.get(owner))?;
                    let at = names.iter().position(|name| name == field)?;
                    types.get(at).cloned()
                })?;
                Some(self.type_from(&ty, owner))
            }
        }
    }

    /// The type of each field of the struct `owner`, in their order.
    pub(super) fn field_types(&self, owner: &str) -> Option<Vec<TypeAnn>> {
        match self.structs.get(owner) {
            Some(local) => {
                let types = |fields: &Vec<(String, TypeAnn)>| {
                    fields.iter().map(|(_, ty)| ty.clone()).collect()
                };
                local.as_ref().map(types)
            }
            None => crate::ir::with_global_enums(|g| {
                let known = g.structs.get(owner);
                let known = known.or_else(|| g.qualified_structs.get(owner));
                known.map(|(_, types)| types.clone())
            }),
        }
    }

    /// The fact of field `field` of struct `owner`, when declared.
    pub(super) fn declared_field_fact(&self, owner: &str, field: &str) -> Option<Fact> {
        let ty = self.field_ty(owner, field)?;
        let stored = self
            .contradicted
            .fields
            .get(super::slots::struct_key(owner));
        if owner.starts_with(CLOSURE_RECORD) {
            // The record of a closure declares each field as an `i64`.
            let kept = self.contradicted.learned.get(&format!("{owner}.{field}"));
            return Some(kept.cloned().unwrap_or(Fact::Never));
        }
        let fact = self.typed_fact(&ty);
        if stored.is_some_and(|fields| fields.contains(field)) {
            return Some(fact.maybe());
        }
        Some(fact)
    }

    /// Every struct (local or registered) that declares a field `field`.
    pub(super) fn structs_with_field(&self, field: &str) -> Vec<String> {
        let mut owners: Vec<String> = self
            .structs
            .iter()
            .filter(|(_, fields)| {
                fields
                    .as_ref()
                    .is_some_and(|fields| fields.iter().any(|(name, _)| name == field))
            })
            .map(|(owner, _)| owner.clone())
            .collect();
        crate::ir::with_global_enums(|g| {
            for (owner, (names, _)) in g.structs.iter().chain(g.qualified_structs.iter()) {
                if names.iter().any(|name| name == field) && !owners.contains(owner) {
                    owners.push(owner.clone());
                }
            }
        });
        owners
    }

    /// Whether `name` is the string record here: not a `String` that the module declares with
    /// other fields.
    pub(super) fn names_string(&self, name: &str) -> bool {
        let std_layout = |fields: &Vec<(String, TypeAnn)>| {
            super::std_string_fields(fields.iter().map(|(n, t)| (n.as_str(), t)))
        };
        let own = match self.structs.get(name) {
            Some(local) => !local.as_ref().is_some_and(std_layout),
            None if self.enums.contains_key(name) => true,
            None => super::text_keys::foreign_string(name),
        };
        super::classify::is_string_record(name) && !own
    }

    pub(super) fn knows_struct(&self, name: &str) -> bool {
        match self.structs.get(name) {
            Some(local) => local.is_some(),
            None => crate::ir::with_global_enums(|g| {
                g.structs.contains_key(name) || g.qualified_structs.contains_key(name)
            }),
        }
    }

    /// Is `name` a struct that is known and declares no field?
    pub(super) fn has_no_field(&self, name: &str) -> bool {
        match self.structs.get(name) {
            Some(local) => local.as_ref().is_some_and(Vec::is_empty),
            None => crate::ir::with_global_enums(|g| {
                let known = g
                    .structs
                    .get(name)
                    .or_else(|| g.qualified_structs.get(name));
                known.is_some_and(|(fields, _)| fields.is_empty())
            }),
        }
    }

    /// A callee's declared result. A module-local declaration wins over an
    /// imported one; an ambiguous or invisible name proves nothing.
    pub(super) fn call_ret(&self, callee: &str) -> Option<Ret> {
        // This also covers a function of another module of the project that
        // returns a string through its result: the project summary records
        // it under the name the project build's calls use (see
        // [`super::project`]).
        let declared = self.declared_ret(callee).flatten();
        let bare = super::slots::struct_key(callee);
        if self.contradicted.returns.contains(bare) {
            let declared = declared.unwrap_or(Ret::Undeclared);
            return Some(Ret::Stored(Box::new(declared)));
        }
        declared
    }

    /// The name of the project function that `callee` calls (`provider.eqh`, or a bare imported
    /// `eqh`), when another module declares it.
    pub(super) fn project_fn<'c>(&self, callee: &'c str) -> Option<&'c str> {
        let name = super::written_numbers::tail(callee);
        let local = matches!(self.params.get(callee), Some(Some(_)));
        (!local && self.project_fns.contains_key(name)).then_some(name)
    }

    /// The project function of another module that `callee` calls, when that module refuses a
    /// comparison in it: the project does not build, so the call is refused where it is checked.
    pub(super) fn refusing_project_fn<'c>(
        &self,
        callee: &'c str,
        env: &Env,
    ) -> Option<(&'c str, &'static str)> {
        if holds_local(env, callee) {
            return None;
        }
        let name = self.project_fn(callee)?;
        Some((name, self.project_refusing.get(name)?))
    }

    /// The fact a module-level binding's declaration gives it, when `name`
    /// is one and its declarations agree.
    pub(super) fn global_declared(&self, name: &str) -> Option<Fact> {
        self.consts.get(name).cloned().flatten()
    }

    /// Bind `name` as `bound`. Every binding is recorded, so a name with no
    /// entry is never a local of unknown type mistaken for a constant.
    fn bind_bound(&self, env: &mut Env, name: &str, bound: Bound) {
        if env.get(name) != Some(&bound) {
            Rc::make_mut(env).insert(name.to_string(), bound);
        }
    }

    /// Bind the local binding `name` (see [`site`]), whose initial value has
    /// `fact`, as every store into it leaves it (see [`Self::local_fact`]).
    pub(super) fn bind_site(
        &self,
        env: &mut Env,
        name: &String,
        fact: Fact,
        declared: bool,
        shape: Option<Fact>,
    ) {
        let at = site(name);
        if !declared {
            self.note_first(at, &fact);
        }
        let fact = self.local_fact(at, fact, declared).settled();
        let shape = shape.map(|says| self.unplaced(at, says));
        let site = Some((at, declared));
        self.bind_bound(env, name, Bound { fact, site, shape });
    }

    /// The fact of the local binding at `site` whose initial value has
    /// `fact`, after every assignment a walk recorded (see
    /// `Decls::record_local_assign`): a declared binding keeps its declared
    /// fact unless an assignment contradicts the declaration, and an
    /// unannotated one keeps its fact only while every assigned value has
    /// the same fact. Each assigned value is read in its own scope, with the
    /// binding holding the fact the previous walk gave it, so the module is
    /// walked again until no binding changes.
    pub(super) fn local_fact(&self, site: usize, fact: Fact, declared: bool) -> Fact {
        let fact = self.unplaced(site, fact);
        match self.contradicted.locals.get(&site) {
            None => fact,
            Some(_) if declared && fact.num() != Num::Address => fact.maybe(),
            Some(list) if self.takes_stores(site, &fact, list) => list.clone(),
            Some(assigned) => join(fact, assigned.clone()),
        }
    }

    /// Whether storing `value` where `declared` is declared contradicts the
    /// declaration (see [`contradicts`]). The null handle `0` is a valid
    /// value of a `string` slot, and an empty literal one of a list or a map.
    pub(super) fn stores_contradiction(&self, declared: &Fact, value: &Node, env: &Env) -> bool {
        if *declared == Fact::STR && is_null(value) {
            return false;
        }
        let fact = self.value_for(declared, value, env);
        self.place_stored(declared, &fact, value, env);
        !stores_nothing(declared, value) && contradicts(declared, &fact)
    }

    /// Bind a declaration's parameters over `env`. `owner` names the function
    /// they belong to (`None` for a closure): a parameter some call in the
    /// module gives a value its declaration does not hold is not proven to
    /// hold what is declared. A parameter of a type parameter of the function
    /// (`type_params`) may hold anything.
    pub(super) fn param_env(
        &self,
        mut env: Env,
        params: &[Param],
        owner: Option<&str>,
        type_params: &[String],
    ) -> Env {
        let stored = owner.and_then(|name| self.contradicted.params.get(name));
        for name in type_params {
            let key = owner.map_or(String::new(), |owner| generic(&self.keyed(owner), name));
            let learned = |key: &str| self.contradicted.learned.get(key).cloned();
            let others = learned(&typed::others(&key));
            note_number_given(&mut env, others.as_ref());
            let fact = match (learned(&key), learned(&typed::enums(&key))) {
                (None, None) => Fact::Any,
                (None, Some(Fact::Mixed(_) | Fact::NotStr(_)))
                | (Some(Fact::NotStr(_)), Some(_)) => Fact::Enums,
                (Some(one), None) | (None, Some(one)) => one,
                (Some(record), Some(plain)) => join(record, plain),
            };
            let fact = match others {
                // The tag of an enum without values compares as a number does.
                Some(Fact::NotStr(_)) if plain(&fact).is_some() => fact,
                Some(_) => fact.marked(By::Parameter),
                None => fact,
            };
            let (site, shape) = (None, None);
            self.bind_bound(&mut env, &generic("", name), Bound { fact, site, shape });
        }
        for (index, param) in params.iter().enumerate() {
            let declared = self.fact_in(&param.ty, &env);
            let typed = if stored.is_some_and(|at| at.contains(&index)) {
                declared.clone().maybe()
            } else {
                declared.clone()
            };
            self.note_written(param, &declared);
            self.bind_site(&mut env, &param.name, typed, true, Some(declared));
            self.note_whole(&mut env, &param.name, Some(&param.ty), (None, None));
        }
        self.mark_mixed(env, owner, params, type_params)
    }

    pub(super) fn fn_env(&self, fd: &FnDefData) -> Env {
        let owner = Some(fn_key(&fd.name));
        self.param_env(Env::default(), &fd.params, owner, &fd.type_params)
    }
}
