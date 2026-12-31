// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Callees whose body this module does not analyse, and what a call hands to them (see
//! [`super::flows`]).

use std::collections::BTreeSet;

use crate::ast::{Node, Span, TypeAnn};
use crate::project::link_names;
use crate::test::std_import_fns::std_link_set::AMBIENT_STD;

use super::RefusedKind;
use super::borders::refused;
use super::elements::type_names::Judge;
use super::elements::{is_element, stores_element};
use super::facts::{Decls, Env, Fact, Ret};
use super::kinds::SCALAR_NAMES;
use super::slots::{Contradicted, holds_local, holds_str};
use super::truths::is_bool;
use super::written_numbers::{only_reads, tail};

/// The prefix of compiler intrinsics.
pub(super) const INTRINSIC_PREFIX: &str = "__mind_";

/// The intrinsic that stores a 64-bit value, and the one that loads it back.
const RAW_STORE: &str = "__mind_store_i64";
pub(super) const RAW_LOAD: &str = "__mind_load_i64";

/// The function of std that reads one byte of a text, and what is said of a list there.
const BYTE_READ: &str = "string_get_byte";
const LIST_AS_TEXT: &str = "a text here, and this is a list of numbers with eight bytes for each \
                            one: read an element of it, `b[i]`";

/// The entry of the function `symbol` of `owner`. No source writes it, and it has no `.`, so no
/// reader of the part behind a module name takes it for a function of the program.
fn linked_key(symbol: &str, owner: &str) -> String {
    format!("{symbol}#{owner}").replace('.', ":")
}

impl Decls {
    /// Enter the declarations of each function that a call of this module means in place of a
    /// function of the same name (`link_names`); the lowering reads the same ones.
    pub(super) fn linked_fns(&mut self) {
        for (symbol, owner, (params, ret)) in link_names::contested_fns() {
            let key = linked_key(&symbol, &owner);
            let ret = ret.map_or(Ret::Invisible, |ty| Ret::of(Some(&ty), &[]));
            self.returns.insert(key.clone(), Some(ret));
            self.opaque_params.insert(key, params);
        }
    }

    /// The name under which the declarations of the callee of the call at `span` are read, when
    /// that is not `callee` as written: `lib.name`, or its entry in [`Self::linked_fns`] where
    /// the program has a function of the name and the call means one of std. The functions of
    /// `std.vec`, `std.map` and `std.string` stay under their names: the rules for their elements
    /// read them.
    pub(super) fn called(&self, callee: &str, span: Span) -> Option<String> {
        let shared = self.params.contains_key(callee) || self.project_fn(callee).is_some();
        let of_std = |(owner, _): &(String, _)| {
            owner.starts_with("std.") && !AMBIENT_STD.contains(&owner.as_str())
        };
        if let Some((owner, _)) =
            link_names::declared(callee, span).filter(|found| of_std(found) && shared)
        {
            let symbol = link_names::call(callee.to_string(), callee, span);
            let key = linked_key(&symbol, &owner);
            if self.opaque_params.contains_key(&key) {
                return Some(key);
            }
        }
        self.qualified(callee, span)
    }

    /// Whether `callee` is not a function this module analyses: not a local
    /// binding (a closure value), not a local function with one declaration,
    /// not a variant constructor.
    pub(super) fn is_opaque(&self, callee: &str, env: &Env) -> bool {
        !holds_local(env, callee)
            && !matches!(self.params.get(callee), Some(Some(_)))
            && !self.is_variant(callee)
    }

    /// The declared parameter types of opaque `callee`, when declared.
    pub(super) fn opaque_types(&self, callee: &str) -> Option<Vec<TypeAnn>> {
        self.opaque(callee).or_else(|| self.opaque(tail(callee)))
    }

    /// The record types opaque `callee`'s declaration names (parameters and
    /// result, other than scalars and strings): what it can keep a value in.
    /// Read off the declaration, not the arguments, so the answer does not
    /// depend on which records this module's registry knows.
    pub(super) fn callee_records(&self, callee: &str) -> BTreeSet<String> {
        let ret = match self.call_ret(callee) {
            Some(Ret::Ty(ty)) => Some(ty),
            _ => None,
        };
        let params = self.opaque_types(callee).unwrap_or_default();
        self.records_named(params.iter().chain(ret.as_ref()))
    }

    /// The record types among `types`, other than scalars and strings.
    pub(super) fn records_named<'t>(
        &self,
        types: impl Iterator<Item = &'t TypeAnn>,
    ) -> BTreeSet<String> {
        let mut records = BTreeSet::new();
        for ty in types {
            let mut ty = self.resolve(ty);
            while let TypeAnn::Ref { target, .. } = ty {
                ty = self.resolve(&target);
            }
            if let TypeAnn::Named(name) = ty {
                let scalar = SCALAR_NAMES.contains(&name.as_str());
                if !scalar && name != "string" && name != "String" {
                    records.insert(name);
                }
            }
        }
        records
    }

    /// Record a call to an opaque callee (see [`Self::is_opaque`]) that is
    /// handed a value that may be a string ([`holds_str`], so also a value
    /// whose type the pass did not establish) through a parameter not
    /// declared `string`: by the record types its declaration names, or as a
    /// raw store when it names none. Of the compiler intrinsics only the
    /// 64-bit store keeps a value whole for a later load to give back.
    pub(super) fn escape_flows(
        &self,
        callee: &str,
        args: &[&Node],
        env: &Env,
        out: &mut Contradicted,
    ) {
        if callee.starts_with(INTRINSIC_PREFIX) {
            self.note_load(callee);
            let stores = callee.starts_with("__mind_store_");
            let value = stores.then(|| args.get(1)).flatten();
            if let Some(fact) = value.map(|v| self.value_fact(v, env)) {
                self.note_kept(&fact);
                out.escaped_raw |= callee == RAW_STORE && holds_str(&fact);
            }
            return;
        }
        self.note_store(callee, args, env, out);
        let types = self.opaque_types(callee);
        // `println(s)` writes the text and keeps nothing.
        if types.is_none()
            && !self.params.contains_key(callee)
            && crate::type_checker::resolve::io_calls::is_name(callee)
        {
            return;
        }
        if self.hands_over_str(types.as_deref(), args, env) {
            out.escaped(self.callee_records(callee));
        }
    }

    /// Does `args` hold a value that may be a string where the declared `types` do not keep it?
    pub(super) fn hands_over_str(
        &self,
        types: Option<&[TypeAnn]>,
        args: &[&Node],
        env: &Env,
    ) -> bool {
        args.iter().enumerate().any(|(index, arg)| {
            // A string or record parameter (`string_len(s: String)`,
            // `vec_get(v: Vec, i)`) keeps no handle as an integer.
            let declared = types.and_then(|types| types.get(index));
            let kept = declared.is_none_or(|ty| !self.names_record(ty));
            kept && holds_str(&self.value_fact(arg, env))
        })
    }

    /// Place each argument in the type that the opaque `callee` declares for it.
    pub(super) fn place_handed(
        &self,
        callee: &str,
        types: &[TypeAnn],
        args: &[&Node],
        facts: &[Fact],
        env: &Env,
    ) {
        for (at, ((ty, arg), fact)) in types.iter().zip(args).zip(facts).enumerate() {
            // A function of std that keeps a value in an `i64` gives it back in one.
            let declared = self.typed_fact(ty);
            let stored = self.stored_by_std(callee, at, args, facts, env);
            if stores_element(callee, at) {
                self.note_kept(fact);
                self.note_element(&facts[0], fact);
            }
            if !only_reads(callee) {
                self.note_open(&declared, fact);
            }
            let kept = declared.is_number()
                && (matches!(fact, Fact::Record(_))
                    || matches!(fact, Fact::Boxed(_))
                        && self.keeps_any(callee, at, args, facts, env)
                    || is_element(callee, at, &facts[0], fact));
            if self.refuses_other_type(&declared, (arg, fact), env, Judge::Kinds) {
                continue;
            }
            // An element of a list has eight bytes, and this function reads one.
            if at == 0 && tail(callee) == BYTE_READ && self.is_table(arg, env) {
                self.report(refused(RefusedKind::Type, arg.span(), LIST_AS_TEXT.into()));
                continue;
            }
            if !stored && !kept {
                match self.written_element(callee, at, args, facts, env) {
                    Some(element) => {
                        self.stores_beside(args[0], element, arg, env);
                        self.warns_unnamed(fact, arg);
                    }
                    None => {
                        // The argument of a C function keeps the rule of the call.
                        if self.opaque_params.contains_key(callee) {
                            self.place_payload(&declared, arg, env);
                            self.fits_word(&declared, fact, arg, env);
                        } else {
                            self.fits(&declared, fact, arg, env);
                        }
                        // A list of std keeps a `bool` as an integer.
                        if is_bool(&declared) {
                            self.truth_place(&declared, fact, arg);
                        }
                    }
                }
            }
        }
    }

    /// The element type that the call of std `callee` stores its argument `at` as, where that is
    /// a tuple or a tagged value and the collection has a written type: it is judged by that type,
    /// as `push` judges it, not as the number that the function of std takes.
    fn written_element<'f>(
        &self,
        callee: &str,
        at: usize,
        args: &[&Node],
        facts: &'f [Fact],
        env: &Env,
    ) -> Option<&'f Fact> {
        let name = callee.rsplit_once('.').map_or(callee, |(_, tail)| tail);
        let stores = matches!((name, at), ("vec_push", 1) | ("vec_set" | "map_insert", 2));
        if !stores || !matches!(facts.get(at), Some(Fact::Tuple(..) | Fact::Sum(..))) {
            return None;
        }
        self.written_type(args.first()?, env)?;
        match facts.first()? {
            Fact::Elems(element, _) | Fact::Vec(element) | Fact::Map(element, _) => Some(element),
            _ => None,
        }
    }

    /// Whether `ty` names a string or a record type (not a scalar, a
    /// collection, a tensor or a type of unknown shape): a parameter of that
    /// type does not keep an integer handle.
    fn names_record(&self, ty: &TypeAnn) -> bool {
        let mut ty = self.resolve(ty);
        while let TypeAnn::Ref { target, .. } = ty {
            ty = self.resolve(&target);
        }
        matches!(ty, TypeAnn::Named(name) if !SCALAR_NAMES.contains(&name.as_str()))
    }
}
