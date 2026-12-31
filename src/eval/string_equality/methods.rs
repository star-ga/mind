// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `value.name()` on a record that has a field `name` and a method `name`: the call is the method.

use std::collections::BTreeSet;

use super::RefusedKind;
use super::borders::refused;
use super::facts::{Decls, Env, Fact};
use super::parts::is_unit;
use super::slots::Contradicted;
use crate::ast::{Literal, Module, Node, TypeAnn};
use crate::eval::callees::is_method;
use crate::eval::string_record::std_method;

fn in_std() -> bool {
    let path = crate::qualified_enums::current_module_path();
    path.is_some_and(|path| path.trim_start_matches("crate.").starts_with("std."))
}

/// The names of functions of std that a module of the program gives to `module` by an import.
#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
pub(super) fn shown_std(module: &Module) -> BTreeSet<String> {
    use crate::project::active_module_table::imported_shows;
    use crate::test::std_import_fns::std_link_set::runtime_support_exports;

    let import = |item: &&Node| matches!(item, Node::Import { .. } | Node::Block { .. });
    let imports: Vec<Node> = module.items.iter().filter(import).cloned().collect();
    if imports.is_empty() || in_std() {
        return BTreeSet::new();
    }
    let std = runtime_support_exports().iter();
    let shown = std.filter(|name| imported_shows(&imports, name));
    shown.map(|name| name.to_string()).collect()
}

#[cfg(not(all(feature = "std-surface", feature = "cross-module-imports")))]
pub(super) fn shown_std(_module: &Module) -> BTreeSet<String> {
    BTreeSet::new()
}

/// Has the module a function of its own, or of an import, with the name of one of std? A method
/// call alone is a reason to look at the module then.
#[cfg(feature = "std-surface")]
pub(super) fn hides_std(module: &Module) -> bool {
    use crate::test::std_import_fns::std_link_set::runtime_support_exports;

    if in_std() {
        return false;
    }
    let std = runtime_support_exports();
    let own = |item: &Node| matches!(item, Node::FnDef(fd, _) if std.contains(fd.name.as_str()));
    module.items.iter().any(own) || !shown_std(module).is_empty()
}

#[cfg(not(feature = "std-surface"))]
pub(super) fn hides_std(_module: &Module) -> bool {
    false
}

impl Decls {
    /// Does the module declare an enum or a struct of the name `name` itself?
    fn declares_type(&self, name: &str) -> bool {
        let struct_of_its_own =
            self.structs.contains_key(name) && !(name == "String" && self.names_string(name));
        self.enums.contains_key(name) || struct_of_its_own
    }

    /// The function of std that `method` of a value of the type `name` means: none where an `impl`
    /// of the program gives the method.
    /// `of_std` says that the value is known to be a text or a list of std, whatever `name` is.
    fn std_meant(&self, name: &str, method: &str, of_std: bool) -> Option<String> {
        let function = match of_std {
            true => std_method::of_collection(name, method)?,
            false => std_method::meant(name, method, |n| self.declares_type(n))?,
        };
        let of_impl = self.impls.contains(&function) && !std_method::stays(name, method);
        (!of_impl).then_some(function)
    }

    /// The function of this file that `method` of a value of std with `args` means: the one of std
    /// with its name takes another number of values. The type check lets the same calls through.
    pub(super) fn own_of_other_number(
        &self,
        of: &Fact,
        method: &str,
        args: &[Node],
    ) -> Option<String> {
        let kind = match of {
            Fact::Str(_) => "string",
            Fact::Elems(element, _) if **element != Fact::Never => "array",
            Fact::Vec(_) => "array",
            Fact::Map(..) => "map",
            _ => return None,
        };
        let function = self.std_meant(kind, method, true)?;
        let own = self.params.get(&function)?.as_ref()?;
        let other = std_method::count(&function)? != own.len() && own.len() == args.len() + 1;
        let first = own.first().map(|of| self.aliases.resolve(of));
        (other && std_method::takes(kind, first.as_slice())).then_some(function)
    }

    /// The method of an `impl` of the program that `method` of a list or a map means.
    pub(super) fn impl_of_list(&self, of: &Fact, method: &str) -> Option<String> {
        let kind = match of {
            Fact::Elems(element, _) if **element != Fact::Never => "array",
            Fact::Vec(_) => "array",
            Fact::Map(..) => "map",
            _ => return None,
        };
        let method = if method == "length" { "len" } else { method };
        let function = std_method::of_collection(kind, method)?;
        (self.impls.contains(&function) && !std_method::stays(kind, method)).then_some(function)
    }

    /// The function of std that `receiver.method(..)` means where the program has a function with
    /// the name that the method has as a call. `of_receiver` is the fact of `receiver`. Every
    /// place that looks up the function of a method asks here first.
    pub(super) fn std_beside_own(
        &self,
        receiver: &Node,
        of_receiver: &Fact,
        method: &str,
        env: &Env,
    ) -> Option<String> {
        let (name, of_std): (&str, bool) = match of_receiver {
            Fact::Str(_) => ("string", true),
            Fact::Record(owner) | Fact::Boxed(owner) => (owner, false),
            Fact::Vec(_) => ("array", true),
            // A static call on the type name of the strings.
            Fact::Unknown | Fact::Any => match receiver {
                Node::Lit(Literal::Ident(name), _)
                    if !env.contains_key(name) && (name == "string" || name == "String") =>
                {
                    (name, false)
                }
                _ => return None,
            },
            _ => return None,
        };
        let function = self.std_meant(name, method, of_std)?;
        let own = self.params.contains_key(&function) || self.project_fns.contains_key(&function);
        own.then_some(function)
    }

    /// The fact of `receiver.method(..)` when it means a function of std beside a function of the
    /// program: the result is the one that std declares, not the one of that function.
    pub(super) fn std_method_fact(
        &self,
        receiver: &Node,
        of_receiver: &Fact,
        method: &str,
        env: &Env,
    ) -> Option<Fact> {
        let function = self.std_beside_own(receiver, of_receiver, method, env)?;
        Some(match std_method::declared_result(&function) {
            Some(ty) => {
                let fact = self.typed_fact(&ty);
                // As without that function: a string handed over earlier may come back.
                let number = fact == Fact::NUMBER && !is_unit(&fact);
                match number && self.std_returns_escaped(&function) {
                    true => Fact::MaybeStr,
                    false => fact,
                }
            }
            // The one result of the runtime's own functions that is known here.
            None if method == "trim" => Fact::STR,
            None => Fact::Unknown,
        })
    }

    /// The record types that the declaration of std of `function` names.
    fn std_records(&self, function: &str) -> BTreeSet<String> {
        let (params, result) = std_method::declared(function).unwrap_or_default();
        self.records_named(params.iter().chain(result.as_ref()))
    }

    /// [`Decls::returns_escaped`] of the function of std `function`, by the declaration of std.
    pub(super) fn std_returns_escaped(&self, function: &str) -> bool {
        let c = &self.contradicted;
        c.escaped_raw || !self.std_records(function).is_disjoint(&c.escaped_records)
    }

    /// [`Decls::escape_flows`] of the function of std `function`, by the declaration of std.
    pub(super) fn std_escape_flows(
        &self,
        function: &str,
        args: &[&Node],
        env: &Env,
        out: &mut Contradicted,
    ) {
        self.note_store(function, args, env, out);
        let declared = std_method::declared(function);
        let types = declared.as_ref().map(|(params, _)| params.as_slice());
        if self.hands_over_str(types, args, env) {
            out.escaped(self.std_records(function));
        }
    }

    /// What a method that means `function` of std hands to it, where the program has a function
    /// of the same name: nothing is given to the parameters of that one.
    pub(super) fn std_call_flows(
        &self,
        function: &str,
        args: &[&Node],
        env: &Env,
        out: &mut Contradicted,
    ) {
        let facts: Vec<Fact> = args.iter().map(|arg| self.value_fact(arg, env)).collect();
        let (types, _) = std_method::declared(function).unwrap_or_default();
        self.place_handed(function, &types, args, &facts, env);
        self.std_escape_flows(function, args, env, out);
    }

    /// Does the record `owner` have a method `method` whose result is not what its field of that
    /// name holds? With an equal fact it makes no difference which of the two the call reads.
    pub(super) fn has_method_over_field(&self, owner: &str, method: &str) -> bool {
        // A record of std has its fields and the methods of std only.
        if self.std_meant(owner, method, false).is_some() {
            return false;
        }
        let (function, params) = self.method_params(owner, method);
        let types = params.iter().flatten().map(|ty| self.resolve(ty));
        let result = self
            .call_ret(&function)
            .map(|ret| self.ret_fact(&ret, &function));
        let field = self.declared_field_fact(owner, method);
        let equal = matches!((&result, &field), (Some(a), Some(b)) if a.is_exactly(b));
        is_method(&types.collect::<Vec<TypeAnn>>(), owner) && !equal
    }

    /// The function with the name of a method `method` of `owner`, and its parameters.
    fn method_params(&self, owner: &str, method: &str) -> (String, Option<Vec<TypeAnn>>) {
        let bare = owner.rsplit('.').next().unwrap_or(owner);
        let function = format!("{}_{method}", bare.to_lowercase());
        let mut params = self.params.get(&function).cloned().flatten();
        // Another module can have a record of the same name, with a method of its own.
        if params.is_none() && !self.structs.contains_key(owner) {
            params = self.opaque(&function);
        }
        (function, params)
    }

    /// Does the record `owner` have a method `method`, of std or of the program?
    fn has_method(&self, owner: &str, method: &str) -> bool {
        let of_std = || std_method::meant(owner, method, |n| self.declares_type(n)).is_some();
        let (_, params) = self.method_params(owner, method);
        let types: Vec<TypeAnn> = params.iter().flatten().map(|ty| self.resolve(ty)).collect();
        is_method(&types, owner) || of_std()
    }

    /// The function with the name of a method `method` of `owner` that takes no such record.
    fn function_beside(&self, owner: &str, method: &str) -> Option<String> {
        // A record of std has its fields and the methods of std only.
        if self.std_meant(owner, method, false).is_some() {
            return None;
        }
        let (function, params) = self.method_params(owner, method);
        let types: Vec<TypeAnn> = params?.iter().map(|ty| self.resolve(ty)).collect();
        (!is_method(&types, owner)).then_some(function)
    }

    /// Warn at a call that reads a field where the function with the name of the method takes no
    /// such record. Once for each call.
    fn warn_field_call(&self, receiver: &Node, owner: &str, method: &str) {
        let Some(function) = self.function_beside(owner, method) else {
            return;
        };
        let owner = owner.rsplit('.').next().unwrap_or(owner);
        let value = match receiver {
            Node::Lit(Literal::Ident(name), _) => name.as_str(),
            _ => "value",
        };
        let text = format!(
            "the call reads the field `{method}` of `{owner}`; `{function}` is not called; write \
             `{value}.{method}` for the field or `{function}(..)` for the function"
        );
        let at = receiver.span();
        let warning = refused(
            RefusedKind::Said(crate::diagnostics::NARROWING_CODE),
            at,
            text,
        );
        // The key is reversed, so this warning never hides a refusal at the same place.
        let at = (at.end(), at.start());
        self.misplaced.borrow_mut().entry(at).or_insert(warning);
    }

    /// Warn at a call `receiver.method(args)` that means the method of std where this file has a
    /// function with its name and as many values: that function is not called. Once for each call.
    pub(super) fn warn_std_call(
        &self,
        receiver: &Node,
        of_receiver: &Fact,
        method: &str,
        args: &[Node],
        env: &Env,
    ) {
        // The function that the lowering calls has one name for two words.
        let word = match (of_receiver, method) {
            (_, "length") => "len",
            (Fact::Map(..), "contains" | "has") => "contains_key",
            _ => method,
        };
        let on = |kind: &str, of_std| self.std_meant(kind, word, of_std);
        let of_type = match receiver {
            Node::Lit(Literal::Ident(name), _) if !env.contains_key(name) => {
                Some(name).filter(|name| matches!(name.as_str(), "String" | "string"))
            }
            _ => None,
        };
        let function = match of_receiver {
            _ if of_type.is_some() => of_type.and_then(|name| on(name, false)),
            Fact::Elems(_, _) => on("array", true),
            Fact::Map(..) => on("map", true),
            _ => self.std_beside_own(receiver, of_receiver, word, env),
        };
        let here = |name: &String| self.params.contains_key(name);
        let Some(function) = function.filter(|name| here(name) || self.shown_std.contains(name))
        else {
            return;
        };
        let of = if here(&function) {
            "this file"
        } else {
            "an import"
        };
        let given = args.len() + usize::from(of_type.is_none());
        let wants = std_method::declared(&function).map(|(params, _)| params.len());
        if in_std() || wants.is_some_and(|wants| wants != given) {
            return;
        }
        let text = format!(
            "`.{method}` means the method of std here; `{function}` of {of} is not called; \
             write `{function}(..)` for it"
        );
        let at = receiver.span();
        let warning = refused(
            RefusedKind::Said(crate::diagnostics::NARROWING_CODE),
            at,
            text,
        );
        let at = (at.end(), at.start());
        self.misplaced.borrow_mut().entry(at).or_insert(warning);
    }

    /// [`Self::method_callee`] for the values that a method call hands over. `q.name()` reads the
    /// field `name` of `q` where that field holds a record, an `Option` or a `Result`, and
    /// `{q}_name` is no method of `q` or one that gives back that field. Lowering calls no
    /// function there, so nothing is handed over. The same for each other field where no `{q}_name`
    /// of any file takes such a record; a text there keeps its report, as nothing else names its
    /// address.
    pub(super) fn flow_callee(
        &self,
        receiver: &Node,
        of_receiver: &Fact,
        method: &str,
        args: &[Node],
        env: &Env,
    ) -> Option<String> {
        if let Fact::Record(owner) = of_receiver {
            if args.is_empty() && self.reads_record_field(owner, method) {
                self.warn_field_call(receiver, owner, method);
                return None;
            }
            let field = self.declared_field_fact(owner, method);
            let kept = |field: Fact| {
                field.is_number()
                    || matches!(field, Fact::Enum(..) | Fact::Boxed(_) | Fact::Tuple(..))
                    || matches!(field, Fact::Elems(_, _) | Fact::Map(..) | Fact::Vec(_))
            };
            let read = args.is_empty() && field.is_some_and(kept);
            if read && !self.has_method(owner, method) {
                return None;
            }
        }
        self.method_callee(receiver, of_receiver, method, env)
    }

    /// Is `value.name()` on the record `owner` the read of its field `name`, a record or an
    /// `Option` / `Result`?
    pub(super) fn reads_record_field(&self, owner: &str, name: &str) -> bool {
        let field = self.declared_field_fact(owner, name);
        let held = matches!(field, Some(Fact::Record(_) | Fact::Sum(..)));
        held && !self.has_method_over_field(owner, name)
    }
}
