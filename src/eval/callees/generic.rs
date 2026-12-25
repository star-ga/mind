// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The result of a call of a generic function at the records of its arguments, and whose function
//! a method means beside a function of the program with its name.

use std::collections::BTreeSet;

use super::{ACTIVE, Callee, Callees};
use crate::ast::{Module, Node, Span, TypeAnn};
use crate::eval::lower::generic_instance::substitute;
use crate::eval::string_record::std_method;

impl Callees {
    /// Has another module the function `name` that is a method of the record `owner`, which this
    /// module does not declare? For a record of std it is one that this module sees: a private
    /// function of another file is no method.
    pub(super) fn method_of_another(&self, owner: &str, name: &str) -> bool {
        let own =
            |of: &str| self.records.contains(of) || self.records.contains(&format!("enum {of}"));
        if std_method::of_std(owner, own) {
            let seen = self.functions.get(name);
            let seen = seen.filter(|found| !super::of_std(found));
            return seen.is_some_and(|found| super::is_method(&found.params, owner));
        }
        !self.records.contains(owner) && super::imported_method(name, owner)
    }

    /// [`Callees::returns`]; a generic result is read at the records of the arguments, which
    /// `record` gives by their number.
    pub(crate) fn returns_at(
        &self,
        callee: &str,
        span: Span,
        record: impl Fn(usize) -> Option<String>,
    ) -> Option<TypeAnn> {
        result_at(self.resolve(callee, span)?, record)
    }

    /// The same of the function `name` that a method call means: argument 0 is the receiver.
    pub(crate) fn method_returns_at(
        &self,
        name: &str,
        record: impl Fn(usize) -> Option<String>,
    ) -> Option<TypeAnn> {
        result_at(self.functions.get(name)?, record)
    }

    /// The function of std that `method` of a value of the type `owner` means, when the program
    /// has a function with the name that the method has as a call. Without such a function there
    /// is nothing to choose, and the answer is `None`.
    pub(crate) fn std_beside_own(&self, owner: &str, method: &str) -> Option<String> {
        let own = |name: &str| {
            self.records.contains(name) || self.records.contains(&format!("enum {name}"))
        };
        let function = std_method::meant(owner, method, own)?;
        let found = self.functions.get(&function);
        let of_program = found.is_some_and(|found| !super::of_std(&found));
        // The method of an `impl` of the program stands before the one of std.
        let of_impl = self.impls.contains(&function) && !std_method::stays(owner, method);
        (of_program && !of_impl).then_some(function)
    }

    /// The method of an `impl` of the program that `method` of a value of the type `owner` means,
    /// where std has a function of that name too. `array`, `map` and `set` are values of std.
    pub(crate) fn impl_meant(&self, owner: &str, method: &str) -> Option<String> {
        let own = |name: &str| {
            self.records.contains(name) || self.records.contains(&format!("enum {name}"))
        };
        let function = match owner {
            "array" | "map" | "set" => std_method::of_collection(owner, method)?,
            _ => std_method::meant(owner, method, own)?,
        };
        (self.impls.contains(&function) && !std_method::stays(owner, method)).then_some(function)
    }

    /// The declared result of the function of std that [`Callees::std_beside_own`] names; the
    /// inner `None` is one that std does not write. `None`: the method is the program's.
    pub(crate) fn std_result(&self, owner: &str, method: &str) -> Option<Option<TypeAnn>> {
        let function = self.std_beside_own(owner, method)?;
        Some(std_method::declared_result(&function))
    }

    /// The parameters of std of the function that [`Callees::std_beside_own`] names, as a call
    /// is judged; the inner `None` is one that std does not write. `None`: the program's.
    pub(crate) fn std_params_beside_own(
        &self,
        owner: &str,
        method: &str,
    ) -> Option<Option<Vec<Option<TypeAnn>>>> {
        let function = self.std_beside_own(owner, method)?;
        Some(std_method::judged(&function))
    }

    /// The number of values of the function of std that `owner.method(..)` means, where the call
    /// gives `given` others and only a file that this module does not see has a function of that
    /// name for them: the one of std would run with another number.
    pub(crate) fn std_count_beside_unseen(
        &self,
        owner: &str,
        method: &str,
        given: usize,
    ) -> Option<usize> {
        // A call on `set` or `array` has the name of no function of std.
        if matches!(owner, "set" | "array") {
            return None;
        }
        let own = |name: &str| {
            self.records.contains(name) || self.records.contains(&format!("enum {name}"))
        };
        let function = std_method::meant(owner, method, own)?;
        let found = self.functions.get(&function);
        let seen = found.is_some_and(|found| !super::of_std(&found));
        if seen || self.impls.contains(&function) {
            return None;
        }
        let std = std_method::count(&function)?;
        (std != given && super::program_has(&function, given)).then_some(std)
    }

    /// Does the function of this file with the name of `method`, beside the one of std, take a
    /// value of the type `owner` and then `given` values?
    pub(crate) fn own_takes(&self, owner: &str, method: &str, given: usize) -> bool {
        let function = self.std_beside_own(owner, method);
        let own = function.and_then(|name| self.functions.get(&name));
        own.is_some_and(|own| {
            own.local && own.params.len() == given + 1 && std_method::takes(owner, &own.params)
        })
    }

    /// The same of each method of a value of std, without a table: `own` says whether the
    /// module declares the type itself.
    pub(crate) fn std_params_of(
        owner: &str,
        method: &str,
        own: impl Fn(&str) -> bool,
    ) -> Option<Option<Vec<Option<TypeAnn>>>> {
        let function = std_method::meant(owner, method, own)?;
        Some(std_method::judged(&function))
    }
}

/// [`Callees::std_beside_own`] of the installed table.
pub(in crate::eval) fn std_beside_own(owner: &str, method: &str) -> Option<String> {
    ACTIVE.with(|active| active.borrow().std_beside_own(owner, method))
}

/// [`Callees::impl_meant`] of the installed table.
pub(in crate::eval) fn impl_meant(owner: &str, method: &str) -> Option<String> {
    ACTIVE.with(|active| active.borrow().impl_meant(owner, method))
}

/// [`Callees::std_result`] of the installed table.
pub(in crate::eval) fn std_result(owner: &str, method: &str) -> Option<Option<TypeAnn>> {
    ACTIVE.with(|active| active.borrow().std_result(owner, method))
}

fn result_at(found: Callee, record: impl Fn(usize) -> Option<String>) -> Option<TypeAnn> {
    let at = |name: &str| {
        if !found.type_params.iter().any(|tp| tp == name) {
            return None;
        }
        let mut params = found.params.iter();
        let at = params.position(|ty| matches!(ty, TypeAnn::Named(n) if n == name))?;
        record(at).map(TypeAnn::Named)
    };
    Some(substitute(&found.ret?, &at))
}

/// Is `item` the record `String` of std with its three fields, which the program writes itself? A
/// value of it is a text.
pub(super) fn text_again(item: &Node) -> bool {
    let Node::StructDef { name, fields, .. } = item else {
        return false;
    };
    let names = fields.iter().map(|field| field.name.as_str());
    name == "String" && names.eq(["addr", "len", "cap"])
}

/// The functions of the `impl` blocks of `module` for a type of std. A type of the program has
/// methods of its own, also under the name `vec`, `map` or `String`: a list, a map and a text of
/// std beside it keep the ones of std. Only the name that the block writes says the type:
/// `string_len` is of `impl P for string` and of `impl P for String`.
pub(crate) fn impls_for_std(module: &Module) -> BTreeSet<String> {
    let declares = |of: &str| {
        module.items.iter().any(|item| match item {
            Node::StructDef { name, .. } | Node::EnumDef { name, .. } => name == of,
            _ => false,
        })
    };
    let all = module.spelling.impl_functions.iter();
    let copy = module.items.iter().any(text_again);
    let is_std = |of: &str| !declares(of) && !std_method::declared_elsewhere(of);
    let of_std = all.filter(|(_, of)| copy && *of == "String" || is_std(of));
    of_std.map(|(function, _)| function.clone()).collect()
}

/// Is `String` an enum of the program, declared by the file (`records`) or by one that it sees? A
/// struct `String` has the rules of its fields.
pub(super) fn enum_text(records: &BTreeSet<String>) -> bool {
    let is_enum = || crate::ir::with_global_enums(|g| g.names.iter().any(|name| name == "String"));
    records.contains("enum String")
        || !records.contains("String") && std_method::declared_elsewhere("String") && is_enum()
}
