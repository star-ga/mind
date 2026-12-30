// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call and a method call: the types that their arguments and their result have.

use super::decls::Declared;
use super::keyed::TO_FLOAT;
use super::ty::{Int, Ty, callable, element, parts_of_ref, payload};
use super::{Engine, Origin, Typer};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::string_record::std_method;
use crate::type_checker::qualified_imports::has_module;

pub(crate) mod number_calls;

/// The type of a closure that is not yet a record: its part is the result.
pub(super) const CLOSURE: &str = "|";

impl Typer<'_> {
    pub(super) fn call(&mut self, node: &mut Node, want: Option<&TypeAnn>) -> Ty {
        let Node::Call { callee, args, span } = node else {
            return Ty::No;
        };
        let at = *span;
        if callee == "__mind_string_eq" {
            args.iter_mut().for_each(|arg| drop(self.whole(arg)));
            return Ty::No;
        }
        if callee == TO_FLOAT && self.engine == Engine::Lowering {
            args.iter_mut().for_each(|arg| drop(self.expr(arg)));
            return Ty::Is(TypeAnn::ScalarF64);
        }
        // A value is not called: only a closure hides a function of its name.
        let bound = self.bound(callee).is_some_and(|b| callable(&b.ty)) && !has_module(*span);
        if !bound {
            self.name_variant(callee, args, *span, want);
        }
        let found = (!bound).then(|| self.decls.callee(callee, *span)).flatten();
        let wants = self.argument_types(callee, found.as_ref(), want);
        let made: Vec<_> = args.iter().map(|arg| self.made(arg)).collect();
        let types = self.arguments((callee, found.as_ref()), args, &wants);
        if bound {
            return match self.bound(callee).map(|bound| &bound.ty) {
                Some(Ty::Is(TypeAnn::Generic { args, .. })) => Ty::of(&args[0]),
                _ => Ty::No,
            };
        }
        let found = found.or_else(|| self.number_call(callee, args, &types, *span));
        // A load or another word of the machine is an `i64`: it takes no width from the operand
        // beside it. The names with a float or a conversion keep their own rules.
        if found.is_none()
            && crate::intrinsics::std_surface_intrinsic_arity(callee).is_some()
            && !["f32", "f64", "conv"]
                .iter()
                .any(|part| callee.contains(part))
        {
            return Ty::Is(TypeAnn::ScalarI64);
        }
        let Some(found) = found else {
            let (payload, _) = self.decls.payload(callee).unwrap_or_default();
            for (arg, place) in args.iter_mut().zip(&payload) {
                self.part(arg, place);
            }
            return self.decls.variant(callee, &types);
        };
        self.unheld_arguments(&found, args, &types, &made);
        self.payload_arguments(args, &found.params);
        // `vec_push(v, (43,))`: an integer slot of `std` takes the element.
        for ((arg, ty), param) in args.iter_mut().zip(&types).zip(&found.params) {
            if Ty::of(param).int().is_some() {
                self.whole_of(arg, ty.clone());
            }
        }
        for ((arg, ty), place) in args.iter_mut().zip(&types).zip(&found.params) {
            self.fill_place(arg, ty, &self.argument_place(&found, place));
        }
        self.stored_by_call(&found, callee, &types, args);
        if !found.foreign && found.params.len() != args.len() {
            let what = "call with a wrong number of arguments";
            self.decls.refuse(*span, what);
        }
        self.by_text(&found, callee, &types);
        if let Some(ty) = self.vec_call(callee, &found, &types) {
            return ty;
        }
        let Some(ret) = &found.ret else {
            return Ty::No;
        };
        if found.type_params.is_empty() {
            // An enum whose name two modules have is known by its complete name only.
            let owned = self.decls.returned_enum(callee, *span);
            if let Some(key) = owned.filter(|key| key.contains("::")) {
                return Ty::Is(TypeAnn::Named(key));
            }
            let ty = Ty::Is(self.decls.resolve(ret));
            // The evaluator's stand-in for a C function gives 64 bits: keep the declared width,
            // as the C call of a build does. A C call gives its `u64` as a signed word, so the
            // sign stands beside it too.
            let cut = self.engine == Engine::Evaluator
                && matches!(ty.int(), Some(Int::Narrow(_) | Int::Half(_)));
            let unsigned = self.engine != Engine::Updates && ty.int() == Some(Int::U64);
            if found.foreign && (cut || unsigned) {
                if let Ty::Is(ann) = &ty {
                    self.cast(node, ann);
                }
            }
            return ty;
        }
        // A generic function runs at the type of its arguments.
        for (arg, ty) in args.iter_mut().zip(&types) {
            if let (Some(Int::U64 | Int::Half(_) | Int::Narrow(_)), Ty::Is(ann)) = (ty.int(), ty) {
                if !matches!(arg, Node::As { .. }) {
                    self.cast(arg, ann);
                }
            }
        }
        if self.engine != Engine::Updates {
            if let Some(name) = self.decls.instance(callee, *span, &types) {
                // The name of an instance is complete: no import binding of the call applies.
                (*callee, *span) = (name, Span::new(0, 0));
                self.changed = true;
                // No declaration has this name, so the type of the result stands beside it.
                if let ty @ Ty::Is(ann) = &found.at(&types) {
                    if ty.int().is_some() {
                        self.cast(node, ann);
                    }
                }
            }
        }
        self.compiled(at, &found, &types)
    }

    /// The result of a call of `found` at `types`. No declaration has the type of this one, and
    /// the back end holds a result of 32 bits in 32 bits (`is_half`).
    fn compiled(&mut self, span: Span, found: &Declared, types: &[Ty]) -> Ty {
        let ty = found.at(types);
        if matches!(ty.int(), Some(Int::Half(_))) && !found.foreign {
            self.halves.insert(span);
        }
        ty
    }

    /// Is the value of `owner.method(..)` the collection itself? It is with the `vec_push` and the
    /// `map_insert` of std; a function of the program with that name says what it gives.
    fn gives_itself(&self, owner: &Ty, method: &str) -> bool {
        let Ty::Is(TypeAnn::Generic { name, .. }) = owner else {
            return false;
        };
        let (function, record) = match (name.as_str(), method) {
            ("array", "push") => ("vec_push", "Vec"),
            ("map", "insert") | ("set", "insert" | "add") => ("map_insert", "Map"),
            _ => return false,
        };
        let gives = |found: Declared| match found.ret {
            Some(TypeAnn::Named(ret)) => ret.rsplit('.').next() == Some(record),
            _ => false,
        };
        self.method_of(name, function).is_none_or(gives)
    }

    /// The function that a method call on a value of the type `name` calls as `function`.
    pub(super) fn method_of(&self, name: &str, function: &str) -> Option<Declared> {
        self.decls.method(function, self.of_std(name))
    }

    /// Is `name` the type of a string, a vector or a map of std? A method of such a value means
    /// the function of std.
    pub(super) fn of_std(&self, name: &str) -> bool {
        std_method::of_std(name, |name| {
            let record = match name {
                "array" | "map" | "set" => self.decls.has_fields(name),
                _ => !self.decls.is_std(name, &format!("std.{name}")),
            };
            let of = |key: &String| key.split_once("::").is_some_and(|(of, _)| of == name);
            record || self.decls.schemas().payloads.keys().any(of)
        })
    }

    /// The method call `node` on a value of `owner` that means the function `function` of the
    /// program. The evaluator reads it as the call by its name. A call by name that no line of
    /// the source holds would mean std in a build, so the lowering keeps the method and reads
    /// the function from a mark: no source name holds a `#`.
    fn own_call(&mut self, node: &mut Node, owner: Ty, function: String) -> Ty {
        let Node::MethodCall {
            receiver,
            method,
            args,
            span,
        } = node
        else {
            return Ty::No;
        };
        if self.engine == Engine::Evaluator {
            let (callee, span) = (function, *span);
            let receiver = std::mem::replace(&mut **receiver, Node::Lit(Literal::Int(0), span));
            let args = std::iter::once(receiver).chain(args.drain(..)).collect();
            *node = Node::Call { callee, args, span };
            self.changed = true;
            return self.call(node, None);
        }
        let Some(found) = self.decls.method(&function, false) else {
            return Ty::No;
        };
        let span = *span;
        let args = args.iter_mut().zip(found.params.iter().skip(1));
        let given = args.map(|(arg, param)| {
            self.lend(arg);
            self.at(arg, Some(param))
        });
        let full: Vec<Ty> = std::iter::once(owner).chain(given).collect();
        if self.engine == Engine::Lowering && !method.starts_with('#') {
            *method = format!("#{function}");
            self.changed = true;
        }
        let ty = self.compiled(span, &found, &full);
        self.half_result(span, &found, ty)
    }

    /// The result `ty` of the method call at `at` that calls `found`: one of 32 bits is a value of
    /// 32 bits in the back end too (`is_half`).
    fn half_result(&mut self, at: Span, found: &Declared, ty: Ty) -> Ty {
        if !found.foreign && matches!(ty.int(), Some(Int::Half(_))) {
            self.mixed.half_methods.insert(at);
        }
        ty
    }

    /// The call of a function on the name of its type, as `S.find(1)`: each argument has the type
    /// of its parameter, and the result the declared one.
    fn type_call(
        &mut self,
        receiver: &Node,
        method: &str,
        (args, span): (&mut [Node], Span),
    ) -> Option<Ty> {
        let Node::Lit(Literal::Ident(name), _) = receiver else {
            return None;
        };
        if self.bound(name).is_some() || !self.decls.has_fields(name) {
            return None;
        }
        let function = format!("{}_{method}", name.to_lowercase());
        let found = self.decls.method(&function, self.of_std(name))?;
        if !found.type_params.is_empty() || found.params.len() != args.len() {
            return None;
        }
        for (arg, param) in args.iter_mut().zip(&found.params) {
            let place = self.decls.resolve(param);
            self.at(arg, Some(&place));
            self.float_place(arg, &place);
            self.truth_place(arg, &place);
            self.settle(arg, &place);
        }
        let ty = self.compiled(span, &found, &[]);
        Some(self.half_result(span, &found, ty))
    }

    pub(super) fn method(&mut self, node: &mut Node) -> Ty {
        let Node::MethodCall {
            receiver,
            method,
            args,
            span,
        } = node
        else {
            return Ty::No;
        };
        if let Some(ty) = self.type_call(receiver, method, (args, *span)) {
            return ty;
        }
        let made = self.made(receiver);
        let later = self.counted(receiver) == Some(Origin::Payload);
        let wanted = self.receiver_type(receiver, method);
        self.lend(receiver);
        let mut owner = parts_of_ref(self.at(receiver, wanted.as_ref()));
        // A name of a bare `None` is an `Option` that no type names.
        if owner == Ty::No {
            owner = self.or_option(receiver, owner);
        }
        // A function of the program with another number of parameters is what the call means.
        if let Some(function) = self.own_method(&owner, method, args.len()) {
            return self.own_call(node, owner, function);
        }
        let wants = self.method_types(&owner, method, args.len());
        if let ("push" | "set", Some(last)) = (method.as_str(), args.last_mut()) {
            self.whole_part(last, &owner);
        }
        let types = args.iter_mut().enumerate();
        let types: Vec<Ty> = types.map(|(i, arg)| self.at(arg, wants.get(i))).collect();
        if let ("push" | "set" | "add" | "insert", Some(last), Some(ty)) =
            (method.as_str(), args.last(), types.last())
        {
            self.unheld_element(last, ty, &owner, made);
        }
        if let ("unwrap_or", [last], [ty]) = (method.as_str(), &args[..], &types[..]) {
            self.unheld_or(last, ty, &owner, made);
        }
        if let ("push" | "set", Some(last), Ty::Is(place)) =
            (method.as_str(), args.last_mut(), element(owner.clone()))
        {
            self.part(last, &place);
        }
        self.stored_by_method(&owner, method, args);
        if let ("unwrap_or", Some(last), Ty::Is(place)) =
            (method.as_str(), args.last_mut(), payload(&owner, 0))
        {
            self.default_part(last, &place);
        }
        self.method_count(&owner, method, args, *span);
        if let Some((ty, word)) = self.keyed_method(&owner, receiver, method, args, *span) {
            self.keyed_result(node, word);
            return ty;
        }
        let collection = owner.clone();
        if let Some(ty) = self.vec_method(&mut owner, method) {
            return ty;
        }
        if matches!(owner, Ty::Is(TypeAnn::Generic { .. })) {
            let sum = self.or_option(receiver, owner.clone());
            self.payload_call(&sum, method, types.last(), *span);
            return match method.as_str() {
                // Nothing names the payload of a bare `None`: the default is the value.
                "unwrap_or" if payload(&owner, 0) == Ty::No && !later => {
                    self.default_type(types.last())
                }
                "unwrap" | "expect" | "unwrap_or" => payload(&owner, 0),
                "unwrap_err" => payload(&owner, 1),
                "get" | "last" | "pop" => element(owner),
                "clone" => owner,
                "push" | "insert" | "add" if self.gives_itself(&owner, method) => owner,
                "len" | "length" => Ty::Is(TypeAnn::ScalarI64),
                _ => Ty::No,
            };
        }
        let Some(name) = owner.name() else {
            // A fixed array, a slice or a borrow of a collection.
            return match method.as_str() {
                "get" | "last" | "pop" => element(owner),
                _ if args.is_empty() => self.field(&owner, method),
                _ => Ty::No,
            };
        };
        let bare = name.rsplit('.').next().unwrap_or(name).to_lowercase();
        let function = format!("{bare}_{method}");
        // A function of another value does not hide the field of that name.
        let field = args.is_empty() && self.decls.field(name, method).is_some();
        let std = self.of_std(name);
        let found = self.decls.method(&function, std);
        let found = found.filter(|found| found.generic_takes(name));
        match found.filter(|found| !field || self.decls.hides_field((name, method), found)) {
            Some(found) => {
                // A read of a map gives its key or value type, as the call by name does.
                let read = self.vec_call(&function, &found, std::slice::from_ref(&collection));
                // The first parameter of the function is the receiver.
                let full: Vec<Ty> = std::iter::once(collection.clone())
                    .chain(types.iter().cloned())
                    .collect();
                let ret = read.unwrap_or_else(|| self.compiled(*span, &found, &full));
                let ret = self.half_result(*span, &found, ret);
                // An argument has the type of its parameter; the first one is the receiver.
                for (arg, place) in args.iter_mut().zip(found.params.iter().skip(1)) {
                    let place = self.argument_place(&found, place);
                    self.float_place(arg, &place);
                    self.truth_place(arg, &place);
                    self.settle(arg, &place);
                }
                // The lowering makes this call itself; the evaluator needs it written.
                if self.engine == Engine::Evaluator && self.decls.has_fields(name) {
                    let first =
                        std::mem::replace(&mut **receiver, Node::Lit(Literal::Int(0), *span));
                    let rest = std::mem::take(args);
                    // As in a build, a method of a value of std means the function of std.
                    let at = match std {
                        true => std_method::made(*span),
                        false => *span,
                    };
                    // A generic function runs at the types of these arguments here too.
                    let instance = self.decls.instance(&function, at, &full);
                    let made = instance.is_some();
                    let (callee, span) = match instance {
                        Some(name) => (name, Span::new(0, 0)),
                        None => (function, at),
                    };
                    *node = Node::Call {
                        callee,
                        args: std::iter::once(first).chain(rest).collect(),
                        span,
                    };
                    self.changed = true;
                    // No declaration has the name of an instance, so its result type stands
                    // beside it.
                    if let (true, true, Ty::Is(ann)) = (made, ret.int().is_some(), &ret) {
                        self.cast(node, ann);
                    }
                }
                ret
            }
            None if args.is_empty() => self.field(&owner, method),
            None => Ty::No,
        }
    }
}
