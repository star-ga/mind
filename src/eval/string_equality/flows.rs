// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Values stored into declared slots that cannot hold them.
//!
//! `mindc check` accepts a value of another type where a declaration names
//! one: a call argument for a parameter, a value returned through a result, a
//! struct field, a variant payload, a collection element (by index
//! assignment or `push` / `set` / `insert` / `add`), a module-level binding
//! assigned in a function, and a local binding assigned in its own scope. A
//! value whose type the pass did not establish may be a string, so storing
//! it counts as storing one. The declaration then no longer proves what
//! the slot holds (see [`super::slots`]), and `==` on two such slots would
//! compare string handles, which is false for equal text, or read an integer
//! as a string record. A walk records each such store here; the next walk
//! reads every recorded slot as [`Fact::MaybeStr`], so a comparison of two of
//! them is refused like any other pair of operands of unknown type, and
//! storing one of them into another declared slot is recorded in turn. A
//! function with no declared result type that returns a string is recorded
//! the same way.
//!
//! A value that may be a string (one whose type the pass did not establish
//! included) handed to a callee whose body this module does not analyse (an
//! imported or std function, an extern, an intrinsic), through a parameter
//! not declared `string`, may be kept there and given back as an integer:
//! `vec_push(v, "abc")` and `vec_get(v, 0)`, `__mind_store_i64(p, s)` and
//! `__mind_load_i64(p)`. Such a store is recorded by the record types the
//! callee's declaration names (or as a raw store when it names none), and
//! the integer result of a later call to such a callee whose declaration
//! names one of those record types (or, after a raw store, any opaque
//! callee) is maybe a string. Of the intrinsics only `__mind_store_i64`
//! keeps a handle whole, and only `__mind_load_i64` gives one back, from raw
//! memory or from a collection's storage (`vec_addr(v)`).

use std::rc::Rc;

use crate::ast::{ClosureData, FnDefData, Node, StructLitField};

use super::borders::{is_struct, kept_address};
use super::classify::{OPEN_END, lowered_args};
use super::facts::typed::{result_key, tail_value};
use super::facts::{Bound, CLOSURE_RECORD, Decls, Env, Fact, Ret, join};
use super::kinds::{By, Num};
use super::parts::is_unit;
use super::slots::{Contradicted, holds_local, holds_str, is_record, struct_key};

mod result_arms;

/// Collection methods that store their last argument as an element.
pub(super) const STORE_METHODS: &[&str] = &["push", "set", "insert", "add"];

impl Decls {
    /// Record in `out` every declared slot that `node` stores a contradicting value into. `owner`
    /// is the function of `node` (`None` at module level and in a closure).
    pub(super) fn record_flows(
        &self,
        node: &Node,
        env: &Env,
        owner: Option<&str>,
        out: &mut Contradicted,
    ) {
        match node {
            Node::Call { callee, args, span } => {
                let args: Vec<&Node> = args.iter().collect();
                let name = self.called(callee, *span);
                self.call_flows(name.as_ref().unwrap_or(callee), &args, env, out);
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } => self.method_flows(receiver, method, args, env, out),
            Node::Return {
                value: Some(value), ..
            } => {
                if let Some(owner) = owner {
                    self.return_flow(owner, value, &self.value_fact(value, env), env, out);
                }
            }
            Node::Return { value: None, .. } => {
                if let Some(owner) = owner {
                    out.learn(result_key(&self.keyed(owner)), Fact::NOTHING);
                }
            }
            Node::StructLit { name, fields, .. } => self.struct_flows(name, fields, env, out),
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => self.field_assign_flow(receiver, field, value, env, out),
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => match self.value_fact(receiver, env) {
                // A byte stored into a string.
                Fact::Str(_) => {}
                of if self.refuses_store(receiver, &of, Some(index), value, env) => {}
                Fact::Elems(element, _) | Fact::Map(element, _) => {
                    if self.stores_beside(receiver, &element, value, env) {
                        out.add_element(*element);
                    }
                }
                of => {
                    let fact = self.value_fact(value, env);
                    if let Fact::Vec(element) = of {
                        self.note_shape(&element, &fact);
                    }
                    if holds_str(&fact) {
                        out.add_element(Fact::Unknown);
                    }
                }
            },
            _ => {}
        }
    }

    /// Record `name = value` on a local binding in scope (see
    /// `Decls::local_fact`): a value that contradicts a declared binding, or
    /// whose fact an unannotated binding does not have, read in the scope of
    /// the assignment.
    pub(super) fn record_local_assign(
        &self,
        name: &str,
        value: &Node,
        env: &Env,
        out: &mut Contradicted,
    ) {
        // A store into the name of a closure is refused (E2037): the name stays what it is.
        let Some(bound) = env.get(name).filter(|bound| !self.names_closure(bound)) else {
            return;
        };
        let Some((site, declared)) = bound.site else {
            return;
        };
        let mut assigned = self.value_fact(value, env);
        if bound.fact.is_read_back() && assigned.by() != bound.fact.by() {
            out.mixed.insert(site);
        }
        if is_struct(&bound.fact) && assigned.num() == Num::Address {
            let text = "a record, and this is an address in one: give it a name of its own";
            // The name keeps its type: the next walk refuses the same store.
            return self.misplace(Some((text.to_string(), false)), value.span());
        }
        let contradicts = declared && self.slot_contradiction(&bound.fact, value, env);
        // An `i64` with an address in it may get another number: it is no address then.
        let address = bound.fact.num() == Num::Address;
        if declared && !address {
            if contradicts {
                out.add_local(site, Fact::MaybeStr);
            }
        } else {
            // An enum keeps its type for a number that `let e: Z = ..` takes too.
            if assigned.is_number() && self.keeps(&bound.fact, &assigned, value, env) {
                return;
            }
            if address && is_struct(&assigned) {
                assigned = bound.fact.clone();
            }
            let after = join(bound.fact.clone(), assigned.clone());
            // `a = Ok(2)` on `Some(1)` and `a = &x` on a number change only what `==` does not see.
            // A name that starts as 0 or 1 is a truth value only while each store gives it one.
            let truth = bound.fact.num() == Num::Literal(0, 1);
            let told = is_record(&after)
                || after.by() != By::Itself
                || is_unit(&bound.fact)
                || address
                || truth;
            if after != bound.fact || told && !after.is_exactly(&bound.fact) {
                out.add_local(site, assigned);
            }
        }
    }

    /// Record `name = value` on a module-level binding.
    pub(super) fn record_global_assign(
        &self,
        name: &str,
        value: &Node,
        env: &Env,
        out: &mut Contradicted,
    ) {
        if env.contains_key(name) {
            return;
        }
        let Some(declared) = self.global_declared(name) else {
            return;
        };
        if self.slot_contradiction(&declared, value, env) {
            out.globals.insert(name.to_string());
        }
    }

    /// Record a function body's tail expression, which the function returns, or that it has none.
    pub(super) fn record_tail_flow(&self, fd: &FnDefData, env: &Env, out: &mut Contradicted) {
        let name = super::facts::fn_key(&fd.name);
        let ret = self.declared_ret(name).flatten();
        if !self.project_fns.is_empty() && ret == Some(Ret::Unit) {
            let key = result_key(&self.keyed(name));
            out.learn(key, Fact::UNIT.marked(By::Elsewhere));
        }
        let valued = matches!(&ret, Some(Ret::Ty(ty)) if !is_unit(&self.typed_fact(ty)));
        if !valued || tail_value(&fd.body) {
            let mut judged = env.clone();
            if valued {
                let none = Bound {
                    fact: Fact::Never,
                    site: None,
                    shape: None,
                };
                Rc::make_mut(&mut judged).insert(OPEN_END.to_string(), none);
            }
            if let Some((last, tail, mut at)) = self.tail_of(&fd.body, &judged) {
                Rc::make_mut(&mut at).remove(OPEN_END);
                self.tail_flow(name, (last, &tail), [env, &at], out);
            }
        }
    }

    /// Record `value` (with fact `fact`) returned from `owner`. With no
    /// declared result type, a returned string makes the result one on some
    /// path.
    pub(super) fn return_flow(
        &self,
        owner: &str,
        value: &Node,
        fact: &Fact,
        env: &Env,
        out: &mut Contradicted,
    ) {
        let declared = match self.declared_ret(owner) {
            Some(Some(Ret::Ty(ty))) => {
                let declared = self.typed_fact(&ty);
                self.place_slot(&declared, fact, value, env);
                self.note_handed((owner, None), &declared, value, env);
                if declared.is_number() && !is_unit(&declared) {
                    let mut arms = Vec::new();
                    self.constructed(value, &mut arms);
                    for arm in arms.into_iter().filter(|a| !std::ptr::eq(*a, value)) {
                        self.place(&declared, &self.value_fact(arm, env), arm, env);
                    }
                }
                let given = kept_address(declared.clone(), fact);
                if owner == "main" && given.num() == Num::Address {
                    let text = crate::certain_address::EXIT.to_string();
                    self.misplace(Some((text, false)), value.span());
                }
                declared
            }
            Some(Some(Ret::Undeclared)) => {
                out.learn(result_key(&self.keyed(owner)), fact.clone().settled());
                Fact::NUMBER
            }
            _ => return,
        };
        let null = declared == Fact::STR && super::slots::is_null(value);
        let empty = super::slots::stores_nothing(&declared, value);
        let built = self.wanted_variant(&declared, value, env);
        let built = built.or_else(|| self.new_collection(&declared, value, env));
        let fact = built.as_ref().unwrap_or(fact);
        if !null && !empty && super::slots::contradicts(&declared, fact) {
            out.returns.insert(owner.to_string());
        }
    }

    /// The scope of the body of the closure `data` in `env`. A capture keeps its fact unless the
    /// closure assigns it; it is the closure's own copy, so no store reaches its binding.
    pub(super) fn closure_env(&self, data: &ClosureData, env: &Env) -> Env {
        let assigned = super::assigned_in(&data.body);
        let captured = data
            .captures
            .iter()
            .filter(|name| !assigned.contains(*name));
        let captured = captured.filter_map(|name| {
            let fact = env.get(name)?.fact.clone();
            let (site, shape) = (None, None);
            Some((name.clone(), Bound { fact, site, shape }))
        });
        self.param_env(Rc::new(captured.collect()), &data.params, None, &[])
    }

    /// Record the arguments of a call to a local function, a variant
    /// constructor or an opaque callee.
    fn call_flows(&self, callee: &str, args: &[&Node], env: &Env, out: &mut Contradicted) {
        if holds_local(env, callee) {
            return;
        }
        let facts: Vec<Fact> = args.iter().map(|arg| self.value_fact(arg, env)).collect();
        for (key, fact) in self.parameters_given(callee, &facts) {
            out.learn(key, fact);
        }
        if let Some(declared) = self.params.get(callee) {
            let Some(types) = declared else {
                return self.escape_flows(callee, args, env, out);
            };
            for (index, (ty, arg)) in types.iter().zip(args).enumerate() {
                let declared = self.typed_fact(ty);
                if self.slot_contradiction(&declared, arg, env) {
                    let at = out.params.entry(callee.to_string()).or_default();
                    at.insert(index);
                }
                self.note_handed((callee, Some(index)), &declared, arg, env);
            }
        } else if let Some(name) = self.project_fn(callee) {
            // Its own module analyses its body and reads this store (see [`super::project`]).
            let types = self.project_fns.get(name).cloned().flatten();
            for (index, arg) in args.iter().enumerate() {
                let stored = match types.as_ref().and_then(|t| t.get(index)) {
                    Some(ty) => self.passed_contradiction(&self.typed_fact(ty), arg, env),
                    None => holds_str(&self.value_fact(arg, env)),
                };
                if stored {
                    out.params
                        .entry(name.to_string())
                        .or_default()
                        .insert(index);
                }
            }
        } else if self.is_variant(callee) {
            // A built-in constructor takes no payload of a variant of its name, here or in another
            // file of the program: a bare name is looked up in all of them.
            let bare = !callee.contains("::") && self.builtin_variant(callee).is_some();
            let own = !bare && self.beside_variant(callee).is_none();
            if let Some(payload) = own.then(|| self.variant_payload(callee)).flatten() {
                for (index, (ty, arg)) in payload.types.iter().zip(args).enumerate() {
                    if self.slot_contradiction(&self.typed_fact(ty), arg, env) {
                        let at = out.payloads.entry(payload.key.clone()).or_default();
                        at.insert(index);
                    }
                }
            }
        } else {
            let types = self.opaque_types(callee);
            if types.is_none() {
                self.note_inner(callee, &facts);
            }
            self.place_handed(callee, types.as_deref().unwrap_or(&[]), args, &facts, env);
            self.escape_flows(callee, args, env, out);
        }
    }

    /// Record a method call: an element stored into a collection, or the
    /// arguments of the function the method lowers to.
    fn method_flows(
        &self,
        receiver: &Node,
        method: &str,
        args: &[Node],
        env: &Env,
        out: &mut Contradicted,
    ) {
        let receiver_fact = self.value_fact(receiver, env);
        if let Some(own) = self.own_of_other_number(&receiver_fact, method, args) {
            let given: Vec<&Node> = std::iter::once(receiver).chain(args).collect();
            return self.call_flows(&own, &given, env, out);
        }
        self.warn_std_call(receiver, &receiver_fact, method, args, env);
        if let Fact::Elems(element, _) | Fact::Map(element, _) = &receiver_fact {
            if let (true, Some(value)) = (STORE_METHODS.contains(&method), args.last()) {
                let key = args.first().filter(|_| args.len() == 2);
                if !self.refuses_store(receiver, &receiver_fact, key, value, env)
                    && self.stores_beside(receiver, element, value, env)
                {
                    out.add_element((**element).clone());
                }
            }
            return;
        }
        // The function of std, also where the program has a function of its name.
        let std = self.std_beside_own(receiver, &receiver_fact, method, env);
        let of_method = || self.flow_callee(receiver, &receiver_fact, method, args, env);
        match std.clone().or_else(of_method) {
            Some(callee) => {
                let lowered = lowered_args(receiver, &receiver_fact, args);
                let opaque = std.is_some() || self.is_opaque(&callee, env);
                if let (Fact::Vec(element), true) = (&receiver_fact, opaque) {
                    // `std.vec` declares an element as an `i64`, whatever the type of the `Vec` is.
                    if let (true, Some(value)) = (STORE_METHODS.contains(&method), args.last()) {
                        if !self.refuses_store(receiver, &receiver_fact, None, value, env) {
                            self.place(element, &self.value_fact(value, env), value, env);
                        }
                    }
                    return match std {
                        Some(function) => self.std_escape_flows(&function, &lowered, env, out),
                        None => self.escape_flows(&callee, &lowered, env, out),
                    };
                }
                match std {
                    Some(function) => self.std_call_flows(&function, &lowered, env, out),
                    None => self.call_flows(&callee, &lowered, env, out),
                }
            }
            // The callee is not known: whatever it is, it is not analysed.
            None => {
                let args: Vec<&Node> = args.iter().collect();
                self.escape_flows("", &args, env, out);
            }
        }
    }

    /// Record `receiver.field = value`. A receiver whose struct is not known
    /// records the field of every struct declaring one of that name.
    fn field_assign_flow(
        &self,
        receiver: &Node,
        field: &str,
        value: &Node,
        env: &Env,
        out: &mut Contradicted,
    ) {
        let owners = match self.value_fact(receiver, env) {
            Fact::Record(owner) | Fact::Boxed(owner) => vec![owner],
            _ => self.structs_with_field(field),
        };
        for owner in owners {
            let Some(declared) = self.written_field_fact(&owner, field) else {
                continue;
            };
            if self.slot_contradiction(&declared, value, env) {
                out.fields
                    .entry(struct_key(&owner).to_string())
                    .or_default()
                    .insert(field.to_string());
            }
        }
    }

    /// Record the fields of a struct literal, or of a struct variant's
    /// literal.
    fn struct_flows(
        &self,
        name: &str,
        fields: &[StructLitField],
        env: &Env,
        out: &mut Contradicted,
    ) {
        if name.starts_with(CLOSURE_RECORD) {
            for field in fields {
                let kept = self.value_fact(&field.value, env);
                out.learn(format!("{name}.{}", field.name), kept);
            }
        } else if self.knows_struct(name) {
            for field in fields {
                let Some(declared) = self.written_field_fact(name, &field.name) else {
                    continue;
                };
                if self.slot_contradiction(&declared, &field.value, env) {
                    let at = out.fields.entry(struct_key(name).to_string()).or_default();
                    at.insert(field.name.clone());
                }
            }
        } else if let Some(payload) = self.variant_payload(name) {
            for field in fields {
                let index = payload.names.iter().position(|n| *n == field.name);
                let Some((index, ty)) = index.and_then(|i| Some((i, payload.types.get(i)?))) else {
                    continue;
                };
                if self.slot_contradiction(&self.typed_fact(ty), &field.value, env) {
                    let at = out.payloads.entry(payload.key.clone()).or_default();
                    at.insert(index);
                }
            }
        }
    }
}
