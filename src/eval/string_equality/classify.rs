// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The fact of an expression's value, for typed string equality.
//!
//! Every expression form gets a fact from what is declared: a literal, a
//! binding, a callee's declared result (including the `string_<method>` and
//! `<type>_<method>` functions a method call lowers to), a struct field, a
//! collection element, or both branches of an `if` / every arm of a `match`.
//! A form the pass cannot type is [`Fact::Unknown`], never "not a string":
//! that default is what lets two strings of unknown type be refused instead
//! of compiled to a handle compare.

use crate::ast::{Literal, Node, TypeAnn};
use crate::opt::fold::const_int;

use super::borders::kept_address;
use super::facts::typed::Args;
use super::facts::{Class, Decls, Env, Fact, fact_class, join};
use super::kinds::{Aside, By, Num};
use super::opaque::{INTRINSIC_PREFIX, RAW_LOAD};
use super::parts::{is_compound, is_unit};
use super::slots::{contradicts, holds_local, is_null, stores_nothing};

/// Nesting beyond this depth is not analysed: the value is `Unknown`. The
/// bound keeps the recursive walk off deep `else if` chains, whose analysis
/// would otherwise grow the compiler thread stack.
const MAX_DEPTH: usize = 64;

/// In a scope that judges what a function gives: its result, and the fact of a way without a value.
pub(super) const OPEN_END: &str = "@open_end";

/// The fact of a way that ends without a value. In `OPEN_END` a function with a result type gives no
/// value of another type there, so its result stays the declared one.
fn no_value(env: &Env) -> Fact {
    env.get(OPEN_END)
        .map_or(Fact::NOTHING, |end| end.fact.clone())
}

pub(crate) mod tail;

impl Decls {
    pub(super) fn classify(&self, node: &Node, env: &Env) -> Class {
        match node {
            Node::Lit(Literal::Int(_), _) => Class::IntLiteral,
            Node::Neg { operand, .. } if matches!(**operand, Node::Lit(Literal::Int(_), _)) => {
                Class::IntLiteral
            }
            Node::Paren(inner, _) => self.classify(inner, env),
            _ => fact_class(&self.value_fact(node, env)),
        }
    }

    pub(super) fn value_fact(&self, node: &Node, env: &Env) -> Fact {
        let fact = self.fact_at(node, env, 0);
        self.note_list(&fact);
        fact
    }

    /// Whether `expr as ty` casts an integer literal other than the null
    /// handle `0` to `string`: no string record is at that address, so the
    /// cast is refused.
    pub(super) fn refused_cast(&self, expr: &Node, ty: &TypeAnn, env: &Env) -> bool {
        self.typed_fact(ty) == Fact::STR
            && self.classify(expr, env) == Class::IntLiteral
            && !is_null(expr)
    }

    /// The fact of `expr as ty`. A cast to `string` stores its operand in a
    /// string slot: an operand not proven a string, other than the null
    /// handle, is no string record there (see `Decls::stores_contradiction`).
    /// A refused cast keeps its declared fact, so it is reported once.
    fn cast_fact(&self, expr: &Node, ty: &TypeAnn, env: &Env, depth: usize) -> Fact {
        let declared = self.fact_in(ty, env);
        if is_compound(&declared) {
            self.note_shape(&declared, &self.fact_at(expr, env, depth));
        }
        if declared.num() == Num::Is("i64") {
            return kept_address(declared, &self.of_cast(self.fact_at(expr, env, depth)));
        }
        if declared != Fact::STR || is_null(expr) || self.refused_cast(expr, ty, env) {
            return declared;
        }
        if contradicts(&declared, &self.fact_at(expr, env, depth)) {
            Fact::MaybeStr
        } else {
            declared
        }
    }

    /// The fact of a `let` binding. An annotation is trusted unless the value
    /// contradicts it (see `Decls::stores_contradiction`): a value that may
    /// be a string under a non-string annotation is still a string handle,
    /// and an integer other than the null handle under a `string` annotation
    /// is no string record.
    pub(super) fn binding_fact(
        &self,
        ann: Option<&TypeAnn>,
        value: &Node,
        env: &Env,
        depth: usize,
    ) -> Fact {
        let Some(ty) = ann else {
            return self.fact_at(value, env, depth);
        };
        let declared = self.fact_in(ty, env);
        if declared == Fact::STR && is_null(value) {
            return declared;
        }
        let fact = self.value_for(&declared, value, env);
        self.place_slot(&declared, &fact, value, env);
        if stores_nothing(&declared, value) || !contradicts(&declared, &fact) {
            kept_address(declared, &fact)
        } else if is_unit(&declared) {
            fact
        } else {
            declared.maybe()
        }
    }

    /// The fact of one round over a collection, a key of a map, `Unknown` when unknown.
    pub(super) fn element_fact(&self, collection: &Node, env: &Env) -> Fact {
        match self.value_fact(collection, env) {
            Fact::Elems(element, _) | Fact::Vec(element) => self.contradicted.element(*element),
            Fact::Map(_, key) => self.contradicted.element(*key.0),
            Fact::Str(_) => Fact::NUMBER,
            fact @ (Fact::MaybeStr | Fact::Any) => fact,
            _ => Fact::Unknown,
        }
    }

    pub(super) fn fact_at(&self, node: &Node, env: &Env, depth: usize) -> Fact {
        if depth > MAX_DEPTH {
            return Fact::Unknown;
        }
        let d = depth + 1;
        if let Some(fact) = self.table_result(node, env) {
            return fact;
        }
        match node {
            Node::Lit(Literal::Str(_), _) => Fact::STR,
            Node::Lit(Literal::Int(0 | 1), span)
                if self.bools.contains(&(span.start(), span.end())) =>
            {
                Fact::number(Num::Is("bool"))
            }
            // A literal above the last `i64` has the bits of a negative one, and a `-` is an operator.
            Node::Lit(Literal::Int(..0), _) => Fact::number(Num::Is("u64")),
            Node::Neg { operand, .. } if const_int(operand) == Some(i64::MIN) => {
                Fact::number(Num::Literal(i64::MIN, i64::MIN))
            }
            Node::Lit(Literal::Int(value), _) => Fact::number(Num::Literal(*value, *value)),
            Node::Lit(Literal::Float(_), _) => Fact::number(Num::Float),
            Node::Lit(Literal::Ident(name), span) => match (self.qualified(name, *span))
                .and_then(|name| self.project_consts.get(&name).cloned())
            {
                Some(fact) => fact,
                None => self.name_fact(name, *span, env),
            },
            Node::Paren(inner, _) => self.fact_at(inner, env, d),
            Node::Ref { inner, .. } => self.fact_at(inner, env, d).marked(By::Reference),
            Node::Binary { .. }
            | Node::Logical { .. }
            | Node::Bitwise { .. }
            | Node::Neg { .. }
            | Node::Not { .. }
            | Node::BitNot { .. } => self.computed(node, env, d),
            // A literal of the std `String` record is a string.
            Node::StructLit { name, .. } if self.names_string(name) => Fact::STR,
            Node::StructLit { name, .. } if self.is_variant(name) && !self.knows_struct(name) => {
                self.variant_fact(name).unwrap_or(Fact::Unknown)
            }
            Node::StructLit { name, .. } => self.literal_fact(name),
            Node::ArrayLit { elements, .. } | Node::SetLit { elements, .. } => {
                let element = elements
                    .iter()
                    .map(|e| self.fact_at(e, env, d))
                    .reduce(join)
                    .unwrap_or(Fact::Unknown);
                Fact::Elems(Box::new(element), Aside(false))
            }
            Node::MapLit { entries, .. } => {
                let of = |part: fn(&(Node, Node)) -> &Node| {
                    let facts = entries.iter().map(|e| self.fact_at(part(e), env, d));
                    Box::new(facts.reduce(join).unwrap_or(Fact::Unknown))
                };
                Fact::Map(of(|(_, value)| value), Aside(of(|(key, _)| key)))
            }
            Node::Tuple { elements, .. } => {
                Fact::tuple(elements.iter().map(|e| self.fact_at(e, env, d)))
            }
            Node::Call { callee, args, span } => match self
                .builtin_variant(callee)
                .or_else(|| self.beside_variant(callee))
            {
                // A function of the module with that name is called, not the variant.
                Some(variant)
                    if !holds_local(env, callee) && !self.variant_fns.contains(callee.as_str()) =>
                {
                    variant.build(
                        args.first()
                            .map_or(Fact::Never, |a| self.fact_at(a, env, d)),
                    )
                }
                _ => {
                    let facts = || args.iter().map(|a| self.fact_at(a, env, d)).collect();
                    let name = self.called(callee, *span).unwrap_or(callee.clone());
                    self.stored_list(&name, args, self.call_fact(&name, &facts, env), env)
                }
            },
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } => self.method_fact(receiver, method, args, env, d),
            Node::FieldAccess {
                receiver, field, ..
            } => self.field_fact(receiver, field, env, d),
            Node::IndexAccess { receiver, .. } => match self.fact_at(receiver, env, d) {
                Fact::Elems(element, _) | Fact::Map(element, _) | Fact::Vec(element) => {
                    self.contradicted.element(*element)
                }
                // A byte of a string.
                Fact::Str(_) => Fact::NUMBER,
                fact @ (Fact::MaybeStr | Fact::Any) => fact,
                _ => Fact::Unknown,
            },
            Node::SliceRange { receiver, .. } => match self.fact_at(receiver, env, d) {
                fact @ (Fact::Elems(_, _) | Fact::MaybeStr | Fact::Any) => fact,
                _ => Fact::Unknown,
            },
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                let then = self.block_fact(then_branch, env, d);
                let other = match else_branch {
                    Some(branch) => self.block_fact(branch, env, d),
                    None => no_value(env),
                };
                join(then, other)
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let scrutinee = self.fact_at(scrutinee, env, d);
                arms.iter()
                    .map(|arm| {
                        let mut arm_env = env.clone();
                        self.bind_pattern(&arm.pattern, scrutinee.clone(), &mut arm_env);
                        match &arm.body {
                            Node::Block { stmts, .. } => self.block_fact(stmts, &arm_env, d),
                            body => self.end_fact(body, &arm_env, d),
                        }
                    })
                    .reduce(join)
                    .unwrap_or(Fact::Never)
            }
            Node::Block { stmts, .. } => self.block_fact(stmts, env, d).of_block(stmts),
            Node::Region { body, .. } => self.block_fact(body, env, d),
            Node::As { expr, ty, .. } => self.cast_fact(expr, ty, env, d),
            Node::Try { inner, .. } => self.try_fact(inner, env, d),
            Node::Return { .. } | Node::Break { .. } | Node::Continue { .. } => Fact::Never,
            Node::Closure(data, _) => {
                let given = data.ret_type.as_ref().map(|ty| self.fact_in(ty, env));
                Fact::Pointer(Box::new(given.unwrap_or(Fact::Unknown)))
            }
            Node::CallGrad { .. }
            | Node::CallTensorSum { .. }
            | Node::CallTensorMean { .. }
            | Node::CallReshape { .. }
            | Node::CallExpandDims { .. }
            | Node::CallSqueeze { .. }
            | Node::CallTranspose { .. }
            | Node::CallIndex { .. }
            | Node::CallSlice { .. }
            | Node::CallSliceStride { .. }
            | Node::CallGather { .. }
            | Node::CallDot { .. }
            | Node::CallMatMul { .. }
            | Node::TensorMatmul { .. }
            | Node::TensorElemwise { .. }
            | Node::CallTensorRelu { .. }
            | Node::CallTensorRand { .. } => Fact::NUMBER,
            Node::Let { .. }
            | Node::LetTuple { .. }
            | Node::Assign { .. }
            | Node::IndexAssign { .. }
            | Node::FieldAssign { .. }
            | Node::For { .. }
            | Node::ForEach { .. }
            | Node::While { .. }
            | Node::Print { .. }
            | Node::Assert { .. } => no_value(env),
            _ => Fact::Unknown,
        }
    }

    /// The fact of the result of `callee(args)`. A callee whose body is not analysed here may give
    /// back, as an integer, a string an earlier call handed it (see `Decls::escape_flows`).
    pub(super) fn call_fact(&self, callee: &str, args: &Args, env: &Env) -> Fact {
        let answer = self.answer(callee, env);
        let fact = answer.unwrap_or_else(|| self.declared_call_fact(callee, args, env));
        if fact == Fact::NUMBER && !is_unit(&fact) && self.returns_escaped(callee, env) {
            Fact::MaybeStr
        } else {
            self.read_back(callee, args, env, fact)
        }
    }

    /// Whether `callee` may return a string handed to an opaque callee
    /// earlier: it is opaque itself, and its declaration names a record type
    /// such a string was handed over with, or a string was stored to raw
    /// memory (which may be any record's storage), or it names no record
    /// while a string was handed over with none (see `Decls::escape_flows`).
    /// The raw 64-bit load reads any record's storage (`vec_addr(v)`,
    /// `map_vals_addr(m)`), so it may give back a string handed over by
    /// either route.
    pub(super) fn returns_escaped(&self, callee: &str, env: &Env) -> bool {
        let c = &self.contradicted;
        if (!c.escaped_raw && c.escaped_records.is_empty()) || !self.is_opaque(callee, env) {
            return false;
        }
        if callee.starts_with(INTRINSIC_PREFIX) {
            return callee == RAW_LOAD;
        }
        let records = self.callee_records(callee);
        c.escaped_raw || !records.is_disjoint(&c.escaped_records)
    }

    /// The fact a callee's declaration gives its result.
    fn declared_call_fact(&self, callee: &str, args: &Args, env: &Env) -> Fact {
        // A local binding called as a function (a closure value).
        if let Some(bound) = env.get(callee).filter(|_| holds_local(env, callee)) {
            return match &bound.fact {
                // Its parameters take any value, a string too. A call of a number is another error.
                Fact::Pointer(result) => (**result).clone().maybe(),
                Fact::NotStr(_) => Fact::Any,
                _ => Fact::Unknown,
            };
        }
        if let Some(ret) = self.call_ret(callee) {
            return self.result_at(&ret, callee, args);
        }
        if self.declares_ret(callee) {
            // Two local declarations disagree.
            return Fact::Unknown;
        }
        // A module-qualified call names the imported function by its tail.
        let tail = super::written_numbers::tail(callee);
        if let Some(ret) = self.call_ret(tail) {
            return self.result_at(&ret, tail, args);
        }
        // Intrinsics, `tensor.` builtins, the number functions and the bare math /
        // tensor builtins (`sqrt`, `exp`) return a number or a tensor; a variant
        // constructor builds an enum record.
        if callee.starts_with("__mind_")
            || callee.starts_with("tensor.")
            || crate::number_fns::find(callee.rsplit('.').next().unwrap_or(callee)).is_some()
            || crate::type_checker::resolve::BARE_BUILTINS
                .binary_search(&callee)
                .is_ok()
        {
            return Fact::NUMBER;
        }
        // A callee that no declaration names is another error: the program has no value.
        self.variant_fact(callee).unwrap_or(Fact::Any)
    }

    /// The callee a method call lowers to, as lowering resolves it, given the
    /// receiver's fact.
    pub(super) fn method_callee(
        &self,
        receiver: &Node,
        receiver_fact: &Fact,
        method: &str,
        env: &Env,
    ) -> Option<String> {
        if let Node::Lit(Literal::Ident(name), _) = receiver {
            // No binding and no constant has the name of a type.
            let of_type = matches!(receiver_fact, Fact::Unknown | Fact::Any);
            if !env.contains_key(name) && of_type {
                // A static call on a type name: `string.from_utf8_bytes(b)`.
                if name == "string" || name == "String" {
                    return Some(format!("string_{method}"));
                }
                if self.knows_struct(name) || self.knows_enum(name) {
                    return Some(format!("{}_{method}", name.to_lowercase()));
                }
            }
        }
        match receiver_fact {
            Fact::Str(_) => Some(format!("string_{method}")),
            Fact::Record(owner) | Fact::Boxed(owner) => {
                let bare = owner.rsplit('.').next().unwrap_or(owner);
                Some(format!("{}_{method}", bare.to_lowercase()))
            }
            Fact::Vec(_) => Some(format!("vec_{method}")),
            of => self.method_of_number((receiver, of), method, env),
        }
    }

    /// Whether the method call `receiver.method(..)` is a method on a string,
    /// which lowering makes a call of `string_<method>`: `Some(true)` for a
    /// string value receiver (passed first), `Some(false)` for the type name (not
    /// passed). `None` leaves a method call: no `string_<method>` is here to run, or
    /// the value is a record of a `String` of the program.
    pub(super) fn string_method(&self, receiver: &Node, method: &str, env: &Env) -> Option<bool> {
        use crate::eval::extern_c_intrinsics::{is_extern_c_intrinsic, is_runtime_string_fn};
        let function = format!("string_{method}");
        let runs = self.params.contains_key(&function)
            || self.supplied.contains(&function)
            || is_runtime_string_fn(&function)
            || is_extern_c_intrinsic(&function);
        if !runs {
            return None;
        }
        let fact = self.value_fact(receiver, env);
        if fact == Fact::STR {
            return Some(true);
        }
        let callee = self.method_callee(receiver, &fact, method, env)?;
        let record = matches!(fact, Fact::Record(_) | Fact::Boxed(_));
        (callee == function && !record).then_some(false)
    }
}

/// Whether `name` names the std `String` record (a `string` value).
pub(super) fn is_string_record(name: &str) -> bool {
    matches!(name.rsplit('.').next(), Some("String" | "string"))
}

/// The arguments a method call lowers to: a value receiver first; a
/// type-name receiver (`String.from(x)`) is not an argument.
pub(super) fn lowered_args<'n>(
    receiver: &'n Node,
    receiver_fact: &Fact,
    args: &'n [Node],
) -> Vec<&'n Node> {
    let value_receiver = matches!(
        receiver_fact,
        Fact::Str(_) | Fact::Record(_) | Fact::Boxed(_) | Fact::Vec(_)
    );
    value_receiver
        .then_some(receiver)
        .into_iter()
        .chain(args)
        .collect()
}
