// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Source admission walk for the candidate lane profile (the IR leg is
//! `admit_ir`).

use super::admit_extern;
use super::operators::{ast_bin, beside, binary};
use super::records::Records;
use super::signature::{drops_last, signature};
use super::types::{
    Callees, Check, Functions, LaneProfileRejection, Signature, Ty, call_type, equal, narrow,
    reject, unify, value,
};
use super::{alloc_size, arrays, lists, names, sums};
use crate::ast::{self, Literal, Node, TypeAnn};
use std::collections::{BTreeMap, BTreeSet};

struct Source<'a> {
    callees: Callees<'a>,
    result: Ty,
    loops: usize,
    /// Proven-positive allocation sizes are required of the user image
    /// (`alloc_size`). A seed body is the shipped blob and is typed, not
    /// re-proved.
    prove_alloc_size: bool,
    /// Names the function assigns: they carry no positivity fact.
    assigned: BTreeSet<String>,
}
impl Source<'_> {
    /// `print(a, b, ..)`: each argument is a string literal, an i64 or a bool. Both back ends evaluate
    /// every argument, from left to right, before the first byte is written.
    /// `print` and its runtime helper names must not have a user or extern definition.
    fn print_statement(&mut self, args: &[Node], env: &mut BTreeMap<String, Ty>) -> Check<Ty> {
        if !self.callees.print {
            return reject("lane.source.print");
        }
        let helpers = [
            "print",
            "printI64",
            "printU64",
            "printNewline",
            "print_bytes",
        ];
        if helpers
            .iter()
            .any(|n| self.callees.user.contains_key(*n) || self.callees.externs.contains_key(*n))
        {
            return reject("lane.source.print_collision");
        }
        for arg in args {
            let checked = match self.node(arg, env)? {
                Ty::I64 | Ty::Bool => Ok(()),
                _ => reject("lane.source.print_argument"),
            };
            checked.map_err(|r| r.located(arg.span().start()))?;
        }
        Ok(Ty::Unit)
    }
    fn block(&mut self, nodes: &[Node], env: &mut BTreeMap<String, Ty>) -> Check<Ty> {
        let mut result = Ty::Unit;
        for node in nodes {
            let next = self.node(node, env)?;
            if self.prove_alloc_size {
                alloc_size::learn(node, env, &self.assigned);
            }
            if result != Ty::Never {
                result = next;
            }
        }
        Ok(result)
    }
    /// The type of `node` in a place that takes a list (`list`) or another value. A literal of
    /// i64 values is a list only in the first one.
    fn taken(&mut self, node: &Node, list: bool, env: &mut BTreeMap<String, Ty>) -> Check<Ty> {
        match node {
            Node::ArrayLit { elements, .. } if list => {
                for element in elements {
                    equal(self.node(element, env)?, Ty::I64)?;
                }
                Ok(Ty::List)
            }
            _ => self.node(node, env),
        }
    }
    /// A list, or a field whose name two records have: the compiler tells which one it is.
    fn is_list(&mut self, node: &Node, env: &mut BTreeMap<String, Ty>) -> bool {
        let field = matches!(node, Node::FieldAccess { .. });
        let ty = self.node(node, env);
        ty == Ok(Ty::List) || field && ty == Ok(Ty::Never)
    }
    fn node(&mut self, node: &Node, env: &mut BTreeMap<String, Ty>) -> Check<Ty> {
        self.node_kind(node, env)
            .map_err(|r| r.located(node.span().start()))
    }
    fn node_kind(&mut self, node: &Node, env: &mut BTreeMap<String, Ty>) -> Check<Ty> {
        match node {
            Node::Lit(Literal::Int(_) | Literal::Str(_), _) => Ok(Ty::I64),
            Node::Lit(Literal::Float(_), _) => Ok(Ty::F64),
            Node::Lit(Literal::Ident(name), _) => match env.get(name) {
                Some(&ty) => Ok(ty),
                None => sums::built(name, &[], self.callees.records)
                    .unwrap_or_else(|| Err(arrays::not_scalar(name, env))),
            },
            Node::Paren(inner, _) => self.node(inner, env),
            Node::Assert { cond, .. } => equal(self.node(cond, env)?, Ty::I64).map(|()| Ty::Unit),
            Node::Binary {
                op, left, right, ..
            } => {
                let (l, r) = (self.node(left, env)?, self.node(right, env)?);
                binary(&ast_bin(*op), beside(left, l, r), beside(right, r, l))
            }
            Node::Bitwise { left, right, .. } | Node::Logical { left, right, .. } => {
                equal(self.node(left, env)?, Ty::I64)?;
                equal(self.node(right, env)?, Ty::I64)?;
                Ok(Ty::I64)
            }
            // `-x` of an f64 is `-0.0 - x` in the lowered module, the sign bit in the compiler.
            Node::Neg { operand, .. } => match self.node(operand, env)? {
                Ty::Bool => reject("lane.bool.width"),
                Ty::Store => Ok(Ty::I64),
                ty @ (Ty::I64 | Ty::F64 | Ty::Never) => Ok(ty),
                _ => reject("lane.source.neg_type"),
            },
            Node::Not { operand, .. } => match self.node(operand, env)? {
                Ty::Bool => Ok(Ty::Bool),
                ty => equal(ty, Ty::I64).map(|()| Ty::I64),
            },
            Node::BitNot { operand, .. } => match self.node(operand, env)? {
                Ty::Bool => reject("lane.bool.width"),
                ty => equal(ty, Ty::I64).map(|()| Ty::I64),
            },
            Node::Let {
                name,
                ann,
                value: init,
                ..
            } => {
                let records = self.callees.records;
                let list = ann.as_ref().is_some_and(|ann| records.is_list(ann));
                if let (Node::ArrayLit { elements, .. }, false) = (init.as_ref(), list) {
                    alloc_size::forget(name, env);
                    arrays::bind(name, ann.as_ref(), elements, env)?;
                    return Ok(Ty::Unit);
                }
                let init_ty = self.taken(init, list, env)?;
                let mut ty = if init_ty == Ty::Bool {
                    Ty::Bool
                } else {
                    value(init_ty)
                };
                if let Some(ann) = ann {
                    let same = narrow(ann).filter(|small| *small == ty);
                    let annotated = same.map_or_else(|| names::scalar_named(ann, records), Ok)?;
                    equal(ty, annotated)?;
                    if matches!(annotated, Ty::Bool | Ty::List | Ty::Sum(_)) {
                        ty = annotated;
                    }
                }
                // Never is an extern result: it matches the annotation already. A narrow number
                // keeps its type, so it reaches i64 code through a cast only.
                if matches!(ty, Ty::Unit | Ty::Ptr | Ty::Store | Ty::U64) {
                    return reject("lane.source.binding_type");
                }
                env.insert(name.clone(), ty);
                arrays::shadow(name, env);
                alloc_size::forget(name, env);
                Ok(Ty::Unit)
            }
            Node::IndexAccess {
                receiver, index, ..
            } => {
                let ty = self.node(index, env)?;
                if self.is_list(receiver, env) {
                    return equal(ty, Ty::I64).map(|()| Ty::I64);
                }
                arrays::read(receiver, ty, env)
            }
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } if self.is_list(receiver, env) => {
                equal(self.node(index, env)?, Ty::I64)?;
                equal(self.node(value, env)?, Ty::I64)?;
                Ok(Ty::Unit)
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } if self.is_list(receiver, env) => {
                let types: Check<Vec<_>> = args.iter().map(|a| self.node(a, env)).collect();
                lists::method(method, &types?)
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } if self.callees.records.sums && crate::eval::sum_methods::is_sum_method(method) => {
                let Ty::Sum(of) = self.node(receiver, env)? else {
                    return reject(names::source(node));
                };
                let types: Check<Vec<_>> = args.iter().map(|a| self.node(a, env)).collect();
                sums::method(of, method, &types?)
            }
            Node::Assign { name, value, .. } => {
                let old = *env.get(name).ok_or_else(|| arrays::not_scalar(name, env))?;
                let ty = self.taken(value, old == Ty::List, env)?;
                if !(old == Ty::List && ty == Ty::Unit && lists::rebinds(value)) {
                    equal(ty, old)?;
                }
                Ok(Ty::Unit)
            }
            Node::Call { callee, args, .. }
                if callee == "vec_new"
                    && args.is_empty()
                    && self.callees.lookup(callee).is_empty() =>
            {
                Ok(Ty::List)
            }
            Node::Call { callee, args, .. } => {
                let sig = self.callees.lookup(callee).pop().map(|(_, sig)| sig.params);
                let is_list = |i: usize| sig.as_ref().and_then(|p| p.get(i)) == Some(&Ty::List);
                let types = args
                    .iter()
                    .enumerate()
                    .map(|(i, a)| self.taken(a, is_list(i), env))
                    .collect::<Check<Vec<_>>>()?;
                if let Some(sum) = sums::built(callee, &types, self.callees.records) {
                    return sum;
                }
                let result = call_type(callee, &types, self.callees)?;
                // The ordinary signature first, so wrong types/arity keep their diagnostics. A size
                // not proven positive refuses in the user image; the seed blob is not re-proved.
                if self.prove_alloc_size {
                    if let Some(size) = alloc_size::size_operand(callee, args) {
                        if !alloc_size::proven(size, env) {
                            return reject("lane.alloc.size_positive");
                        }
                    }
                }
                Ok(result)
            }
            Node::Return { value, .. } => {
                let ty = match value {
                    Some(v) => self.taken(v, self.result == Ty::List, env)?,
                    None => Ty::Unit,
                };
                equal(ty, self.result)?;
                Ok(Ty::Never)
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                equal(self.node(cond, env)?, Ty::I64)?;
                let a = self.block(then_branch, &mut env.clone())?;
                let b = match else_branch {
                    Some(b) => self.block(b, &mut env.clone())?,
                    None => Ty::Unit,
                };
                // Statement ifs can have a value on just one branch; both
                // values are discarded. Value contexts reject Unit downstream.
                if a == Ty::Unit || b == Ty::Unit {
                    Ok(Ty::Unit)
                } else {
                    unify(a, b)
                }
            }
            Node::While { cond, body, .. } => {
                self.loops += 1;
                equal(self.node(cond, env)?, Ty::I64)?;
                self.block(body, &mut env.clone())?;
                self.loops -= 1;
                Ok(Ty::Unit)
            }
            Node::For {
                var,
                start,
                end,
                body,
                attrs,
                ..
            } => {
                if !attrs.is_empty() {
                    return reject("lane.source.loop_attributes");
                }
                equal(self.node(start, env)?, Ty::I64)?;
                equal(self.node(end, env)?, Ty::I64)?;
                let mut local = env.clone();
                local.insert(var.clone(), Ty::I64);
                arrays::shadow(var, &mut local);
                alloc_size::forget(var, &mut local);
                self.loops += 1;
                self.block(body, &mut local)?;
                self.loops -= 1;
                Ok(Ty::Unit)
            }
            // `for x in list`: the list and its length are read once, x is a new name each round.
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } if self.is_list(collection, env)
                || self.taken(collection, true, env) == Ok(Ty::List) =>
            {
                let mut local = env.clone();
                local.insert(var.clone(), Ty::I64);
                arrays::shadow(var, &mut local);
                alloc_size::forget(var, &mut local);
                self.loops += 1;
                self.block(body, &mut local)?;
                self.loops -= 1;
                Ok(Ty::Unit)
            }
            Node::Break { .. } | Node::Continue { .. } => {
                if self.loops == 0 {
                    reject("lane.source.loop_exit_scope")
                } else {
                    Ok(Ty::Never)
                }
            }
            Node::As { expr, ty, .. } => {
                let from = value(self.node(expr, env)?);
                // Narrow source casts retain width semantics in subsequent expressions, but legacy
                // scalar IR erases that information. Both back ends convert i64 -> f64 with IEEE
                // round-to-nearest-even and f64 -> an integer by SATURATING truncation (NaN -> 0,
                // out of range -> the nearest number of the type). A value of i32 / u32 / 8 or 16
                // bits / a pointer has no operator and no return, so it reaches only a binding of
                // that type, an extern argument or a further cast; two u64 are compared.
                let word = matches!(from, Ty::I32 | Ty::U32 | Ty::U64 | Ty::Ptr);
                let int_like = word || matches!(from, Ty::I64 | Ty::Never);
                match ty {
                    TypeAnn::ScalarI64 if int_like || matches!(from, Ty::F64 | Ty::Small(_)) => {
                        Ok(Ty::I64)
                    }
                    TypeAnn::ScalarF64 if matches!(from, Ty::I64 | Ty::Never) => Ok(Ty::F64),
                    TypeAnn::ScalarI32 if int_like => Ok(Ty::I32),
                    TypeAnn::ScalarU32 if int_like => Ok(Ty::U32),
                    TypeAnn::Named(name) if name == "u64" && int_like => Ok(Ty::U64),
                    TypeAnn::RawPtr { .. } if int_like => Ok(Ty::Ptr),
                    ty if from == Ty::F64 => {
                        narrow(ty).map_or_else(|| reject("lane.source.cast"), Ok)
                    }
                    _ => reject("lane.source.cast"),
                }
            }
            // `print` lowers to runtime calls (src/eval/lower.rs, `Node::Print`). Only a compiler
            // with the `nbprint1` mark lowers it; others keep the refusal at the source site.
            Node::Print { args, .. } => self.print_statement(args, env),
            Node::FieldAccess {
                receiver, field, ..
            } => {
                self.node(receiver, env)?;
                Ok(self.callees.records.field(field))
            }
            // The values run as written, and the record is its address. Only a std body builds a text
            // from its three words.
            Node::StructLit { name, fields, .. }
                if self.callees.records.has(name) || !self.prove_alloc_size && name == "String" =>
            {
                for field in fields {
                    let ty = self.taken(&field.value, true, env)?;
                    equal(ty, self.callees.records.field(&field.name))?;
                }
                Ok(Ty::I64)
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } if self.callees.records.any() => {
                self.node(receiver, env)?;
                let ty = self.taken(value, true, env)?;
                equal(ty, self.callees.records.field(field))?;
                Ok(Ty::Unit)
            }
            Node::ExternBlock { .. } => reject("lane.extern.nested"),
            Node::FnDef(..) => reject("lane.source.nested_function"),
            Node::Const { .. }
            | Node::Export { .. }
            | Node::Import { .. }
            | Node::Tuple { .. }
            | Node::CallGrad { .. }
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
            | Node::CallTensorRand { .. }
            | Node::CallTensorConv2d { .. }
            | Node::LetTuple { .. }
            | Node::ArrayLit { .. }
            | Node::MapLit { .. }
            | Node::SetLit { .. }
            | Node::Block { .. }
            | Node::ForEach { .. }
            | Node::MethodCall { .. }
            | Node::ExternConst { .. }
            | Node::TypeAlias { .. }
            | Node::StructDef { .. }
            | Node::EnumDef { .. }
            | Node::StructLit { .. }
            | Node::SliceRange { .. }
            | Node::IndexAssign { .. }
            | Node::FieldAssign { .. }
            | Node::Match { .. }
            | Node::Try { .. }
            | Node::Ref { .. }
            | Node::Region { .. }
            | Node::Closure(..)
            | Node::TraitDef { .. }
            | Node::ImplBlock { .. } => Err(LaneProfileRejection::new(names::source(node))),
        }
    }
}

/// User functions and the admitted extern tier of one module.
pub(super) struct Admitted {
    pub(super) user: Functions,
    pub(super) externs: Functions,
    /// See `Callees::print`.
    pub(super) print: bool,
    pub(super) records: Records,
}

impl Admitted {
    /// The call-resolution chain of the user image over `seed`.
    pub(super) fn callees<'a>(&'a self, seed: &'a Functions) -> Callees<'a> {
        Callees {
            user: &self.user,
            externs: &self.externs,
            seed,
            print: self.print,
            records: &self.records,
        }
    }
}

/// Walk one function body under `callees`: parameters over `globals`. `prove_alloc_size` is set
/// for the user image only.
pub(super) fn walk_function(
    fd: &ast::FnDefData,
    sig: &Signature,
    globals: &BTreeMap<String, Ty>,
    callees: Callees,
    prove_alloc_size: bool,
) -> Check<()> {
    let mut env = globals.clone();
    let mut names = BTreeSet::new();
    for (p, ty) in fd.params.iter().zip(&sig.params) {
        if !names.insert(&p.name) {
            return reject("lane.source.duplicate_parameter");
        }
        env.insert(p.name.clone(), *ty);
        alloc_size::forget(&p.name, &mut env);
    }
    let mut walker = Source {
        callees,
        result: sig.result,
        loops: 0,
        prove_alloc_size,
        assigned: alloc_size::assigned_names(&fd.body),
    };
    let last = walker.block(&fd.body, &mut env)?;
    if sig.result == Ty::Unit && drops_last(fd) {
        return Ok(());
    }
    equal(last, sig.result)
}

/// User signatures and bodies: the user image rechecks its own functions here. `seed` is the
/// reached std seed tier, `print` the selected compiler's `nbprint1` mark (`Callees::print`),
/// `records` the records that the image sees.
pub(super) fn source_facts(
    source: &ast::Module,
    seed: &Functions,
    print: bool,
    records: &Records,
) -> Check<Admitted> {
    let mut functions = Functions::new();
    for node in &source.items {
        if let Node::FnDef(fd, _) = node {
            let at = node.span().start();
            let fault = |key| LaneProfileRejection::new(key).located(at);
            if crate::parser::unit_variants::is_inner(&fd.name) {
                return Err(fault("lane.source.nested_function"));
            }
            let sig = signature(fd, records).map_err(|r| r.in_function(&fd.name).located(at))?;
            if functions.insert(fd.name.clone(), sig).is_some() {
                return Err(fault("lane.source.duplicate_function").in_function(&fd.name));
            }
        }
    }
    let externs = admit_extern::collect_externs(&source.items, &functions)?;
    let callees = Callees {
        user: &functions,
        externs: &externs,
        seed,
        print,
        records,
    };
    let mut globals = BTreeMap::new();
    for node in &source.items {
        if let Node::Const {
            name,
            ty,
            value,
            attrs,
            ..
        } = node
        {
            (|| -> Check<()> {
                if !attrs.is_empty() {
                    return reject("lane.source.const_attributes");
                }
                if let Node::ArrayLit { elements, .. } = value.as_ref() {
                    return arrays::bind_const(name, ty.as_ref(), elements, &mut globals);
                }
                let actual = Source {
                    callees,
                    result: Ty::Unit,
                    loops: 0,
                    prove_alloc_size: true,
                    assigned: BTreeSet::new(),
                }
                .node(value, &mut globals.clone())?;
                if let Some(ty) = ty {
                    equal(actual, names::scalar_named(ty, records)?)?;
                }
                if !matches!(actual, Ty::I64 | Ty::F64)
                    || globals.insert(name.clone(), actual).is_some()
                {
                    return reject("lane.source.const_type");
                }
                Ok(())
            })()
            .map_err(|r| r.located(node.span().start()))?;
        }
    }
    // A declared type must not take a name that is typed by its spelling, or a name twice.
    let mut taken = BTreeSet::from(["String", "unit", "i64", "f64", "bool"]);
    let headers = &source.spelling.module_headers;
    let plain_import = |s: &Node| matches!(s, Node::Import { alias: None, .. });
    for node in &source.items {
        let checked: Check<()> = match node {
            Node::FnDef(fd, _) => walk_function(fd, &functions[&fd.name], &globals, callees, true)
                .map_err(|r| r.in_function(&fd.name)),
            Node::Const { .. } | Node::ExternBlock { .. } => Ok(()),
            // A plain project import names a module the bridge's resolver already linked into this
            // image; it has no runtime meaning, and the frozen parser skips the `;`-terminated item
            // (the bridge refuses an unterminated one). Calls bind only to functions in this image.
            Node::Import { alias: None, .. } => Ok(()),
            Node::Export {
                names, category, ..
            } if category.is_none() && names.iter().all(|n| callees.user.contains_key(n)) => Ok(()),
            Node::StructDef { name, fields, .. } if taken.insert(name) => fields
                .iter()
                .try_for_each(|f| names::scalar_named(&f.ty, records).map(drop)),
            Node::EnumDef {
                is_pub: false,
                name,
                variants,
                ..
            } if taken.insert(name) => variants
                .iter()
                .flat_map(|v| &v.payload)
                .try_for_each(|ty| names::scalar_named(ty, records).map(drop)),
            Node::TraitDef { name, methods, .. } if methods.is_empty() && taken.insert(name) => {
                Ok(())
            }
            // The compiler swallows the item after a file header `module m`.
            Node::Block { stmts, span }
                if headers.iter().any(|(s, _)| s == span) && stmts.iter().all(plain_import) =>
            {
                Ok(())
            }
            _ => reject("lane.source.top_level"),
        };
        checked.map_err(|r| r.located(node.span().start()))?;
    }
    // Keep established source refusals ahead of the entry ABI restriction.
    if functions
        .get("main")
        .is_some_and(|sig| sig.result == Ty::F64)
    {
        return Err(LaneProfileRejection::new("lane.entry.f64_result").in_function("main"));
    }
    Ok(Admitted {
        user: functions,
        externs,
        print,
        records: records.clone(),
    })
}
