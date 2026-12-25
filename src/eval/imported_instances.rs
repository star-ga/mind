// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Instances of a generic function that another module of an executable asks for.
//!
//! The declaring module emits them, so the body is lowered in its own scope (its functions,
//! constants and private items); each reader calls that one symbol. The plan is made from all
//! sources before the first module is lowered, in ordered maps, and the sources that decide it
//! are the sources that key the build cache. A call or a template outside the covered form is
//! not planned, and the gate (`lower::imported_generic`) refuses it.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::generic_instance::{Bound, symbol};
use super::{MonoCtx, MonoRequest, generic_scope, infer_concrete_arg_type, mangle_suffix};
use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::ir::IRModule;
use crate::type_checker::nerve_walk::walk;

#[derive(Clone)]
struct Instance {
    owner: String,
    generic: String,
    symbol: String,
    bound: Bound,
    ret: Option<TypeAnn>,
}

/// Reader module, then the span of the call in it.
type Plan = BTreeMap<String, BTreeMap<(usize, usize), Instance>>;

thread_local! {
    static PLAN: RefCell<Plan> = RefCell::default();
}

/// Clears the plan when the compile of the project ends.
pub(crate) struct PlanGuard;

impl Drop for PlanGuard {
    fn drop(&mut self) {
        PLAN.with(|plan| plan.borrow_mut().clear());
    }
}

/// Plan the instances of the program `modules`. The project module table must be installed.
/// Only an executable holds all readers and owners; any other artifact gets an empty plan.
pub(crate) fn install(modules: &[(String, Module)], executable: bool) -> PlanGuard {
    let plan = if executable {
        plan(modules)
    } else {
        Plan::new()
    };
    PLAN.with(|active| active.replace(plan));
    PlanGuard
}

/// Is the call at `span` of the module being compiled served by an instance that `owner` emits?
pub(crate) fn planned(span: Span, owner: &str) -> bool {
    lookup(span).is_some_and(|instance| instance.owner == owner)
}

fn lookup(span: Span) -> Option<Instance> {
    let reader = crate::qualified_enums::current_module_path()?;
    PLAN.with(|plan| {
        let plan = plan.borrow();
        plan.get(&reader)?.get(&(span.start(), span.end())).cloned()
    })
}

/// The symbol of the call: the planned instance of another module, else an own instance.
pub(super) fn call(callee: &str, args: &[Node], span: Span) -> Option<String> {
    match lookup(span) {
        Some(instance) if instance.generic == callee => Some(instance.symbol),
        _ => super::try_register_mono_instance(callee, args),
    }
}

/// Request from the drain of this module each instance that its readers call.
pub(super) fn request(ctx: &mut MonoCtx) {
    let Some(owner) = crate::qualified_enums::current_module_path() else {
        return;
    };
    PLAN.with(|plan| {
        for instance in plan.borrow().values().flat_map(BTreeMap::values) {
            if instance.owner == owner && ctx.templates.contains_key(&instance.generic) {
                ctx.requests
                    .entry(instance.symbol.clone())
                    .or_insert_with(|| MonoRequest {
                        generic_name: instance.generic.clone(),
                        bound: instance.bound.clone(),
                    });
            }
        }
    });
}

/// The signature of each instance that this module calls and another one emits.
pub(super) fn declare(ir: &mut IRModule) {
    let Some(reader) = crate::qualified_enums::current_module_path() else {
        return;
    };
    PLAN.with(|plan| {
        let plan = plan.borrow();
        for instance in plan.get(&reader).into_iter().flat_map(BTreeMap::values) {
            let params = instance.bound.iter().map(|(_, ty)| ty.clone()).collect();
            let signature = (params, instance.ret.clone());
            ir.fn_signatures.insert(instance.symbol.clone(), signature);
        }
    });
}

/// Add the spans of the calls in a branch of `if false`: that branch is not in the executable,
/// so its calls ask for no instance and are not refused.
pub(crate) fn never_run(node: &Node, spans: &mut BTreeSet<(usize, usize)>) {
    let Node::If {
        cond, then_branch, ..
    } = node
    else {
        return;
    };
    if matches!(cond.as_ref(), Node::Lit(Literal::Int(0), _)) {
        for stmt in then_branch {
            walk(stmt, &mut |inner| {
                if let Node::Call { span, .. } = inner {
                    spans.insert((span.start(), span.end()));
                }
            });
        }
    }
}

/// A template that another module can ask an instance of.
struct Template<'a> {
    owner: &'a str,
    type_param: &'a str,
    ret: Option<&'a TypeAnn>,
}

/// The covered templates: `pub fn f<T>(x: T)` whose name is generic in one module only, whose
/// body does not name `T` and calls no generic function.
fn templates(modules: &[(String, Module)]) -> BTreeMap<&str, Template<'_>> {
    let mut declared: BTreeMap<&str, usize> = BTreeMap::new();
    for item in modules.iter().flat_map(|(_, module)| &module.items) {
        walk(item, &mut |node| {
            if let Node::FnDef(fd, _) = node {
                if !fd.type_params.is_empty() {
                    *declared.entry(fd.name.as_str()).or_default() += 1;
                }
            }
        });
    }
    let mut found = BTreeMap::new();
    for (owner, module) in modules {
        for item in &module.items {
            let Node::FnDef(fd, _) = item else {
                continue;
            };
            let ([type_param], [param]) = (fd.type_params.as_slice(), fd.params.as_slice()) else {
                continue;
            };
            let is_t = |ty: &TypeAnn| matches!(ty, TypeAnn::Named(n) if n == type_param);
            let ret = fd.ret_type.as_ref();
            let covered = fd.is_pub
                && !fd.is_test
                && declared.get(fd.name.as_str()) == Some(&1)
                && is_t(&param.ty)
                && ret.is_none_or(|r| is_t(r) || mangle_suffix(r).is_some())
                && !fd
                    .body
                    .iter()
                    .any(|n| super::node_mentions_type_name(n, type_param));
            let mut calls_generic = false;
            walk(item, &mut |node| {
                if let Node::Call { callee, .. } = node {
                    calls_generic |= declared.contains_key(callee.as_str());
                }
            });
            if covered && !calls_generic {
                let template = Template {
                    owner: owner.as_str(),
                    type_param: type_param.as_str(),
                    ret,
                };
                found.insert(fd.name.as_str(), template);
            }
        }
    }
    found
}

fn plan(modules: &[(String, Module)]) -> Plan {
    let templates = templates(modules);
    let mut plan = Plan::new();
    if templates.is_empty() {
        return plan;
    }
    for (reader, module) in modules {
        let _module = crate::qualified_enums::ModuleGuard::install(reader.clone());
        let _scope = crate::type_checker::cross_module_types::seen::file_scope(module);
        let calls = reader_calls(reader, module, &templates);
        if !calls.is_empty() {
            plan.insert(reader.clone(), calls);
        }
    }
    plan
}

/// The planned calls of one module. An argument type is read as the lowering of an own generic
/// function reads it; a call in a closure or in a branch of `if false` is left to the gate.
fn reader_calls(
    reader: &str,
    module: &Module,
    templates: &BTreeMap<&str, Template<'_>>,
) -> BTreeMap<(usize, usize), Instance> {
    let mut own = BTreeSet::new();
    let mut fn_returns = HashMap::new();
    // Calls that are left to the gate.
    let mut left = BTreeSet::new();
    for item in &module.items {
        walk(item, &mut |node| match node {
            Node::FnDef(fd, _) => {
                own.insert(fd.name.as_str());
                if let Some(ret) = fd.ret_type.as_ref() {
                    if fd.type_params.is_empty() && mangle_suffix(ret).is_some() {
                        fn_returns.insert(fd.name.clone(), ret.clone());
                    }
                }
            }
            Node::ExternBlock { fns, .. } => own.extend(fns.iter().map(|f| f.name.as_str())),
            Node::Closure(..) => walk(node, &mut |inner| {
                if let Node::Call { span, .. } = inner {
                    left.insert((span.start(), span.end()));
                }
            }),
            _ => never_run(node, &mut left),
        });
    }
    let mut found = BTreeMap::new();
    for item in &module.items {
        let types = match item {
            Node::FnDef(fd, _) => generic_scope::arg_types(&fd.params, &fd.body, &fn_returns),
            _ => generic_scope::ArgTypes::new(),
        };
        walk(item, &mut |node| {
            let Node::Call { callee, args, span } = node else {
                return;
            };
            let ([arg], Some(template)) = (args.as_slice(), templates.get(callee.as_str())) else {
                return;
            };
            let at = (span.start(), span.end());
            let declared = crate::import_collision_gate::generic_calls::declaring_module(
                callee,
                *span,
                Some(reader),
                &own,
            );
            if left.contains(&at) || declared.as_deref() != Some(template.owner) {
                return;
            }
            let concrete = types.get(&arg.span()).cloned().or_else(|| match arg {
                Node::Lit(Literal::Ident(_), _) => None,
                _ => infer_concrete_arg_type(arg, &HashMap::new(), &fn_returns),
            });
            // Narrow and unsigned types are not covered.
            let Some(concrete) = concrete.filter(|ty| {
                matches!(
                    ty,
                    TypeAnn::ScalarI64 | TypeAnn::ScalarF64 | TypeAnn::ScalarBool
                )
            }) else {
                return;
            };
            let ret = template.ret.map(|ty| match ty {
                TypeAnn::Named(n) if n == template.type_param => concrete.clone(),
                other => other.clone(),
            });
            let bound = vec![(template.type_param.to_string(), concrete)];
            let instance = Instance {
                owner: template.owner.to_string(),
                generic: callee.clone(),
                symbol: symbol(callee, &bound),
                bound,
                ret,
            };
            found.insert(at, instance);
        });
    }
    found
}
