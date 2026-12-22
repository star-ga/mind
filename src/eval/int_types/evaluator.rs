// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations of a module that the tree evaluator runs, with the module that owns each.

use std::any::Any;
use std::collections::BTreeMap;

use super::decls::constant_type;
use super::{Declared, Decls, Engine, Schemas, elaborate};
use crate::ast::{Module, Node, Span, TypeAnn};
use crate::eval::{
    EvalBindingKind, EvalOwnerGuard, UserFn, current_eval_owner, eval_bound_symbol,
    fn_table_install, fn_table_lookup, module_bindings, resolve_user_fn, symbol_owner,
};

struct Table {
    schemas: Schemas,
    /// Owner-scoped or bare constant name, and its declared type.
    constants: BTreeMap<String, Option<TypeAnn>>,
}

/// Register the functions of `module`, then the functions with their integer types written
/// out: the pass reads the signatures that the first step registers. The module that runs has
/// its operands in order too (`operand_order`).
pub(in crate::eval) fn install_fns(module: &Module) -> Option<Module> {
    let ordered = crate::eval::operand_order::normalize(module);
    let module = ordered.as_ref().unwrap_or(module);
    fn_table_install(module);
    let constants = module.items.iter().filter_map(|item| match item {
        Node::Const {
            name, ty, value, ..
        } => Some((name.clone(), constant_type(ty, value))),
        _ => None,
    });
    let table = Table {
        schemas: Schemas::new(module),
        constants: constants.collect(),
    };
    let (typed, _) = elaborate(module, &table, Engine::Evaluator);
    if let Some(typed) = &typed {
        fn_table_install(typed);
    }
    typed.or(ordered)
}

fn declared(found: UserFn) -> Declared {
    #[cfg(feature = "cross-module-imports")]
    let ret = match (&found.owner, found.ret_type) {
        (Some(owner), Some(ty)) => Some(crate::ir::with_global_enums(|g| {
            crate::project::std_struct_schema::own_type(&g.owned_layouts, owner, &ty)
        })),
        (_, ret) => ret,
    };
    #[cfg(not(feature = "cross-module-imports"))]
    let ret = found.ret_type;
    Declared {
        type_params: found.type_params,
        params: found.param_types,
        ret,
    }
}

impl Decls for Table {
    fn callee(&self, name: &str, span: Span) -> Option<Declared> {
        resolve_user_fn(name, span).ok().flatten().map(declared)
    }

    fn method(&self, function: &str) -> Option<Declared> {
        let scoped = module_bindings::owner_scoped_fn(function).ok().flatten();
        scoped.or_else(|| fn_table_lookup(function)).map(declared)
    }

    fn constant(&self, name: &str, span: Span) -> Option<TypeAnn> {
        if let Some(bound) = eval_bound_symbol(span, EvalBindingKind::Value) {
            return self.constants.get(&bound)?.clone();
        }
        let (keys, _) = module_bindings::const_lookup_keys(name);
        keys.iter().find_map(|key| self.constants.get(key))?.clone()
    }

    fn owner(&self) -> Option<String> {
        current_eval_owner()
    }

    fn schemas(&self) -> &Schemas {
        &self.schemas
    }

    fn enter(&self, name: &str) -> Option<Box<dyn Any>> {
        Some(Box::new(EvalOwnerGuard::enter(symbol_owner(name))))
    }
}
