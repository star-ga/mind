// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations of a module that the tree evaluator runs, with the module that owns each.

use std::any::Any;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use super::decls::constant_type;
use super::ty::Ty;
use super::{Declared, Decls, Engine, Schemas, Typer, elaborate};
use crate::ast::{FnDefData, Module, Node, Param, Span, TypeAnn};
use crate::eval::{
    EvalBindingKind, EvalOwnerGuard, UserFn, current_eval_owner, eval_bound_symbol,
    fn_table_install, fn_table_lookup, module_bindings, resolve_user_fn, symbol_owner,
};

struct Table {
    schemas: Schemas,
    /// Owner-scoped or bare constant name, and its declared type.
    constants: BTreeMap<String, Option<TypeAnn>>,
    /// The generic functions at the integer types of their calls, by complete name.
    instances: RefCell<BTreeMap<String, Node>>,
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
        instances: RefCell::default(),
    };
    let (mut typed, _) = elaborate(module, &table, Engine::Evaluator);
    // An instance may call another one: type each new one until there is none.
    let mut done = BTreeSet::new();
    loop {
        let all = table.instances.borrow().clone();
        let new = all
            .into_iter()
            .filter(|(name, _)| done.insert(name.clone()));
        let new: Vec<Node> = new.map(|(_, item)| item).collect();
        if new.is_empty() {
            break;
        }
        let out = typed.get_or_insert_with(|| module.clone());
        for item in new {
            let one = Typer::new(&table, Engine::Evaluator).item(&item);
            out.items.insert(0, one.unwrap_or(item));
        }
    }
    if let Some(typed) = &typed {
        fn_table_install(typed);
    }
    typed.or(ordered)
}

fn declared(found: UserFn) -> Declared {
    #[cfg(feature = "cross-module-imports")]
    let ret = match (&found.owner, found.ret_type) {
        (Some(owner), Some(ty)) => Some(crate::ir::with_global_enums(|g| {
            let imports = g.qualified.module_imports.get(owner);
            let imports = imports.map_or(&[][..], Vec::as_slice);
            crate::project::std_struct_schema::own_type(&g.owned_layouts, owner, imports, &ty)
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

/// The function `found` with each type parameter replaced by its type in `at`.
fn instantiate(name: &str, found: &UserFn, at: &[(&String, TypeAnn)]) -> Node {
    let span = Span::new(0, 0);
    let params = found.params.iter().zip(&found.param_types);
    let params = params.map(|(name, ty)| Param {
        name: name.clone(),
        ty: ty.clone(),
        span,
    });
    let data = FnDefData {
        is_pub: false,
        is_test: false,
        name: name.to_string(),
        type_params: Vec::new(),
        params: params.collect(),
        ret_type: found.ret_type.clone(),
        body: found.body.clone(),
        reap_threshold: None,
        attrs: Vec::new(),
    };
    let mut item = Node::FnDef(Box::new(data), span);
    crate::eval::type_names::each_type(&mut item, &|ty| {
        let is = |name: &String| matches!(ty, TypeAnn::Named(n) if n == name);
        let given = at.iter().find(|(name, _)| is(name));
        given.map_or_else(|| ty.clone(), |(_, given)| given.clone())
    });
    item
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

    fn instance(&self, callee: &str, span: Span, types: &[Ty]) -> Option<String> {
        let found = resolve_user_fn(callee, span).ok().flatten()?;
        let mut suffix = String::new();
        let mut at: Vec<(&String, TypeAnn)> = Vec::new();
        for (ty, given) in found.param_types.iter().zip(types) {
            let given = given.clone().or_i64();
            let is = |param: &&String| matches!(ty, TypeAnn::Named(name) if name == *param);
            if let Some(param) = found.type_params.iter().find(is)
                && at.iter().all(|(known, _)| *known != param)
                && given.int().is_some()
            {
                let given = given.ann();
                suffix += &format!("${given:?}");
                at.push((param, given));
            }
        }
        if at.is_empty() {
            return None;
        }
        let base = callee.rsplit("::").next().unwrap_or(callee);
        let bare = format!("{}{suffix}", module_bindings::symbol_display_name(base));
        let name = match &found.owner {
            Some(owner) => module_bindings::owned_symbol(owner, &bare),
            None => bare,
        };
        let mut instances = self.instances.borrow_mut();
        let instance = instances.entry(name.clone());
        instance.or_insert_with(|| instantiate(&name, &found, &at));
        Some(name)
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
