// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations of a module that the tree evaluator runs, with the module that owns each.

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};

use super::const_sign::Variants;
use super::const_sign::written_below_zero;
use super::decls::constant_types;
use super::generics::{self, Given};
use super::lowering::imported_constant;
use super::ty::{Ty, int_of, through_ref};
use super::{Declared, Decls, Engine, Schemas, Typer, above_i64, elaborate};
use crate::ast::{FnDefData, Module, Node, Param, Span, TypeAnn};
use crate::eval::callees;
use crate::eval::string_record::std_method;
use crate::eval::struct_patterns::WRONG_STRUCT;
use crate::eval::type_aliases::LocalTypeAliases;
use crate::eval::{
    EvalBindingKind, EvalError, EvalOwnerGuard, UserFn, current_eval_owner, eval_bound_symbol,
    fn_table_install, fn_table_lookup, module_bindings, resolve_user_fn, symbol_owner,
};

struct Table {
    schemas: Schemas,
    /// Owner-scoped or bare constant name, and its declared type.
    constants: BTreeMap<String, Option<TypeAnn>>,
    /// The declared C functions and their results.
    foreign: BTreeMap<String, Option<TypeAnn>>,
    /// The generic functions at the integer types of their calls, by complete name.
    instances: RefCell<BTreeMap<String, Node>>,
    appends_only: bool,
    /// A struct pattern that reads a value of another type.
    refused: Cell<bool>,
    /// The constants written above `i64::MAX`, without a type.
    high: BTreeSet<String>,
    /// The constants without a type that calculate a number below 0.
    bits: BTreeSet<String>,
}

fn high_constants(module: &Module) -> BTreeSet<String> {
    let high = module.items.iter().filter_map(|item| match item {
        Node::Const {
            name,
            ty: None,
            value,
            ..
        } => above_i64(value).then(|| name.clone()),
        _ => None,
    });
    high.collect()
}

/// The constants of `module` that write no type and no number below 0, among those with a sign (`types`).
fn calculated_below_zero(
    module: &Module,
    types: &BTreeMap<String, Option<TypeAnn>>,
    key: &dyn Fn(&str, &str) -> String,
) -> BTreeSet<String> {
    let own = module.items.iter().filter_map(|item| match item {
        Node::Const {
            name,
            ty: None,
            value,
            ..
        } => Some((name, &**value)),
        _ => None,
    });
    let own: BTreeMap<&String, &Node> = own.collect();
    let low = own.keys().filter(|name| {
        let signed = matches!(types.get(**name), Some(Some(TypeAnn::ScalarI64)));
        let value = |of: &str| {
            let at = if of == name.as_str() {
                of.to_string()
            } else {
                key(name, of)
            };
            own.get(&at).map(|value| (*value).clone())
        };
        signed && !written_below_zero(name, true, &value)
    });
    low.map(|name| (*name).clone()).collect()
}

/// Register the functions of `module`, then the functions with their integer types written
/// out: the pass reads the signatures that the first step registers. The module that runs has
/// its operands in order too (`operand_order`).
pub(in crate::eval) fn install_fns(module: &Module) -> Result<Option<Module>, EvalError> {
    fn_table_install(module);
    let constants = module.items.iter().filter_map(|item| match item {
        Node::Const {
            name, ty, value, ..
        } => Some((name, ty, &**value)),
        _ => None,
    });
    let key = |reader: &str, name: &str| match symbol_owner(reader) {
        Some(owner) => module_bindings::owned_symbol(owner, name),
        None => name.to_string(),
    };
    let sign = |name: &str| imported_constant(name, true).filter(|ty| int_of(ty).is_some());
    let schemas = Schemas::new(module);
    let variants = Variants::of(&schemas.numbers);
    let constants = constants.chain(variants.constants());
    let constants = constant_types(constants, &key, &sign);
    let mut table = Table {
        bits: calculated_below_zero(module, &constants, &key),
        constants,
        schemas,
        foreign: callees::foreign_results(module, &LocalTypeAliases::new(&module.items))
            .into_iter()
            .map(|(name, ret, _)| (name, ret))
            .collect(),
        instances: RefCell::default(),
        appends_only: true,
        refused: Cell::new(false),
        high: high_constants(module),
    };
    // The appends of std are written before the operands are ordered, as in a build.
    let kept = elaborate(module, Typer::new(&table, Engine::Updates)).0;
    table.appends_only = false;
    let module = kept.as_ref().unwrap_or(module);
    let ordered = crate::eval::operand_order::normalize(module);
    let module = ordered.as_ref().unwrap_or(module);
    fn_table_install(module);
    let (mut typed, _) = elaborate(module, Typer::new(&table, Engine::Evaluator));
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
            let mut typer = Typer::new(&table, Engine::Evaluator);
            typer.numbers_of(module);
            let one = typer.item(&item);
            out.items.insert(0, one.unwrap_or(item));
        }
    }
    if table.refused.get() {
        return Err(EvalError::UnsupportedMsg(WRONG_STRUCT.to_string()));
    }
    if let Some(typed) = &typed {
        fn_table_install(typed);
    }
    Ok(typed.or(ordered).or(kept))
}

/// The integer result of the C function `name` of the module whose code is typed now: an imported
/// module declares its own, which the module that runs does not see.
#[cfg(feature = "cross-module-imports")]
fn owner_extern(name: &str) -> Option<TypeAnn> {
    use crate::qualified_enums::imported_const_declared_types;
    let owner = current_eval_owner()?;
    let bare = |module: &str| module.strip_prefix("crate.").unwrap_or(module).to_string();
    let mut declared = imported_const_declared_types(&format!("{name}()")).into_iter();
    let (_, ty) = declared.find(|(module, _)| bare(module) == bare(&owner))?;
    Some(ty).filter(|ty| int_of(ty).is_some())
}

#[cfg(not(feature = "cross-module-imports"))]
fn owner_extern(_name: &str) -> Option<TypeAnn> {
    None
}

/// The module of `found`. The test merge reaches an imported function by a forwarder, whose
/// module is that of its target.
fn owner_of(found: &UserFn) -> Option<String> {
    #[cfg(feature = "std-surface")]
    if found.owner.is_none() && found.body.len() == 1 {
        if let Node::FnDef(forwarder, _) = instantiate("", found, &Vec::new()) {
            if let Some(target) = module_bindings::forwarder_target(&forwarder) {
                return symbol_owner(target).map(str::to_string);
            }
        }
    }
    found.owner.clone()
}

fn declared(found: &UserFn) -> Declared {
    let owner = owner_of(found);
    #[cfg(feature = "cross-module-imports")]
    let ret = match (&found.owner, found.ret_type.clone()) {
        (Some(owner), Some(ty)) => Some(crate::ir::with_global_enums(|g| {
            let imports = g.qualified.module_imports.get(owner);
            let imports = imports.map_or(&[][..], Vec::as_slice);
            let own = |ty: &TypeAnn| {
                crate::project::std_struct_schema::own_type(&g.owned_layouts, owner, imports, ty)
            };
            let open = |name: &str| found.type_params.iter().any(|param| param == name);
            crate::eval::type_aliases::beside_params(&ty, &open, &own)
        })),
        (_, ret) => ret,
    };
    #[cfg(not(feature = "cross-module-imports"))]
    let ret = found.ret_type.clone();
    Declared {
        type_params: found.type_params.clone(),
        params: found.param_types.clone(),
        ret,
        foreign: false,
        owner,
    }
}

/// The function `found` with each type parameter replaced by its type in `at`.
fn instantiate(name: &str, found: &UserFn, at: &Given) -> Node {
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
    let names: Vec<String> = at.iter().map(|(name, _)| (*name).clone()).collect();
    crate::eval::type_names::each_type(&mut item, &|ty| generics::replace(ty, &names, at));
    item
}

impl Decls for Table {
    fn compares_bits(&self, name: &str) -> bool {
        let (keys, _) = module_bindings::const_lookup_keys(name);
        let own = keys.iter().find(|key| self.constants.contains_key(*key));
        own.is_some_and(|key| self.bits.contains(key))
    }

    fn high_constant(&self, name: &str) -> bool {
        self.high.contains(name)
    }

    fn callee(&self, name: &str, span: Span) -> Option<Declared> {
        let own = resolve_user_fn(name, span)
            .ok()
            .flatten()
            .map(|found| declared(&found));
        own.or_else(|| {
            let ret = match owner_extern(name) {
                Some(ret) => Some(ret),
                None => self.foreign.get(name)?.clone(),
            };
            Some(Declared {
                ret,
                foreign: true,
                ..Declared::default()
            })
        })
    }

    fn std_params(&self, name: &str, span: Span) -> Option<Vec<TypeAnn>> {
        let found = resolve_user_fn(name, span).ok().flatten()?;
        // `mindc test` binds a bare name of std to a function that only calls the owned one.
        let bound = match found.body.first() {
            Some(Node::Return { value, .. }) => value.as_deref(),
            _ => None,
        };
        let owner = match bound {
            Some(Node::Call { callee, .. }) => symbol_owner(callee),
            _ => None,
        };
        let owner = found.owner.as_deref().or(owner)?;
        owner.starts_with("std.").then(|| found.param_types.clone())
    }

    fn appends_only(&self) -> bool {
        self.appends_only
    }

    fn method(&self, function: &str, std: bool) -> Option<Declared> {
        let by_name = || {
            let scoped = module_bindings::owner_scoped_fn(function).ok().flatten();
            scoped
                .or_else(|| fn_table_lookup(function))
                .map(|found| declared(&found))
        };
        // Of a value of std the type is that of the function that runs for the method.
        match std.then(|| std_method::resolve(function, Span::new(0, 0))) {
            // The types as std writes them, as the bare name of std gives them.
            Some(Some(found)) => found.map(|found| Declared {
                ret: found.ret_type.clone(),
                ..declared(&found)
            }),
            _ => by_name(),
        }
    }

    fn constant(&self, name: &str, span: Span) -> Option<TypeAnn> {
        if let Some(bound) = eval_bound_symbol(span, EvalBindingKind::Value) {
            return self.constants.get(&bound)?.clone();
        }
        let (keys, _) = module_bindings::const_lookup_keys(name);
        keys.iter().find_map(|key| self.constants.get(key))?.clone()
    }

    fn qualified(&self, span: Span) -> bool {
        eval_bound_symbol(span, EvalBindingKind::Value).is_some()
    }

    fn instance(&self, callee: &str, span: Span, types: &[Ty]) -> Option<String> {
        let found = resolve_user_fn(callee, span).ok().flatten()?;
        let mut at = generics::given(&found.type_params, &found.param_types, types);
        // A borrow of an integer is that integer (`through_ref`).
        for (_, ty) in &mut at {
            if let Ty::Is(plain) = through_ref(Ty::Is(ty.clone())) {
                *ty = plain;
            }
        }
        // An `f32` is computed at its own width, like an integer type.
        at.retain(|(_, ty)| int_of(ty).is_some() || *ty == TypeAnn::ScalarF32);
        let suffix: String = at
            .iter()
            .map(|(name, ty)| format!("${name}{ty:?}"))
            .collect();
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

    fn refuse(&self, _span: Span, what: &'static str) {
        let own = !self.appends_only && what == WRONG_STRUCT;
        self.refused.set(self.refused.get() || own);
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
