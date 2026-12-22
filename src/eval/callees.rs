// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that the module being lowered can call: one table per module, with the
//! owner and the declared types of each name.
//!
//! The owner of an imported name is the module that the import resolver selects
//! (`active_module_table`); a name with two owners is absent, and a local definition wins.
//! Every method, field and `let` lookup of a callee reads this table, in every body: the body
//! of an `if`, a loop or a match arm lowers into a scratch sub-module that copies no
//! `fn_signatures`. No lookup reads a function of a module that the caller did not import.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use super::int_types::Declared;
use super::type_aliases::LocalTypeAliases;
use crate::ast::{Module, Node, Span, TypeAnn};
use crate::ir::IRModule;

#[derive(Clone, Default)]
struct Callee {
    /// The defining module; `None` outside a project.
    #[cfg_attr(not(feature = "cross-module-imports"), allow(dead_code))]
    owner: Option<String>,
    /// A generic function is a template: it has no signature in the IR.
    type_params: Vec<String>,
    params: Vec<TypeAnn>,
    ret: Option<TypeAnn>,
}

#[derive(Default)]
pub(crate) struct Callees {
    owner: Option<String>,
    functions: BTreeMap<String, Callee>,
}

thread_local! {
    static ACTIVE: RefCell<Rc<Callees>> = RefCell::default();
}

/// Build the table of `module` and install it for the lookups below.
pub(super) fn install(module: &Module, aliases: &LocalTypeAliases) {
    let table = Callees::of_module(module, aliases);
    ACTIVE.with(|active| active.replace(Rc::new(table)));
}

/// Register the installed signatures in `ir` (RFC 0012 §5.1): a `func.call` uses the declared
/// scalar and record types of its callee, not the all-i64 default.
pub(super) fn register(ir: &mut IRModule) {
    let table = ACTIVE.with(|active| active.borrow().clone());
    let concrete = |(_, callee): &(&String, &Callee)| callee.type_params.is_empty();
    for (name, callee) in table.functions.iter().filter(concrete) {
        let signature = (callee.params.clone(), callee.ret.clone());
        ir.fn_signatures.insert(name.clone(), signature);
    }
}

fn declared(callee: Callee) -> Declared {
    Declared {
        type_params: callee.type_params,
        params: callee.params,
        ret: callee.ret,
    }
}

/// The declared signature of the callee of the call at `span`.
pub(super) fn signature(callee: &str, span: Span) -> Option<Declared> {
    let found = ACTIVE.with(|active| active.borrow().resolve(callee, span));
    found.map(declared)
}

/// The declared signature of the function `name`.
pub(super) fn signature_of(name: &str) -> Option<Declared> {
    let found = ACTIVE.with(|active| active.borrow().functions.get(name).cloned());
    found.map(declared)
}

/// The declared return type of the callee of the call at `span`.
pub(super) fn returns(callee: &str, span: Span) -> Option<TypeAnn> {
    ACTIVE.with(|active| active.borrow().returns(callee, span))
}

/// The declared return type of the function `name`.
pub(super) fn returns_of(name: &str) -> Option<TypeAnn> {
    ACTIVE.with(|active| active.borrow().returns_of(name).cloned())
}

/// The declared parameter types of the function `name`, empty for an unknown one.
pub(super) fn params_of(name: &str) -> Vec<TypeAnn> {
    ACTIVE.with(|active| {
        let table = active.borrow();
        let callee = table.functions.get(name);
        callee.map_or_else(Vec::new, |c| c.params.clone())
    })
}

/// The registry key of the enum that the call at `span` returns, when it names one type.
pub(super) fn returned_enum(callee: &str, span: Span) -> Option<String> {
    let found = ACTIVE.with(|active| active.borrow().resolve(callee, span))?;
    let Some(TypeAnn::Named(name)) = found.ret else {
        return None;
    };
    #[cfg(feature = "cross-module-imports")]
    if let Some(owner) = found.owner {
        let key = crate::qualified_enums::enum_key(&owner, &name);
        return Some(key.unwrap_or(name));
    }
    Some(name)
}

impl Callees {
    pub(crate) fn of_module(module: &Module, aliases: &LocalTypeAliases) -> Self {
        #[cfg(feature = "cross-module-imports")]
        let owner = crate::qualified_enums::current_module_path();
        #[cfg(not(feature = "cross-module-imports"))]
        let owner = None;
        let mut table = Self {
            owner,
            functions: BTreeMap::new(),
        };
        #[cfg(feature = "cross-module-imports")]
        let external = crate::type_checker::cm_owned_fn_signatures(module);
        #[cfg(not(feature = "cross-module-imports"))]
        let external = crate::type_checker::bundled_std_fn_signatures(module)
            .cloned()
            .map(|signature| (None, signature));
        for (owner, (name, params, ret)) in external {
            let callee = table.imported(owner, params, ret);
            table.functions.insert(name, callee);
        }
        table.add_local(&module.items, aliases);
        table
    }

    /// The functions of the module. `Node::Block` is transparent: the parser gives a
    /// source-level `module name { ... }` wrapper as that node.
    fn add_local(&mut self, items: &[Node], aliases: &LocalTypeAliases) {
        for item in items {
            match item {
                Node::FnDef(fd, _) => {
                    let callee = Callee {
                        owner: self.owner.clone(),
                        type_params: fd.type_params.clone(),
                        params: fd.params.iter().map(|p| aliases.resolve(&p.ty)).collect(),
                        ret: fd.ret_type.as_ref().map(|ret| aliases.resolve(ret)),
                    };
                    self.functions.insert(fd.name.clone(), callee);
                }
                Node::Block { stmts, .. } => self.add_local(stmts, aliases),
                _ => {}
            }
        }
    }

    /// The callee of the call at `span`: a qualified call (`lib.f(x)`) names its module.
    fn resolve(&self, callee: &str, span: Span) -> Option<Callee> {
        #[cfg(not(feature = "cross-module-imports"))]
        let _ = span;
        #[cfg(feature = "cross-module-imports")]
        {
            use crate::project::active_module_table::{QualifiedFn, lookup_qualified_fn};
            if let QualifiedFn::Found(owner, found) = lookup_qualified_fn(span, callee) {
                return Some(self.imported(Some(owner), found.param_types, found.ret_type));
            }
        }
        self.functions.get(callee).cloned()
    }

    /// The callee of module `owner`: its return type names the owner of a struct whose bare
    /// name has several layouts in the project.
    fn imported(
        &self,
        owner: Option<String>,
        params: Vec<TypeAnn>,
        ret: Option<TypeAnn>,
    ) -> Callee {
        #[cfg(feature = "cross-module-imports")]
        let ret = match (&owner, ret) {
            (Some(module), Some(ty)) if owner != self.owner => {
                use crate::project::std_struct_schema::own_type;
                Some(crate::ir::with_global_enums(|g| {
                    let imports = g.qualified.module_imports.get(module);
                    let imports = imports.map_or(&[][..], Vec::as_slice);
                    own_type(&g.owned_layouts, module, imports, &ty)
                }))
            }
            (_, ret) => ret,
        };
        Callee {
            owner,
            type_params: Vec::new(),
            params,
            ret,
        }
    }

    /// The number of parameters that the callee of the call at `span` declares.
    pub(crate) fn arity(&self, callee: &str, span: Span) -> Option<usize> {
        Some(self.resolve(callee, span)?.params.len())
    }

    pub(super) fn returns(&self, callee: &str, span: Span) -> Option<TypeAnn> {
        self.resolve(callee, span)?.ret
    }

    pub(super) fn returns_of(&self, name: &str) -> Option<&TypeAnn> {
        self.functions.get(name)?.ret.as_ref()
    }
}
