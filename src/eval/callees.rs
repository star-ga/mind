// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that the module being lowered can call: one table per module, with the owner
//! and the declared types of each name. The owner of an imported name is the module that the
//! import resolver selects (`active_module_table`); a name with two owners is absent, and a
//! local definition wins. Every method, field and `let` lookup of a callee reads this table, in
//! every body: the body of an `if`, a loop or a match arm lowers into a scratch sub-module that
//! copies no `fn_signatures`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

#[path = "callees_alias.rs"]
mod alias;
use super::{int_types::Declared, slice_abi::lists, type_aliases::LocalTypeAliases};
use crate::ast::{FnDefData, Literal, Module, Node, Span, TypeAnn};
use crate::ir::IRModule;
#[cfg(feature = "cross-module-imports")]
mod far_impls;
mod functions;
mod generic;
use alias::declared_of as of;
use functions::Functions;
pub(crate) use generic::impls_for_std;
pub(in crate::eval) use generic::{impl_meant, std_beside_own, std_result};

#[derive(Clone, Default)]
struct Callee {
    /// The defining module; `None` outside a project.
    owner: Option<String>,
    /// A generic function is a template: it has no signature in the IR.
    type_params: Vec<String>,
    params: Vec<TypeAnn>,
    ret: Option<TypeAnn>,
    /// Not a function of std: the module that is lowered defines it, or it is one of C.
    local: bool,
    /// A C function: only its result type is read; its arguments lower as before.
    foreign: bool,
}

#[derive(Default)]
pub(crate) struct Callees {
    owner: Option<String>,
    functions: Functions,
    /// The names that the module declares in an `extern` block.
    externs: BTreeSet<String>,
    /// The records of the module, and its enums as `enum E`, which no record is named.
    records: BTreeSet<String>,
    /// Does the file see an enum `String` of the program? The name is no word for a text then.
    enum_text: bool,
    /// Does it see any type `String` of the program? A text has the word `string` then.
    own_text: bool,
    /// The functions that `eval::desugar_traits` made of the `impl` blocks of the module, and those
    /// of the other files that have the name of a function of std.
    impls: BTreeSet<String>,
    /// Each function of the module, with the field that it gives back as it is
    /// (`fn p_len(p: P) -> i64 { return p.len; }`).
    reads: BTreeMap<String, Option<String>>,
    /// The C functions that a bare call reaches. They have no signature in the IR.
    foreign: BTreeMap<String, Callee>,
    /// Set for the receiver table of `call_arity`: it also reads the type that a `let` names
    /// and the type of a string literal. The table of the lowering does not.
    pub(super) written: bool,
}

thread_local! {
    static ACTIVE: RefCell<Rc<Callees>> = RefCell::default();
}

/// Build the table of `module` and install it for the lookups below.
pub(super) fn install(module: &Module, aliases: &LocalTypeAliases) {
    let table = Callees::of_module(module, aliases);
    ACTIVE.with(|active| active.replace(Rc::new(table)));
}

/// Register the signatures of the own functions in `ir` (RFC 0012 §5.1) for the `func.call` of
/// each. Std and the other files have more than a thousand, so [`register_called`] adds the ones
/// that a call names when all calls are known, and [`signature_in`] reads them before that.
pub(super) fn register(ir: &mut IRModule) {
    let table = ACTIVE.with(|active| active.borrow().clone());
    let signatures = table.functions.own().filter_map(|(name, callee)| {
        let signature = (callee.params.clone(), callee.ret.clone());
        (callee.type_params.is_empty()).then(|| (name.clone(), signature))
    });
    ir.fn_signatures.extend(signatures);
    ir.reads_callees = true;
}

/// The signature of the function `name` for a call in `ir`: one that `ir` declares, or one of
/// another file or of std. A branch has none.
pub(super) fn signature_in(ir: &IRModule, name: &str) -> Option<(Vec<TypeAnn>, Option<TypeAnn>)> {
    let known = ir.fn_signatures.get(name).cloned();
    known.or_else(|| {
        let table = ir
            .reads_callees
            .then(|| ACTIVE.with(|active| active.borrow().clone()))?;
        let callee = table.functions.get(name)?;
        (callee.type_params.is_empty()).then_some((callee.params, callee.ret))
    })
}

/// Add the signature of each function of another file and of std that a call of `ir` names.
pub(super) fn register_called(ir: &mut IRModule, called: &BTreeSet<String>) {
    for name in called {
        if let Some(signature) = signature_in(ir, name) {
            ir.fn_signatures.entry(name.clone()).or_insert(signature);
        }
    }
}

fn declared(callee: Callee) -> Declared {
    Declared {
        type_params: callee.type_params,
        params: callee.params,
        ret: callee.ret,
        foreign: callee.foreign,
        owner: callee.owner,
    }
}

/// Does the module define a function `name`? A call of that name is that function, also when
/// a variant has the name.
pub(super) fn is_local(name: &str) -> bool {
    ACTIVE.with(|active| active.borrow().reads.contains_key(name))
}

/// The declared signature of the callee of the call at `span`.
pub(super) fn signature(callee: &str, span: Span) -> Option<Declared> {
    let found = ACTIVE.with(|active| active.borrow().resolve(callee, span));
    found.map(declared)
}

/// The declared signature of the function `name`.
pub(super) fn signature_of(name: &str) -> Option<Declared> {
    let found = ACTIVE.with(|active| active.borrow().functions.get(name));
    found.map(declared)
}

/// Does an `extern` block of the module declare `name`? Then a bare `name` is no function of std.
pub(super) fn is_extern(name: &str) -> bool {
    ACTIVE.with(|active| active.borrow().externs.contains(name))
}

/// Is `name` a struct of the module itself?
pub(super) fn is_own_record(name: &str) -> bool {
    ACTIVE.with(|active| active.borrow().records.contains(name))
}

/// Is `name` a struct or an enum of the module itself?
pub(super) fn is_own_type(name: &str) -> bool {
    is_own_record(name) || is_own_record(&format!("enum {name}"))
}

/// Is `name` the word `String`, and an enum of the program here?
pub(super) fn is_no_text(name: &str) -> bool {
    name == "String" && ACTIVE.with(|active| active.borrow().enum_text)
}

/// Does the file see a type `String` of the program?
pub(super) fn has_own_text() -> bool {
    ACTIVE.with(|active| active.borrow().own_text)
}

/// Is `name` a method of an `impl` of the program?
pub(super) fn is_impl(name: &str) -> bool {
    ACTIVE.with(|active| active.borrow().impls.contains(name))
}

/// Has the program a function `name` that this file sees, or a method of an `impl` with it?
pub(super) fn program_gives(name: &str) -> bool {
    let of_program = |callee: &Callee| !of_std(callee);
    is_impl(name) || ACTIVE.with(|a| a.borrow().functions.has(name, of_program))
}

/// The methods of an `impl` of another file that have the name of a function of std.
pub(super) fn far_impl_names() -> BTreeSet<String> {
    #[cfg(feature = "cross-module-imports")]
    let found = far_impls::names();
    #[cfg(not(feature = "cross-module-imports"))]
    let found = BTreeSet::new();
    found
}

/// Has the module a method of an `impl`, or another file one with the name of a function of std?
pub(super) fn has_impls() -> bool {
    ACTIVE.with(|active| !active.borrow().impls.is_empty())
}

/// Has the program a function `name` with `params` parameters, in this file or in another one?
pub(super) fn program_has(name: &str, params: usize) -> bool {
    let of = |own: &Callee| own.local && own.params.len() == params;
    let here = ACTIVE.with(|active| active.borrow().functions.has(name, of));
    #[cfg(feature = "cross-module-imports")]
    let here = here
        || crate::project::active_module_table::with(|table| {
            table.is_some_and(|table| table.program_has(name, params))
        });
    here
}

/// Is `name` a C function, of an `extern` block of this module or of one that it imports?
pub(super) fn is_foreign(name: &str) -> bool {
    is_extern(name) || ACTIVE.with(|active| active.borrow().foreign.contains_key(name))
}

/// Outside a project the bundled std is the only import, and it has no owner.
fn of_std(callee: &Callee) -> bool {
    let std = |owner: &String| owner.starts_with("std.");
    !callee.local && callee.owner.as_ref().is_none_or(std)
}

/// The declared parameters of `name`, whose callee in the table is `callee`, when it is a function
/// of std. The table of a library has none: there no module of the project may export the name.
fn params_in_std(name: &str, callee: Option<Callee>) -> Option<Vec<TypeAnn>> {
    #[cfg(feature = "cross-module-imports")]
    if callee.is_none() {
        if is_extern(name) {
            return None;
        }
        return crate::project::active_module_table::with(|table| {
            let all = table?.exported_fn_candidate_refs(name);
            let std = all.iter().all(|(owner, _)| owner.starts_with("std."));
            let (_, function) = all.first().filter(|_| std)?;
            Some(function.param_types.clone())
        });
    }
    #[cfg(not(feature = "cross-module-imports"))]
    let _ = name;
    callee.filter(of_std).map(|callee| callee.params)
}

/// Does the call of `name` that the lowering writes itself reach std?
pub(super) fn reaches_std(name: &str) -> bool {
    let callee = ACTIVE.with(|active| active.borrow().functions.get(name));
    params_in_std(name, callee).is_some()
}

/// May `method` of a collection be a function of the program, as its `map_add` is for `m.add`?
pub(super) fn is_own_method(method: &str) -> bool {
    let table = ACTIVE.with(|active| active.borrow().clone());
    let own = |of: &&str| {
        let name = format!("{of}_{method}");
        let callee = table.functions.get(&name);
        table.externs.contains(&name) || callee.is_some_and(|callee| !of_std(&callee))
    };
    ["map", "set", "vec"].iter().any(own)
}

/// The declared parameters of the callee of the call at `span`, when it is a function of std.
pub(super) fn std_params(name: &str, span: Span) -> Option<Vec<TypeAnn>> {
    let callee = ACTIVE.with(|active| active.borrow().resolve(name, span));
    params_in_std(name, callee)
}

/// Can the module call a function of another file of the program, one that is not of std?
pub(super) fn has_foreign() -> bool {
    ACTIVE.with(|active| active.borrow().functions.has_far())
}

/// The declared return type of the callee of the call at `span`.
pub(super) fn returns(callee: &str, span: Span) -> Option<TypeAnn> {
    ACTIVE.with(|active| active.borrow().returns(callee, span))
}

/// The declared return type of the function `name`.
pub(super) fn returns_of(name: &str) -> Option<TypeAnn> {
    ACTIVE.with(|active| active.borrow().returns_of(name))
}

/// The declared parameter types of the function `name`, empty for an unknown one.
pub(super) fn params_of(name: &str) -> Vec<TypeAnn> {
    ACTIVE.with(|active| {
        let table = active.borrow();
        let callee = table.functions.get(name);
        callee.map_or_else(Vec::new, |c| c.params)
    })
}

/// Does the call at `span` name the module of `callee` (`lib.f(x)`)?
pub(super) fn names_module(callee: &str, span: Span) -> bool {
    #[cfg(feature = "cross-module-imports")]
    {
        use crate::project::active_module_table::{QualifiedFn, lookup_qualified_fn};
        matches!(lookup_qualified_fn(span, callee), QualifiedFn::Found(..))
    }
    #[cfg(not(feature = "cross-module-imports"))]
    {
        let _ = (callee, span);
        false
    }
}

/// Is `callee` a function that the module sees: its own, an `extern`, an imported, a std or a
/// builtin one? A variant of that name does not take its place at a call.
pub(super) fn names_fn(callee: &str, span: Span) -> bool {
    ACTIVE.with(|active| active.borrow().names(callee, span))
}

/// See [`Callees::method_over_field`].
pub(super) fn method_over_field(owner: &str, method: &str) -> Option<String> {
    ACTIVE.with(|active| active.borrow().method_over_field(owner, method))
}

/// Do `params` make a function a method without arguments of the record `owner`? A name with its
/// module (`crate.lib.P`) is not that of another module; `Self` is the record of an impl.
pub(super) fn is_method(params: &[TypeAnn], owner: &str) -> bool {
    let [param] = params else {
        return false;
    };
    let one_bare = |name: &str| !(name.contains('.') && owner.contains('.'));
    record(param).is_some_and(|name| {
        name == owner || name == "Self" || (one_bare(name) && bare(name) == bare(owner))
    })
}

fn bare(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

/// The record that a parameter takes by value or by reference.
fn record(ty: &TypeAnn) -> Option<&str> {
    match ty {
        TypeAnn::Named(name) => Some(name),
        TypeAnn::Ref { target, .. } => record(target),
        _ => None,
    }
}

/// Has another module of the program a function `name` that is a method of the record `owner`? A
/// function of std with the name of a field only gives back that field (`vec_len`, `map_cap`).
#[cfg(feature = "cross-module-imports")]
fn imported_method(name: &str, owner: &str) -> bool {
    crate::project::active_module_table::with(|table| {
        let found = table.map_or_else(Vec::new, |table| table.exported_fn_candidate_refs(name));
        found.iter().any(|(module, function)| {
            let params = function.param_types.iter().map(|ty| owned(module, ty));
            !module.starts_with("std.") && is_method(&params.collect::<Vec<_>>(), owner)
        })
    })
}

#[cfg(not(feature = "cross-module-imports"))]
fn imported_method(_name: &str, _owner: &str) -> bool {
    false
}

/// `ty`, written in `module`, with the owner of each struct that has several layouts in the project.
#[cfg(feature = "cross-module-imports")]
fn owned(module: &str, ty: &TypeAnn) -> TypeAnn {
    crate::ir::with_global_enums(|g| {
        let imports = g.qualified.module_imports.get(module);
        let imports = imports.map_or(&[][..], Vec::as_slice);
        crate::project::std_struct_schema::own_type(&g.owned_layouts, module, imports, ty)
    })
}

/// The field that `fd` gives back as it is, with the type that `items` declare for it. A float
/// is no such field: a call names the type of its result.
fn field_read(fd: &FnDefData, items: &[Node], aliases: &LocalTypeAliases) -> Option<String> {
    let ([param], [body]) = (&fd.params[..], &fd.body[..]) else {
        return None;
    };
    let value = match body {
        Node::Return { value, .. } => value.as_deref()?,
        value => value,
    };
    let Node::FieldAccess {
        receiver, field, ..
    } = value
    else {
        return None;
    };
    let own = matches!(&**receiver, Node::Lit(Literal::Ident(name), _) if *name == param.name);
    let owner = bare(record(&param.ty)?);
    let declared = items.iter().find_map(|item| match item {
        Node::StructDef { name, fields, .. } if name == owner => {
            let found = fields.iter().find(|f| f.name == *field)?;
            Some(aliases.resolve(&found.ty))
        }
        _ => None,
    })?;
    let float = matches!(declared, TypeAnn::ScalarF32 | TypeAnn::ScalarF64);
    let same = aliases.resolve(fd.ret_type.as_ref()?) == declared;
    (own && same && !float).then(|| field.clone())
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
            functions: Functions::of(module, owner.as_deref()),
            owner,
            impls: impls_for_std(module),
            ..Self::default()
        };
        table.add_local(&module.items, aliases);
        table.add_foreign(module, aliases);
        for (symbol, owner, (params, ret)) in crate::project::link_names::contested_fns() {
            // The symbol is exact, a name of the table may be a std function: only an own one stays.
            if table.functions.get(&symbol).is_none_or(|own| !own.local) {
                let callee = table.imported(Some(owner), params, ret);
                table.functions.insert(symbol, callee);
            }
        }
        #[cfg(feature = "cross-module-imports")]
        table.add_far_impls();
        table.enum_text = generic::enum_text(&table.records);
        table.own_text = table.enum_text
            || table.records.contains("String")
            || super::string_record::std_method::declared_elsewhere("String");
        table
    }

    /// [`names_fn`] by this table, for a pass that runs before one is installed.
    pub(crate) fn names(&self, callee: &str, span: Span) -> bool {
        self.externs.contains(callee)
            || self.functions.contains_key(callee)
            || crate::type_checker::resolve::is_builtin_fn(callee)
            || names_module(callee, span)
    }

    /// The functions of the module; `Node::Block` is the `module name { ... }` wrapper.
    fn add_local(&mut self, items: &[Node], aliases: &LocalTypeAliases) {
        for item in items {
            match item {
                Node::FnDef(fd, _) => {
                    let callee = Callee {
                        owner: self.owner.clone(),
                        type_params: fd.type_params.clone(),
                        params: fd.params.iter().map(|p| of(aliases, &p.ty)).collect(),
                        ret: fd.ret_type.as_ref().map(|ret| of(aliases, ret)),
                        local: true,
                        foreign: false,
                    };
                    self.functions.insert(fd.name.clone(), callee);
                    let read = field_read(fd, items, aliases);
                    self.reads.insert(fd.name.clone(), read);
                }
                // The record of a text, written again by the program, is the text of std.
                item if generic::text_again(item) => {}
                Node::StructDef { name, .. } => _ = self.records.insert(name.clone()),
                Node::EnumDef { name, .. } => _ = self.records.insert(format!("enum {name}")),
                Node::ExternBlock { fns, .. } => {
                    for own in fns {
                        self.externs.insert(own.name.clone());
                        if let Some(mut callee) = self.functions.get(&own.name) {
                            callee.local = true;
                            self.functions.insert(own.name.clone(), callee);
                        }
                    }
                }
                Node::Block { stmts, .. } => self.add_local(stmts, aliases),
                _ => {}
            }
        }
    }

    /// A declared C function types its calls as a function of the program does. A declaration
    /// of this module hides an imported function of its name; an imported one does not.
    fn add_foreign(&mut self, module: &Module, aliases: &LocalTypeAliases) {
        for (name, ret, local) in foreign_results(module, aliases) {
            let own = self.functions.get(&name);
            if own.is_some_and(|found| !local || found.owner == self.owner) {
                continue;
            }
            let callee = Callee {
                ret,
                local: true,
                foreign: true,
                ..Callee::default()
            };
            self.foreign.insert(name, callee);
        }
    }

    /// The callee of the call at `span`: a qualified call (`lib.f(x)`) names its module.
    fn resolve(&self, callee: &str, span: Span) -> Option<Callee> {
        #[cfg(feature = "cross-module-imports")]
        {
            use crate::project::active_module_table::{QualifiedFn, lookup_qualified_fn};
            if let QualifiedFn::Found(owner, found) = lookup_qualified_fn(span, callee) {
                return Some(self.imported(Some(owner), found.param_types, found.ret_type));
            }
        }
        if let Some(foreign) = self.foreign.get(callee) {
            return Some(foreign.clone());
        }
        if let Some((owner, (params, ret))) = crate::project::link_names::declared(callee, span) {
            return Some(self.imported(Some(owner), params, ret));
        }
        self.functions.get(callee)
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
            (Some(module), Some(ty)) if owner != self.owner => Some(owned(module, &ty)),
            (_, ret) => ret,
        };
        Callee {
            owner,
            type_params: Vec::new(),
            params: lists::all(&params),
            ret: ret.as_ref().map(lists::listed),
            local: false,
            foreign: false,
        }
    }

    /// The declared parameter types and return type of the callee of the call at `span`.
    pub(crate) fn declared_at(
        &self,
        callee: &str,
        span: Span,
    ) -> Option<(Vec<TypeAnn>, Option<TypeAnn>)> {
        let found = self.resolve(callee, span)?;
        Some((found.params, found.ret))
    }

    /// The function that `value.method()` calls on a value of the record `owner` that has a field
    /// `method` too. `None` when the record has no such method, or when the method gives back
    /// that field: the read of the field has the same value.
    pub(crate) fn method_over_field(&self, owner: &str, method: &str) -> Option<String> {
        let name = format!("{}_{method}", bare(owner).to_lowercase());
        let calls = match (self.reads.get(&name), self.functions.get(&name)) {
            (Some(Some(read)), _) if read == method => false,
            (Some(_), Some(own)) => is_method(&own.params, owner),
            // Another module can have a record of the same name, with a method of its own.
            _ => self.method_of_another(owner, &name),
        };
        (calls && self.std_beside_own(owner, method).is_none()).then_some(name)
    }

    /// The number of parameters that the callee of the call at `span` declares.
    pub(crate) fn arity(&self, callee: &str, span: Span) -> Option<usize> {
        let found = self.resolve(callee, span).filter(|found| !found.foreign);
        Some(found?.params.len())
    }

    pub(crate) fn returns(&self, callee: &str, span: Span) -> Option<TypeAnn> {
        self.resolve(callee, span)?.ret
    }

    pub(super) fn returns_of(&self, name: &str) -> Option<TypeAnn> {
        self.functions.get(name)?.ret
    }
}

/// Each C function: its name, its integer or `bool` result, and whether it is declared here.
pub(super) fn foreign_results(
    module: &Module,
    aliases: &LocalTypeAliases,
) -> Vec<(String, Option<TypeAnn>, bool)> {
    let mut found = Vec::new();
    #[cfg(feature = "cross-module-imports")]
    {
        use crate::project::active_module_table::visible_externs;
        let owner = crate::qualified_enums::current_module_path();
        for ext in visible_externs(owner.as_deref()) {
            found.push((ext.name, ext.ret_type.filter(is_scalar), false));
        }
    }
    local_foreign(&module.items, aliases, &mut found);
    found
}

fn local_foreign(
    items: &[Node],
    aliases: &LocalTypeAliases,
    found: &mut Vec<(String, Option<TypeAnn>, bool)>,
) {
    for item in items {
        match item {
            Node::ExternBlock { fns, .. } => {
                for function in fns {
                    let ret = function.ret_type.as_ref().map(|ret| aliases.resolve(ret));
                    found.push((function.name.clone(), ret.filter(is_scalar), true));
                }
            }
            Node::Block { stmts, .. } => local_foreign(stmts, aliases, found),
            _ => {}
        }
    }
}

/// An integer or `bool` type. Another result of a C function is typed as before.
fn is_scalar(ty: &TypeAnn) -> bool {
    matches!(
        ty,
        TypeAnn::ScalarI32 | TypeAnn::ScalarI64 | TypeAnn::ScalarU32 | TypeAnn::ScalarBool
    ) || matches!(ty, TypeAnn::Named(name) if matches!(name.as_str(),
        "i8" | "u8" | "i16" | "u16" | "i32" | "u32" | "i64" | "u64" | "isize" | "usize" | "bool"))
}
