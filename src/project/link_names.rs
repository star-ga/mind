// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Link names by origin, for the objects of one linked unit.
//!
//! A program may define a function with the name of a std or runtime function. A linker knows one
//! definition for a name, so such a name is CONTESTED: the function of the program keeps it (a
//! host and a C object find it there), and the other two yield: `mind.std.<name>` for std,
//! `__mind_rt_<name>` for the runtime. No source can write either: a `.` is no part of a name,
//! and `__mind_` names are refused. A build without a contested name is the same byte for byte.
//!
//! The names live in the open linked unit (`link::LinkedUnitScope`). A build of objects sets them,
//! and so do `mindc test`, `mindc check` and a native build, which ask what a call means there. The
//! IR that `--emit-mic3`, `--emit-evidence` and `--emit-mlir` show is made without them and keeps
//! the source names.
//!
//! Which function a written call means is decided in [`calls`]. A call that the compiler makes
//! itself (`print`, `v[i]`, a for-each loop, a method of a string) always means the runtime.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use super::program_names::given_without_import;
use super::stdlib::bundled_module_ast;
use crate::ast::{FnDefData, Module, Node, TypeAnn};
use crate::test::std_import_fns::std_link_set::{
    AMBIENT_STD, LATE_RUNTIME_FNS, in_no_build, runtime_support_exports,
};
use crate::type_checker::cross_module_types::seen::Scope;

mod calls;
mod unit;
pub(crate) use calls::{
    FileScope, call, contested_calls, contested_fns, declared, differing, meant, method_call,
    program_calls,
};

/// The object symbol prefix of a std function whose name the program defines too.
const STD_PREFIX: &str = "mind.std.";
/// The object symbol prefix of a runtime function whose name the program defines too.
const RUNTIME_PREFIX: &str = "__mind_rt_";
/// The std module whose `pub` functions have link names of their own.
const POSIX: &str = "std.posix";

/// The declared parameter and return types of a function.
type Signature = (Vec<TypeAnn>, Option<TypeAnn>);

/// One function of the program's own sources.
#[cfg_attr(test, derive(Debug))]
struct ProgramFn {
    module: String,
    /// Another file sees it: `pub` where its file has no `export` list, else named in the list.
    given: bool,
    /// A method of an `impl`.
    method: bool,
    signature: Signature,
}

/// The contested names of one linked unit.
#[cfg_attr(test, derive(Debug))]
pub(crate) struct LinkNames {
    /// The module paths of the program.
    modules: BTreeSet<String>,
    /// The functions of the program, by name.
    program: BTreeMap<String, Vec<ProgramFn>>,
    /// The struct and enum names that each module of the program declares.
    types: BTreeMap<String, BTreeSet<String>>,
    /// The declared type of each struct field of the program, `None` when two differ.
    fields: BTreeMap<String, Option<TypeAnn>>,
    /// The structs and enums of the program and of the std modules of this unit.
    records: BTreeSet<String>,
    /// Contested source name: the std modules of this unit that define it `pub`.
    std: BTreeMap<String, Vec<&'static str>>,
    /// Contested object symbols that a std module exports.
    std_symbols: BTreeSet<String>,
    /// Contested object symbols that std defines, private ones included.
    std_all: BTreeSet<String>,
    /// Contested names of the runtime support.
    runtime: BTreeSet<&'static str>,
    /// The calls in the constants of the program that mean a function with such a name.
    in_constants: calls::Constants,
}

thread_local! {
    /// This thread compiles std modules, not sources of the program.
    static STD_OBJECTS: Cell<bool> = const { Cell::new(false) };
}

/// Find the contested names of the open linked unit: `sources` are the program's sources with
/// their module paths, `closure` the std modules that the unit compiles.
pub(crate) fn open<'a>(
    sources: impl IntoIterator<Item = (String, &'a str)>,
    closure: &BTreeSet<&'static str>,
) {
    let sources = sources.into_iter();
    let sources = sources.filter(|(path, text)| !LinkNames::is_std(path, text));
    // A source that does not parse reports its error in its own compile.
    let parsed = sources.filter_map(|(path, text)| Some((path, crate::parser::parse(text).ok()?)));
    open_parsed(parsed.collect(), closure);
}

/// [`open`] of the sources of the program that std does not have, as they parse.
fn open_parsed(sources: Vec<(String, Module)>, closure: &BTreeSet<&'static str>) {
    let names = LinkNames::new(&sources, closure);
    let contested = !(names.std.is_empty() && names.std_all.is_empty() && names.runtime.is_empty());
    super::link::set_names(contested.then(|| Rc::new(names)));
}

/// Open the contested names of the program `files`, its sources with their module paths, for a route
/// that builds no object of this back end: a bare call means in `mindc check` and in a native build
/// what it means here. Under the module table of the program. Nothing opens or is parsed where a build
/// has opened them already, or where no function without `pub` has a name of std or of the runtime.
/// A check that is not `asked` for types opens them with the first question, which may never come.
pub(crate) fn open_for_check(
    files: &[(String, &str)],
    asked: bool,
) -> Option<super::LinkedUnitScope> {
    let contested = |t: &super::module_table::ModuleTable| {
        t.any_unshown(|name| {
            let of_std = |(module, _): &(&str, _)| module.starts_with("std.");
            runtime_support_exports().contains(name)
                || t.exported_fn_candidate_refs(name).iter().any(of_std)
        })
    };
    if contested_unit() || !super::active_module_table::with(|t| t.is_some_and(contested)) {
        return None;
    }
    let unit = super::LinkedUnitScope::open();
    if asked {
        find(files);
        return Some(unit);
    }
    let copy = |(module, text): &(String, &str)| (module.clone(), text.to_string());
    let files: Vec<(String, String)> = files.iter().map(copy).collect();
    super::link::find_names_late(Box::new(move || {
        // The names are those of an opening before the first file: no module is read then.
        let _none = crate::qualified_enums::ModuleGuard::none();
        let files = files.iter().map(|(module, text)| (module.clone(), &**text));
        find(&files.collect::<Vec<_>>());
    }));
    Some(unit)
}

/// Find the contested names of the program `files` for the open unit.
fn find(files: &[(String, &str)]) {
    // Both questions read each file as it parses now.
    let parsed = files
        .iter()
        .filter_map(|file| Some((file, crate::parser::parse(file.1).ok()?)));
    let mut parsed: Vec<(&(String, &str), Module)> = parsed.collect();
    let trees: Vec<_> = parsed
        .iter()
        .map(|((module, _), tree)| (module.clone(), tree))
        .collect();
    let mut closure = super::substrate_link::closure_of_trees(&trees);
    let own = files.iter().map(|(module, _)| module.as_str());
    super::substrate_link::drop_project_supplied(&mut closure, own);
    parsed.retain(|((module, text), _)| !LinkNames::is_std(module, text));
    let own = parsed
        .into_iter()
        .map(|((module, _), tree)| (module.clone(), tree));
    open_parsed(own.collect(), &closure);
}

/// The contested names of the open unit, if it has any.
fn active() -> Option<Rc<LinkNames>> {
    super::link::names()
}

/// The contested names of a moment: the same ones answer the same.
#[derive(Default)]
pub(crate) struct Unit(Option<Rc<LinkNames>>);

impl Unit {
    pub(crate) fn open() -> Self {
        Self(active())
    }

    pub(crate) fn is(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(one), Some(other)) => Rc::ptr_eq(one, other),
            (one, other) => one.is_none() && other.is_none(),
        }
    }
}

/// True when the open linked unit has a contested name.
pub(crate) fn contested_unit() -> bool {
    active().is_some()
}

/// [`LinkNames::hides_private`] for the open unit: the type check and the linkage plan ask it too.
/// `imported`: a std module that the file imports, or that one of these gives on.
/// `Ok(x)` and the other variants of the language mean no function without `pub` of another file.
/// A built-in name (`max`, `floor`) is no such name: the function of the program has the call.
pub(crate) fn hides_private(name: &str, imported: impl Fn(&str) -> bool) -> bool {
    super::program_names::is_variant(name)
        || active().is_some_and(|names| names.hides_private(name, imported))
}

/// The functions of `items` by name: `module` blocks are transparent, and a method of an
/// `impl` is the function `<type>_<method>`.
fn functions<'a>(items: &'a [Node], out: &mut Vec<(String, &'a FnDefData)>) {
    for item in items {
        match item {
            Node::FnDef(fd, _) => out.push((fd.name.clone(), &**fd)),
            Node::Block { stmts, .. } => functions(stmts, out),
            Node::ImplBlock {
                type_name, methods, ..
            } => {
                let methods = methods.iter().filter_map(|m| match m {
                    Node::FnDef(fd, _) => Some(&**fd),
                    _ => None,
                });
                let of_type = type_name.to_lowercase();
                out.extend(methods.map(|fd| (format!("{of_type}_{}", fd.name), fd)));
            }
            _ => {}
        }
    }
}

/// The names that [`functions`] makes of the methods of an `impl`.
fn methods(items: &[Node], out: &mut BTreeSet<String>) {
    for item in items {
        match item {
            Node::Block { stmts, .. } => methods(stmts, out),
            Node::ImplBlock { .. } => {
                let mut found = Vec::new();
                functions(std::slice::from_ref(item), &mut found);
                out.extend(found.into_iter().map(|(name, _)| name));
            }
            _ => {}
        }
    }
}

/// The names of the `export` lists of `items`.
fn exports<'a>(items: &'a [Node], out: &mut BTreeSet<&'a String>) {
    for item in items {
        match item {
            Node::Export { names, .. } => out.extend(names),
            Node::Block { stmts, .. } => exports(stmts, out),
            _ => {}
        }
    }
}

fn signature(fd: &FnDefData) -> Signature {
    let params = fd.params.iter().map(|p| p.ty.clone()).collect();
    (params, fd.ret_type.clone())
}

/// The declared signature of the `pub` function `name` of the std module `module`.
fn std_signature(module: &str, name: &str) -> Option<Signature> {
    let mut found = Vec::new();
    functions(&bundled_module_ast(module)?.items, &mut found);
    let of_name = |(n, fd): &&(String, &FnDefData)| n == name && fd.is_pub;
    found.iter().find(of_name).map(|(_, fd)| signature(fd))
}

fn fields(
    items: &[Node],
    out: &mut BTreeMap<String, Option<TypeAnn>>,
    types: &mut BTreeSet<String>,
) {
    for item in items {
        match item {
            Node::EnumDef { name, .. } => {
                types.insert(name.clone());
            }
            Node::StructDef { name, fields, .. } => {
                types.insert(name.clone());
                for field in fields {
                    let known = out.entry(field.name.clone());
                    let ty = known.or_insert_with(|| Some(field.ty.clone()));
                    if ty.as_ref() != Some(&field.ty) {
                        *ty = None;
                    }
                }
            }
            Node::Block { stmts, .. } => self::fields(stmts, out, types),
            _ => {}
        }
    }
}

/// The names of the structs and enums of `items`.
fn types(items: &[Node], out: &mut BTreeSet<String>) {
    for item in items {
        match item {
            Node::StructDef { name, .. } | Node::EnumDef { name, .. } => {
                out.insert(name.clone());
            }
            Node::Block { stmts, .. } => types(stmts, out),
            _ => {}
        }
    }
}

impl LinkNames {
    fn add_source(&mut self, path: &str, module: &Module) {
        self.modules.insert(path.to_string());
        let mut found = Vec::new();
        functions(&module.items, &mut found);
        let (mut of_impl, mut exported) = (BTreeSet::new(), BTreeSet::new());
        methods(&module.items, &mut of_impl);
        exports(&module.items, &mut exported);
        for (name, fd) in found {
            let given = match exported.is_empty() {
                true => fd.is_pub,
                false => exported.contains(&fd.name),
            };
            let method = of_impl.contains(&name);
            self.program.entry(name).or_default().push(ProgramFn {
                module: path.to_string(),
                given,
                method,
                signature: signature(fd),
            });
        }
        fields(&module.items, &mut self.fields, &mut self.records);
        let own = self.types.entry(path.to_string()).or_default();
        types(&module.items, own);
    }

    fn add_std(&mut self, module: &'static str) {
        let mut found = Vec::new();
        if let Some(ast) = bundled_module_ast(module) {
            fields(&ast.items, &mut BTreeMap::new(), &mut self.records);
            functions(&ast.items, &mut found);
        }
        let ambient = AMBIENT_STD.contains(&module);
        for (name, fd) in found {
            if in_no_build(module, &name) || LATE_RUNTIME_FNS.contains(&&*name) {
                continue;
            }
            if fd.is_pub && self.program.contains_key(&name) {
                self.std.entry(name.clone()).or_default().push(module);
            }
            let symbol = source_symbol(module, &name, fd.is_pub);
            if self.program.contains_key(&symbol) && !ambient {
                if fd.is_pub {
                    self.std_symbols.insert(symbol.clone());
                }
                self.std_all.insert(symbol);
            }
        }
    }

    /// Does std answer a bare `name` before a function without `pub` of another file, in a file
    /// that imports the std modules `imported`?
    fn hides_private(&self, name: &str, imported: impl Fn(&str) -> bool) -> bool {
        let mut std = self.std.get(name).into_iter().flatten();
        let given = |m: &&str| AMBIENT_STD.contains(m) || imported(m);
        self.program.contains_key(name)
            && (std.any(given) || given_without_import(name, self.runtime.contains(name)))
    }

    fn runtime_symbol(&self, name: &str) -> Option<String> {
        let contested = self.runtime.contains(name);
        contested.then(|| format!("{RUNTIME_PREFIX}{name}"))
    }

    /// The symbol of the `pub` function `name` of the std module `module`.
    fn std_symbol(&self, module: &str, name: &str) -> String {
        if let (Some(symbol), true) = (self.runtime_symbol(name), AMBIENT_STD.contains(&module)) {
            return symbol;
        }
        let symbol = source_symbol(module, name, true);
        match self.std_symbols.contains(&symbol) {
            true => format!("{STD_PREFIX}{symbol}"),
            false => symbol,
        }
    }
}

/// The object symbol of a std function whose name nobody contests.
fn source_symbol(module: &str, name: &str, is_pub: bool) -> String {
    match module == POSIX && is_pub {
        true => format!("mind_posix_{name}"),
        false => name.to_string(),
    }
}

/// The callee of a call that the compiler makes itself.
pub(crate) fn runtime_call(name: String) -> String {
    let symbol = active().and_then(|names| names.runtime_symbol(&name));
    symbol.unwrap_or(name)
}

/// The symbol of a `std.posix` function, given its link name.
fn posix_symbol(name: String) -> String {
    match active().is_some_and(|names| names.std_symbols.contains(&name)) {
        true => format!("{STD_PREFIX}{name}"),
        false => name,
    }
}

/// The preprocessor arguments that give the contested runtime functions their symbols, in the
/// definitions and in every reference of the runtime support source.
pub(crate) fn runtime_defines() -> Vec<String> {
    let of_unit = |names: Rc<LinkNames>| {
        let define = |n: &&str| format!("-D{n}={RUNTIME_PREFIX}{n}");
        names.runtime.iter().map(define).collect()
    };
    active().map(of_unit).unwrap_or_default()
}

/// Scope of the std modules of a unit: their calls mean std, their symbols yield.
pub(crate) struct StdObjects(bool);

impl StdObjects {
    pub(crate) fn enter() -> Self {
        Self(STD_OBJECTS.with(|s| s.replace(true)))
    }
}

impl Drop for StdObjects {
    fn drop(&mut self) {
        STD_OBJECTS.with(|s| s.set(self.0));
    }
}

/// Inside [`StdObjects`], `mlir` with its contested symbols renamed; else `mlir` as it is.
pub(crate) fn std_objects_yield(mlir: String) -> String {
    match active().filter(|_| STD_OBJECTS.with(Cell::get)) {
        Some(names) => names.yield_symbols(&mlir),
        None => mlir,
    }
}

impl LinkNames {
    fn yield_symbols(&self, mlir: &str) -> String {
        use crate::mlir::symbol_refs::{defined_symbols, rename_refs};
        let own = defined_symbols(mlir);
        rename_refs(mlir, |name, c_form| {
            // An `extern "C"` name of std is a libc name, or one of the runtime.
            if c_form {
                return self.runtime_symbol(name);
            }
            let std = || format!("{STD_PREFIX}{name}");
            if own.contains(name) && self.std_all.contains(name) || self.std_symbols.contains(name)
            {
                return Some(std());
            }
            let runtime = self.runtime_symbol(name);
            runtime.or_else(|| self.std_all.contains(name).then(std))
        })
    }
}

#[cfg(test)]
#[path = "link_names_tests.rs"]
mod tests;
