// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which function a written call of a contested name means.
//!
//! The function of the file itself comes first, and a qualified call `m.f()` means the member of
//! `m`, else the one function behind `m` that the check accepts (`members::behind`). An import of
//! the item (`use m.f`) names that function, with or without `pub`. A bare call of any other
//! file's function takes the first of these that fits the arguments and the use of the result:
//!
//! 1. a `pub` or exported function of a module of the program that the file imports, then one that
//!    such a module gives on by `pub import`;
//! 2. a std module that the file imports, or that an import gives on;
//! 3. `std.vec`, `std.map`, `std.string`, or a function that only the runtime has and that std
//!    gives with no import;
//! 4. a `pub` or exported function of another module of the program;
//! 5. a function that its module does not give out, of an imported file first;
//! 6. another std module of the unit, then a name that only the runtime has.
//!
//! A module gives out a function by `pub` where it has no `export` list, else by the list. A
//! module of 1 stands alone. 4 to 6 are asked only when none of 2 and 3 takes the number of
//! arguments, and then only what takes it. When none fits, the first one stands.
//! A written number, a struct and an enum are no handle: where a call has one for a string,
//! vector or map of std and a function of the program takes the arguments, std is none for it.
//! A bare name never means a method of an `impl` when an imported std module gives it. "Fits" compares
//! the number of parameters and, where both are known, whether a type is a container (a string,
//! vector, map), a record or a number; of a function that only the runtime has, `extern "C"`.
//
// shortcut: a container held in an `i64` variable counts as a number; upgrade when the
// checker hands its resolved callee of each call to lowering.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use super::{LinkNames, STD_OBJECTS, Scope, Signature, active, functions};
use crate::ast::{Module, Node, Span, TypeAnn};
use crate::eval::lower::map_methods::is_added;
use crate::parser::import_words::Words;
use crate::type_checker::nerve_walk::for_each_child;

#[path = "choice.rs"]
mod choice;
#[path = "constants.rs"]
mod constants;
#[path = "kinds.rs"]
mod kinds;
#[path = "order.rs"]
mod order;
use constants::written;
pub(super) use constants::{Constants, in_constants};
use kinds::Kind;
pub(crate) use order::{contested_calls, program_calls};

/// The callee of one written call.
#[derive(Clone)]
struct Callee {
    symbol: String,
    /// The defining module and the signature; `None` for a function of the file.
    found: Option<(String, Signature)>,
}

impl Callee {
    /// The owner and the signature. A function that only the runtime has declares none.
    fn signature(&self) -> Option<&(String, Signature)> {
        self.found.as_ref().filter(|(owner, _)| !owner.is_empty())
    }
}

type Written = BTreeMap<(usize, usize, String), Callee>;

/// The module being lowered: its written calls of contested names, and the types that it sees.
struct File {
    written: Written,
    /// See [`order::owners`].
    meant: BTreeMap<String, Option<String>>,
    types: BTreeSet<String>,
}

thread_local! {
    static FILE: RefCell<Option<File>> = const { RefCell::new(None) };
}

/// Scope of the lowering of one module of the program.
pub(crate) struct FileScope(Option<File>, #[expect(dead_code)] Option<Scope>);

impl FileScope {
    /// Resolve the written calls of `module`, before any rewrite of its tree.
    pub(crate) fn install(module: &Module) -> Self {
        let std = STD_OBJECTS.with(std::cell::Cell::get);
        let names = active().filter(|_| !std);
        let file = names.map(|names| Walk::of(&names, module).file(module));
        let old = FILE.with(|f| f.replace(file));
        let changed = old.is_some() || FILE.with(|f| f.borrow().is_some());
        Self(old, changed.then(Scope::enter))
    }
}

impl Drop for FileScope {
    fn drop(&mut self) {
        FILE.with(|f| *f.borrow_mut() = self.0.take());
    }
}

/// The module whose function every written call of the contested `name` in the open file means.
pub(crate) fn meant(name: &str) -> Option<String> {
    FILE.with(|f| f.borrow().as_ref()?.meant.get(name).cloned().flatten())
}

/// The symbol of the callee of the call at `span`: `name` is its symbol so far, `callee` its
/// source name. A call that no source line holds is one that the compiler makes.
pub(crate) fn call(name: String, callee: &str, span: Span) -> String {
    match written(callee, span) {
        None => name,
        Some(Some(found)) if found.found.is_some() => found.symbol,
        Some(Some(_)) => name,
        Some(None) => match super::runtime_call(callee.to_string()) {
            symbol if symbol != callee => symbol,
            _ if name != callee => super::posix_symbol(name),
            _ => name,
        },
    }
}

/// The callee of a method call that became `<type>_<method>`: a method of a string, vector or
/// map means the runtime, also of `std.vec.Vec` beside an own `Vec`; any other is the program's.
pub(crate) fn method_call(name: String, of_type: &str) -> String {
    let of_std = of_type.starts_with("std.");
    let of_type = of_type.rsplit('.').next().unwrap_or(of_type);
    let sees = |f: &File| f.types.contains(of_type);
    let own = FILE.with(|f| f.borrow().as_ref().is_some_and(sees));
    let behind = |f: String| crate::qualified_enums::declared_behind(&f, of_type);
    let own = own || crate::qualified_enums::current_module_path().is_some_and(behind);
    let of_type = of_type.trim_start_matches('#').to_lowercase(); // `#vec` is a made name.
    match matches!(of_type.as_str(), "string" | "vec" | "map" | "set" | "array") {
        // A method that the language got later is a function of the program here.
        true if (own && of_std) || (!own && !is_added(&name)) => super::runtime_call(name),
        _ => name,
    }
}

/// The owner and the declared types of the callee of the call at `span`, when that is not a
/// function of the file.
pub(crate) fn declared(callee: &str, span: Span) -> Option<(String, Signature)> {
    match written(callee, span)? {
        Some(found) => found.signature().cloned(),
        None => {
            let names = active()?;
            names.runtime_symbol(callee)?;
            names.ambient(callee)
        }
    }
}

/// Each contested symbol that this module can call, with its owner and declared types; a name
/// of the program is among them only when a call of this file means it.
pub(crate) fn contested_fns() -> Vec<(String, String, Signature)> {
    let mut out = Vec::new();
    let Some(names) = active() else {
        return out;
    };
    for name in &names.runtime {
        if let (Some(symbol), Some((owner, sig))) =
            (names.runtime_symbol(name), names.ambient(name))
        {
            out.push((symbol, owner, sig));
        }
    }
    FILE.with(|f| {
        for callee in f.borrow().iter().flat_map(|f| f.written.values()) {
            if let Some((owner, sig)) = callee.signature() {
                out.push((callee.symbol.clone(), owner.clone(), sig.clone()));
            }
        }
    });
    out
}

impl LinkNames {
    /// The module that the import `path` of the current file names: the answer of the module
    /// table, else the only module of the program with that end of its path.
    fn module(&self, path: &[String]) -> Option<String> {
        let current = crate::qualified_enums::current_module_path();
        let table = super::super::active_module_table::resolve_import(current.as_deref(), path);
        let end = format!(".{}", path.join("."));
        let mut same_end = self.modules.iter().filter(|m| m.ends_with(&end));
        let only = same_end.next().filter(|_| same_end.next().is_none());
        table.or_else(|| only.cloned())
    }

    fn contested(&self, name: &str) -> bool {
        self.program.contains_key(name)
            && (self.std.contains_key(name) || self.runtime.contains(name))
    }
}

/// One import of the file.
struct Import {
    /// The path as it is written.
    path: String,
    module: String,
    /// `use m.f` names one item of the module `m`.
    item: Option<String>,
}

struct Walk<'a> {
    names: &'a LinkNames,
    /// The functions of the file, `extern "C"` ones included.
    own: BTreeMap<String, Kind>,
    imports: Vec<Import>,
    words: Words,
    qualifiers: BTreeMap<(usize, usize), String>,
    /// Calls that the parser made for `array<T>.new()`.
    made: BTreeSet<(usize, usize)>,
    vars: BTreeMap<String, Kind>,
    result: Kind,
    written: Written,
}

impl<'a> Walk<'a> {
    fn of(names: &'a LinkNames, module: &Module) -> Self {
        let mut found = Vec::new();
        functions(&module.items, &mut found);
        let own = found
            .iter()
            .map(|(name, fd)| (name.clone(), Kind::of_option(fd.ret_type.as_ref())))
            .collect();
        let at = |span: &Span| (span.start(), span.end());
        let spelling = &module.spelling;
        let qualifiers = spelling.call_qualifiers.iter();
        let mut walk = Self {
            names,
            own,
            imports: Vec::new(),
            words: Words::of(module),
            qualifiers: qualifiers
                .map(|(s, q)| (at(s), q.replace("::", ".")))
                .collect(),
            made: spelling.collection_ctors.iter().map(at).collect(),
            vars: BTreeMap::new(),
            result: Kind::Unknown,
            written: BTreeMap::new(),
        };
        walk.scope(&module.items);
        walk
    }

    fn scope(&mut self, items: &[Node]) {
        for item in items {
            match item {
                Node::Import { path, .. } => {
                    let parent = &path[..path.len().saturating_sub(1)];
                    let joined = path.join(".");
                    let module = self.names.module(path);
                    let module = module
                        .or_else(|| self.names.module(parent))
                        .unwrap_or_else(|| joined.clone());
                    let last = path.last().map(String::as_str);
                    let item = path.last().filter(|_| module.rsplit('.').next() != last);
                    self.imports.push(Import {
                        path: joined,
                        item: item.cloned(),
                        module,
                    });
                }
                Node::ExternBlock { fns, .. } => {
                    let of_c = fns.iter().map(|f| (f.name.clone(), Kind::Unknown));
                    self.own.extend(of_c);
                }
                Node::Block { stmts, .. } => self.scope(stmts),
                _ => {}
            }
        }
    }

    fn file(mut self, module: &Module) -> File {
        for item in &module.items {
            self.node(item, Kind::Unknown);
        }
        let mut types = BTreeSet::new();
        super::types(&module.items, &mut types);
        let of_imports = self.imports.iter();
        let of_imports = of_imports.filter_map(|i| self.names.types.get(&i.module));
        types.extend(of_imports.flatten().cloned());
        File {
            meant: order::owners(&self.written),
            written: self.written,
            types,
        }
    }

    /// Walk `node`, whose value is used as a `want`.
    fn node(&mut self, node: &Node, want: Kind) {
        match node {
            Node::FnDef(fd, _) => {
                self.body(&fd.params, fd.ret_type.as_ref(), &fd.body, BTreeMap::new())
            }
            Node::Closure(cd, _) => {
                let vars = self.vars.clone();
                self.body(&cd.params, cd.ret_type.as_ref(), &cd.body, vars);
            }
            Node::Let {
                name, ann, value, ..
            } => {
                let declared = self.declared_kind(ann.as_ref());
                self.node(value, declared);
                let kind = declared.holding(self.kind(value));
                self.vars.insert(name.clone(), kind);
            }
            Node::Assign { name, value, .. } => {
                let want = self.vars.get(name).copied().unwrap_or(Kind::Unknown);
                self.node(value, want);
            }
            Node::Return { value: Some(v), .. } => self.node(v, self.result),
            Node::Paren(inner, _) => self.node(inner, want),
            Node::Call { callee, args, span } => {
                for (i, arg) in args.iter().enumerate() {
                    let want = self.parameter(callee, i);
                    self.node(arg, want);
                }
                let at = (span.start(), span.end());
                if self.names.contested(callee) && !self.made.contains(&at) {
                    let found = self.resolve(callee, at, args, want);
                    self.written.insert((at.0, at.1, callee.clone()), found);
                }
            }
            Node::Block { .. }
            | Node::If { .. }
            | Node::For { .. }
            | Node::ForEach { .. }
            | Node::Match { .. } => {
                let vars = self.vars.clone();
                for_each_child(node, &mut |child| self.node(child, Kind::Unknown));
                self.vars = vars;
            }
            _ => for_each_child(node, &mut |child| self.node(child, Kind::Unknown)),
        }
    }

    fn body(
        &mut self,
        params: &[crate::ast::Param],
        ret: Option<&TypeAnn>,
        body: &[Node],
        mut vars: BTreeMap<String, Kind>,
    ) {
        let kinds = params.iter().map(|p| self.declared_kind(Some(&p.ty)));
        vars.extend(params.iter().map(|p| p.name.clone()).zip(kinds));
        let vars = std::mem::replace(&mut self.vars, vars);
        let declared = self.declared_kind(ret);
        let result = std::mem::replace(&mut self.result, declared);
        for (i, stmt) in body.iter().enumerate() {
            let last = i + 1 == body.len();
            let want = if last { self.result } else { Kind::Unknown };
            self.node(stmt, want);
        }
        (self.vars, self.result) = (vars, result);
    }

    /// The declared kind of parameter `i` of `callee`, where one function has the name.
    fn parameter(&self, callee: &str, i: usize) -> Kind {
        let program = self.names.program.get(callee);
        let ambient = self.names.ambient(callee);
        let params = match (program.map(Vec::as_slice), &ambient) {
            (Some([only]), None) => &only.signature.0,
            (None, Some((_, sig))) => &sig.0,
            _ => return Kind::Unknown,
        };
        self.declared_kind(params.get(i))
    }

    fn resolve(&self, name: &str, at: (usize, usize), args: &[Node], want: Kind) -> Callee {
        let plain = Callee {
            symbol: name.to_string(),
            found: None,
        };
        if let Some(qualifier) = self.qualifiers.get(&at) {
            if let Some(found) = self.of_word(qualifier, name) {
                return found;
            }
        } else if self.own.contains_key(name) && !self.method_yields(name) {
            return plain;
        }
        let (candidates, fallback) = self.candidates(name, args);
        let kinds: Vec<Kind> = args.iter().map(|a| self.kind(a)).collect();
        let in_c = || choice::c_arity(name).is_none_or(|n| n == args.len());
        let fits = |c: &&Callee| {
            let Some((_, (params, ret))) = c.signature() else {
                return in_c();
            };
            params.len() == args.len()
                && (params.iter().zip(&kinds)).all(|(p, a)| self.declared_kind(Some(p)).agrees(*a))
                && self.declared_kind(ret.as_ref()).agrees(want)
        };
        let fallback = fallback.filter(|c| c.signature().is_some() || in_c());
        let other = || candidates.iter().find(|c| c.signature().is_some()).cloned();
        let found = candidates.iter().find(fits).cloned().or(fallback);
        let found = found.or_else(other);
        found.unwrap_or(plain)
    }
}
