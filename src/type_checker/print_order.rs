// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warning `print_order`: a `print` works out all its arguments before it writes its first byte.
//!
//! An MLIR build of 0.10.8 wrote each argument before it worked out the next one. The bytes of a run
//! that ends well differ where an argument behind the first one writes, or leaves the function or a
//! loop: `?`, `return`, `break`, `continue`. A call of a function whose body is not known here counts
//! as one that writes. An argument that can only stop the program, as an index or a division, has no
//! warning.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::{BTreeMap, BTreeSet};

use super::resolve::{bare_variants::is_builtin_fn, io_calls::is_name};
use super::{Pretty, diag_from_span, nerve_walk};
use crate::ast::{FnDefData, Literal, Module, Node};
use crate::diagnostics::{PRINT_ORDER_CODE, Severity};
use crate::ir::is_write;

/// The functions of `items` by their names, those of an `impl` and of a `module` block too.
fn functions<'m>(items: &'m [Node], out: &mut BTreeMap<&'m str, &'m FnDefData>) {
    for item in items {
        match item {
            Node::FnDef(function, _) => _ = out.insert(&function.name, function),
            Node::ImplBlock { methods: list, .. } | Node::Block { stmts: list, .. } => {
                functions(list, out);
            }
            _ => {}
        }
    }
}

/// The built-in calls beside those of `is_write` that write, end the process or start one.
const LEAVE: [&str; 8] = [
    "__mind_nerve_rt_exit",
    "__mind_nerve_rt_write_stderr",
    "__mind_nerve_rt_write_stdout",
    "__mind_sys_dup2",
    "__mind_sys_execveat",
    "__mind_sys_exit_group",
    "__mind_sys_fork",
    "__mind_sys_kill",
];

/// A function by its module (`""` for the file) and its name.
type Key = (String, String);

/// The functions that a call can mean.
struct Known<'m> {
    of_file: BTreeMap<&'m str, &'m FnDefData>,
    /// The names of the modules that are no part of std, as a call writes them.
    modules: Vec<&'m str>,
    std: Vec<String>,
    /// Does each function write by itself, and the functions that it calls.
    asked: BTreeMap<Key, (bool, Vec<Key>)>,
}

impl<'m> Known<'m> {
    fn of(module: &'m Module) -> Self {
        let mut of_file = BTreeMap::new();
        functions(&module.items, &mut of_file);
        let mut modules = Vec::new();
        for item in &module.items {
            if let Node::Import { path, alias, .. } = item {
                if path.first().is_some_and(|first| first != "std") {
                    modules.extend(alias.as_ref().or(path.last()).map(String::as_str));
                }
            }
        }
        Self {
            of_file,
            modules,
            std: of_std::modules(module),
            asked: BTreeMap::new(),
        }
    }

    /// Does the evaluation of `value` write, by itself or in a function that it reaches?
    fn writes(&mut self, value: &Node) -> bool {
        let mut open = Vec::new();
        let mut found = self.direct(value, "", &mut open);
        let mut seen = BTreeSet::new();
        while let Some(key) = open.pop() {
            if found {
                return true;
            }
            if !seen.insert(key.clone()) {
                continue;
            }
            let (own, calls) = self.function(&key);
            found = own;
            open.extend(calls);
        }
        found
    }

    fn function(&mut self, key: &Key) -> (bool, Vec<Key>) {
        if let Some(known) = self.asked.get(key) {
            return known.clone();
        }
        let (home, name) = (key.0.as_str(), key.1.as_str());
        let function = match home {
            "" => self.of_file.get(name).copied(),
            _ => of_std::function(&self.std, name, home).map(|(_, function)| function),
        };
        let (mut own, mut calls) = (false, Vec::new());
        for node in function.iter().flat_map(|function| &function.body) {
            own |= self.direct(node, home, &mut calls);
        }
        self.asked.insert(key.clone(), (own, calls.clone()));
        (own, calls)
    }

    /// Does `node` write by itself? The functions that it calls go into `calls`. A closure and a
    /// function inside of it do nothing where they stand.
    fn direct(&self, node: &Node, home: &str, calls: &mut Vec<Key>) -> bool {
        let mut found = match node {
            Node::Closure(..) | Node::FnDef(..) => return false,
            Node::Print { .. } => true,
            Node::Call { callee, .. } => self.call(callee, home, calls),
            Node::MethodCall {
                receiver, method, ..
            } => self.method(receiver, method, home, calls),
            _ => false,
        };
        nerve_walk::for_each_child(node, &mut |child| {
            found |= self.direct(child, home, calls);
        });
        found
    }

    /// The function `name` that a call in `home` means: of the module itself, then of std.
    fn declared(&self, name: &str, home: &str) -> Option<Key> {
        if home.is_empty() && self.of_file.contains_key(name) {
            return Some((String::new(), name.to_string()));
        }
        let (module, _) = of_std::function(&self.std, name, home)?;
        Some((module, name.to_string()))
    }

    fn call(&self, callee: &str, home: &str, calls: &mut Vec<Key>) -> bool {
        let (of, name) = callee.rsplit_once(['.', ':']).unwrap_or(("", callee));
        let other = self.modules.contains(&of.rsplit('.').next().unwrap_or(of));
        let found = (!other).then(|| self.declared(name, home)).flatten();
        if let Some(key) = found {
            calls.push(key);
            return false;
        }
        // A variant with a value: `Some(x)`, `E::V(x)`. No function has the name.
        let variant = !other && name.starts_with(char::is_uppercase);
        let quiet = variant || is_builtin_fn(name) || crate::number_fns::find(callee).is_some();
        other || is_name(name) || is_write(name) || !quiet || LEAVE.contains(&name)
    }

    /// A method is a function of the file or of std behind the name of a type, or one of a value.
    fn method(&self, receiver: &Node, method: &str, home: &str, calls: &mut Vec<Key>) -> bool {
        if let Node::Lit(Literal::Ident(name), _) = receiver {
            if self.modules.contains(&name.as_str()) {
                return true;
            }
            // `io.print_bytes(..)`: a function of std behind the name of its module.
            if self
                .std
                .iter()
                .any(|m| m.strip_prefix("std.") == Some(name))
            {
                calls.extend(self.declared(method, home));
            }
        }
        if home.is_empty() {
            let ends = |name: &str| name.strip_suffix(method).is_some_and(|t| t.ends_with('_'));
            let named = self.of_file.keys().filter(|n| **n == method || ends(n));
            calls.extend(named.map(|name| (String::new(), name.to_string())));
        }
        for kind in ["string", "vec", "map"] {
            calls.extend(self.declared(&format!("{kind}_{method}"), home));
        }
        is_write(method)
    }
}

/// The std functions that a file sees, each with its body.
#[cfg(feature = "cross-module-imports")]
mod of_std {
    use crate::ast::{FnDefData, Module, Node};
    use crate::project::stdlib;

    pub(super) fn modules(module: &Module) -> Vec<String> {
        let extras = stdlib::imported_std_extras(module).into_iter();
        let implicit = stdlib::IMPLICIT_STD_MODULES.iter().copied();
        implicit.chain(extras).map(String::from).collect()
    }

    fn named<'m>(module: &'m Module, name: &str) -> Option<&'m FnDefData> {
        module.items.iter().find_map(|item| match item {
            Node::FnDef(function, _) if function.name == name => Some(&**function),
            _ => None,
        })
    }

    /// The function `name`, of the module `home` first. Only the module that has it is parsed whole.
    pub(super) fn function(
        modules: &[String],
        name: &str,
        home: &str,
    ) -> Option<(String, &'static FnDefData)> {
        let of_home = modules.iter().filter(|module| *module == home);
        let has = |module: &&String| {
            stdlib::declared_std_module(module).is_some_and(|m| named(m, name).is_some())
        };
        let module = of_home.chain(modules).find(has)?;
        let function = named(stdlib::bundled_module_ast(module)?, name)?;
        Some((module.clone(), function))
    }
}

/// Without the loader of other modules no std function has a body here.
#[cfg(not(feature = "cross-module-imports"))]
mod of_std {
    use crate::ast::{FnDefData, Module};

    pub(super) fn modules(_module: &Module) -> Vec<String> {
        Vec::new()
    }

    pub(super) fn function(
        _modules: &[String],
        _name: &str,
        _home: &str,
    ) -> Option<(String, &'static FnDefData)> {
        None
    }
}

/// Does the evaluation of `node` leave the `print` for the end of its function or of a loop around it?
/// A closure is left alone, and so is a loop inside of `node`: `looped` says that one stands there.
fn leaves(node: &Node, looped: bool) -> bool {
    let looped = match node {
        Node::Closure(..) | Node::FnDef(..) => return false,
        Node::Try { .. } | Node::Return { .. } => return true,
        #[cfg(feature = "std-surface")]
        Node::Break { .. } | Node::Continue { .. } => return !looped,
        #[cfg(feature = "std-surface")]
        Node::While { .. } => true,
        Node::For { .. } | Node::ForEach { .. } => true,
        _ => looped,
    };
    let mut found = false;
    nerve_walk::for_each_child(node, &mut |child| found |= leaves(child, looped));
    found
}

/// What the warning says behind the reason.
const WAY_OUT: &str = "an MLIR build of 0.10.8 wrote the arguments in front of it first: write \
                       what stands first in a `print` of its own";

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Pretty>) {
    let mut known = None;
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::Print { args, span } = node else {
                return;
            };
            let empty =
                |arg: &Node| matches!(arg, Node::Lit(Literal::Str(text), _) if text.is_empty());
            let first = args.iter().position(|arg| !empty(arg));
            let later = &args[first.map_or(args.len(), |at| at + 1)..];
            let mut writes =
                |arg: &Node| known.get_or_insert_with(|| Known::of(module)).writes(arg);
            let reason = if later.iter().any(&mut writes) {
                "can write"
            } else if later.iter().any(|arg| leaves(arg, false)) {
                "can leave the function or the loop"
            } else {
                return;
            };
            let text = format!(
                "a later argument of this `print` {reason}, and it runs before the first byte of the `print`; {WAY_OUT}"
            );
            let mut warning = diag_from_span(src, file, text, *span, PRINT_ORDER_CODE);
            warning.severity = Severity::Warning;
            errors.push(warning);
        });
    }
}
