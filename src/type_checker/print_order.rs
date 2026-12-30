// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warning `print_order`: a `print` works out all its arguments before it writes its first byte.
//!
//! An MLIR build of 0.10.8 wrote each argument before it worked out the next one. The bytes differ
//! where an argument behind the first one writes, or stops the program. A call of a function whose
//! body is not known here counts as one that writes.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::{BTreeMap, BTreeSet};

use super::resolve::{bare_variants::is_builtin_fn, io_calls::is_name};
use super::{Pretty, diag_from_span, nerve_walk};
use crate::ast::{BinOp, FnDefData, Literal, Module, Node, Param, TypeAnn};
use crate::diagnostics::{PRINT_ORDER_CODE, Severity};
use crate::ir::is_write;

/// What the evaluation of a value does beside giving the value.
#[derive(Clone, Copy, Default)]
struct Acts {
    writes: bool,
    stops: bool,
}

impl Acts {
    const WRITES: Acts = Acts {
        writes: true,
        stops: false,
    };
    const STOPS: Acts = Acts {
        writes: false,
        stops: true,
    };

    fn and(self, other: Acts) -> Acts {
        Acts {
            writes: self.writes || other.writes,
            stops: self.stops || other.stops,
        }
    }
}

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

type Floats<'n> = BTreeSet<&'n str>;

fn is_float_type(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::ScalarF32 | TypeAnn::ScalarF64)
}

/// Is `node` a float for sure? A division of floats stops no program.
fn is_float(node: &Node, floats: &Floats) -> bool {
    match node {
        Node::Lit(Literal::Float(_), _) => true,
        Node::Lit(Literal::Ident(name), _) => floats.contains(name.as_str()),
        Node::As { ty, .. } => is_float_type(ty),
        Node::Binary { left, right, .. } => is_float(left, floats) || is_float(right, floats),
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => is_float(inner, floats),
        _ => false,
    }
}

/// The names of `params` and below `nodes` that are floats each time they are declared.
fn floats<'n>(params: &'n [Param], nodes: &'n [Node]) -> Floats<'n> {
    fn note<'n>(name: &'n str, float: bool, [found, others]: &mut [Floats<'n>; 2]) {
        _ = if float { found } else { others }.insert(name);
    }
    let mut names = [Floats::new(), Floats::new()];
    for param in params {
        note(&param.name, is_float_type(&param.ty), &mut names);
    }
    for node in nodes {
        nerve_walk::walk(node, &mut |node| match node {
            Node::FnDef(function, _) => {
                for param in &function.params {
                    note(&param.name, is_float_type(&param.ty), &mut names);
                }
            }
            Node::Let {
                name, ann, value, ..
            } => {
                let written = ann.as_ref().map(is_float_type);
                let float = written.unwrap_or_else(|| is_float(value, &names[0]));
                note(name, float, &mut names);
            }
            _ => {}
        });
    }
    &names[0] - &names[1]
}

/// A function by its module (`""` for the file) and its name.
type Key = (String, String);

/// The functions that a call can mean.
struct Known<'m> {
    of_file: BTreeMap<&'m str, &'m FnDefData>,
    /// The names of the modules that are no part of std, as a call writes them.
    modules: Vec<&'m str>,
    std: Vec<String>,
    /// What each function does by itself, and the functions that it calls.
    asked: BTreeMap<Key, (Acts, Vec<Key>)>,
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

    /// What the evaluation of `value` does, with each function that it reaches.
    fn acts(&mut self, value: &Node, floats: &Floats) -> Acts {
        let mut open = Vec::new();
        let mut found = self.direct(value, "", floats, &mut open);
        let mut seen = BTreeSet::new();
        while let Some(key) = open.pop() {
            if found.writes || !seen.insert(key.clone()) {
                continue;
            }
            let (own, calls) = self.function(&key);
            found = found.and(own);
            open.extend(calls);
        }
        found
    }

    fn function(&mut self, key: &Key) -> (Acts, Vec<Key>) {
        if let Some(known) = self.asked.get(key) {
            return known.clone();
        }
        let (home, name) = (key.0.as_str(), key.1.as_str());
        let function = match home {
            "" => self.of_file.get(name).copied(),
            _ => of_std::function(&self.std, name, home).map(|(_, function)| function),
        };
        let (mut own, mut calls) = (Acts::default(), Vec::new());
        if let Some(function) = function {
            let floats = floats(&function.params, &function.body);
            for node in &function.body {
                own = own.and(self.direct(node, home, &floats, &mut calls));
            }
        }
        self.asked.insert(key.clone(), (own, calls.clone()));
        (own, calls)
    }

    /// What `node` does by itself; the functions that it calls go into `calls`. A closure and a
    /// function inside of it do nothing where they stand.
    fn direct(&self, node: &Node, home: &str, floats: &Floats, calls: &mut Vec<Key>) -> Acts {
        let divides = |right: &Node| match right {
            Node::Lit(Literal::Int(number), _) => *number == 0,
            Node::Lit(Literal::Float(_), _) => false,
            _ => true,
        };
        let mut found = match node {
            Node::Closure(..) | Node::FnDef(..) => return Acts::default(),
            Node::Print { .. } => Acts::WRITES,
            Node::Call { callee, .. } => self.call(callee, home, calls),
            Node::MethodCall {
                receiver, method, ..
            } => self.method(receiver, method, home, calls),
            Node::Binary {
                op: BinOp::Div | BinOp::Mod,
                right,
                ..
            } if !is_float(node, floats) && divides(right) => Acts::STOPS,
            Node::IndexAccess { .. }
            | Node::IndexAssign { .. }
            | Node::SliceRange { .. }
            | Node::Assert { .. }
            | Node::Try { .. } => Acts::STOPS,
            _ => Acts::default(),
        };
        nerve_walk::for_each_child(node, &mut |child| {
            found = found.and(self.direct(child, home, floats, calls));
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

    fn call(&self, callee: &str, home: &str, calls: &mut Vec<Key>) -> Acts {
        let (of, name) = callee.rsplit_once(['.', ':']).unwrap_or(("", callee));
        let other = self.modules.contains(&of.rsplit('.').next().unwrap_or(of));
        let found = (!other).then(|| self.declared(name, home)).flatten();
        if let Some(key) = found {
            calls.push(key);
            return Acts::default();
        }
        // A variant with a value: `Some(x)`, `E::V(x)`. No function has the name.
        let variant = !other && name.starts_with(char::is_uppercase);
        let quiet = variant || is_builtin_fn(name) || crate::number_fns::find(callee).is_some();
        if other || is_name(name) || is_write(name) || !quiet || LEAVE.contains(&name) {
            Acts::WRITES
        } else if name == "__mind_argv" {
            Acts::STOPS
        } else {
            Acts::default()
        }
    }

    /// A method is a function of the file or of std behind the name of a type, or one of a value.
    fn method(&self, receiver: &Node, method: &str, home: &str, calls: &mut Vec<Key>) -> Acts {
        if let Node::Lit(Literal::Ident(name), _) = receiver {
            if self.modules.contains(&name.as_str()) {
                return Acts::WRITES;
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
            let named = self.of_file.keys().filter(|n| **n == method || ends(**n));
            calls.extend(named.map(|name| (String::new(), name.to_string())));
        }
        for kind in ["string", "vec", "map"] {
            calls.extend(self.declared(&format!("{kind}_{method}"), home));
        }
        match method {
            "unwrap" | "unwrap_err" | "expect" => Acts::STOPS,
            _ if is_write(method) => Acts::WRITES,
            _ => Acts::default(),
        }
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

/// What the warning says behind the reason.
const WAY_OUT: &str = "an MLIR build of 0.10.8 wrote the arguments in front of it first: write \
                       what stands first in a `print` of its own";

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Pretty>) {
    let mut known = None;
    for item in &module.items {
        let mut names = None;
        nerve_walk::walk(item, &mut |node| {
            let Node::Print { args, span } = node else {
                return;
            };
            let empty =
                |arg: &Node| matches!(arg, Node::Lit(Literal::Str(text), _) if text.is_empty());
            let first = args.iter().position(|arg| !empty(arg));
            let later = args.iter().skip(first.map_or(args.len(), |at| at + 1));
            let mut acts = Acts::default();
            for arg in later {
                let known = known.get_or_insert_with(|| Known::of(module));
                let names = names.get_or_insert_with(|| floats(&[], std::slice::from_ref(item)));
                acts = acts.and(known.acts(arg, names));
            }
            let reason = match acts {
                Acts { writes: true, .. } => "can write, and it runs",
                Acts { stops: true, .. } => "can stop the program, and it runs",
                _ => return,
            };
            let text = format!(
                "a later argument of this `print` {reason} before the first byte of the `print`; {WAY_OUT}"
            );
            let mut warning = diag_from_span(src, file, text, *span, PRINT_ORDER_CODE);
            warning.severity = Severity::Warning;
            errors.push(warning);
        });
    }
}
