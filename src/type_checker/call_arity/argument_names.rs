// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names of the arguments of a call of a function: each one is the name of the parameter at
//! its place, for a call gives its values by place. The question is which function the call
//! reaches: one of the program (a function inside a function has a name of its own here), else one
//! of an import, else one of std. A call that is written with a module asks that module. A method is
//! judged by the type of its receiver. The parser judges closures and the functions of the file
//! (`parser::lost::named`).

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{ArgumentNames, Module, Node, Span};
use crate::diagnostics::Diagnostic;
use crate::eval::callees::Callees;
use crate::parser::lost::named::{first_name, message, methods, misnamed, no_names};
use crate::project::stdlib::bundled_module_ast;
use crate::test::std_import_fns::std_link_set::AMBIENT_STD;
use crate::type_checker::diag_from_span;

const CODE: &str = "E1107";

/// The words that the tensor operations take; they are no names of parameters.
const OF_TENSORS: [&str; 10] = [
    "axes", "axis", "dim", "dims", "dtype", "keepdims", "padding", "shape", "stride", "strides",
];

/// The types of std whose methods the back ends have themselves: their values have no names.
const OF_STD: [&str; 10] = [
    "Map", "Option", "Result", "Set", "String", "Vec", "array", "map", "set", "string",
];

/// What the file says about its calls.
pub(super) struct Own<'m> {
    /// Each function of the program here, with the names of its parameters; `None`: two of them.
    fns: BTreeMap<&'m str, Option<Vec<&'m str>>>,
    /// The C functions that the file declares: a call of one is not judged.
    externs: BTreeSet<&'m str>,
    /// The places of the calls that are written with a module.
    written: BTreeSet<(usize, usize)>,
    /// The names that arguments are written with.
    names: &'m ArgumentNames,
}

impl<'m> Own<'m> {
    pub(super) fn of(module: &'m Module) -> Self {
        let written = module.spelling.call_qualifiers.iter();
        let mut own = Own {
            fns: BTreeMap::new(),
            externs: BTreeSet::new(),
            written: written.map(|(at, _)| (at.start(), at.end())).collect(),
            names: &module.spelling.argument_names,
        };
        own.add(&module.items);
        own
    }

    fn add(&mut self, items: &'m [Node]) {
        for item in items {
            match item {
                // The function of a closure is written by no source, and it takes its capture too.
                Node::FnDef(function, _) if !function.name.starts_with("__cl") => {
                    let name = function.name.as_str();
                    let params = function.params.iter().map(|p| p.name.as_str());
                    let first = !self.fns.contains_key(name);
                    self.fns.insert(name, first.then(|| params.collect()));
                }
                Node::ExternBlock { fns, .. } => {
                    self.externs.extend(fns.iter().map(|f| f.name.as_str()));
                }
                Node::Block { stmts, .. } => self.add(stmts),
                _ => {}
            }
        }
    }
}

/// Refuse the call of `callee` at `span` when an argument has the name of another parameter.
pub(super) fn check(
    (callee, args, span): (&str, &[Node], Span),
    own: &Own<'_>,
    src: &str,
    file: Option<&str>,
    errors: &mut Vec<Diagnostic>,
) {
    if first_name(src, own.names, args).is_none() {
        return;
    }
    let judge = |params: &[&str], errors: &mut Vec<Diagnostic>| {
        if let Some((at, name, param)) = misnamed(src, own.names, args, params) {
            let (said, at) = (message(name, param), args[at].span());
            errors.push(diag_from_span(src, file, said, at, CODE));
        }
    };
    if !own.written.contains(&(span.start(), span.end())) {
        match own.fns.get(callee) {
            Some(Some(params)) => return judge(params, errors),
            Some(None) => return,
            None if own.externs.contains(callee) => return,
            None => {}
        }
    }
    if let Some(params) = elsewhere(callee, span) {
        let params: Vec<&str> = params.iter().map(String::as_str).collect();
        judge(&params, errors);
    }
}

/// What a method call means: the type of its receiver, or the function of `Type.method(..)`.
pub(super) enum Target<'a> {
    Of(&'a str),
    Function(String),
    Unknown,
}

/// The same for `receiver.method(args)`, a call with at least one written name.
pub(super) fn method(
    (method, args, target): (&str, &[Node], Target<'_>),
    (module, callees): (&Module, &Callees),
    (src, file): (&str, Option<&str>),
    errors: &mut Vec<Diagnostic>,
) {
    let written = &module.spelling.argument_names;
    let Some((first, name)) = first_name(src, written, args) else {
        return;
    };
    let lists = match target {
        Target::Function(function) => functions(module, None, &function),
        Target::Of(of) => of_type(module, callees, of, method, args.len()),
        Target::Unknown => each_method(module, method),
    };
    let found: Vec<_> = lists
        .iter()
        .map(|list| {
            let list: Vec<&str> = list.iter().map(String::as_str).collect();
            misnamed(src, written, args, &list).map(|(at, name, param)| (at, message(name, param)))
        })
        .collect();
    let (at, said) = match found.iter().flatten().next() {
        None if !found.is_empty() || OF_TENSORS.contains(&name) => return,
        None => (first, no_names(name, method)),
        Some((at, _)) if found.iter().any(Option::is_none) => (*at, open(method)),
        Some((at, said)) => (*at, said.clone()),
    };
    errors.push(diag_from_span(src, file, said, args[at].span(), CODE));
}

/// What is said where only some of the methods that the call can mean take the names.
fn open(method: &str) -> String {
    format!(
        "the type of the value in front of `.{method}` is not known here, and not each method \
         `{method}` takes these names in this order: keep the value with its type first, \
         `let v: T = ..;`, or write the arguments without names"
    )
}

/// The parameters of `method` of a value of the type `of`, without the receiver. None for a
/// method of std.
fn of_type(
    module: &Module,
    callees: &Callees,
    of: &str,
    method: &str,
    given: usize,
) -> Vec<Vec<String>> {
    let std = callees.std_params_beside_own(of, method).is_some();
    if std && !callees.own_takes(of, method, given) {
        return Vec::new();
    }
    let (owner, bare) = of
        .rsplit_once('.')
        .map_or((None, of), |(m, t)| (Some(m), t));
    let function = format!("{}_{method}", bare.to_lowercase());
    let mut found = functions(module, owner, &function);
    if found.is_empty() && !OF_STD.contains(&bare) {
        return each_method(module, method);
    }
    let receiver = |list: &mut Vec<String>| _ = list.drain(..1.min(list.len()));
    found.iter_mut().for_each(receiver);
    found
}

/// The parameters of the function `name` of the file, else of each one of the program. `owner`,
/// where it is written, is the module that is asked first.
fn functions(module: &Module, owner: Option<&str>, name: &str) -> Vec<Vec<String>> {
    let mut own = Vec::new();
    let mut pending: Vec<&Node> = module.items.iter().collect();
    while let Some(item) = pending.pop() {
        match item {
            Node::Block { stmts, .. } => pending.extend(stmts),
            Node::FnDef(function, _) if function.name == name => {
                own.push(function.params.iter().map(|p| p.name.clone()).collect());
            }
            _ => {}
        }
    }
    if owner.is_none() && !own.is_empty() {
        return own;
    }
    let far = far(&|function| function == name);
    let of = |module: &str| {
        let last = |path: &str| path.trim_start_matches("crate.").to_string();
        owner.is_some_and(|owner| last(owner) == last(module))
    };
    let named: Vec<_> = far.iter().filter(|(module, ..)| of(module)).collect();
    if !named.is_empty() {
        return named.into_iter().map(|(.., list)| list.clone()).collect();
    }
    own.extend(far.into_iter().map(|(.., list)| list));
    own
}

/// The parameters of each method of that name in the program, without the receiver.
fn each_method(module: &Module, method: &str) -> Vec<Vec<String>> {
    let owned = |list: Vec<&str>| list.into_iter().map(str::to_string).collect();
    let mut found: Vec<Vec<String>> = methods(&module.items, method)
        .into_iter()
        .map(owned)
        .collect();
    let end = format!("_{method}");
    let far = far(&|function| function.ends_with(&end)).into_iter();
    let far = far.filter(|(_, of_impl, _)| *of_impl);
    found.extend(far.map(|(.., list)| list.into_iter().skip(1).collect()));
    found
}

/// The module, whether an `impl` gives it, and the parameters of each function of the program
/// whose name `is` takes.
fn far(is: &dyn Fn(&str) -> bool) -> Vec<(String, bool, Vec<String>)> {
    #[cfg(feature = "cross-module-imports")]
    return crate::project::active_module_table::with(|table| {
        let all = table.into_iter().flat_map(|table| table.parameters(is));
        let all =
            all.map(|(module, _, list, of_impl)| (module.to_string(), of_impl, list.to_vec()));
        all.collect()
    });
    #[cfg(not(feature = "cross-module-imports"))]
    {
        let _ = is;
        Vec::new()
    }
}

/// The names of the parameters of the function of another file that the call means.
fn elsewhere(callee: &str, span: Span) -> Option<Vec<String>> {
    #[cfg(feature = "cross-module-imports")]
    {
        use crate::project::active_module_table::{QualifiedFn, lookup_qualified_fn};
        match lookup_qualified_fn(span, callee) {
            QualifiedFn::Found(_, function) => return Some(function.param_names),
            QualifiedFn::Missing => return None,
            QualifiedFn::Bare => {}
        }
        if let Some(function) = crate::type_checker::cm_lookup_fn(callee) {
            return Some(function.param_names);
        }
    }
    let _ = span;
    AMBIENT_STD.iter().find_map(|module| {
        let items = bundled_module_ast(module)?.items.iter();
        let mut found = items.filter_map(|item| match item {
            Node::FnDef(function, _) if function.name == callee => {
                let names = function.params.iter().map(|p| p.name.clone());
                Some(names.collect())
            }
            _ => None,
        });
        found.next()
    })
}
