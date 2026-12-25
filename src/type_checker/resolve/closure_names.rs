// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The name of a closure (`let f = |n; x: i64| -> i64 { x + n }`) is no value.
//!
//! A closure can be called, `f(1)`, and nothing else. Its name at any other
//! place is refused with `FN_AS_VALUE_CODE` (E2037), the code of a function
//! name at such a place. The one question "what does this name stand for" is
//! asked where every name of a body is resolved (`Resolver::check_ident`), so
//! there is no list of places here: a place that reads a name asks it.
//!
//! The resolver runs behind `eval::desugar_closures`. A closure is then the
//! literal of its environment, and the call `f(1)` is `__cl_N(f, 1)`. That first
//! argument is the callee and the one read of the name that is right; it has the
//! span of the whole call, which no name in the source can have.
//!
//! No place is exempt: no function takes a closure (`f(g)` for a parameter
//! `g: fn(i64) -> i64` was never lowered), so no working program is refused.

use super::scopes::Binding;
use super::{Resolver, Unresolved};
use crate::ast::{Literal, Module, Node, Span};
#[cfg(feature = "std-surface")]
use crate::type_checker::lowering_refusals::E_STRING_EQUALITY_OPERAND;
use crate::type_checker::qualified_imports::{Member, gives};
#[cfg(feature = "std-surface")]
use crate::type_checker::{FN_AS_VALUE_CODE, Pretty};

/// Is `node` the environment that the desugar puts in the place of a closure?
/// The name holds the position of the closure, so a struct of a user is not one.
pub(in crate::type_checker) fn is_environment(node: &Node) -> bool {
    environment_key(node).is_some()
}

fn environment_key(node: &Node) -> Option<&str> {
    match node {
        Node::StructLit { name, span, .. } => name
            .strip_prefix("__clenv_")
            .filter(|key| **key == span.start().to_string()),
        _ => None,
    }
}

/// The captures of the closure whose lifted body has `params`, that are closures
/// themselves. Each one is refused at the capture list, so the body says nothing
/// more about it: a call of it there is no second fault.
pub(super) fn refused_captures<'a>(module: &'a Module, params: &[String]) -> Vec<&'a str> {
    let Some(key) = params.first().and_then(|p| p.strip_prefix("__clenv_self_")) else {
        return Vec::new();
    };
    module
        .items
        .iter()
        .find_map(|item| match item {
            Node::FnDef(fd, _) => closures_captured(&fd.body, key),
            _ => None,
        })
        .unwrap_or_default()
}

/// The captures of the closure `key` that name a closure where `body` builds its
/// environment. `None` when `body` does not build it.
fn closures_captured<'a>(body: &'a [Node], key: &str) -> Option<Vec<&'a str>> {
    let mut closures: Vec<&str> = Vec::new();
    for stmt in body {
        let Node::Let { name, value, .. } = stmt else {
            if let Node::LetTuple { names, .. } = stmt {
                closures.retain(|c| !names.iter().any(|n| n == c));
            }
            continue;
        };
        if let Node::StructLit { fields, .. } = value.as_ref() {
            if environment_key(value) == Some(key) {
                closures.retain(|c| fields.iter().any(|f| f.name == *c));
                return Some(closures);
            }
        }
        let alias = matches!(value.as_ref(), Node::Lit(Literal::Ident(n), _)
            if closures.contains(&n.as_str()));
        let closure = is_environment(value) || alias;
        closures.retain(|c| c != name);
        if closure {
            closures.push(name);
        }
    }
    None
}

/// An operator with an operand that names a closure has one fault, the name. The report on the
/// operator would tell the type that the lowering gave the closure, which no source can write.
#[cfg(feature = "std-surface")]
pub(in crate::type_checker) fn one_message(errors: &mut Vec<Pretty>) {
    let at = |e: &Pretty| e.span.as_ref().map(|s| (s.line, s.column, s.length));
    let names: Vec<_> = errors
        .iter()
        .filter(|e| e.code == FN_AS_VALUE_CODE)
        .filter_map(at)
        .collect();
    errors.retain(|e| {
        let Some((line, column, length)) = at(e) else {
            return true;
        };
        let mut names = names.iter().filter(|n| n.0 == line);
        if e.message.contains("`__clenv_") {
            return names.next().is_none();
        }
        e.code != E_STRING_EQUALITY_OPERAND
            || !names.any(|n| n.1 >= column && n.1 < column + length)
    });
}

/// Is `name` a function that another module of the project gives this one?
fn visible_function(name: &str) -> bool {
    #[cfg(feature = "cross-module-imports")]
    {
        crate::type_checker::cm_lookup_fn(name).is_some()
    }
    #[cfg(not(feature = "cross-module-imports"))]
    {
        let _ = name;
        false
    }
}

impl Resolver<'_> {
    /// What the name at `span` stands for. The parser drops the module of
    /// `limits.f` and notes the span: such a name is never a local one.
    fn local(&self, name: &str, span: Span) -> Option<Binding> {
        let qualified = |(at, _): &(Span, String)| *at == span;
        self.scopes
            .binding(name)
            .filter(|_| !self.module.spelling.call_qualifiers.iter().any(qualified))
    }

    /// The module that the name at `span` is written with, beside a closure of the
    /// same name. The written module wins: the closure is only the bare name.
    fn beside_closure(&self, name: &str, span: Span) -> Option<String> {
        if !matches!(
            self.scopes.binding(name),
            Some(Binding::Closure | Binding::Refused)
        ) {
            return None;
        }
        let written = self.module.spelling.call_qualifiers.iter();
        written
            .filter(|(at, _)| *at == span)
            .map(|(_, module)| module.clone())
            .next()
    }

    /// Settle a call with a written module beside a closure: it is a call of that
    /// module, or E2002 when the module has and exports no such function.
    pub(super) fn module_wins(&mut self, callee: &str, span: Span) -> bool {
        let Some(module) = self.beside_closure(callee, span) else {
            return false;
        };
        if gives(span, callee, Member::Function) == Some(false) || !self.module_has_call(callee) {
            self.push_unknown(format!("{module}.{callee}"), span);
        }
        true
    }

    /// The same for a value: a constant of the module is right, a function of it
    /// is no value (E2037), and each other name is unknown (E2002).
    fn module_value(&mut self, name: &str, span: Span) -> bool {
        let Some(module) = self.beside_closure(name, span) else {
            return false;
        };
        let function = gives(span, name, Member::Function);
        if function.unwrap_or_else(|| self.module_has_call(name)) {
            self.push_fn_as_value(&format!("{module}.{name}"), span);
        } else if gives(span, name, Member::Constant) != Some(true) {
            self.push_unknown(format!("{module}.{name}"), span);
        }
        true
    }

    /// Is `name` a function without its local binding?
    fn module_has_call(&self, name: &str) -> bool {
        let syms = self.syms;
        syms.fns.contains(name) || syms.std_fns.contains(name) || visible_function(name)
    }

    pub(super) fn push_unknown(&mut self, name: String, span: Span) {
        self.out.push(Unresolved {
            name,
            span,
            is_call: false,
            suggestion: None,
            variant_of: None,
            undeclared_assign: false,
            fn_value_call: false,
            non_fn_call: false,
            closure: false,
        });
    }

    /// Report `name` when it stands for a closure, and say so.
    pub(super) fn closure_as_value(&mut self, name: &str, span: Span) -> bool {
        if self.module_value(name, span) {
            return true;
        }
        let closure = self.local(name, span) == Some(Binding::Closure);
        if closure {
            self.push_closure_as_value(name, span);
        }
        closure
    }

    /// `f += 1` reads `f` two times at one position: one report.
    fn push_closure_as_value(&mut self, name: &str, span: Span) {
        if self.out.iter().any(|u| u.closure && u.span == span) {
            return;
        }
        self.push_fn_as_value(name, span);
        self.out.last_mut().expect("pushed above").closure = true;
    }

    /// Bind the name of a `let` whose value is walked already; `reported` is the
    /// number of reports before the value. A value that was refused for the name
    /// of a closure makes a refused name.
    pub(super) fn bind_let(&mut self, name: &str, value: &Node, reported: usize) {
        let binding = if is_environment(value) {
            Binding::Closure
        } else if self.refused_since(reported) {
            Binding::Refused
        } else {
            self.alias(value)
        };
        self.scopes.bind_as(name, binding);
    }

    /// The same for the names of `let (a, b) = ..`.
    pub(super) fn bind_let_tuple(&mut self, names: &[String], reported: usize) {
        let binding = if self.refused_since(reported) {
            Binding::Refused
        } else {
            Binding::Value
        };
        for name in names {
            self.scopes.bind_as(name, binding);
        }
    }

    fn refused_since(&self, reported: usize) -> bool {
        self.out[reported..].iter().any(|u| u.closure)
    }

    /// `let g = f;` for a closure `f` is refused at `f`; `g` is no second fault.
    fn alias(&self, value: &Node) -> Binding {
        match value {
            Node::Paren(inner, _) => self.alias(inner),
            Node::Lit(Literal::Ident(name), span) => match self.local(name, *span) {
                Some(Binding::Closure | Binding::Refused) => Binding::Refused,
                _ => Binding::Value,
            },
            _ => Binding::Value,
        }
    }

    /// `f = 3;` for a closure `f`: the name would no longer be the closure that
    /// `f(1)` calls. `reported` is the number of reports before the value.
    pub(super) fn assign_to_closure(&mut self, name: &str, span: Span, reported: usize) {
        if self.scopes.binding(name) == Some(Binding::Closure)
            && !self.out[reported..]
                .iter()
                .any(|u| u.closure && u.name == name)
        {
            self.push_closure_as_value(name, span);
        }
    }

    /// Walk the arguments of a call. In `__cl_N(f, 1)` the first one is the
    /// callee; when `f` is no longer the closure (`let f = 3; f(1)`), the call
    /// would read a number as an environment: E2012.
    pub(super) fn walk_args(&mut self, callee: &str, args: &[Node], span: Span) {
        let mut rest = args;
        if let [Node::Lit(Literal::Ident(name), at), tail @ ..] = args {
            if *at == span && callee.starts_with("__cl_") {
                rest = tail;
                if self.scopes.binding(name) == Some(Binding::Value) {
                    self.push_fn_as_value(name, span);
                    self.out.last_mut().expect("pushed above").is_call = true;
                }
            }
        }
        for a in rest {
            self.walk(a);
        }
    }

    /// Walk nodes whose other names are not judged: the shape and the fill value of
    /// `tensor.full(f32, (2,), f)`, where a dimension needs no declaration, and
    /// the value of a `const` in a body. Only the name of a closure is reported.
    pub(super) fn walk_closure_names(&mut self, nodes: &[Node]) {
        let (reported, advised) = (self.out.len(), self.self_host_only.len());
        nodes.iter().for_each(|n| self.walk(n));
        let new = self.out.split_off(reported);
        self.out.extend(new.into_iter().filter(|u| u.closure));
        self.self_host_only.truncate(advised);
    }
}

#[cfg(test)]
mod tests {
    use super::super::resolve_fn_body;
    use super::*;
    use std::collections::BTreeSet;

    /// The names that are reported in `main` of `source`, after `edit`.
    fn reported(source: &str, edit: impl Fn(&mut Vec<Node>)) -> Vec<String> {
        let mut module = crate::parser::parse(source).expect("the source parses");
        assert!(crate::eval::desugar_closures(&mut module, source, None).is_empty());
        let mut body = module
            .items
            .iter()
            .find_map(|i| match i {
                Node::FnDef(fd, _) if fd.name == "main" => Some(fd.body.clone()),
                _ => None,
            })
            .expect("the source has a main");
        edit(&mut body);
        let (found, ..) = resolve_fn_body(&body, &["n".to_string()], &module, &BTreeSet::new());
        found.into_iter().map(|u| u.name).collect()
    }

    const CLOSURE: &str = "fn main(n: i64) -> i64 { let f = |n; x: i64| -> i64 { x + n }; ";

    /// Only the callee of a closure is skipped, not each first argument that a
    /// later rewrite gives the span of its call.
    #[test]
    fn a_first_argument_with_the_span_of_its_call_is_judged() {
        let source = format!("fn h(k: i64) -> i64 {{ k }} {CLOSURE} f(1) }}");
        assert!(reported(&source, |_| {}).is_empty());
        let to_h = |body: &mut Vec<Node>| match body.last_mut() {
            Some(Node::Call { callee, .. }) => *callee = "h".to_string(),
            other => panic!("the body ends with {other:?}"),
        };
        assert_eq!(reported(&source, to_h), ["f"]);
    }

    /// A dimension without a declaration stays accepted and the element type is
    /// no name of a value; the closure is reported.
    #[test]
    fn a_shape_reports_the_closure_only() {
        let source = format!(
            "{CLOSURE} let f32 = |n; x: i64| -> i64 {{ x }}; let t = tensor.zeros(f32, (rows, f)); 0 }}"
        );
        assert_eq!(reported(&source, |_| {}), ["f"]);
    }
}
