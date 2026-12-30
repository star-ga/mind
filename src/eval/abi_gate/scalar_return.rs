// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Fail-closed gate: an enum value returned where a bare scalar is declared.
//!
//! An enum with a value in a variant is a heap record, so its value is an address. A function
//! declared `-> i64` (or another bare scalar) that returns one gave the caller that address as
//! a number: `divide(5, 0)` returning `Res::Err(0)` answered `369049072`. The type checker has
//! no unification of the declared return with the body, so it compiled.
//!
//! The type of a value comes from what the program declares: a constructor `E::V`, a call, a
//! parameter, a `let`, a field, an element, a part of a tuple and the name that a pattern gives a
//! payload. A name that a branch gives such a value holds it behind the branch too. Everything else
//! is left alone: a module with no enum of this kind is not walked, and a fieldless enum is a plain
//! number. The type check refuses these programs before (`E2001`); this gate stands behind it.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use super::{PHASE, declarations};
use crate::ast::{EnumVariant, Field, FnDefData, Literal, Module, Node, Pattern, TypeAnn};
use crate::diagnostics::{Diagnostic, Span};
use crate::eval::closures::node_children_ref;
use crate::eval::type_aliases::{LocalTypeAliases, each_name};

mod values;
use values::element;

const CODE: &str = "lower::enum_handle_in_scalar_return";
const PRINT_CODE: &str = "lower.print_operand";

const HELP: &str = "a function returning a bare scalar must not return an enum value on any path: \
     an enum value with a payload is a heap-record handle (an i64 address), so returning it where \
     a scalar is declared leaks a pointer. Declare the return type as the enum, or `match` the \
     enum to a scalar before returning.";

/// The types of the names of one scope.
type Names = BTreeMap<String, TypeAnn>;
/// A value at the end of a path, and the enum that it is one of.
type Leaf<'n> = (&'n Node, Option<TypeAnn>);

struct Gate<'a> {
    aliases: LocalTypeAliases,
    /// The enums with a value in a variant.
    boxed: BTreeSet<&'a str>,
    /// The variants of these enums as `E::V`.
    variants: BTreeMap<String, &'a EnumVariant>,
    structs: BTreeMap<&'a str, &'a [Field]>,
    /// The declared result of each function; `None` when two of one name differ.
    results: BTreeMap<&'a str, Option<TypeAnn>>,
    /// The names of the function that a number reaches on one way: the type pass warns of their
    /// `print` (`string_equality::elements::number_ways`).
    numbers: RefCell<BTreeSet<String>>,
    src: &'a str,
    file: Option<&'a str>,
    out: Vec<Diagnostic>,
}

/// Flag a function with a bare-scalar declared return that returns an enum value on any path
/// (`Node::Return` value, or the tail of the body, an if-branch, a match arm or a block), and a
/// `print` of a name that holds one.
pub fn check_enum_handle_scalar_return(
    module: &Module,
    src: &str,
    file: Option<&str>,
) -> Vec<Diagnostic> {
    let mut gate = Gate {
        aliases: LocalTypeAliases::new(&module.items),
        boxed: BTreeSet::new(),
        variants: BTreeMap::new(),
        structs: BTreeMap::new(),
        results: BTreeMap::new(),
        numbers: RefCell::default(),
        src,
        file,
        out: Vec::new(),
    };
    let mut functions: Vec<&FnDefData> = Vec::new();
    for item in declarations(&module.items) {
        match item {
            Node::EnumDef { name, variants, .. } => gate.note_enum(name, variants),
            Node::StructDef { name, fields, .. } => _ = gate.structs.insert(name, fields),
            Node::FnDef(function, _) => functions.push(function),
            _ => {}
        }
    }
    if gate.boxed.is_empty() {
        return gate.out;
    }
    for function in &functions {
        let result = gate.result(function);
        let known = gate.results.entry(&function.name);
        let known = known.or_insert_with(|| result.clone());
        if *known != result {
            *known = None;
        }
    }
    for function in functions {
        gate.function(function);
    }
    gate.out
}

/// Is `ty` a number or a `bool`? A struct, an enum, a tensor or a slice is none.
fn is_bare_scalar(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::Named(name) => matches!(
            name.as_str(),
            "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "usize" | "isize"
        ),
        TypeAnn::ScalarI64 | TypeAnn::ScalarI32 | TypeAnn::ScalarU32 => true,
        ty => matches!(
            ty,
            TypeAnn::ScalarF64 | TypeAnn::ScalarF32 | TypeAnn::ScalarBool
        ),
    }
}

impl<'a> Gate<'a> {
    fn note_enum(&mut self, name: &'a str, variants: &'a [EnumVariant]) {
        if variants.iter().any(|v| !v.payload.is_empty()) {
            self.boxed.insert(name);
            let own = variants.iter();
            self.variants
                .extend(own.map(|v| (format!("{name}::{}", v.name), v)));
        }
    }

    /// `ty` of the signature of `function`. A type parameter hides the enum of its name: it gets a
    /// name that no type has.
    fn written(&self, function: &FnDefData, ty: &TypeAnn) -> TypeAnn {
        let open = |name: &str| function.type_params.iter().any(|param| param == name);
        let apart = |name: &str| open(name).then(|| TypeAnn::Named(format!("<{name}>")));
        self.aliases.resolve(&each_name(ty.clone(), &apart))
    }

    fn result(&self, function: &FnDefData) -> Option<TypeAnn> {
        let result = function.ret_type.as_ref();
        result.map(|ty| self.written(function, ty))
    }

    fn function(&mut self, function: &FnDefData) {
        let params = function.params.iter();
        let mut names: Names = params
            .map(|p| (p.name.clone(), self.written(function, &p.ty)))
            .collect();
        let result = self.result(function);
        let scalar = result.as_ref().is_some_and(is_bare_scalar);
        if scalar {
            let mut found = Vec::new();
            self.tail(&function.body, &names, &mut found);
            found
                .into_iter()
                .for_each(|(node, _)| self.flag(node, false));
        }
        self.numbers.borrow_mut().clear();
        self.stmts(&function.body, &mut names, scalar);
    }

    /// What a statement does to the names of its scope, also by what a branch assigns.
    fn bind(&self, node: &Node, names: &mut Names) {
        match node {
            Node::Let {
                name, ann, value, ..
            } => {
                self.note_number(name, value, names);
                // A name holds the enum value that it gets, whatever its declared type says.
                let written = ann.as_ref().map(|ty| self.aliases.resolve(ty));
                let ty = self.held(value, names).or(written);
                let ty = ty.or_else(|| self.type_of(value, names));
                self.pattern(&Pattern::Ident(name.clone()), ty, names);
            }
            Node::LetTuple {
                names: parts,
                value,
                ..
            } => {
                let parts = parts.iter().map(|name| Pattern::Ident(name.clone()));
                let of = self.type_of(value, names);
                self.pattern(&Pattern::Tuple(parts.collect()), of, names);
            }
            Node::Assign { name, value, .. } => {
                self.note_number(name, value, names);
                if let Some(ty) = self.held(value, names) {
                    names.insert(name.clone(), ty);
                }
            }
            _ => {
                for list in lists(node) {
                    let mut inner = names.clone();
                    list.iter().for_each(|stmt| self.bind(stmt, &mut inner));
                    let own = |name: &String| list.iter().any(|stmt| lets(stmt, name));
                    inner.retain(|name, ty| self.is_handle(ty) && !own(name));
                    let known = |(name, _): &(String, TypeAnn)| names.contains_key(name);
                    let assigned: Vec<_> = inner.into_iter().filter(known).collect();
                    names.extend(assigned);
                }
            }
        }
    }

    /// Note `name` when a way of `value` gives it a number.
    fn note_number(&self, name: &str, value: &Node, names: &Names) {
        if self.has_number(value, names) {
            self.numbers.borrow_mut().insert(name.to_string());
        }
    }

    /// Gives a way of `value` a number?
    fn has_number(&self, value: &Node, names: &Names) -> bool {
        let last = |list: &[Node]| list.last().is_some_and(|end| self.has_number(end, names));
        match value {
            Node::Paren(inner, _) => self.has_number(inner, names),
            Node::Block { stmts, .. } => last(stmts),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => last(then_branch) || else_branch.as_deref().is_some_and(last),
            Node::Match { arms, .. } => arms.iter().any(|arm| self.has_number(&arm.body, names)),
            Node::Lit(Literal::Int(_), _) => true,
            value => self
                .type_of(value, names)
                .is_some_and(|ty| is_bare_scalar(&ty)),
        }
    }

    /// Walk a statement list for its `return`s and `print`s, each in the scope it stands in.
    fn stmts(&mut self, list: &[Node], names: &mut Names, scalar: bool) {
        for stmt in list {
            self.visit(stmt, names, scalar);
            self.bind(stmt, names);
        }
    }

    /// A function or closure in the body returns for itself: `node_children_ref` stops there.
    fn visit(&mut self, node: &Node, names: &Names, scalar: bool) {
        let values = match node {
            Node::Return { value: Some(v), .. } if scalar => std::slice::from_ref(&**v),
            Node::Print { args, .. } => args,
            _ => &[],
        };
        let mut found = Vec::new();
        for value in values {
            self.leaves(value, names, &mut found);
        }
        let printed = matches!(node, Node::Print { .. });
        if printed && values.iter().any(|value| self.has_number(value, names)) {
            found.clear();
        }
        let numbers = self.numbers.borrow().clone();
        let number = |node: &Node| matches!(node, Node::Lit(Literal::Ident(name), _) if numbers.contains(name));
        found.retain(|(node, _)| !(printed && number(node)));
        found
            .into_iter()
            .for_each(|(node, _)| self.flag(node, printed));
        match node {
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.visit(scrutinee, names, scalar);
                let of = self.type_of(scrutinee, names);
                for arm in arms {
                    let mut inner = names.clone();
                    self.pattern(&arm.pattern, of.clone(), &mut inner);
                    if let Some(guard) = &arm.guard {
                        self.visit(guard, &inner, scalar);
                    }
                    self.visit(&arm.body, &inner, scalar);
                }
            }
            _ => {
                let lists = lists(node);
                for list in &lists {
                    let mut inner = names.clone();
                    if let Node::For { var, .. } | Node::ForEach { var, .. } = node {
                        let of = match node {
                            Node::ForEach { collection, .. } => self.type_of(collection, names),
                            _ => None,
                        };
                        let var = Pattern::Ident(var.clone());
                        self.pattern(&var, of.and_then(element), &mut inner);
                    }
                    self.stmts(list, &mut inner, scalar);
                }
                let in_list = |child: &Node| {
                    lists
                        .iter()
                        .any(|l| l.as_ptr_range().contains(&std::ptr::from_ref(child)))
                };
                for child in node_children_ref(node) {
                    if !in_list(child) {
                        self.visit(child, names, scalar);
                    }
                }
            }
        }
    }

    fn flag(&mut self, node: &Node, printed: bool) {
        let what = match node {
            Node::Call { callee, .. } if self.variant(callee).is_some() => {
                format!("the enum constructor `{callee}`")
            }
            Node::Call { callee, .. } => format!("the enum value of `{callee}(..)`"),
            Node::Lit(Literal::Ident(name), _) => format!("the enum value `{name}`"),
            _ => "an enum value".to_string(),
        };
        let span = node.span();
        let span = Span::from_offsets(self.src, span.start(), span.end(), self.file);
        if printed {
            let message = format!("`print` of an enum value with a payload: {what}");
            let report = Diagnostic::error(PHASE, PRINT_CODE, message);
            let help = "print a field, an element, or a `match` of the value";
            return self.out.push(report.with_span(span).with_help(help));
        }
        let message = format!(
            "function with a bare-scalar return returns {what} (a heap-record handle) on this \
             path; returning it as a scalar leaks a pointer; declare the return type as the enum \
             or match it to a scalar first"
        );
        let report = Diagnostic::error(PHASE, CODE, message);
        self.out.push(report.with_span(span).with_help(HELP));
    }
}

/// The statement lists of `node`, each a scope of its own.
fn lists(node: &Node) -> Vec<&[Node]> {
    match node {
        Node::Block { stmts, .. } => vec![stmts],
        #[cfg(feature = "std-surface")]
        Node::Region { body, .. } | Node::While { body, .. } => vec![body],
        Node::For { body, .. } | Node::ForEach { body, .. } => vec![body],
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            let other = else_branch.as_deref().unwrap_or_default();
            vec![then_branch, other]
        }
        _ => Vec::new(),
    }
}

fn lets(stmt: &Node, name: &str) -> bool {
    match stmt {
        Node::Let { name: own, .. } => own == name,
        Node::LetTuple { names, .. } => names.iter().any(|own| own == name),
        _ => false,
    }
}
