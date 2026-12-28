// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `print`, `println`, `eprint` and `eprintln` as calls, for the lowering.
//!
//! [`mark`] turns each call (as the name pass of the check resolves it) into the `print` node,
//! so the pass around this file proves its operand a string or refuses it like any `print`
//! operand. [`Marked::expand`] then writes each one with its own stream and line end. What is
//! no string and no `i64` stays the call: it has no definition, so nothing wrong is written,
//! and [`Marked::refused`] names it for a runnable artifact.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::rc::Rc;

use super::{Refused, RefusedKind, children_mut, children_ref, print_text};
use crate::ast::{BinOp, FnDefData, Literal, Module, Node, Pattern, Span, TypeAnn};
use crate::eval::module_bindings::symbol_display_name;
use crate::type_checker::TypeEnv;
use crate::type_checker::nerve_walk;
use crate::type_checker::resolve::{Bodies, collect_decl_names, io_calls::is_name};
use crate::types::ValueType;

mod marked;

#[derive(Clone, Copy)]
struct Call {
    name: &'static str,
    stderr: bool,
    newline: bool,
}

const CALLS: [Call; 4] = [
    call("print", false, false),
    call("println", false, true),
    call("eprint", true, false),
    call("eprintln", true, true),
];

const fn call(name: &'static str, stderr: bool, newline: bool) -> Call {
    Call {
        name,
        stderr,
        newline,
    }
}

/// How one marked call is written.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    Text,
    Number,
    Refused,
}

/// A module whose io calls are `print` nodes.
pub(crate) struct Marked {
    pub(crate) module: Module,
    /// One entry for each `print` node in preorder: the call it was, `None` for a statement.
    calls: Vec<Option<Call>>,
}

/// `module` with its io calls marked, `None` when it has none.
pub(crate) fn mark(module: &Module) -> Option<Marked> {
    if !module.items.iter().any(occur_in) {
        return None;
    }
    let mut declared = BTreeSet::new();
    collect_decl_names(module, &mut declared);
    // The merged module of a test run qualifies a name with its owner.
    let shown = |name: &String| (symbol_display_name(name).to_string(), ValueType::ScalarI64);
    let declared: TypeEnv = declared.iter().map(shown).collect();
    let bodies = Bodies::of(module);
    let mut marked = module.clone();
    let mut calls = Vec::new();
    let none = Rc::new(HashSet::new());
    let mut pending: Vec<(&mut Node, Rc<HashSet<Span>>)> = Vec::new();
    pending.extend(marked.items.iter_mut().rev().map(|n| (n, none.clone())));
    while let Some((node, found)) = pending.pop() {
        // A position counts inside its function only: the merged module of a test run holds
        // the functions of many files.
        let found = match node {
            Node::FnDef(fd, _) => Rc::new(calls_of(fd, &bodies, &declared)),
            _ => found,
        };
        match node {
            Node::Print { .. } => calls.push(None),
            Node::Call { callee, args, span } if args.len() == 1 && found.contains(span) => {
                if let Some(call) = CALLS.iter().copied().find(|c| c.name == *callee) {
                    calls.push(Some(call));
                    let (args, span) = (std::mem::take(args), *span);
                    *node = Node::Print { args, span };
                }
            }
            _ => {}
        }
        let children = children_mut(node).into_iter().rev();
        pending.extend(children.map(|child| (child, found.clone())));
    }
    let any = calls.iter().any(Option::is_some);
    any.then_some(Marked {
        module: marked,
        calls,
    })
}

/// Whether `node` holds a call with one of the four names.
fn occur_in(node: &Node) -> bool {
    let named = |n: &Node| matches!(n, Node::Call { callee, .. } if is_name(callee));
    nerve_walk::any(node, &named)
}

/// The calls of the four functions in the body of `fd`, by position, from the name pass.
fn calls_of(fd: &FnDefData, bodies: &Bodies, declared: &TypeEnv) -> HashSet<Span> {
    if !fd.body.iter().any(occur_in) {
        return HashSet::new();
    }
    let params: Vec<String> = fd.params.iter().map(|p| p.name.clone()).collect();
    bodies.resolve(&fd.body, &params, declared).2
}

impl Marked {
    /// The form of each marked call in `module`, this one or its normalized copy, with the
    /// position of its operand.
    fn forms(&self, module: &Module) -> Vec<Option<(Call, Form, Span)>> {
        let globals = Rc::new(Names::of_items(&module.items));
        let mut forms = Vec::new();
        let mut pending: Vec<(&Node, Rc<Names>)> = Vec::new();
        pending.extend(module.items.iter().rev().map(|n| (n, globals.clone())));
        while let Some((node, names)) = pending.pop() {
            let names = match node {
                Node::FnDef(..) => Rc::new(Names::of_function(node, globals.clone())),
                _ => names,
            };
            if let Node::Print { args, .. } = node {
                let call = self.calls.get(forms.len()).copied().flatten();
                forms.push(call.zip(args.first()).map(|(call, arg)| {
                    let form = if print_text(arg).is_some() {
                        Form::Text
                    } else if !call.stderr && names.writes_i64(arg) {
                        Form::Number
                    } else {
                        Form::Refused
                    };
                    (call, form, arg.span())
                }));
            }
            let children = children_ref(node).into_iter().rev();
            pending.extend(children.map(|child| (child, names.clone())));
        }
        forms
    }

    /// The marked calls no runnable artifact writes, other than the operands in `known`.
    pub(crate) fn refused(&self, module: &Module, known: &[Refused]) -> Vec<Refused> {
        let refused = |(call, form, span): (Call, Form, Span)| {
            let new = form == Form::Refused && !known.iter().any(|r| r.span == span && !r.warns());
            new.then_some(Refused {
                op: BinOp::Eq,
                kind: RefusedKind::PrintNumber(call.name),
                span,
                function: None,
                what: String::new(),
            })
        };
        let forms = self.forms(module).into_iter().flatten();
        forms.filter_map(refused).collect()
    }

    /// Write the line end of each `println` beside its operand in `module`, this one or its
    /// normalized copy, for the evaluator: it runs the `print` node as it stands.
    pub(crate) fn line_ends(&self, module: &mut Module) {
        let mut calls = self.calls.iter();
        let mut pending: Vec<&mut Node> = module.items.iter_mut().rev().collect();
        while let Some(node) = pending.pop() {
            if let Node::Print { args, .. } = node {
                let newline = matches!(calls.next(), Some(Some(call)) if call.newline);
                if newline && args.len() == 1 {
                    args.insert(0, crate::eval::print_statement::line_end());
                }
            }
            pending.extend(children_mut(node).into_iter().rev());
        }
    }

    /// The module to lower: `normalized`, the rewritten copy of the marked module if there is
    /// one, with each marked call written out.
    pub(crate) fn expand(self, normalized: Option<Module>) -> Module {
        let forms = self.forms(normalized.as_ref().unwrap_or(&self.module));
        let mut module = normalized.unwrap_or(self.module);
        let mut forms = forms.into_iter();
        let mut pending: Vec<&mut Node> = module.items.iter_mut().rev().collect();
        while let Some(node) = pending.pop() {
            if let Node::Print { args, span } = node {
                if let Some(Some((call, form, _))) = forms.next() {
                    *node = written(call, form, std::mem::take(args), *span);
                }
            }
            pending.extend(children_mut(node).into_iter().rev());
        }
        module
    }
}

fn written(call: Call, form: Form, mut args: Vec<Node>, span: Span) -> Node {
    let line = || Node::Lit(Literal::Str("\n".to_string()), span);
    // The value of the call is unit: the placeholder that a `print` node gives.
    let unit = |mut stmts: Vec<Node>| {
        stmts.push(Node::Lit(Literal::Int(0), span));
        Node::Block { stmts, span }
    };
    let callee = |name: &str, args| Node::Call {
        callee: name.to_string(),
        args,
        span,
    };
    match form {
        Form::Refused => callee(call.name, args),
        // The `print` node ends a number with a newline.
        Form::Number if call.newline => Node::Print { args, span },
        Form::Number => unit(vec![callee("printI64", args)]),
        Form::Text if call.stderr => {
            let text = args
                .pop()
                .map(|arg| print_text(&arg).cloned().unwrap_or(arg));
            let mut stmts: Vec<Node> = Vec::new();
            for text in text.into_iter().chain(call.newline.then(line)) {
                stmts.extend(to_stderr(text, stmts.len(), span));
            }
            unit(stmts)
        }
        Form::Text => {
            args.extend(call.newline.then(line));
            Node::Print { args, span }
        }
    }
}

/// `let t = text; __mind_write(2, <address of t>, <length of t>, -1)`.
fn to_stderr(text: Node, at: usize, span: Span) -> [Node; 2] {
    let name = format!("__mind_io_text{at}");
    let int = |n| Node::Lit(Literal::Int(n), span);
    let record = || Node::Lit(Literal::Ident(name.clone()), span);
    let callee = |name: &str, args| Node::Call {
        callee: name.to_string(),
        args,
        span,
    };
    let length = Node::Binary {
        op: BinOp::Add,
        left: Box::new(record()),
        right: Box::new(int(8)),
        span,
    };
    let load = |place| callee("__mind_load_i64", vec![place]);
    let write = callee(
        "__mind_write",
        vec![int(2), load(record()), load(length), int(-1)],
    );
    let bind = Node::Let {
        name: name.clone(),
        mutable: false,
        ann: Some(TypeAnn::ScalarI64),
        value: Box::new(text),
        span,
    };
    [bind, write]
}

/// Where a name gets its value.
enum Source<'a> {
    Type(&'a TypeAnn),
    Value(&'a Node),
    Assigned(&'a Node),
    Unknown,
}

/// The names of one function (every binding of a name counts, whatever its scope), or the
/// constants and function results of the module.
#[derive(Default)]
struct Names<'a> {
    sources: BTreeMap<&'a str, Vec<Source<'a>>>,
    results: BTreeMap<&'a str, bool>,
    globals: Option<Rc<Names<'a>>>,
}

impl<'a> Names<'a> {
    fn add(&mut self, name: &'a str, source: Source<'a>) {
        self.sources.entry(name).or_default().push(source);
    }

    fn of_items(items: &'a [Node]) -> Self {
        let mut names = Self::default();
        let mut pending: Vec<&Node> = items.iter().collect();
        while let Some(item) = pending.pop() {
            match item {
                Node::Block { stmts, .. } => pending.extend(stmts),
                Node::Const {
                    name, ty, value, ..
                } => {
                    let source = match (ty, &**value) {
                        (Some(ty), _) => Source::Type(ty),
                        (None, Node::Lit(Literal::Int(_), _)) => Source::Value(value),
                        _ => Source::Unknown,
                    };
                    names.add(name, source);
                }
                Node::FnDef(fd, _) => {
                    let known = fd.ret_type == Some(TypeAnn::ScalarI64);
                    let all = names.results.entry(&fd.name).or_insert(true);
                    *all &= known;
                }
                _ => {}
            }
        }
        names
    }

    fn of_function(node: &'a Node, globals: Rc<Names<'a>>) -> Self {
        let mut names = Self {
            globals: Some(globals),
            ..Self::default()
        };
        nerve_walk::walk(node, &mut |node| match node {
            Node::FnDef(fd, _) => {
                for param in &fd.params {
                    names.add(&param.name, Source::Type(&param.ty));
                }
            }
            Node::Let {
                name, ann, value, ..
            } => names.add(
                name,
                ann.as_ref().map_or(Source::Value(value), Source::Type),
            ),
            Node::Assign { name, value, .. } => names.add(name, Source::Assigned(value)),
            Node::For {
                var, start, end, ..
            } => {
                names.add(var, Source::Value(start));
                names.add(var, Source::Value(end));
            }
            Node::ForEach { var, .. } => names.add(var, Source::Unknown),
            Node::LetTuple { names: parts, .. } => {
                parts.iter().for_each(|n| names.add(n, Source::Unknown));
            }
            Node::Match { arms, .. } => {
                let mut patterns: Vec<&Pattern> = arms.iter().map(|arm| &arm.pattern).collect();
                while let Some(pattern) = patterns.pop() {
                    match pattern {
                        Pattern::Ident(name) => names.add(name, Source::Unknown),
                        Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                            patterns.extend(parts);
                        }
                        Pattern::EnumStruct { fields, .. } => {
                            patterns.extend(fields.iter().map(|(_, part)| part));
                        }
                        Pattern::Literal(_) | Pattern::Wildcard => {}
                    }
                }
            }
            _ => {}
        });
        names
    }

    /// Whether the declarations prove `node` an `i64`. `open` holds the names whose proof is
    /// under way: a value made from the name itself (`i = i + 1`) adds nothing against it.
    fn is_i64(&self, node: &'a Node, open: &mut Vec<&'a str>) -> bool {
        match node {
            // The parser wraps a literal above the largest `i64` to a negative value; a
            // written minus is a `Neg` node.
            Node::Lit(Literal::Int(value), _) => *value >= 0,
            Node::Neg { operand, .. }
                if matches!(**operand, Node::Lit(Literal::Int(i64::MIN), _)) =>
            {
                true
            }
            Node::Lit(Literal::Ident(name), _) => self.name_is_i64(name, open),
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.is_i64(inner, open),
            Node::As { ty, .. } => *ty == TypeAnn::ScalarI64,
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                right,
                ..
            } => self.is_i64(left, open) && self.is_i64(right, open),
            Node::Call { callee, .. } => {
                let globals = self.globals.as_ref();
                let result = globals.and_then(|g| g.results.get(callee.as_str()));
                !self.sources.contains_key(callee.as_str()) && result == Some(&true)
            }
            _ => false,
        }
    }

    fn name_is_i64(&self, name: &'a str, open: &mut Vec<&'a str>) -> bool {
        if open.contains(&name) {
            return true;
        }
        let Some(sources) = self.sources.get(name) else {
            let globals = self.globals.as_ref();
            return globals.is_some_and(|g| g.name_is_i64(name, &mut Vec::new()));
        };
        open.push(name);
        // An assignment gives a binding without a declared type its type too.
        let inferred = sources.iter().any(|s| matches!(s, Source::Value(_)));
        sources.iter().all(|source| match source {
            Source::Type(ty) => **ty == TypeAnn::ScalarI64,
            Source::Value(value) => self.is_i64(value, open),
            Source::Assigned(value) => !inferred || self.is_i64(value, open),
            Source::Unknown => false,
        })
    }
}
