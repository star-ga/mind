// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `match p { P { x, y: w } if x > 1 => w, P { x, y: _ } => x }`, written as field reads.
//!
//! No engine reads the fields of a struct from a pattern: the lowering gave each name the
//! address of the record. This pass writes such a `match` as the code that it stands for, so the
//! type check, the lowering and `mindc test` see the same reads:
//!
//! * the matched value is bound once, with the type that the pattern names;
//! * each name of an arm is a `let` that reads the field of that NAME, in front of the guard and
//!   of the body, so no arm sees the names of another one;
//! * a literal in a field is a test in front of the guard;
//! * the arms are `if .. else ..` in written order, up to the first arm that cannot fail.
//!
//! The pattern names a field at most one time, with a new name, `_`, a literal or the pattern of
//! the struct that the field holds; a field that it does not name is not read. A type alias of a
//! struct is that struct. Every other form is a [`Refusal`]. A module without a struct pattern is
//! not changed.

use std::collections::BTreeMap;

use crate::ast::{BinOp, Literal, LogicalOp, MatchArm, Module, Node, Pattern, Span, TypeAnn};
use crate::diagnostics::{Diagnostic, Span as DiagSpan};
use crate::eval::closures::node_children_mut;
use crate::eval::int_types::Schemas;
use crate::eval::type_aliases::LocalTypeAliases;
use crate::type_checker::nerve_walk;

mod parts;
use parts::{Parts, Test, Way};

/// The name of a matched value starts with it.
pub(super) const HIDDEN: &str = "__mind_matched_";
/// The matched value has not the struct that the pattern names: its fields are no such fields.
pub(super) const WRONG_STRUCT: &str = "struct pattern on a value that has another type";
const FORM: &str = "match::struct_pattern";
const NOT_EXHAUSTIVE: &str = "match::non_exhaustive";

/// A `match` with a struct pattern that this pass does not write.
pub(crate) struct Refusal {
    pub(crate) span: Span,
    pub(crate) code: &'static str,
    pub(crate) message: String,
}

/// The module that declares the function `name`.
type Owner<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The module without its struct patterns, `None` when it has none, and the refused ones, which
/// stay as they are written. With `dead`, an arm that never runs stays in the code, so the type
/// check still reads it.
pub(crate) fn rewrite(
    module: &Module,
    owner: Owner<'_>,
    dead: bool,
) -> (Option<Module>, Vec<Refusal>) {
    let found = |node: &Node| match node {
        Node::Match { arms, .. } => arms.iter().any(|arm| path_of(arm).is_some()),
        _ => false,
    };
    if !module.items.iter().any(|i| nerve_walk::any(i, &found)) {
        return (None, Vec::new());
    }
    let mut pass = Pass {
        schemas: Schemas::new(module),
        aliases: LocalTypeAliases::new(&module.items),
        owner,
        dead,
        module: None,
        matches: 0,
        arm: Span::new(0, 0),
        used: 0,
        refused: Vec::new(),
    };
    let mut out = module.clone();
    out.items.iter_mut().for_each(|item| pass.node(item));
    (Some(out), pass.refused)
}

/// The module that the type check reads: [`rewrite`], and an error for each refused `match`.
pub(crate) fn check(
    module: &Module,
    src: &str,
    file: Option<&str>,
    errors: &mut Vec<Diagnostic>,
) -> Option<Module> {
    let (written, refused) = rewrite(module, &own_module, true);
    errors.extend(refused.into_iter().map(|refusal| {
        let at = DiagSpan::from_offsets(src, refusal.span.start(), refusal.span.end(), file);
        Diagnostic::error("type-check", refusal.code, refusal.message).with_span(at)
    }));
    for span in written
        .iter()
        .flat_map(crate::eval::int_types::other_structs)
    {
        let at = DiagSpan::from_offsets(src, span.start(), span.end(), file);
        let message = "the pattern names another struct than the one this value has: name the \
                       struct of the value";
        errors.push(Diagnostic::error("type-check", "E2001", message).with_span(at));
    }
    written
}

/// Does a report of `others` say at the place of `found`, a refused form of a pattern, which enum
/// the name belongs to?
pub(crate) fn told_by(found: &Diagnostic, others: &[Diagnostic]) -> bool {
    let unknown = crate::type_checker::resolve::UNKNOWN_IDENT_CODE;
    let at = |report: &Diagnostic| report.span.as_ref().map(|at| (at.line, at.column));
    found.code == FORM
        && (others.iter()).any(|other| other.code == unknown && at(other) == at(found))
}

/// [`rewrite`] for a checked module that is lowered next.
pub(crate) fn desugar(module: &mut Module) {
    if let (Some(written), _) = rewrite(module, &own_module, false) {
        *module = written;
    }
}

fn own_module(_function: &str) -> Option<String> {
    crate::qualified_enums::current_module_path()
}

/// The arm whose pattern names the fields of a variant that `known` does not have.
pub(super) fn unknown<'a>(
    arms: &'a [MatchArm],
    known: &BTreeMap<String, Vec<String>>,
) -> Option<&'a MatchArm> {
    let has = |path: &str| known.contains_key(path) || known.contains_key(&dotted(path));
    arms.iter()
        .find(|arm| path_of(arm).is_some_and(|path| !has(path)))
}

/// `E.V` is another spelling of `E::V`.
fn dotted(path: &str) -> String {
    match path.rsplit_once('.') {
        Some((owner, variant)) => format!("{owner}::{variant}"),
        None => path.to_string(),
    }
}

/// The path of the braced pattern of `arm`: a struct, or a variant with named fields.
fn path_of(arm: &MatchArm) -> Option<&str> {
    match &arm.pattern {
        Pattern::EnumStruct { path, .. } => Some(path),
        _ => None,
    }
}

struct Pass<'a> {
    schemas: Schemas,
    aliases: LocalTypeAliases,
    owner: Owner<'a>,
    dead: bool,
    /// The module of the function that is read now.
    module: Option<String>,
    matches: usize,
    /// The arm that is written now, and how many of its spans are used.
    arm: Span,
    used: usize,
    refused: Vec<Refusal>,
}

impl Pass<'_> {
    fn node(&mut self, node: &mut Node) {
        match node {
            Node::FnDef(fd, _) => {
                let module = (self.owner)(&fd.name);
                let outer = std::mem::replace(&mut self.module, module);
                let count = std::mem::take(&mut self.matches);
                fd.body.iter_mut().for_each(|stmt| self.node(stmt));
                (self.module, self.matches) = (outer, count);
            }
            Node::Closure(data, _) => data.body.iter_mut().for_each(|stmt| self.node(stmt)),
            Node::ImplBlock { methods, .. } => methods.iter_mut().for_each(|m| self.node(m)),
            _ => {
                let children = node_children_mut(node);
                children.into_iter().for_each(|child| self.node(child));
            }
        }
        let Node::Match {
            scrutinee,
            arms,
            span,
        } = node
        else {
            return;
        };
        let Some(first) = arms.iter().find(|arm| self.names_no_variant(arm)) else {
            return;
        };
        let of = self.record(path_of(first).unwrap_or_default());
        self.arm = first.span;
        match self.write(&of, scrutinee, arms, *span) {
            Ok(written) => *node = written,
            Err((code, message)) => self.refused.push(Refusal {
                span: self.arm,
                code,
                message,
            }),
        }
    }

    fn names_no_variant(&self, arm: &MatchArm) -> bool {
        let variant = |path: &str| self.schemas.payload(&dotted(path)).is_some();
        path_of(arm).is_some_and(|path| !path.contains("::") && !variant(path))
    }

    /// The struct that `path` names: `path` itself, or the struct that it is an alias of.
    fn record(&self, path: &str) -> String {
        let written = TypeAnn::Named(path.to_string());
        match self.aliases.resolve_with_imports(&written) {
            TypeAnn::Named(of) if self.schemas.fields(&of, self.module.as_deref()).is_some() => of,
            _ => path.to_string(),
        }
    }

    fn write(&mut self, of: &str, value: &Node, arms: &[MatchArm], span: Span) -> Written<Node> {
        if self.schemas.fields(of, self.module.as_deref()).is_none() {
            return refuse(format!(
                "no struct has the name `{of}`; a variant is written `Enum::{of} {{ .. }}`"
            ));
        }
        self.matches += 1;
        let whole = format!("{HIDDEN}{}", self.matches);
        self.used = 0;
        let ann = Some(TypeAnn::Named(of.to_string()));
        let mut stmts = vec![self.bind(&whole, ann, value.clone())];
        let mut written = Vec::with_capacity(arms.len());
        for arm in arms {
            (self.arm, self.used) = (arm.span, 1);
            let Parts { names, tests } = self.parts(of, arm)?;
            let body = self.with_names(&names, &whole, &arm.body);
            let guard = self.condition(&tests, &whole, arm.guard.as_ref());
            let guard = guard.map(|guard| Node::Block {
                stmts: self.with_names(&names, &whole, &guard),
                span: guard.span(),
            });
            written.push((guard, body, arm.span));
        }
        let Some(last) = written.iter().position(|(guard, ..)| guard.is_none()) else {
            let message = format!(
                "non-exhaustive `match` on struct `{of}`: each arm has a guard or a literal that \
                 can fail; add an arm without them"
            );
            return Err((NOT_EXHAUSTIVE, message));
        };
        written.truncate(if self.dead { written.len() } else { last + 1 });
        let mut chain = None;
        for (guard, then_branch, span) in written.into_iter().rev() {
            if guard.is_none() && chain.is_none() {
                chain = Some(then_branch);
                continue;
            }
            let one = Box::new(Node::Lit(Literal::Int(1), span));
            let always = Node::Binary {
                op: BinOp::Eq,
                left: one.clone(),
                right: one,
                span,
            };
            chain = Some(vec![Node::If {
                cond: Box::new(guard.unwrap_or(always)),
                then_branch,
                else_branch: chain,
                span,
            }]);
        }
        stmts.extend(chain.unwrap_or_default());
        Ok(Node::Block { stmts, span })
    }

    /// `code` with a `let` for each of `names` in front of it.
    fn with_names(&mut self, names: &[(String, Way)], whole: &str, code: &Node) -> Vec<Node> {
        let mut stmts = Vec::with_capacity(names.len() + 1);
        for (name, way) in names {
            let value = self.read(whole, way);
            stmts.push(self.bind(name, None, value));
        }
        match code {
            Node::Block { stmts: own, .. } => stmts.extend(own.iter().cloned()),
            own => stmts.push(own.clone()),
        }
        stmts
    }

    /// The code that must be true for an arm: its literals in written order, then its guard.
    fn condition(
        &mut self,
        tests: &[(Way, Test)],
        whole: &str,
        guard: Option<&Node>,
    ) -> Option<Node> {
        let mut all = Vec::with_capacity(tests.len() + 1);
        for (way, test) in tests {
            let left = Box::new(self.read(whole, way));
            let span = self.span();
            let right = match test {
                Test::Bool(true) => {
                    all.push(*left);
                    continue;
                }
                Test::Bool(false) => {
                    let operand = left;
                    all.push(Node::Not { operand, span });
                    continue;
                }
                Test::Equal(literal) => Node::Lit(literal.clone(), self.span()),
                Test::Minus(value) => Node::Neg {
                    operand: Box::new(Node::Lit(Literal::Int(*value), self.span())),
                    span: self.span(),
                },
            };
            all.push(Node::Binary {
                op: BinOp::Eq,
                left,
                right: Box::new(right),
                span,
            });
        }
        all.extend(guard.cloned());
        all.into_iter().reduce(|left, right| Node::Logical {
            op: LogicalOp::And,
            left: Box::new(left),
            right: Box::new(right),
            span: self.span(),
        })
    }

    /// The part of the matched value at the fields `way`.
    fn read(&mut self, whole: &str, way: &[String]) -> Node {
        let mut value = Node::Lit(Literal::Ident(whole.to_string()), self.span());
        for field in way {
            value = Node::FieldAccess {
                receiver: Box::new(value),
                field: field.clone(),
                span: self.span(),
            };
        }
        value
    }

    fn bind(&mut self, name: &str, ann: Option<TypeAnn>, value: Node) -> Node {
        Node::Let {
            name: name.to_string(),
            mutable: false,
            ann,
            value: Box::new(value),
            span: self.span(),
        }
    }

    /// A span of its own for each written node, inside the arm: the type of a node is found again
    /// by its span.
    fn span(&mut self) -> Span {
        let (start, end) = (self.arm.start(), self.arm.end());
        let length = (end - start).max(1);
        loop {
            let (row, back) = (self.used / length, self.used % length);
            self.used += 1;
            if start + row >= end {
                return self.arm;
            }
            if end - back > start + row {
                return Span::new(start + row, end - back);
            }
        }
    }
}

type Written<T> = Result<T, (&'static str, String)>;

fn refuse<T>(message: String) -> Written<T> {
    Err((FORM, message))
}
