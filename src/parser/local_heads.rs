// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Dotted paths whose head is a local binding.
//!
//! The parser folds `m.K` to a member of the import `m`, `E.V` to a variant of
//! the enum `E` and `inv.p(x)` to a predicate of an `invariant` block without a
//! look at the names that the function binds. This walk finds such a head with
//! the scope of each binding. A local with the name of an enum or an invariant
//! wins at the dot: the source is read again and that head is not folded. A
//! local with the name of an import is recorded in
//! [`crate::ast::SourceSpelling::local_heads`]; the type checker refuses it.

use super::local_kinds::{Init, Items};
use super::{P, ParseError, local_inits, paths::without_owner};
use crate::ast::{Literal, MatchArm, Module, Node, Param, Pattern, Span, TypeAnn};
use crate::parser::import_words::Words;
use crate::type_checker::nerve_walk::for_each_child;
use std::collections::BTreeSet;

/// One binding that is in scope.
#[derive(Clone, Copy)]
pub(super) struct Bound<'m> {
    pub(super) name: &'m str,
    /// Where the search for the name in the source starts.
    from: usize,
    pub(super) init: Init<'m>,
    /// The part of the stack that the initialiser sees.
    pub(super) sees: (usize, usize),
}

struct Walk<'m> {
    src: &'m [u8],
    module: &'m Module,
    items: Items<'m>,
    bound: Vec<Bound<'m>>,
    /// Start of the bindings of the current function or closure.
    base: usize,
    /// Offsets of the heads that a local takes from an enum or an invariant.
    values: BTreeSet<usize>,
    /// The rows of `SourceSpelling::local_heads`.
    paths: Vec<(Span, Span, String, bool)>,
}

impl P<'_> {
    /// Read the module again without the folds that a local binding wins, and
    /// record the import folds whose head is a local binding.
    pub(super) fn bind_local_heads(&mut self, module: Module) -> Result<Module, ParseError> {
        let no_enum = self.enum_names.is_empty() && self.enum_scope.is_empty();
        if no_enum && self.invariants.is_empty() && module.spelling.call_qualifiers.is_empty() {
            return Ok(module);
        }
        let (values, paths) = walked(self.b, &module);
        if values.is_empty() {
            return Ok(with_paths(module, paths));
        }
        let mut again = P::new(self.src);
        again.enum_scope = std::mem::take(&mut self.enum_scope);
        again.eval_import_refs = self.eval_import_refs.take().map(|_| Vec::new());
        again.enum_names = std::mem::take(&mut self.enum_names);
        again.local_heads = values;
        *self = again;
        let module = self.parse_module()?;
        let (_, paths) = walked(self.b, &module);
        Ok(with_paths(module, paths))
    }

    /// `=> E.B = value` as the body of an arm, where a local takes the head from
    /// an enum: the store goes to the field. Each other `expr` comes back as it is.
    pub(super) fn local_head_store(&mut self, expr: Node, at: usize) -> Result<Node, ParseError> {
        let stores = self.at(b'=') && !self.starts_with(b"==");
        match expr {
            Node::FieldAccess {
                receiver, field, ..
            } if stores && self.local_heads.contains(&receiver.span().start()) => {
                self.pos += 1;
                self.skip_ws_and_newlines();
                let value = Box::new(self.parse_expr()?);
                Ok(Node::FieldAssign {
                    receiver,
                    field,
                    value,
                    span: Span::new(at, self.pos),
                })
            }
            other => Ok(other),
        }
    }
}

fn with_paths(mut module: Module, paths: Vec<(Span, Span, String, bool)>) -> Module {
    module.spelling.local_heads = paths;
    module
}

#[allow(clippy::type_complexity)]
fn walked(src: &[u8], module: &Module) -> (BTreeSet<usize>, Vec<(Span, Span, String, bool)>) {
    let mut walk = Walk {
        src,
        module,
        items: Items::new(module),
        bound: Vec::new(),
        base: 0,
        values: BTreeSet::new(),
        paths: Vec::new(),
    };
    walk.each(&module.items);
    (walk.values, walk.paths)
}

impl<'m> Walk<'m> {
    fn bind(&mut self, name: &'m str, from: usize, init: Init<'m>) {
        self.bind_part(name, from, init, self.bound.len());
    }

    /// One name of a list whose values see the first `outer` bindings alone.
    fn bind_part(&mut self, name: &'m str, from: usize, init: Init<'m>, outer: usize) {
        #[rustfmt::skip]
        self.bound.push(Bound { name, from, init, sees: (self.base, outer) });
    }

    fn each(&mut self, nodes: &'m [Node]) {
        for node in nodes {
            self.node(node);
        }
    }

    /// `nodes` in a scope of their own.
    fn scope(&mut self, nodes: &'m [Node]) {
        let outer = self.bound.len();
        self.each(nodes);
        self.bound.truncate(outer);
    }

    /// The body of a function, or of a closure with its captures: nothing else of the
    /// function around it is in scope.
    fn frame(&mut self, captures: Vec<Bound<'m>>, params: &'m [Param], body: &'m [Node]) {
        let (base, outer) = (self.base, self.bound.len());
        self.base = outer;
        self.bound.extend(captures);
        for param in params {
            self.bind(&param.name, param.span.start(), Init::Type(&param.ty));
        }
        self.each(body);
        self.bound.truncate(outer);
        self.base = base;
    }

    fn node(&mut self, node: &'m Node) {
        match node {
            Node::Let {
                name,
                ann,
                value,
                span,
                ..
            } => {
                self.node(value);
                let init = ann.as_ref().map_or(Init::Value(value), Init::Type);
                self.bind(name, span.start() + 3, init);
            }
            Node::LetTuple {
                names, value, span, ..
            } => {
                self.node(value);
                let parts: &[Node] = match value.as_ref() {
                    Node::Tuple { elements, .. } => elements,
                    _ => &[],
                };
                let outer = self.bound.len();
                for (at, name) in names.iter().enumerate() {
                    let init = parts.get(at).map_or(Init::Unknown, Init::Value);
                    self.bind_part(name, span.start() + 3, init, outer);
                }
            }
            Node::FnDef(function, _) => self.frame(Vec::new(), &function.params, &function.body),
            Node::Closure(closure, _) => {
                let captures = closure.captures.iter();
                let captures = captures.filter_map(|name| self.find(name)).collect();
                self.frame(captures, &closure.params, &closure.body);
            }
            Node::Block { stmts, .. } => self.scope(stmts),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.scope(body),
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.node(cond);
                self.scope(body);
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond);
                self.scope(then_branch);
                self.scope(else_branch.as_deref().unwrap_or(&[]));
            }
            Node::For {
                var,
                start,
                end,
                body,
                span,
                ..
            } => {
                self.node(start);
                self.node(end);
                let outer = self.bound.len();
                self.bind(var, span.start(), Init::Type(&TypeAnn::ScalarI64));
                self.each(body);
                self.bound.truncate(outer);
            }
            Node::ForEach {
                var,
                collection,
                body,
                span,
            } => {
                self.node(collection);
                let outer = self.bound.len();
                self.bind(var, span.start(), self.element(collection));
                self.each(body);
                self.bound.truncate(outer);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee);
                for arm in arms {
                    self.arm(arm);
                }
            }
            _ => {
                self.head(node);
                for_each_child(node, &mut |child| self.node(child));
            }
        }
    }

    fn arm(&mut self, arm: &'m MatchArm) {
        let outer = self.bound.len();
        self.pattern(&arm.pattern, arm.span.start());
        if let Some(guard) = &arm.guard {
            self.node(guard);
        }
        self.node(&arm.body);
        self.bound.truncate(outer);
    }

    fn pattern(&mut self, pattern: &'m Pattern, from: usize) {
        match pattern {
            Pattern::Ident(name) => self.bind(name, from, Init::Unknown),
            Pattern::Tuple(parts) => parts.iter().for_each(|part| self.pattern(part, from)),
            Pattern::EnumVariant { path, args } => {
                let types = local_inits::payload(&self.module.items, path);
                for (at, part) in args.iter().enumerate() {
                    match (part, types.get(at)) {
                        (Pattern::Ident(name), Some(ty)) => self.bind(name, from, Init::Type(ty)),
                        _ => self.pattern(part, from),
                    }
                }
            }
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, part)| self.pattern(part, from));
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    /// What a loop over `collection` gives its variable.
    fn element(&self, collection: &'m Node) -> Init<'m> {
        local_inits::element(match collection {
            Node::Lit(Literal::Ident(name), span) if self.items.folded(*span).is_none() => {
                self.find(name).map_or(Init::Unknown, |bound| bound.init)
            }
            other => Init::Value(other),
        })
    }

    fn find(&self, name: &str) -> Option<Bound<'m>> {
        let scope = &self.bound[self.base..];
        scope.iter().rev().find(|bound| bound.name == name).copied()
    }

    /// Judge the path `head.member` that `node` was folded from.
    fn head(&mut self, node: &'m Node) {
        let (name, span, args) = match node {
            Node::Lit(Literal::Ident(name), span) => (name, *span, None),
            Node::Call { callee, args, span } => (callee, *span, Some(args.as_slice())),
            Node::Assign { name, value, .. } => (name, self.target(name, value.span_start()), None),
            _ => return,
        };
        if let Some(qualifier) = self.items.folded(span) {
            let head = qualifier.split('.').next().unwrap_or(qualifier);
            if let Some(bound) = self
                .find(head)
                .filter(|_| !self.module.spelling.path_qualifiers.contains(&span))
            {
                // The head of `a.b.f()` is a value, and `b` is the member that it is asked for.
                let (member, args) = match qualifier.split('.').nth(1) {
                    Some(part) => (part, None),
                    None => (name.as_str(), args),
                };
                let takes = self.items.takes(&self.bound, &bound, member, args);
                // `import geo.shapes;` holds `shapes`, not `geo`: a local `geo` with that
                // member is read.
                if takes && qualifier.contains('.') && !Words::of(self.module).holds(head) {
                    self.values.insert(span.start());
                    return;
                }
                self.paths
                    .push((self.place(&bound), span, name.clone(), takes));
            }
            return;
        }
        if self.bound.len() == self.base {
            return;
        }
        let Some(head) = self.dotted_head(span.start()) else {
            return;
        };
        let own = format!("{head}::");
        let (member, args) = if let Some(path) = without_owner(name).strip_prefix(&own) {
            match path.split_once('.') {
                Some((member, _)) => (member, None),
                None => (path, args),
            }
        } else if let Some(predicate) = name.strip_prefix(&format!("{head}_")) {
            (predicate, args)
        } else {
            return;
        };
        if self
            .find(head)
            .is_some_and(|bound| self.items.takes(&self.bound, &bound, member, args))
        {
            self.values.insert(span.start());
        }
    }

    /// The span of the path `name` that a statement stores the value at `value` to.
    fn target(&self, name: &str, value: usize) -> Span {
        let fold = self.items.folded_before(value);
        if let Some(fold) = fold.filter(|fold| self.src[fold.end()..value].trim_ascii() == b"=") {
            return fold;
        }
        let left = self.src[..value].trim_ascii_end();
        let left = left.strip_suffix(b"=").unwrap_or(left).trim_ascii_end();
        let name = without_owner(name); // the fold wrote `E::V` for `E.V`
        let len = name.len() - usize::from(name.contains("::"));
        Span::new(left.len().saturating_sub(len), value)
    }

    /// The word at `at` when a `.` follows it.
    fn dotted_head(&self, at: usize) -> Option<&'m str> {
        let rest = self.src.get(at..)?;
        let len = rest.iter().take_while(|b| word_byte(**b)).count();
        let next = rest[len..].iter().find(|b| !b.is_ascii_whitespace());
        (len > 0 && next == Some(&b'.')).then(|| std::str::from_utf8(&rest[..len]).ok())?
    }

    /// The name of the binding in the source: the first whole word that is no
    /// part of a path, no field name and no head of a payload.
    fn place(&self, bound: &Bound<'_>) -> Span {
        let (src, name) = (self.src, bound.name.as_bytes());
        let ends = |at: usize| src.get(at).is_none_or(|b| !word_byte(*b));
        let names = |at: &usize| {
            let end = at + name.len();
            let next = src[end..].iter().position(|b| !b.is_ascii_whitespace());
            let next = &src[end + next.unwrap_or(0)..];
            src[*at..].starts_with(name)
                && ends(end)
                && at
                    .checked_sub(1)
                    .is_none_or(|b| ends(b) && src[b] != b'.' && !src[..*at].ends_with(b"::"))
                && !next.starts_with(b".")
                && !next.starts_with(b"::")
        };
        let mut at = (bound.from..src.len().saturating_sub(name.len()) + 1).filter(names);
        let first = at.next().unwrap_or(bound.from);
        // `V { name: name }` binds the second word, `let name: T` the first one.
        let start = match bound.init {
            Init::Unknown if self.is_field(first + name.len()) => at.next().unwrap_or(first),
            _ => first,
        };
        Span::new(start, start + name.len())
    }

    fn is_field(&self, end: usize) -> bool {
        let next = self.src[end..].iter().find(|b| !b.is_ascii_whitespace());
        next == Some(&b':')
    }
}

fn word_byte(b: u8) -> bool {
    b == b'_' || b.is_ascii_alphanumeric()
}
