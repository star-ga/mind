// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `let P { y, x } = p;`: a struct pattern that takes each value.
//!
//! The parser keeps the statement as a `match` of one arm whose source starts with `let`, so
//! the formatter prints it as it is written. Here it is written as the code that it stands for,
//! and `p` is evaluated one time:
//!
//! * the value is bound once;
//! * a `match` on it with the pattern, its names replaced by `_`, gives the refusals of a
//!   pattern of a `match` (no struct, another struct, an unknown field, a field two times);
//! * each name is a `let` that reads the field of the struct.
//
// Rust today; the MIND replacement is the pattern pass of the self-hosted front end.

use super::{Enums, Refusal};
use crate::ast::{Literal, MatchArm, Node, Pattern, Span, TypeAnn};
use crate::eval::closures::node_children_mut;
use crate::parser::{P, ParseError};

/// The name of the matched value starts with it.
const HIDDEN: &str = "__mind_record_";

/// Is the type of the `let` of this name the word of a struct pattern?
pub(crate) fn is_of_a_pattern(name: &str) -> bool {
    name.starts_with(HIDDEN)
}

impl P<'_> {
    /// Is a name with a `{` behind it at the cursor?
    pub(in crate::parser) fn at_record_pattern(&self) -> bool {
        let rest = self.b.get(self.pos..).unwrap_or_default();
        let part = |c: &u8| P::is_ident_cont(*c) || matches!(c, b'.' | b':');
        let length = rest.iter().position(|c| !part(c)).unwrap_or(rest.len());
        rest.first().is_some_and(|c| P::is_ident_start(*c))
            && !rest[..length].ends_with(b":")
            && rest[length..].trim_ascii_start().starts_with(b"{")
    }

    /// The rest of `let P { .. } = value`, with the cursor on `P` and the `let` at `start`.
    pub(in crate::parser) fn parse_record_let(&mut self, start: usize) -> Result<Node, ParseError> {
        let pattern = self.parse_pattern()?;
        self.skip_ws_and_newlines();
        self.expect(b'=')?;
        self.skip_ws_and_newlines();
        let value = self.parse_expr()?;
        let span = Span::new(start, self.pos);
        let body = Node::Lit(Literal::Int(0), Span::new(start, start + 3));
        Ok(Node::Match {
            scrutinee: Box::new(value),
            arms: vec![MatchArm {
                pattern,
                guard: None,
                body,
                span,
            }],
            span,
        })
    }
}

/// Write each `let` of a struct pattern as the code that it stands for.
pub(super) fn expand(
    items: &mut Vec<Node>,
    enums: &Enums<'_, '_>,
    src: &str,
    out: &mut Vec<Refusal>,
) {
    let mut pass = Pass { enums, src, out };
    pass.list(items);
}

struct Pass<'e, 'p, 'a> {
    enums: &'e Enums<'p, 'a>,
    src: &'e str,
    out: &'e mut Vec<Refusal>,
}

/// The spans of the written nodes: each has its own, inside the text in front of the value, for
/// the type of a node is found again by its span.
struct Spans {
    start: usize,
    end: usize,
    used: usize,
}

impl Spans {
    fn next(&mut self) -> Span {
        let length = (self.end - self.start).max(1);
        loop {
            let (row, back) = (self.used / length, self.used % length);
            self.used += 1;
            if self.start + row >= self.end {
                return Span::new(self.start, self.end);
            }
            if self.end - back > self.start + row {
                return Span::new(self.start + row, self.end - back);
            }
        }
    }

    fn name(&mut self, name: &str) -> Node {
        Node::Lit(Literal::Ident(name.to_string()), self.next())
    }

    fn bind(&mut self, name: &str, mutable: bool, ann: Option<TypeAnn>, value: Node) -> Node {
        Node::Let {
            name: name.to_string(),
            mutable,
            ann,
            value: Box::new(value),
            span: self.next(),
        }
    }
}

/// A name of a pattern and the fields that lead to its value.
type Names = Vec<(String, Vec<String>)>;

impl Pass<'_, '_, '_> {
    fn list(&mut self, statements: &mut Vec<Node>) {
        let mut at = 0;
        while at < statements.len() {
            self.node(&mut statements[at]);
            if !self.is_record_let(&statements[at]) {
                at += 1;
                continue;
            }
            let written = self.write(statements.remove(at));
            let count = written.len();
            statements.splice(at..at, written);
            at += count;
        }
    }

    fn is_record_let(&self, node: &Node) -> bool {
        matches!(node, Node::Match { span, arms, .. }
            if arms.len() == 1 && self.src[span.start()..].starts_with("let"))
    }

    fn node(&mut self, node: &mut Node) {
        match node {
            Node::FnDef(function, _) => self.list(&mut function.body),
            Node::Closure(closure, _) => self.list(&mut closure.body),
            Node::ImplBlock { methods, .. } => methods.iter_mut().for_each(|m| self.node(m)),
            Node::Block { stmts, .. } => self.list(stmts),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond);
                self.list(then_branch);
                if let Some(else_branch) = else_branch {
                    self.list(else_branch);
                }
            }
            Node::For {
                start, end, body, ..
            } => {
                self.node(start);
                self.node(end);
                self.list(body);
            }
            Node::ForEach {
                collection, body, ..
            } => {
                self.node(collection);
                self.list(body);
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.node(cond);
                self.list(body);
            }
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.list(body),
            _ => node_children_mut(node)
                .into_iter()
                .for_each(|n| self.node(n)),
        }
    }

    /// The statements that the `match` `marker` stands for.
    fn write(&mut self, marker: Node) -> Vec<Node> {
        let Node::Match {
            scrutinee,
            mut arms,
            span,
        } = marker
        else {
            return vec![marker];
        };
        let Some(mut arm) = arms.pop() else {
            return Vec::new();
        };
        let mutable = self.src[span.start() + 3..]
            .trim_start()
            .starts_with("mut ");
        let mut spans = Spans {
            start: span.start(),
            end: scrutinee.span().start().max(span.start() + 1),
            used: 0,
        };
        let mut names = Names::new();
        let record = match &mut arm.pattern {
            Pattern::EnumStruct { path, fields }
                if !path.contains("::") && !self.enums.is_variant(path) =>
            {
                if let Err(message) = self.take(fields, &mut Vec::new(), &mut names) {
                    self.out.push((span, "E2001", message));
                }
                path.clone()
            }
            _ => {
                let message = "a pattern of `let` names a struct, `let P { x, y } = p;`; take \
                               the values of a variant in a `match`";
                self.out.push((span, "E2001", message.to_string()));
                return Vec::new();
            }
        };
        let whole = format!("{HIDDEN}{}", span.start());
        let typed = format!("{whole}_typed");
        let mut written = vec![spans.bind(&whole, false, None, *scrutinee)];
        arm.body = Node::Lit(Literal::Int(0), spans.next());
        written.push(Node::Match {
            scrutinee: Box::new(spans.name(&whole)),
            arms: vec![arm],
            span,
        });
        let value = spans.name(&whole);
        written.push(spans.bind(&typed, false, Some(TypeAnn::Named(record)), value));
        for (name, way) in names {
            let mut value = spans.name(&typed);
            for field in way {
                value = Node::FieldAccess {
                    receiver: Box::new(value),
                    field,
                    span: spans.next(),
                };
            }
            written.push(spans.bind(&name, mutable, None, value));
        }
        written
    }

    /// Move the names of `fields` into `names`, each with its way, and leave `_` in their places.
    fn take(
        &self,
        fields: &mut [(String, Pattern)],
        way: &mut Vec<String>,
        names: &mut Names,
    ) -> Result<(), String> {
        for (field, part) in fields {
            way.push(field.clone());
            match part {
                Pattern::Wildcard => {}
                Pattern::Ident(name) if !self.enums.is_variant(name) => {
                    if names.iter().any(|(known, _)| known == name) {
                        return Err(format!(
                            "the pattern of this `let` binds `{name}` two times"
                        ));
                    }
                    names.push((std::mem::take(name), way.clone()));
                    *part = Pattern::Wildcard;
                }
                Pattern::EnumStruct { path, fields }
                    if !path.contains("::") && !self.enums.is_variant(path) =>
                {
                    self.take(fields, way, names)?;
                }
                _ => {
                    return Err(format!(
                        "a pattern of `let` takes each value: the field `{field}` takes a new \
                         name, `_` or the pattern of its struct; test a value in an `if`"
                    ));
                }
            }
            way.pop();
        }
        Ok(())
    }
}
