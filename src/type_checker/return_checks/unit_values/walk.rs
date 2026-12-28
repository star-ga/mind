// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One walk with the names in scope: it finds each form with no value where one is needed.

mod calls;
mod closures;
mod loops;
mod names;
mod operands;
mod results;

use std::collections::BTreeSet;

use super::{End, Facts};
use crate::ast::{BinOp, Literal, Node, Param, Span, TypeAnn};
use loops::is_endless;
use names::Local;
use operands::is_written_unit;

/// What a place wants of the form in it.
#[derive(Clone, Copy)]
struct Need<'t> {
    /// It needs a value, and no form around it is judged for it.
    judged: bool,
    /// It is the end of a judged form.
    tail: bool,
    /// It is the end of a function: a form with no value in it is an open way.
    way: bool,
    /// Its written type, when it is known.
    ty: Option<&'t TypeAnn>,
}

const NOTHING: Need = Need {
    judged: false,
    tail: false,
    way: false,
    ty: None,
};
const VALUE: Need = Need {
    judged: true,
    ..NOTHING
};

impl Need<'_> {
    /// The need of the last statement of a list, of a branch, and inside of `( )`.
    fn at_end(self) -> Self {
        Need {
            judged: false,
            tail: self.judged || self.tail,
            ..self
        }
    }
}

pub(super) struct Walk<'a, 'f> {
    facts: &'f Facts<'a>,
    names: Vec<(&'a str, Local<'a>)>,
    /// Where the names of the innermost list begin.
    scope: usize,
    /// The result type of the function or closure around the cursor.
    result: Option<&'a TypeAnn>,
    /// Has a `return` been read in it: with a value, with none, with a value of type unit?
    returns: (bool, bool, bool),
    /// Has the form that was read last a value on one of its ways?
    one_way: bool,
    found: Vec<Span>,
    /// The calls in a place whose written type is unit.
    dropped: BTreeSet<(usize, usize)>,
    /// The statements that end a way of a function and give no value.
    open: Vec<Span>,
}

impl<'a, 'f> Walk<'a, 'f> {
    fn new(facts: &'f Facts<'a>) -> Self {
        Walk {
            facts,
            names: Vec::new(),
            scope: 0,
            result: None,
            returns: (false, false, false),
            one_way: false,
            found: Vec::new(),
            dropped: BTreeSet::new(),
            open: Vec::new(),
        }
    }

    /// The forms with no value where one is needed, in the order of the source.
    pub(super) fn find(facts: &'f Facts<'a>, items: &'a [Node]) -> Vec<Span> {
        let mut walk = Walk::new(facts);
        for item in items {
            walk.visit(item, NOTHING);
        }
        walk.found.sort_unstable_by_key(|s| (s.start(), s.end()));
        walk.found.dedup();
        walk.found
    }

    fn list(&mut self, stmts: &'a [Node], need: Need<'_>, form: Span) -> End {
        let (outer, names) = (self.scope, self.names.len());
        self.scope = names;
        let mut end = End::Unit;
        self.one_way = false;
        for (at, stmt) in stmts.iter().enumerate() {
            let is_value = at + 1 == stmts.len() && !self.facts.ends_in_semicolon(stmt, form);
            let own = self.visit(stmt, if is_value { need } else { NOTHING });
            self.one_way &= is_value;
            if end != End::Never {
                end = if is_value || own == End::Never {
                    own
                } else {
                    End::Unit
                };
            }
        }
        self.names.truncate(names);
        self.scope = outer;
        end
    }

    fn loop_body(&mut self, var: &'a str, body: &'a [Node], node: &Node) -> End {
        self.names.push((var, Local::Other));
        self.list(body, NOTHING, node.span());
        self.names.pop();
        End::Unit
    }

    /// The body of a function or a closure. A `;` after its last expression does not count: the
    /// end of a body is not judged as the end of a block is.
    fn body(&mut self, params: &'a [Param], result: Option<&'a TypeAnn>, stmts: &'a [Node]) -> End {
        let outer = std::mem::replace(&mut self.result, result);
        let names = self.names.len();
        let params = params.iter().map(|p| (&*p.name, Local::Typed(&p.ty)));
        self.names.extend(params);
        // The type of the parts of the end is known.
        let need = Need {
            ty: result,
            way: true,
            ..NOTHING
        };
        let end = self.list(stmts, need, Span::new(0, 0));
        self.names.truncate(names);
        self.result = outer;
        end
    }

    /// Report `node`, whose end is unit, in a place that needs a value. A plain call, `()`, also
    /// in parentheses, and a name with a written type are reported when the type of the place is
    /// written.
    fn report(&mut self, node: &Node, typed: bool) {
        if let Node::Lit(Literal::Ident(name), _) = node {
            if let Some(Local::Form(form)) = self.local(name) {
                self.found.push(form);
                return;
            }
        }
        match node {
            Node::Lit(..) | Node::Call { .. } | Node::MethodCall { .. } | Node::Tuple { .. }
                if !typed => {}
            Node::Paren(..) if !typed && is_written_unit(node) => {}
            _ => self.found.push(node.span()),
        }
    }

    /// Visit `node` and all forms in it, and tell how it ends.
    fn visit(&mut self, node: &'a Node, need: Need<'_>) -> End {
        let end = match node {
            Node::Lit(Literal::Ident(name), _) if self.is_unit(name) => End::Unit,
            Node::Paren(inner, _) => self.visit(inner, need.at_end()),
            Node::Block { stmts, span } | Node::Region { body: stmts, span } => {
                self.list(stmts, need.at_end(), *span)
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                span,
            } => {
                self.visit(cond, VALUE);
                match else_branch {
                    Some(other) => {
                        let then = self.list(then_branch, need.at_end(), *span);
                        let one_way = self.one_way;
                        let end = then.max(self.list(other, need.at_end(), *span));
                        self.one_way |= one_way;
                        end
                    }
                    None => {
                        let way = need.way;
                        self.list(then_branch, Need { way, ..NOTHING }, *span);
                        End::Unit
                    }
                }
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.scrutinee(scrutinee, arms);
                let mut end = End::Never;
                let mut one_way = false;
                for arm in arms {
                    let names = self.names.len();
                    self.bind_pattern(&arm.pattern);
                    if let Some(guard) = &arm.guard {
                        self.visit(guard, VALUE);
                    }
                    end = end.max(self.visit(&arm.body, need.at_end()));
                    one_way |= self.one_way;
                    self.names.truncate(names);
                }
                self.one_way = one_way;
                if arms.is_empty() { End::Value } else { end }
            }
            Node::Return {
                value: Some(value),
                span,
            } if self.is_lifted(*span) => self.visit(value, need),
            Node::Return { value, .. } => {
                match value {
                    Some(value) => {
                        self.returns.0 = true;
                        let need = self.result.map_or(NOTHING, |ann| self.typed(ann));
                        let end = self.visit(value, need);
                        self.returns.2 |= end == End::Unit;
                    }
                    None => self.returns.1 = true,
                }
                End::Never
            }
            Node::Break { .. } | Node::Continue { .. } => End::Never,
            Node::While { cond, body, span } => {
                self.visit(cond, VALUE);
                self.list(body, NOTHING, *span);
                if is_endless(cond, body) {
                    End::Never
                } else {
                    End::Unit
                }
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.visit(start, VALUE);
                self.visit(end, VALUE);
                self.loop_body(var, body, node)
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.visit(collection, VALUE);
                self.loop_body(var, body, node)
            }
            Node::Let {
                name, ann, value, ..
            } => {
                match ann {
                    Some(ann) => {
                        self.visit(value, self.typed(ann));
                        self.names.push((name, Local::Typed(ann)));
                    }
                    None => self.bind(name, value),
                }
                End::Unit
            }
            Node::LetTuple { names, value, .. } => {
                match &**value {
                    Node::Tuple { elements, .. } if elements.len() == names.len() => {
                        for (name, part) in names.iter().zip(elements) {
                            self.bind(name, part);
                        }
                    }
                    value => {
                        self.visit(value, VALUE);
                        self.names
                            .extend(names.iter().map(|n| (&**n, Local::Other)));
                    }
                }
                End::Unit
            }
            Node::Assign { name, value, .. } => {
                let need = match self.local(name) {
                    Some(Local::Typed(ann)) => self.typed(ann),
                    Some(Local::Form(_) | Local::Unit | Local::Assigned) => NOTHING,
                    _ => VALUE,
                };
                let end = self.visit(value, need);
                let at = self.names.iter().rposition(|(n, _)| n == name);
                if let Some(at) = at.filter(|_| end == End::Value) {
                    self.assigned(at);
                }
                End::Unit
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => {
                self.visit(receiver, VALUE);
                let fields = &self.facts.fields;
                let of = self.type_name(receiver);
                let need = match of.and_then(|name| fields.get(&(name, &**field))) {
                    Some(ann) => self.typed(ann),
                    // Which struct is it? One with a unit in this field decides.
                    None => {
                        let mut same = fields.iter().filter(|((_, f), _)| f == field);
                        let unit = same.any(|(_, ann)| !self.facts.has_value(ann));
                        if unit { NOTHING } else { VALUE }
                    }
                };
                self.visit(value, need);
                End::Unit
            }
            // `{ }` is an empty map only where a map can stand.
            Node::MapLit { entries, .. } if entries.is_empty() && is_number(need.ty) => End::Unit,
            Node::Const { ty, value, .. } => {
                self.visit(value, self.typed_or_value(ty.as_ref()));
                End::Value
            }
            Node::FnDef(def, _) => self.function(def),
            Node::Closure(c, span) => self.closure(&c.params, c.ret_type.as_ref(), &c.body, *span),
            Node::Call { args, .. } | Node::MethodCall { args, .. } => {
                if let Node::MethodCall { receiver, .. } = node {
                    self.visit(receiver, VALUE);
                }
                self.note_dropped(node, need);
                self.arguments(node, args, need);
                self.end_of_call(node, need)
            }
            Node::StructLit { name, fields, .. } => {
                for x in fields {
                    let ann = self.facts.fields.get(&(&**name, &*x.name)).copied();
                    let ann = ann.or_else(|| {
                        let variant = self.facts.variant(name)?;
                        let at = variant.field_names.iter().position(|n| *n == x.name)?;
                        variant.payload.get(at)
                    });
                    match ann {
                        Some(ann) => {
                            self.visit(&x.value, self.typed(ann));
                        }
                        None => self.visit_part(&x.value, name, &x.name, false),
                    }
                }
                End::Value
            }
            Node::Tuple { elements, .. } | Node::ArrayLit { elements, .. } => {
                for (at, element) in elements.iter().enumerate() {
                    self.visit(element, self.part(node, need, at));
                }
                match node {
                    Node::Tuple { .. } if elements.is_empty() => End::Unit,
                    _ => End::Value,
                }
            }
            Node::Ref { inner, .. } => {
                self.visit(inner, self.part(node, need, 0));
                End::Value
            }
            Node::Binary {
                op: BinOp::Eq | BinOp::Ne,
                left,
                right,
                ..
            } => self.compare(left, right),
            _ => self.other(node),
        };
        let of_parts = matches!(
            node,
            Node::Paren(..)
                | Node::Block { .. }
                | Node::Region { .. }
                | Node::If { .. }
                | Node::Match { .. }
        );
        if !of_parts {
            self.one_way = end == End::Value;
            let open = need.way && end == End::Unit;
            self.open.extend(open.then(|| node.span()));
        }
        if need.judged && end == End::Unit {
            self.report(node, need.ty.is_some());
        }
        end
    }
}

/// Is `ty` the type of a number or of a truth value?
fn is_number(ty: Option<&TypeAnn>) -> bool {
    ty.is_some_and(|ty| crate::type_checker::scalar_class_of_ann(ty).is_some())
}
