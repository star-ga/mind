// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The walk of `one_tuple`: the type of each node, and the place of each value.

use super::*;
use crate::type_checker::nerve_walk::for_each_child;

impl<'a> Judge<'a> {
    /// The type of `node`, whose value stands where a `want` is expected.
    pub(super) fn visit(&mut self, node: &'a Node, want: Option<&TypeAnn>) -> TypeAnn {
        // Forms that hand the expectation on to their parts.
        match node {
            Node::Paren(inner, _) => return self.visit(inner, want),
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => {
                return self.block(stmts, want);
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.visit(cond, None);
                let Some(other) = else_branch else {
                    self.block(then_branch, None);
                    return unknown();
                };
                let then = self.block(then_branch, want);
                let other = self.block(other, want);
                return if then == unknown() { other } else { then };
            }
            Node::Match {
                scrutinee, arms, ..
            } => return self.arms(scrutinee, arms, want),
            Node::Tuple { elements, .. } => {
                let parts = match want {
                    Some(TypeAnn::Tuple { elements: want }) if want.len() == elements.len() => want,
                    _ => &Vec::new(),
                };
                let ty = TypeAnn::Tuple {
                    elements: self.args(elements, parts),
                };
                if let (Some(want), true) = (want, parts.is_empty()) {
                    self.fit(want, &ty, node.span());
                }
                return ty;
            }
            Node::ArrayLit { elements, .. } => {
                let element = match want {
                    Some(TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. }) => {
                        Some(element.as_ref())
                    }
                    _ => None,
                };
                let types: Vec<TypeAnn> = elements.iter().map(|e| self.visit(e, element)).collect();
                let ty = TypeAnn::Array {
                    element: Box::new(types.into_iter().next().unwrap_or_else(unknown)),
                    length: elements.len() as u32,
                };
                if let (Some(want), None) = (want, element) {
                    self.fit(want, &ty, node.span());
                }
                return ty;
            }
            _ => {}
        }
        let sums = matches!(node, Node::Call { .. });
        let ty = self.shape(node, want.filter(|_| sums));
        let judged = sums && want.is_some_and(|w| matches!(w, TypeAnn::Generic { .. }));
        if let (Some(want), false) = (want, judged) {
            self.fit(want, &ty, node.span());
        }
        ty
    }

    fn shape(&mut self, node: &'a Node, want: Option<&TypeAnn>) -> TypeAnn {
        match node {
            Node::Lit(Literal::Int(_), _) => return TypeAnn::ScalarI64,
            Node::Lit(Literal::Float(_), _) => return TypeAnn::ScalarF64,
            Node::Lit(Literal::Str(_), _) => return TypeAnn::Named("String".to_string()),
            Node::Lit(Literal::Ident(name), _) => {
                return self.bound(name).cloned().unwrap_or_else(unknown);
            }
            Node::Let {
                name, ann, value, ..
            }
            | Node::Const {
                name,
                ty: ann,
                value,
                ..
            } => {
                let ann = ann.as_ref().map(canonical);
                let ty = match &**value {
                    Node::Closure(data, _) => {
                        self.visit(value, None);
                        TypeAnn::FnPtr {
                            params: data.params.iter().map(|p| canonical(&p.ty)).collect(),
                            ret: data.ret_type.as_ref().map(|ty| Box::new(canonical(ty))),
                        }
                    }
                    value => self.visit(value, ann.as_ref()),
                };
                self.bind(name, ann.unwrap_or(ty));
            }
            Node::ExternConst { name, ty, .. } => self.bind(name, canonical(ty)),
            Node::LetTuple { names, value, .. } => {
                let holes = vec![unknown(); names.len()];
                let ty = self.visit(value, None);
                let literal = matches!(&**value, Node::Tuple { .. });
                // The arity rule (E2620) judges a literal.
                if !literal {
                    self.fit(&ty, &TypeAnn::Tuple { elements: holes }, value.span());
                }
                let parts = match ty {
                    TypeAnn::Tuple { elements } => elements,
                    _ => Vec::new(),
                };
                for (i, name) in names.iter().enumerate() {
                    self.bind(name, parts.get(i).cloned().unwrap_or_else(unknown));
                }
            }
            Node::Assign { name, value, .. } => {
                let ty = self.bound(name).cloned();
                self.visit(value, ty.as_ref());
            }
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => {
                let ty = self.at(receiver, index);
                self.visit(value, Some(&ty));
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => {
                let ty = self.field(receiver, field);
                self.visit(value, Some(&ty));
            }
            Node::Return { value, .. } => {
                let ty = self.results.last().cloned();
                if let Some(value) = value {
                    self.visit(value, ty.as_ref());
                }
            }
            Node::FnDef(fd, _) => self.body(&fd.params, fd.ret_type.as_ref(), &fd.body),
            Node::Closure(data, _) => {
                self.body(&data.params, data.ret_type.as_ref(), &data.body);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.plain(start, "the start of the range");
                self.plain(end, "the end of the range");
                self.each(var, TypeAnn::ScalarI64, body);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                let ty = self.element(collection);
                self.each(var, ty, body);
            }
            Node::While { cond, body, .. } => {
                self.visit(cond, None);
                self.block(body, None);
            }
            Node::Binary {
                op: BinOp::Eq | BinOp::Ne,
                left,
                right,
                span,
            } => {
                let (l, r) = (self.visit(left, None), self.visit(right, None));
                let at = self.operator(left, right, *span);
                self.fit(&l, &r, at);
                return TypeAnn::ScalarBool;
            }
            Node::Binary {
                op,
                left,
                right,
                span,
            } => {
                let ty = self.operands(left, right, *span);
                return match op {
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => TypeAnn::ScalarBool,
                    _ => ty,
                };
            }
            Node::Bitwise {
                left, right, span, ..
            } => return self.operands(left, right, *span),
            Node::Neg { operand, span } | Node::BitNot { operand, span } => {
                let ty = self.visit(operand, None);
                if is_one(&ty) {
                    self.no_operand(*span, &ty);
                    return unknown();
                }
                return ty;
            }
            Node::Logical { left, right, .. } => {
                self.visit(left, None);
                self.visit(right, None);
                return TypeAnn::ScalarBool;
            }
            Node::Not { operand, .. } => {
                self.visit(operand, None);
                return TypeAnn::ScalarBool;
            }
            Node::As { expr, ty, .. } => {
                self.visit(expr, None);
                return canonical(ty);
            }
            Node::Call { callee, args, span } => return self.call(callee, args, *span, want),
            Node::MethodCall {
                receiver,
                method,
                args,
                span,
            } => return self.method(receiver, method, args, *span),
            Node::StructLit { name, fields, .. } => {
                let owner = canonical(&TypeAnn::Named(name.clone()));
                for field in fields {
                    let ty = declared_field(self.fields, &owner, &field.name);
                    self.visit(&field.value, ty.as_ref());
                }
                return owner;
            }
            Node::FieldAccess {
                receiver, field, ..
            } => return self.field(receiver, field),
            Node::IndexAccess {
                receiver, index, ..
            } => return self.at(receiver, index),
            Node::Try { inner, .. } => {
                return match self.visit(inner, None) {
                    TypeAnn::Generic { args, .. } if !args.is_empty() => args[0].clone(),
                    _ => unknown(),
                };
            }
            other => {
                let mut children = Vec::new();
                for_each_child(other, &mut |child| children.push(child));
                for child in children {
                    self.visit(child, None);
                }
            }
        }
        unknown()
    }

    fn each(&mut self, var: &str, ty: TypeAnn, body: &'a [Node]) {
        let mark = self.names.len();
        self.bind(var, ty);
        self.block(body, None);
        self.names.truncate(mark);
    }

    fn at(&mut self, receiver: &'a Node, index: &'a Node) -> TypeAnn {
        let ty = self.element(receiver);
        // The key of a map can be a tuple.
        if ty == unknown() {
            self.visit(index, None);
        } else {
            self.plain(index, "the index");
        }
        ty
    }

    fn element(&mut self, receiver: &'a Node) -> TypeAnn {
        match self.visit(receiver, None) {
            TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => *element,
            _ => unknown(),
        }
    }

    fn field(&mut self, receiver: &'a Node, field: &str) -> TypeAnn {
        let ty = self.visit(receiver, None);
        let found = match (&ty, field.parse::<usize>()) {
            (TypeAnn::Tuple { elements }, Ok(at)) => elements.get(at).cloned(),
            _ => declared_field(self.fields, &ty, field),
        };
        found.unwrap_or_else(unknown)
    }
}
