// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that the pass writes for `==` and `!=` by parts (see [`super::parts`]).

use std::collections::BTreeMap;

use super::children_mut;
use super::parts::Shape;
use crate::ast::{BinOp, Literal, Node, TypeAnn};

impl Shape {
    /// The type as a program declares it.
    fn ty(&self) -> TypeAnn {
        let generic = |name: &str, args| TypeAnn::Generic {
            name: name.to_string(),
            args,
        };
        match self {
            Shape::Number("i32") => TypeAnn::ScalarI32,
            Shape::Number("i64") => TypeAnn::ScalarI64,
            Shape::Number("u32") => TypeAnn::ScalarU32,
            Shape::Number("bool") => TypeAnn::ScalarBool,
            Shape::Number(name) => TypeAnn::Named((*name).to_string()),
            Shape::Str => TypeAnn::Named("String".to_string()),
            Shape::Enum(name) => TypeAnn::Named(name.clone()),
            Shape::Tuple(parts) => TypeAnn::Tuple {
                elements: parts.iter().map(Shape::ty).collect(),
            },
            Shape::Option(part) => generic("Option", vec![part.ty()]),
            Shape::Result(ok, err) => generic("Result", vec![ok.ty(), err.ty()]),
        }
    }
}

/// The functions that compare by parts, one for each type, in the order of their first use.
pub(super) struct Helpers {
    /// Between the name and the number: the module, since a project links its modules.
    module: String,
    numbers: BTreeMap<Shape, usize>,
    /// The type of the parameters of each function, by its number.
    types: Vec<TypeAnn>,
    text: String,
}

/// The name of a function in [`Helpers::text`]. No program writes the name that replaces it.
const WRITTEN: &str = "eq_parts_";

impl Helpers {
    pub(super) fn new() -> Self {
        #[cfg(feature = "cross-module-imports")]
        let path = crate::qualified_enums::current_module_path().unwrap_or_default();
        #[cfg(not(feature = "cross-module-imports"))]
        let path = String::new();
        Helpers {
            // A file name may have a hyphen, which no symbol of MLIR has.
            module: path.replace('.', "$").replace('-', "$$"),
            numbers: BTreeMap::new(),
            types: Vec::new(),
            text: String::new(),
        }
    }

    fn name(&self, number: usize) -> String {
        format!("eq_parts${}${number}", self.module)
    }

    /// Replace the equality `node` by a call that compares two values of `shape` by parts, or two
    /// strings.
    pub(super) fn replace(&mut self, node: &mut Node, shape: Option<Shape>) {
        let old = std::mem::replace(node, Node::Lit(Literal::Int(0), node.span()));
        let Node::Binary {
            op,
            left,
            right,
            span,
        } = old
        else {
            unreachable!("target ordinal did not name an equality node")
        };
        let callee = match &shape {
            Some(shape) => {
                let number = self.number(shape);
                self.name(number)
            }
            None => "__mind_string_eq".to_string(),
        };
        let equal = Node::Call {
            callee,
            args: vec![*left, *right],
            span,
        };
        *node = if op == BinOp::Eq && shape.is_none() {
            equal
        } else {
            Node::Binary {
                op: BinOp::Eq,
                left: Box::new(equal),
                right: Box::new(Node::Lit(Literal::Int((op == BinOp::Eq).into()), span)),
                span,
            }
        };
    }

    fn number(&mut self, shape: &Shape) -> usize {
        if let Some(number) = self.numbers.get(shape) {
            return *number;
        }
        let body = match shape {
            // One statement for each part: the parser has a limit for the depth, and none for the
            // number of statements.
            Shape::Tuple(parts) => {
                let mut tests = String::new();
                for (at, part) in parts.iter().enumerate() {
                    let test = self.test(part, &format!("l.{at}"), &format!("r.{at}"), "!=");
                    tests.push_str(&format!("if {test} {{ return 0; }} "));
                }
                format!("{tests}return 1;")
            }
            Shape::Option(part) => {
                let test = self.test(part, "x", "y", "==");
                format!(
                    "return match l {{ Option::Some(x) => match r {{ Option::Some(y) => \
                     if {test} {{ 1 }} else {{ 0 }}, Option::None => 0, }}, \
                     Option::None => match r {{ Option::Some(_) => 0, Option::None => 1, }}, }};"
                )
            }
            Shape::Result(ok, err) => {
                let ok = self.test(ok, "x", "y", "==");
                let err = self.test(err, "x", "y", "==");
                format!(
                    "return match l {{ Result::Ok(x) => match r {{ Result::Ok(y) => \
                     if {ok} {{ 1 }} else {{ 0 }}, Result::Err(_) => 0, }}, \
                     Result::Err(x) => match r {{ Result::Ok(_) => 0, Result::Err(y) => \
                     if {err} {{ 1 }} else {{ 0 }}, }}, }};"
                )
            }
            Shape::Number(_) | Shape::Str | Shape::Enum(_) => {
                unreachable!("a value without parts has its own comparison")
            }
        };
        let number = self.types.len();
        self.types.push(shape.ty());
        self.numbers.insert(shape.clone(), number);
        self.text.push_str(&format!(
            "fn {WRITTEN}{number}(l: i64, r: i64) -> i64 {{ {body} }}\n"
        ));
        number
    }

    /// The condition that two parts of `shape` are equal (`symbol` is `==`) or not (`!=`).
    fn test(&mut self, shape: &Shape, left: &str, right: &str, symbol: &str) -> String {
        match shape {
            Shape::Number(_) | Shape::Enum(_) => format!("{left} {symbol} {right}"),
            Shape::Str => format!("__mind_string_eq({left}, {right}) {symbol} 1"),
            _ => {
                let number = self.number(shape);
                format!("{WRITTEN}{number}({left}, {right}) {symbol} 1")
            }
        }
    }

    /// The written functions as items of the module, whose last span ends at `end`. Theirs begin
    /// behind it: later passes key facts by span.
    pub(super) fn items(self, end: usize) -> Vec<Node> {
        if self.types.is_empty() {
            return Vec::new();
        }
        let text = format!("{}{}", " ".repeat(end + 1), self.text);
        let mut items = crate::parser::parse(&text)
            .expect("the comparison by parts that the compiler writes")
            .items;
        for (number, (item, ty)) in items.iter_mut().zip(&self.types).enumerate() {
            if let Node::FnDef(fd, _) = item {
                fd.name = self.name(number);
                for param in &mut fd.params {
                    param.ty = ty.clone();
                }
            }
            let mut pending = children_mut(item);
            while let Some(node) = pending.pop() {
                if let Node::Call { callee, .. } = node {
                    if let Some(number) = callee.strip_prefix(WRITTEN) {
                        *callee = format!("eq_parts${}${number}", self.module);
                    }
                }
                pending.extend(children_mut(node));
            }
        }
        items
    }
}
