// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The refusals of declarations: constants, `export` of a type, and a method that differs from
//! its trait.

use super::const_runs::prints_again;
use super::{Cx, Literal, Node};
use crate::ast::TypeAnn;
use crate::eval::trait_signatures::{all_ended, may_be_one, one_name};

impl<'m> Cx<'_, 'm> {
    pub(super) fn declarations(&mut self, node: &'m Node) {
        match node {
            Node::Const { name, value, .. }
                if self.names.prints(value) && prints_again(&self.names, self.items, name) =>
            {
                let message = "the value of a `const` is worked out at each use, so a call \
                               that prints would run each time: make this value with `let` \
                               in the function that uses it";
                self.refuse(value.span(), "E2001", message);
            }
            Node::Lit(Literal::Ident(name), span)
                if self.names.extern_consts.contains(name.as_str()) && !self.binds(name) =>
            {
                let message = format!(
                    "`{name}` is an `extern const`, and this compiler gives it no value: \
                     declare `const {name}: .. = ..;`"
                );
                self.refuse(*span, "E2001", message);
            }
            Node::Export {
                names,
                category: Some(category),
                span,
            } => {
                let declares = matches!(category.as_str(), "enum" | "struct");
                if declares && self.src[span.end()..].trim_start().starts_with('{') {
                    let name = names.first().map_or("Name", String::as_str);
                    let message = format!(
                        "`export` does not declare a type: write `pub {category} {name} {{ .. }}`"
                    );
                    self.refuse(*span, "E1105", message);
                }
            }
            Node::ImplBlock {
                trait_name,
                type_name,
                methods,
                ..
            } => self.signatures(trait_name, type_name, methods),
            _ => {}
        }
    }

    /// In the older form of a trait, one without `;`, a method of an `impl` has the parameters and the result of the trait; its first
    /// parameter, the receiver, may have the type of the `impl` in place of the one that the
    /// trait names. One that repeats the trait stays: `q_make(4)` calls such a function. A type
    /// that names `Self`, an alias or a type of another module, or a size that is not written as a
    /// number, is not compared. A trait whose signatures end with `;` is judged by the type check.
    fn signatures(&mut self, trait_name: &str, type_name: &str, methods: &[Node]) {
        let Some(&declared) = self.names.traits.get(trait_name) else {
            return;
        };
        if all_ended(self.src, declared) {
            return;
        }
        let loose = |ty: &TypeAnn| {
            let text = format!("{ty:?}");
            let named = |n: &&str| text.contains(&format!("\"{n}\""));
            // `util::Q` and `util.Q` are types of a module.
            let module = text.contains("::") || text.contains('.');
            let mut names = text.split('"').skip(1).step_by(2);
            let module = module || names.any(|name| self.of_an_import(name));
            module || named(&"Self") || self.names.aliases.iter().any(named) || unread_size(ty)
        };
        let mut differing = Vec::new();
        for method in methods {
            let Node::FnDef(function, span) = method else {
                continue;
            };
            let Some(sig) = declared.iter().find(|s| s.name == function.name) else {
                continue;
            };
            let same = |a: &TypeAnn, b: &TypeAnn| may_be_one(a, b) || loose(a) || loose(b);
            let receiver = |a: &TypeAnn, mut b: &TypeAnn| {
                let open = same(a, b) || self.names.aliases.contains(type_name);
                while let TypeAnn::Ref { target, .. } = b {
                    b = target;
                }
                open || match b {
                    TypeAnn::Named(name) | TypeAnn::Generic { name, .. } => name == type_name,
                    // `ScalarI64` is the type that `i64` writes.
                    other => format!("{other:?}").replace("Scalar", "").to_lowercase() == type_name,
                }
            };
            let mut pairs = sig.params.iter().zip(&function.params).enumerate();
            let params = sig.params.len() == function.params.len()
                && pairs.all(|(at, (a, b))| match at {
                    0 => receiver(&a.ty, &b.ty),
                    _ => same(&a.ty, &b.ty),
                });
            let result = match (&sig.ret_type, &function.ret_type) {
                (Some(a), Some(b)) => same(a, b),
                (Some(a), None) | (None, Some(a)) => {
                    matches!(one_name(a), TypeAnn::Named(name) if name == "unit")
                }
                (None, None) => true,
            };
            if !params || !result {
                differing.push((*span, &function.name));
            }
        }
        for (span, name) in differing {
            let message = format!(
                "`{name}` in `impl {trait_name} for {type_name}` differs from the method of \
                 the trait: write the parameters and the result of `{trait_name}`"
            );
            self.refuse(span, "E2001", message);
        }
    }

    /// Is `name` a type that this file does not declare? It can be an alias in its own file.
    fn of_an_import(&self, name: &str) -> bool {
        let known = ["Map", "Option", "Result", "Set", "String", "Vec"];
        let declares = |item: &Node| match item {
            Node::StructDef { name: own, .. } | Node::EnumDef { name: own, .. } => own == name,
            _ => false,
        };
        name.starts_with(|c: char| c.is_ascii_uppercase())
            && !known.contains(&name)
            && !self.items.iter().any(declares)
    }
}

/// A tensor size that is a name or an expression, or a tensor with no axis, which is its
/// element: the text alone does not say which type it is.
fn unread_size(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::Tensor { dims, .. } | TypeAnn::DiffTensor { dims, .. } => {
            dims.is_empty() || dims.iter().any(|size| size.parse::<i64>().is_err())
        }
        TypeAnn::Slice { element, .. } | TypeAnn::Array { element, .. } => unread_size(element),
        TypeAnn::Ref { target, .. } => unread_size(target),
        TypeAnn::Generic { args, .. } => args.iter().any(unread_size),
        TypeAnn::Tuple { elements } => elements.iter().any(unread_size),
        _ => false,
    }
}
