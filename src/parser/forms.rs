// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which forms a parsed module has.
//!
//! A pass behind the parse, and some checks of the types, look for one form: a `match`, a name
//! that can mean a variant, a `const` inside a function. Most files have few of them, and each
//! pass walked each of them. One walk notes the forms here, and a pass whose form is absent does
//! not run: it would change nothing and refuse nothing.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use super::unit_variants::{self, names_a_built_in_type};
use super::{Code, P, operator_mix};
use crate::ast::{Attribute, Literal, Module, Node};
use crate::diagnostics::{Diagnostic, Span as DiagnosticSpan};
use crate::type_checker::nerve_walk::for_each_child;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Forms {
    /// A function, or a method of an `impl`.
    pub(crate) functions: bool,
    /// A `let` of the file or of a `module` block.
    pub(crate) file_lets: bool,
    /// A struct, an enum or another name of a type.
    pub(crate) types: bool,
    /// A name that is no `let` of the file: a function, a type, a constant, a trait, an import.
    pub(crate) declares: bool,
    /// A struct or an enum with the name of a built-in type.
    pub(crate) built_in_types: bool,
    /// A name that can mean a variant of an enum, also of a built-in one.
    pub(crate) variants: bool,
    pub(crate) enums: bool,
    pub(crate) matches: bool,
    pub(crate) closures: bool,
    pub(crate) ifs: bool,
    /// A `const` or a `type` that is not one of the file, or a function inside a function.
    pub(crate) own_names: bool,
    /// A node that the pass about lost values judges, or that holds a list of statements.
    pub(crate) judged: bool,
    pub(crate) floats: bool,
    pub(crate) gradients: bool,
    pub(crate) attributes: bool,
    /// A `print` with more than one argument.
    pub(crate) prints: bool,
}

/// Can `name`, as it is written, mean a variant of `Option` or `Result`? Every enum of the file
/// and every other name of a type sets `variants` itself.
fn can_be_variant(name: &str) -> bool {
    match name.as_bytes() {
        b"None" | b"Some" | b"Ok" | b"Err" => true,
        letters => letters.iter().any(|b| matches!(b, b'.' | b':')),
    }
}

impl Forms {
    pub(crate) fn of(module: &Module) -> Self {
        let mut forms = Forms::default();
        forms.items(&module.items);
        forms
    }

    /// The items of the file, and those of a `module` block.
    fn items(&mut self, items: &[Node]) {
        for item in items {
            match item {
                Node::Block { stmts, .. } => {
                    self.judged = true;
                    self.items(stmts);
                }
                Node::ImplBlock { methods, .. } => {
                    self.judged = true;
                    self.items(methods);
                }
                Node::Let { value, .. } => {
                    self.file_lets = true;
                    self.node(value);
                }
                // `let P { x } = p;` is a match until its pass writes `let x`.
                Node::Match { .. } => {
                    self.file_lets = true;
                    self.node(item);
                }
                Node::Const { value, attrs, .. } => {
                    (self.declares, self.judged) = (true, true);
                    self.attributes |= !attrs.is_empty();
                    self.node(value);
                }
                Node::FnDef(function, _) => {
                    self.function(&function.attrs);
                    function.body.iter().for_each(|n| self.node(n));
                }
                Node::TypeAlias { .. } => {
                    let own_names = self.own_names;
                    self.node(item);
                    self.own_names = own_names;
                }
                _ => self.node(item),
            }
        }
    }

    fn function(&mut self, attrs: &[Attribute]) {
        (self.functions, self.declares, self.judged) = (true, true, true);
        self.attributes |= !attrs.is_empty();
    }

    /// `node`, which is no item of the file, or an item of another kind, and each node below it.
    fn node(&mut self, node: &Node) {
        match node {
            Node::Lit(Literal::Ident(name), _) => self.variants |= can_be_variant(name),
            Node::Lit(Literal::Float(_), _) => (self.floats, self.judged) = (true, true),
            Node::Call { callee, .. } => self.variants |= can_be_variant(callee),
            Node::StructLit { name, .. } => self.variants |= can_be_variant(name),
            Node::MethodCall { receiver, .. } | Node::FieldAccess { receiver, .. } => {
                self.variants |= matches!(&**receiver, Node::Lit(Literal::Ident(owner), _)
                    if matches!(owner.as_str(), "Option" | "Result"));
            }
            Node::Match { .. } => {
                (self.matches, self.variants, self.judged) = (true, true, true);
            }
            Node::If { .. } => (self.ifs, self.judged) = (true, true),
            Node::Print { args, .. } => self.prints |= args.len() > 1,
            Node::FnDef(function, _) => {
                self.own_names = true;
                self.function(&function.attrs);
            }
            Node::Const { attrs, .. } => {
                (self.own_names, self.declares, self.judged) = (true, true, true);
                self.attributes |= !attrs.is_empty();
            }
            Node::StructDef { name, attrs, .. } => {
                (self.types, self.declares) = (true, true);
                self.built_in_types |= names_a_built_in_type(name);
                self.attributes |= !attrs.is_empty();
            }
            Node::EnumDef { name, attrs, .. } => {
                (self.types, self.enums, self.variants) = (true, true, true);
                self.declares = true;
                self.built_in_types |= names_a_built_in_type(name);
                self.attributes |= !attrs.is_empty();
            }
            Node::TypeAlias { attrs, .. } => {
                self.own_names = true;
                (self.types, self.declares, self.variants) = (true, true, true);
                self.attributes |= !attrs.is_empty();
            }
            Node::For { attrs, .. } => {
                self.judged = true;
                self.attributes |= !attrs.is_empty();
            }
            Node::ExternConst { attrs, .. } => {
                (self.declares, self.judged) = (true, true);
                self.attributes |= !attrs.is_empty();
            }
            Node::Import { .. } | Node::ExternBlock { .. } | Node::TraitDef { .. } => {
                self.declares = true;
            }
            Node::CallGrad { .. } => self.gradients = true,
            Node::Closure(..) => (self.closures, self.judged) = (true, true),
            Node::ImplBlock { .. }
            | Node::Export { .. }
            | Node::Block { .. }
            | Node::ForEach { .. }
            | Node::IndexAssign { .. }
            | Node::FieldAssign { .. }
            | Node::Neg { .. }
            | Node::As { .. }
            | Node::Try { .. } => self.judged = true,
            #[cfg(feature = "std-surface")]
            Node::While { .. } | Node::Region { .. } => self.judged = true,
            _ => {}
        }
        for_each_child(node, &mut |child| self.node(child));
    }
}

/// The module and the forms that it has.
pub(crate) fn parse_with_forms(
    input: &str,
    file: Option<&str>,
) -> Result<(Module, Forms), Vec<Diagnostic>> {
    let code = Code::new(input);
    let src: &str = &code.text;
    let mut p = P::new(src);
    match p.parse_code(&code) {
        // Single expansion chokepoint (pretty-diagnostic adapter). Every
        // module-CONSUMING front-end that takes `PrettyDiagnostic`s — the build
        // pipeline, `run_eval_once`, the REPL, and the project single-module
        // load path — parses here. Shares the SAME `expand_bimap`
        // implementation as the raw-error adapter `parse`; `parse_with_trivia`
        // opts OUT (fmt/doc/lint). The E2017-E2020 bijectivity diagnostics carry
        // their real E-code + span here (the raw adapter folds the code into the
        // message string, `ParseError` having no code field).
        Ok(_) if operator_mix::MIXED_IS_REFUSED && !p.mixed.is_empty() => {
            Err(operator_mix::refusals(&p.mixed, src, file))
        }
        Ok(mut m) => {
            let (forms, diags) = unit_variants::desugar_by(Forms::of, &mut m, &p, src, file);
            if diags.is_empty() {
                Ok((m, forms))
            } else {
                Err(diags)
            }
        }
        Err(e) => {
            let code = e.cause_code.unwrap_or("E1001");
            let diag = Diagnostic {
                phase: "parse",
                code,
                severity: crate::diagnostics::Severity::Error,
                message: e.message,
                span: Some(DiagnosticSpan::from_offsets(
                    src,
                    e.offset,
                    e.offset + 1,
                    file,
                )),
                notes: Vec::new(),
                help: None,
            };
            Err(vec![diag])
        }
    }
}

#[cfg(test)]
mod tests;
