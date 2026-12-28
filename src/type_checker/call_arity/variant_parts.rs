// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A variant takes exactly the parts that its enum declares: E2007 for a constructor call with
//! another number of arguments, E2001 for a `match` pattern that names another number of parts.
//!
//! A missing part has no value, and a part too many is lost. A name that gives no known variant,
//! or that is refused as ambiguous, has no say here, and a variant with field names has no `( )`
//! list. A pattern that names no part (`E::B`, `E::B()`) reads none. The path of a variant with
//! parts is no value: `return E::B;` gave a variant whose parts nobody wrote.

use std::cell::OnceCell;
use std::collections::BTreeMap;

use crate::ast::{EnumVariant, Literal, MatchArm, Module, Node, Pattern, Span, TypeAnn};
use crate::diagnostics::judged;
use crate::eval::callees::Callees;
use crate::eval::sum_methods::{Family, prelude_variant};
use crate::eval::type_aliases::LocalTypeAliases;
use crate::type_checker::resolve::{BARE_BUILTINS, bare_variants};
use crate::type_checker::{TYPE_ERR_CODE, nerve_walk};

const PARTS_CODE: &str = "E2007";

/// The place, the message and the code of a refusal.
pub(super) type Refusal = (Span, String, &'static str);

pub(super) struct Variants<'a> {
    module: &'a Module,
    src: &'a str,
    /// The source with blank comments, made at the first pattern that is refused.
    code: OnceCell<String>,
    aliases: &'a LocalTypeAliases,
    callees: &'a Callees,
    /// The enums of the module, and its structs with no variant: a local name wins.
    own: BTreeMap<&'a str, &'a [EnumVariant]>,
    /// The numbers of parts of the variants that a bare name can give.
    bare: BTreeMap<String, Vec<usize>>,
    #[cfg(feature = "cross-module-imports")]
    imports: Vec<String>,
    pub(super) found: Vec<Refusal>,
}

impl<'a> Variants<'a> {
    pub(super) fn of(
        module: &'a Module,
        src: &'a str,
        aliases: &'a LocalTypeAliases,
        callees: &'a Callees,
    ) -> Self {
        let mut own: BTreeMap<&str, &[EnumVariant]> = BTreeMap::new();
        let mut pending: Vec<&Node> = module.items.iter().collect();
        while let Some(item) = pending.pop() {
            match item {
                Node::EnumDef { name, variants, .. } => {
                    own.insert(name, variants);
                }
                Node::StructDef { name, .. } => {
                    own.insert(name, &[]);
                }
                Node::Block { stmts, .. } => pending.extend(stmts),
                _ => {}
            }
        }
        #[cfg(feature = "cross-module-imports")]
        let imports = crate::qualified_enums::module_imports(module);
        let mut bare: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for variant in own.values().flat_map(|variants| variants.iter()) {
            let known = bare.entry(variant.name.clone()).or_default();
            known.extend(declared(variant));
        }
        #[cfg(feature = "cross-module-imports")]
        for (name, parts) in
            crate::ir::with_global_enums(|g| g.qualified.bare_payload_parts(&imports))
        {
            bare.entry(name).or_default().push(parts);
        }
        for name in ["Some", "None", "Ok", "Err"] {
            let known = bare.entry(name.to_string()).or_default();
            known.extend(predeclared(name));
        }
        Self {
            module,
            src,
            code: OnceCell::new(),
            aliases,
            callees,
            own,
            bare,
            #[cfg(feature = "cross-module-imports")]
            imports,
            found: Vec::new(),
        }
    }

    pub(super) fn visit(&mut self, node: &Node) {
        match node {
            Node::Call { callee, args, span } => self.call(callee, args.len(), *span),
            Node::Lit(Literal::Ident(path), span) => self.value(path, *span),
            Node::Match { arms, .. } => {
                for arm in arms {
                    self.pattern(&arm.pattern, arm);
                }
            }
            _ => {}
        }
    }

    fn call(&mut self, callee: &str, got: usize, span: Span) {
        let Some(parts) = self.misfit(callee, got) else {
            return;
        };
        let other = match callee.split_once("::") {
            None => self.is_other_callee(callee, span),
            // `f.C()` is a method of the value `f`, also beside an enum of that name.
            Some((head, _)) => {
                let written = self.src.get(span.start()..).unwrap_or("");
                let rest = written.strip_prefix(head).unwrap_or("");
                rest.trim_start().starts_with('.') && self.is_value(head)
            }
        };
        if other || bare_variants::ambiguous_call(callee) {
            return;
        }
        let name = shown(callee);
        let message = format!("variant `{name}` expects {parts} argument(s); got {got}");
        self.found.push((span, message, PARTS_CODE));
    }

    /// The path of a variant that stands alone as a value.
    fn value(&mut self, path: &str, span: Span) {
        let Some(parts) = self.misfit(path, 0) else {
            return;
        };
        if !path.contains("::") && (self.is_other_callee(path, span) || self.is_bound(path)) {
            return;
        }
        let name = shown(path);
        let values: Vec<String> = (1..=parts).map(|at| format!("v{at}")).collect();
        let message = format!(
            "variant `{name}` has {parts} part(s), and this value gives none; write `{name}({})`",
            values.join(", ")
        );
        let (message, code) = judged(self.reads_missing_part(path), message, PARTS_CODE);
        self.found.push((span, message, code));
    }

    /// Does the file read a part of the variant `path` that no line of it gives? A value without
    /// its parts that a pattern reads by the variant alone is right.
    fn reads_missing_part(&self, path: &str) -> bool {
        let last = |path: &str| path.rsplit(['.', ':']).next().map(str::to_string);
        let of = last(path);
        let gives = |node: &Node| matches!(node, Node::Call { callee, .. } if last(callee) == of);
        let reads = |node: &Node| match node {
            Node::Match { arms, .. } => arms.iter().any(|arm| match &arm.pattern {
                Pattern::EnumVariant { path, args } if last(path) == of => args.iter().any(|arg| {
                    let Pattern::Ident(name) = arg else {
                        return false;
                    };
                    let own =
                        |node: &Node| matches!(node, Node::Lit(Literal::Ident(n), _) if n == name);
                    arm.guard
                        .iter()
                        .chain([&arm.body])
                        .any(|code| nerve_walk::any(code, &own))
                }),
                _ => false,
            }),
            _ => false,
        };
        let items = &self.module.items;
        let predeclared = matches!(path, "Some" | "Ok" | "Err");
        predeclared
            || items.iter().any(|item| nerve_walk::any(item, &reads))
                && !items.iter().any(|item| nerve_walk::any(item, &gives))
    }

    /// Does the bare name `callee` mean a function, a builtin or a value of the file?
    fn is_other_callee(&self, callee: &str, span: Span) -> bool {
        self.callees.arity(callee, span).is_some()
            || BARE_BUILTINS.binary_search(&callee).is_ok()
            || crate::intrinsics::std_surface_intrinsic_arity(callee).is_some()
            || self.is_value(callee)
    }

    /// Does the file bind `name`, or declare an extern function of that name?
    fn is_value(&self, name: &str) -> bool {
        let named = |node: &Node| match node {
            Node::Let { name: bound, .. } => bound == name,
            Node::FnDef(fd, _) => fd.params.iter().any(|param| param.name == name),
            Node::Closure(data, _) => data.params.iter().any(|param| param.name == name),
            Node::ExternBlock { fns, .. } => fns.iter().any(|function| function.name == name),
            _ => false,
        };
        let mut items = self.module.items.iter();
        items.any(|item| nerve_walk::any(item, &named))
    }

    /// Is the bare name `name` a constant of the program (`shades .Dark` is the one of the module
    /// `shades`), or one that a loop, a pattern or a `let` of a tuple binds?
    fn is_bound(&self, name: &str) -> bool {
        fn in_pattern(pattern: &Pattern, name: &str) -> bool {
            match pattern {
                Pattern::Ident(bound) => bound == name,
                Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                    parts.iter().any(|part| in_pattern(part, name))
                }
                Pattern::EnumStruct { fields, .. } => {
                    fields.iter().any(|(_, part)| in_pattern(part, name))
                }
                Pattern::Literal(_) | Pattern::Wildcard => false,
            }
        }
        let binds = |node: &Node| match node {
            Node::Const { name: bound, .. }
            | Node::For { var: bound, .. }
            | Node::ForEach { var: bound, .. } => bound == name,
            Node::LetTuple { names, .. } => names.iter().any(|bound| bound == name),
            Node::Match { arms, .. } => arms.iter().any(|arm| in_pattern(&arm.pattern, name)),
            _ => false,
        };
        let mut items = self.module.items.iter();
        items.any(|item| nerve_walk::any(item, &binds))
            || crate::ir::project_consts::project_const_value(name).is_some()
    }

    fn pattern(&mut self, pattern: &Pattern, arm: &MatchArm) {
        match pattern {
            Pattern::EnumVariant { path, args } => {
                if !args.is_empty() && bare_variants::pattern_problem(path, false).is_none() {
                    if let Some(parts) = self.misfit(path, args.len()) {
                        let message = format!(
                            "pattern `{}` does not fit: the variant has {parts} part(s), the pattern \
                         names {}",
                            shown(path),
                            args.len()
                        );
                        let span = self.place(pattern, arm);
                        self.found.push((span, message, TYPE_ERR_CODE));
                    }
                }
                for arg in args {
                    self.pattern(arg, arm);
                }
            }
            Pattern::Tuple(items) => {
                for item in items {
                    self.pattern(item, arm);
                }
            }
            Pattern::EnumStruct { fields, .. } => {
                for (_, field) in fields {
                    self.pattern(field, arm);
                }
            }
            Pattern::Ident(_) | Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    /// The declared number of parts, when no variant that `path` can name has `got` of them.
    fn misfit(&self, path: &str, got: usize) -> Option<usize> {
        let known = self.parts(path);
        let first = known.first().copied()?;
        (!known.contains(&got)).then_some(first)
    }

    /// The numbers of parts of the variants that `path` can name: a bare name can have several.
    fn parts(&self, path: &str) -> Vec<usize> {
        let Some((head, variant)) = path.rsplit_once("::") else {
            return self.bare.get(path).cloned().unwrap_or_default();
        };
        let target = self.aliases.resolve(&TypeAnn::Named(head.to_string()));
        let head = match &target {
            TypeAnn::Named(name) => name.as_str(),
            _ => head,
        };
        if let Some(variants) = self.own.get(head) {
            let variant = variants.iter().find(|v| v.name == variant);
            return variant.and_then(declared).into_iter().collect();
        }
        #[cfg(feature = "cross-module-imports")]
        if let Some(parts) = crate::ir::with_global_enums(|g| {
            let imports = &self.imports;
            g.qualified.payload_parts(head, variant, imports)
        }) {
            return vec![parts];
        }
        predeclared(path).into_iter().collect()
    }

    /// Where `pattern` stands in the source of `arm`.
    fn place(&self, pattern: &Pattern, arm: &MatchArm) -> Span {
        let code = self
            .code
            .get_or_init(|| crate::parser::blank_comments(self.src));
        crate::parser::unit_variants::place::of(code, pattern, arm)
    }
}

/// The parts of a declared variant; `None` for one with field names.
fn declared(variant: &EnumVariant) -> Option<usize> {
    let positional = variant.field_names.is_empty();
    positional.then_some(variant.payload.len())
}

/// The parts of `Some`, `None`, `Ok` and `Err`.
fn predeclared(path: &str) -> Option<usize> {
    let (family, success) = prelude_variant(path)?;
    Some(usize::from(success || family == Family::Result))
}

/// `path` without the module that the parser wrote in front of the enum.
fn shown(path: &str) -> &str {
    path.rsplit('.').next().unwrap_or(path)
}
