// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The rules of a signature in a `trait`, checked before `desugar_traits` drops the declaration.

use super::traits::err;
use super::type_aliases::LocalTypeAliases;
use crate::ast::{FnDefData, Literal, Module, Node, Span, TraitMethodSig, TypeAnn};
use crate::diagnostics::{Diagnostic, Span as DiagSpan};
use crate::doc::render_type;

/// Refuse a signature with no parameter (`E1105`), a second one of one name (`E2720`), a function
/// of an `impl` block with other types than its signature (`E2001`) and a type name that the
/// module does not know. A trait with no `;` at all, the older form, is read as before.
pub(super) fn check(module: &Module, source: &str, file: Option<&str>) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    let mut refuse = |span, code, text, help| diags.push(err(source, file, span, code, text, help));
    let traits = module.items.iter().filter_map(|item| match item {
        Node::TraitDef { name, methods, .. } if all_ended(source, methods) => Some((name, methods)),
        _ => None,
    });
    let traits: Vec<_> = traits.collect();
    for (name, methods) in &traits {
        for (i, m) in methods.iter().enumerate() {
            if m.params.is_empty() {
                refuse(
                    m.span,
                    "E1105",
                    format!("`{}` of trait `{name}` has no parameter", m.name),
                    "Write the receiver as the first parameter: `fn get(p: S) -> i64`.",
                );
            }
            if let Some(first) = methods[..i].iter().find(|other| other.name == m.name) {
                let at = |sig: &TraitMethodSig| token_after(source, sig.span.start() + 2, "");
                let place = DiagSpan::from_offsets(source, at(first), at(first) + 1, file);
                refuse(
                    Span::new(at(m), at(m) + m.name.len()),
                    "E2720",
                    format!(
                        "`{}` is declared twice in trait `{name}`; the first one is at line {}",
                        m.name, place.line
                    ),
                    "Give each function of a trait a name of its own.",
                );
            }
        }
    }
    let aliases = LocalTypeAliases::new(&module.items);
    for item in &module.items {
        let Node::ImplBlock {
            trait_name,
            type_name,
            methods,
            ..
        } = item
        else {
            continue;
        };
        let signatures = traits.iter().find(|(name, _)| *name == trait_name);
        let types = Types {
            items: &module.items,
            aliases: &aliases,
            receiver: TypeAnn::Named(type_name.clone()),
        };
        for method in methods {
            let Node::FnDef(fd, span) = method else {
                continue;
            };
            let Some((_, signatures)) = signatures else {
                continue;
            };
            let named = signatures.iter().find(|m| m.name == fd.name);
            let Some(signature) = named.filter(|signature| !signature.params.is_empty()) else {
                continue;
            };
            if let Some((at, what)) = types.fault(signature, fd, *span, source) {
                refuse(
                    at,
                    "E2001",
                    format!("`{}` in the impl for `{type_name}`: {what}", fd.name),
                    "A function of an `impl` block has the types of its signature.",
                );
            }
        }
    }
    let mut declared = module.clone();
    declared.items.retain(|item| match item {
        Node::TraitDef { name, .. } => traits.iter().any(|(known, _)| *known == name),
        item => matches!(item, Node::Import { .. }),
    });
    diags.extend(crate::type_checker::validate_type_names(
        &declared, source, file,
    ));
    diags
}

/// Does `;` end each signature? Such a trait is judged here; one of the older form is not.
pub(crate) fn all_ended(source: &str, methods: &[TraitMethodSig]) -> bool {
    methods.iter().all(|m| {
        let end = token_after(source, m.span.end(), "");
        source.as_bytes().get(end) == Some(&b';')
    })
}

/// `ty` with one name for each type that has more: `string` is `String`, `usize` is `u64`, `()`
/// is the type of no result, `array<T>` is `Vec<T>`, and a reference is passed as its target.
pub(crate) fn one_name(ty: &TypeAnn) -> TypeAnn {
    let all = |types: &[TypeAnn]| types.iter().map(one_name).collect();
    match ty {
        TypeAnn::Named(name) => match name.as_str() {
            "string" | "str" => TypeAnn::Named("String".to_string()),
            "usize" => TypeAnn::Named("u64".to_string()),
            "isize" => TypeAnn::ScalarI64,
            _ => ty.clone(),
        },
        TypeAnn::Ref { target, .. } => one_name(target),
        TypeAnn::Tuple { elements } if elements.is_empty() => TypeAnn::Named("unit".to_string()),
        TypeAnn::Tuple { elements } => TypeAnn::Tuple {
            elements: all(elements),
        },
        TypeAnn::Generic { name, args } => TypeAnn::Generic {
            name: if name == "array" { "Vec" } else { name }.to_string(),
            args: all(args),
        },
        _ => ty.clone(),
    }
}

/// Can `a` and `b` be one type in a trait of the older form? `Vec` and `Map` without parts are each
/// list and each map, and `bytes` is a list of `u8`.
pub(crate) fn may_be_one(a: &TypeAnn, b: &TypeAnn) -> bool {
    let (a, b) = (one_name(a), one_name(b));
    let open = |bare: &TypeAnn, full: &TypeAnn| match (bare, full) {
        (TypeAnn::Named(bare), TypeAnn::Generic { name, args }) => {
            let bytes = || matches!(args.as_slice(), [of] if render_type(of) == "u8");
            match bare.as_str() {
                "bytes" => name == "Vec" && bytes(),
                "Vec" | "Map" => bare.eq_ignore_ascii_case(name),
                _ => false,
            }
        }
        _ => false,
    };
    a == b || open(&a, &b) || open(&b, &a)
}

/// The offset of the first token at or after `at` that is no byte of `marks` and no comment.
fn token_after(source: &str, mut at: usize, marks: &str) -> usize {
    while let Some(rest) = source.get(at..) {
        if rest.starts_with("//") {
            at += rest.find('\n').unwrap_or(rest.len());
        } else if rest.starts_with(|c: char| c.is_ascii_whitespace() || marks.contains(c)) {
            at += 1;
        } else {
            break;
        }
    }
    at
}

/// The types that one `impl` block and its trait write.
struct Types<'a> {
    items: &'a [Node],
    aliases: &'a LocalTypeAliases,
    /// The type of the `impl`, which `Self` is another name of.
    receiver: TypeAnn,
}

impl Types<'_> {
    /// Where the function `fd`, which stands at `span`, has not the types of its signature. The
    /// first parameter is the receiver and has the type of the `impl`.
    fn fault(
        &self,
        signature: &TraitMethodSig,
        fd: &FnDefData,
        span: Span,
        source: &str,
    ) -> Option<(Span, String)> {
        let (wanted, found) = (signature.params.len(), fd.params.len());
        if wanted != found {
            return Some((span, format!("expected {wanted} parameters, found {found}")));
        }
        let differ = |what: &str, wanted: &TypeAnn, found: &TypeAnn| {
            let (wanted, found) = (render_type(wanted), render_type(found));
            format!("{what} is `{found}`, expected `{wanted}`")
        };
        let at = |start: usize| Span::new(start, start + 1);
        for (i, param) in fd.params.iter().enumerate() {
            let wanted = match i {
                0 => &self.receiver,
                _ => &signature.params[i].ty,
            };
            if !self.same(wanted, &param.ty) {
                let place = token_after(source, param.span.start() + param.name.len(), ":");
                let what = format!("the type of `{}`", param.name);
                return Some((at(place), differ(&what, wanted, &param.ty)));
            }
        }
        let unit = TypeAnn::Named("unit".to_string());
        let wanted = signature.ret_type.as_ref().unwrap_or(&unit);
        let found = fd.ret_type.as_ref().unwrap_or(&unit);
        let place = match (&fd.ret_type, fd.params.last()) {
            (Some(_), Some(last)) => at(token_after(source, last.span.end(), ",)->")),
            _ => span,
        };
        (!self.same(wanted, found)).then(|| (place, differ("the result", wanted, found)))
    }

    fn same(&self, a: &TypeAnn, b: &TypeAnn) -> bool {
        let text = |ty: &TypeAnn| {
            let mut ty = self.aliases.resolve_with_imports(ty);
            self.settle(&mut ty);
            render_type(&one_name(&ty))
        };
        // Between two marks stands a name or a size, and `?` is a size that is not known here:
        // it refuses nothing.
        let marks = ['[', ',', ']'];
        let (a, b) = (text(a), text(b));
        let (a, b): (Vec<_>, Vec<_>) = (a.split(marks).collect(), b.split(marks).collect());
        let fits = |(x, y): (&&str, &&str)| x == y || x.trim() == "?" || y.trim() == "?";
        a.len() == b.len() && a.iter().zip(&b).all(fits)
    }

    /// Write a type with no alias in it in the one way that `same` compares.
    fn settle(&self, ty: &mut TypeAnn) {
        match ty {
            TypeAnn::Named(name) if name == "Self" => {
                *ty = self.aliases.resolve_with_imports(&self.receiver);
            }
            TypeAnn::Tensor { dtype, dims, .. } | TypeAnn::DiffTensor { dtype, dims } => {
                let element = TypeAnn::Named(std::mem::take(dtype));
                *dtype = render_type(&self.aliases.resolve(&element));
                for size in dims.iter_mut() {
                    *size = self.size(size).map_or("?".into(), |n| n.to_string());
                }
            }
            TypeAnn::Slice { element, .. } | TypeAnn::Array { element, .. } => self.settle(element),
            TypeAnn::Ref { target, .. } => self.settle(target),
            TypeAnn::Generic { args, .. } => args.iter_mut().for_each(|arg| self.settle(arg)),
            TypeAnn::Tuple { elements } => elements.iter_mut().for_each(|ty| self.settle(ty)),
            _ => {}
        }
        // A tensor with no axis is its element.
        if let TypeAnn::Tensor { dtype, dims, .. } = ty {
            if dims.is_empty() {
                *ty = TypeAnn::Named(std::mem::take(dtype));
            }
        }
    }

    /// The value of a size: an integer, or the name of a constant, which can name another one.
    fn size(&self, text: &str) -> Option<i64> {
        let mut name = text;
        for _ in 0..=self.items.len() {
            if let Ok(size) = name.parse() {
                return Some(size);
            }
            let value = self.items.iter().find_map(|item| match item {
                Node::Const { name: n, value, .. } if n == name => Some(&**value),
                _ => None,
            })?;
            let Node::Lit(Literal::Ident(next), _) = value else {
                return crate::opt::fold::const_int(value);
            };
            name = next;
        }
        None
    }
}
