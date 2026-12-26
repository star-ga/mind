// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which enum a type, a variant or a constant names. An enum is known by its module and its name
//! (`crate.a.W`), or by its name alone in the module that declares it: another module may declare
//! an enum of the same name, or a constant with the name of a variant.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::opt::comptime::eval_const_i64;

use super::super::kinds::{Aside, By};
use super::super::sums::Variant;
use super::{Decls, Env, Fact, Units};

/// The qualifier of each `lib.K` of `module`, by its span. The module that `mindc test` merges
/// has lost them: they are those of the module that it tests.
pub(super) fn qualifiers(module: &Module) -> BTreeMap<(usize, usize), String> {
    let of = |module: &Module| {
        let all = module.spelling.call_qualifiers.iter();
        all.map(|(span, name)| ((span.start(), span.end()), name.replace("::", ".")))
            .collect()
    };
    #[cfg(feature = "cross-module-imports")]
    if module.spelling.call_qualifiers.is_empty() {
        if let Some(project) = super::super::project::active_modules() {
            if let Some(path) = crate::qualified_enums::current_module_path() {
                if let Some(own) = project.module(&path) {
                    return of(own);
                }
            }
        }
    }
    of(module)
}

/// The span of each `true` and `false` of `module`.
pub(super) fn bools(module: &Module) -> BTreeSet<(usize, usize)> {
    let all = module.spelling.bool_literals.iter();
    all.map(|(span, _)| (span.start(), span.end())).collect()
}

/// The number of the integer expression `expr`, where `read` knows the names.
pub(in super::super) fn number(
    expr: &Node,
    read: &dyn Fn(&str, Span) -> Option<i64>,
) -> Option<i64> {
    let of = |node: &Node| number(node, read);
    match expr {
        Node::Lit(Literal::Ident(name), span) => read(name, *span),
        Node::Paren(inner, _) => of(inner),
        Node::As {
            expr,
            ty: TypeAnn::ScalarI64,
            ..
        } => of(expr),
        Node::Neg { operand, .. } => Some(of(operand)?.wrapping_neg()),
        Node::Binary {
            op,
            left,
            right,
            span,
        } => {
            let literal = |node: &Node| Some(Box::new(Node::Lit(Literal::Int(of(node)?), *span)));
            eval_const_i64(&Node::Binary {
                op: *op,
                left: literal(left)?,
                right: literal(right)?,
                span: *span,
            })
        }
        _ => eval_const_i64(expr),
    }
}

/// The constants of `module` with a number.
pub(super) fn const_numbers(module: &Module) -> BTreeMap<String, i64> {
    let mut found = BTreeMap::new();
    let imported = &module.spelling.call_qualifiers;
    loop {
        let before = found.len();
        for item in &module.items {
            if let Node::Const { name, value, .. } = item {
                let own = |name: &str, span: Span| match imported.iter().any(|(at, _)| *at == span)
                {
                    true => None,
                    false => found.get(name).copied(),
                };
                if let Some(value) = number(value, &own) {
                    found.insert(super::fn_key(name).to_string(), value);
                }
            }
        }
        if found.len() == before {
            return found;
        }
    }
}

impl Decls {
    /// Whether this module declares an enum `name`.
    pub(in super::super) fn local_enum(&self, name: &str) -> bool {
        self.enums.contains_key(name)
    }

    /// Whether an enum of this module declares a variant `name`.
    pub(in super::super) fn local_variant(&self, name: &str) -> bool {
        self.enums.values().flatten().any(|v| v.name == name)
    }

    pub(in super::super) fn knows_enum(&self, name: &str) -> bool {
        self.enums.contains_key(name)
            || crate::ir::with_global_enums(|g| g.names.iter().any(|n| n == name))
    }

    /// The fact of a value of the enum that `name` names here: the spelling of a type, or the key
    /// of the registry. A variant with a value makes each value of the enum the address of a
    /// record.
    pub(in super::super) fn enum_fact(&self, name: &str) -> Option<Fact> {
        let own = |name: &str| {
            let variants = self.enums.get(name)?;
            let boxed = variants.iter().any(|v| !v.payload.is_empty());
            Some((name.to_string(), boxed))
        };
        let found = own(name).or_else(|| {
            #[cfg(feature = "cross-module-imports")]
            if let Some((key, boxed)) = crate::qualified_enums::enum_here(name) {
                return own(&key).or(Some((key, boxed)));
            }
            crate::ir::with_global_enums(|g| {
                #[cfg(feature = "std-surface")]
                let boxed = g.boxed.contains(name);
                #[cfg(not(feature = "std-surface"))]
                let boxed = false;
                let legacy = g.names.iter().any(|n| n == name);
                #[cfg(feature = "cross-module-imports")]
                let legacy = legacy && g.qualified.is_empty();
                legacy.then(|| (name.to_string(), boxed))
            })
        });
        found.map(|(name, boxed)| match boxed {
            true => Fact::Boxed(name),
            false => {
                let run = self.run(&name);
                Fact::Enum(Units { name, run }, Aside(By::Itself))
            }
        })
    }

    /// What the values of the enum `name` run as (see [`Units::run`]).
    fn run(&self, name: &str) -> Option<(i64, i64)> {
        let all = self.tags(name)?;
        let first = all.keys().next().map_or(0, |tag| *tag);
        let places = all.iter().all(|(tag, number)| *number == tag - first);
        places.then_some((first, i64::try_from(all.len()).ok()?))
    }

    /// Do the numbers of the enum `name` rise with the places? Then the order of two values, which
    /// run as their places, is the order of their numbers.
    pub(in super::super) fn rises(&self, name: &str) -> bool {
        let all: Vec<i64> = self.tags(name).unwrap_or_default().into_values().collect();
        !all.is_empty() && all.windows(2).all(|two| two[0] < two[1])
    }

    /// The number of each variant of the enum `name` by its tag, which rises with the places.
    pub(in super::super) fn tags(&self, name: &str) -> Option<BTreeMap<i64, i64>> {
        let all = self.numbers_of(name)?.into_iter();
        Some(all.map(|(_, tag, number)| (tag, number)).collect())
    }

    /// Has an enum of the program a written number that is not the place of its variant?
    pub(in super::super) fn has_written_numbers(&self) -> bool {
        let own = self.enums.values().any(|variants| {
            let mut placed = (0..).zip(variants);
            placed.any(|(place, variant)| variant.number != place)
        });
        #[cfg(feature = "cross-module-imports")]
        let own = own || crate::ir::with_global_enums(|g| !g.qualified.numbers.is_empty());
        own
    }

    /// The name, the tag and the number of each variant of the enum `name`.
    pub(in super::super) fn numbers_of(&self, name: &str) -> Option<Vec<(String, i64, i64)>> {
        #[cfg(feature = "cross-module-imports")]
        if let Some(owner) = crate::qualified_enums::declaring_module(name) {
            let bare = name.rsplit(['.', ':']).next()?;
            return crate::ir::with_global_enums(|g| {
                let (tags, numbers) = (&g.qualified.variant_tags, &g.qualified.numbers);
                // The key has the module when another one declares a type of this name.
                let of = |head: String| -> Vec<(String, i64, i64)> {
                    let own = tags.range(head.clone()..);
                    let own = own.take_while(|(key, _)| key.starts_with(&head));
                    let own = own.map(|(key, tag)| (&key[head.len()..], key, tag));
                    let own = own.filter(|(name, ..)| !name.contains("::"));
                    let number = |key, tag| numbers.get(key).map_or(tag, |n| n.1);
                    own.map(|(name, key, tag)| (name.to_string(), *tag, number(key, *tag)))
                        .collect()
                };
                let heads = [format!("{owner}::{bare}::"), format!("{bare}::")];
                heads.into_iter().map(of).find(|all| !all.is_empty())
            });
        }
        let variants = (0..).zip(self.enums.get(name)?);
        Some(
            variants
                .map(|(tag, v)| (v.name.clone(), tag, v.number))
                .collect(),
        )
    }

    /// The number of `expr` when it is made of literals and of constants with a number.
    pub(in super::super) fn constant(&self, expr: &Node, env: &Env) -> Option<i64> {
        number(expr, &|name, _span| {
            if let Some(bound) = env.get(name) {
                return self.fixed.get(&bound.site?.0).copied();
            }
            #[cfg(feature = "cross-module-imports")]
            if self.qualifiers.contains_key(&(_span.start(), _span.end()))
                || !self.numbers.contains_key(name)
            {
                return self.imported_number(name, _span);
            }
            self.numbers.get(name).copied()
        })
    }

    /// The number of the constant `name` that another module of the project declares.
    #[cfg(feature = "cross-module-imports")]
    fn imported_number(&self, name: &str, span: Span) -> Option<i64> {
        let owner = match self.qualifiers.get(&(span.start(), span.end())) {
            Some(written) => crate::qualified_enums::import_named(written)?,
            None => match &crate::qualified_enums::imported_const_declared_types(name)[..] {
                [(owner, _)] => owner.clone(),
                _ => return None,
            },
        };
        let project = super::super::project::active_modules()?;
        const_numbers(project.module(&owner)?).get(name).copied()
    }

    /// The fact of a value of the variant `path`, written with its enum or alone.
    pub(in super::super) fn variant_fact(&self, path: &str) -> Option<Fact> {
        if let Some((owner, _)) = path.rsplit_once("::") {
            return self.enum_fact(owner);
        }
        let mut own = self.enums.iter();
        if let Some((name, _)) = own.find(|(_, all)| all.iter().any(|v| v.name == path)) {
            return self.enum_fact(name);
        }
        #[cfg(feature = "cross-module-imports")]
        if let Some(scope) = crate::qualified_enums::current_module_path() {
            let key = crate::ir::with_global_enums(|g| g.qualified.enum_of(path, &scope));
            return self.enum_fact(&key?);
        }
        None
    }

    /// The fact of a literal of the struct `name`.
    pub(in super::super) fn struct_fact(&self, name: &str) -> Fact {
        match self.resolve(&TypeAnn::Named(name.to_string())) {
            TypeAnn::Named(name) => Fact::Record(name),
            _ => Fact::Record(name.to_string()),
        }
    }

    /// The type `ty` as the module writes it that declares the struct or the enum `owner`,
    /// spelled for this module.
    pub(in super::super) fn type_from(&self, ty: &TypeAnn, owner: &str) -> TypeAnn {
        #[cfg(feature = "cross-module-imports")]
        if let Some(module) = crate::qualified_enums::declaring_module(owner) {
            return crate::qualified_enums::canonical_type_from(ty, &module);
        }
        let _ = owner;
        ty.clone()
    }

    /// `name` with its module in front, when it is written `lib.name` at `span`.
    pub(in super::super) fn qualified(&self, name: &str, span: Span) -> Option<String> {
        let qualifier = self.qualifiers.get(&(span.start(), span.end()))?;
        #[cfg(feature = "cross-module-imports")]
        return crate::qualified_enums::import_named(qualifier).map(|lib| format!("{lib}.{name}"));
        #[cfg(not(feature = "cross-module-imports"))]
        {
            let _ = (qualifier, name);
            None
        }
    }

    /// The fact of a name with no binding in scope: a module-level constant, a
    /// function, an enum variant, or unknown.
    pub(in super::super) fn global_fact(&self, name: &str) -> Fact {
        match self.consts.get(name) {
            Some(fact) => {
                let fact = fact.clone().unwrap_or(Fact::Unknown);
                match self.contradicted.globals.contains(name) {
                    true => fact.maybe(),
                    false => fact,
                }
            }
            None if self.builtin_variant(name) == Some(Variant::None) => {
                Variant::None.build(Fact::Never)
            }
            None => self.outer_fact(name),
        }
    }

    /// Is `name` a record or an enum, or the type of the strings?
    fn names_type(&self, name: &str) -> bool {
        matches!(name, "string" | "String") || self.knows_struct(name) || self.knows_enum(name)
    }

    /// The fact of a name that no binding and no constant of this module declares.
    pub(super) fn outer_fact(&self, name: &str) -> Fact {
        let of_call = |ret| Fact::Pointer(Box::new(self.ret_fact(&ret, name)));
        // The build reads a constant of the project before a variant of the same name.
        (self.project_consts.get(name).cloned())
            .or_else(|| self.call_ret(name).map(of_call))
            .or_else(|| self.variant_fact(name))
            // A type is no value: a call on it means `Decls::method_callee`. A name that nothing
            // declares is another error.
            .unwrap_or_else(|| match self.names_type(name) {
                true => Fact::Unknown,
                false => Fact::Any,
            })
    }

    /// Whether `name` is a registered owner-qualified variant tag.
    ///
    /// The project rebuild keeps those tags on the qualified registry, which
    /// exists only when cross-module imports are compiled in.
    fn owner_variant(name: &str) -> bool {
        crate::ir::with_global_enums(|g| {
            let own = g.variant_tags.contains_key(name);
            #[cfg(feature = "cross-module-imports")]
            {
                own || g.qualified.variant_tags.contains_key(name)
            }
            #[cfg(not(feature = "cross-module-imports"))]
            {
                own
            }
        })
    }

    /// Whether `name` names an enum variant (`E::V`, or a bare registered `V`).
    pub(in super::super) fn is_variant(&self, name: &str) -> bool {
        // The built-in `Option` / `Result` prelude.
        if matches!(name, "Some" | "None" | "Ok" | "Err") {
            return true;
        }
        // A colliding enum is stored under its owner (`crate.table::Table::Raw`).
        // That spelling is still an enum value, not a string.
        if Self::owner_variant(name) {
            return true;
        }
        if let Some((head, _)) = name.rsplit_once("::") {
            let owner = head.rsplit('.').next().unwrap_or(head);
            return owner == "Option" || owner == "Result" || self.knows_enum(owner);
        }
        let suffix = format!("::{name}");
        self.enums.values().flatten().any(|v| v.name == name)
            || crate::ir::with_global_enums(|g| {
                // A project build registers its variants in the qualified registry.
                #[cfg(feature = "cross-module-imports")]
                if g.qualified
                    .variant_tags
                    .keys()
                    .any(|k| k.ends_with(&suffix))
                {
                    return true;
                }
                g.variant_tags.keys().any(|k| k.ends_with(&suffix))
            })
    }
}

/// `fact` as any module reads it: each record module `owner` names by its
/// bare name renamed to its owner-keyed registry entry; `None` when one has
/// no such entry.
#[cfg(feature = "cross-module-imports")]
pub(in super::super) fn pin_records(fact: Fact, owner: &str) -> Option<Fact> {
    let pin = |part: Box<Fact>| pin_records(*part, owner).map(Box::new);
    Some(match fact {
        Fact::Record(name) if name.contains('.') => Fact::Record(name),
        Fact::Boxed(name) if name.contains('.') => Fact::Boxed(name),
        Fact::Enum(of, by) if of.name.contains('.') => Fact::Enum(of, by),
        Fact::Enum(Units { name, run }, by) => {
            let name = format!("{owner}.{name}");
            crate::qualified_enums::enum_here(&name)?;
            Fact::Enum(Units { name, run }, by)
        }
        Fact::Boxed(name) => {
            let key = format!("{owner}.{name}");
            crate::qualified_enums::enum_here(&key)?;
            Fact::Boxed(key)
        }
        Fact::Record(name) => {
            let key = format!("{owner}.{name}");
            #[cfg(feature = "std-surface")]
            if crate::ir::with_global_enums(|g| g.qualified_structs.contains_key(&key)) {
                return Some(Fact::Record(key));
            }
            crate::qualified_enums::enum_here(&key)?;
            Fact::Record(key)
        }
        Fact::Vec(part) => Fact::Vec(pin(part)?),
        Fact::Pointer(part) => Fact::Pointer(pin(part)?),
        Fact::Elems(part, list) => Fact::Elems(pin(part)?, list),
        Fact::Map(part, key) => Fact::Map(
            pin(part)?,
            Aside(pin(key.0).unwrap_or(Box::new(Fact::Unknown))),
        ),
        Fact::Sum(ok, err, family) => Fact::Sum(pin(ok)?, pin(err)?, family),
        Fact::Tuple(parts, by) => Fact::Tuple(
            parts
                .into_iter()
                .map(|part| pin_records(part, owner))
                .collect::<Option<_>>()?,
            by,
        ),
        other => other,
    })
}
