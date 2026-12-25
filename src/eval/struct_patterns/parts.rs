// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the pattern of an arm reads: the names that it binds and the fields that it tests.

use super::{Pass, Written, refuse};
use crate::ast::{Literal, MatchArm, Pattern, TypeAnn};
use crate::eval::declared_width::narrow_scalar_kind;

/// The fields that lead from the matched value to a part of it: none for the whole value.
pub(super) type Way = Vec<String>;

/// The value that a literal in a pattern asks for.
pub(super) enum Test {
    Bool(bool),
    Equal(Literal),
    /// The number below zero with this absolute value.
    Minus(i64),
}

#[derive(Default)]
pub(super) struct Parts {
    pub(super) names: Vec<(String, Way)>,
    pub(super) tests: Vec<(Way, Test)>,
}

impl Pass<'_> {
    /// The parts of the matched struct `of` that `arm` reads.
    pub(super) fn parts(&self, of: &str, arm: &MatchArm) -> Written<Parts> {
        let mut out = Parts::default();
        match &arm.pattern {
            Pattern::Wildcard => {}
            Pattern::Ident(name) if !self.is_variant(name) => {
                out.names.push((name.clone(), Way::new()));
            }
            Pattern::EnumStruct { path, fields } if self.record(path) == of => {
                self.fields(of, fields, &mut Way::new(), &mut out)?;
            }
            _ => {
                return refuse(format!(
                    "this arm is no pattern of the struct `{of}`: the arms of this `match` are \
                     `{of} {{ .. }}`, a new name or `_`"
                ));
            }
        }
        Ok(out)
    }

    /// The parts of the pattern `of { given }`, whose struct is reached by the fields `way`.
    fn fields(
        &self,
        of: &str,
        given: &[(String, Pattern)],
        way: &mut Way,
        out: &mut Parts,
    ) -> Written<()> {
        let schema = self.schemas.fields(of, self.module.as_deref());
        let (fields, types) = schema.unwrap_or_default();
        for (at, (field, part)) in given.iter().enumerate() {
            let Some(slot) = fields.iter().position(|known| known == field) else {
                return refuse(format!("the struct `{of}` has no field `{field}`"));
            };
            if given[..at].iter().any(|(known, _)| known == field) {
                return refuse(format!("the pattern of `{of}` names `{field}` two times"));
            }
            way.push(field.clone());
            match part {
                Pattern::Wildcard => {}
                Pattern::Ident(name) if out.names.iter().any(|(known, _)| known == name) => {
                    return refuse(format!("the pattern of `{of}` binds `{name}` two times"));
                }
                Pattern::Ident(name) if name == field || !self.is_variant(name) => {
                    out.names.push((name.clone(), way.clone()));
                }
                Pattern::EnumStruct { path, fields } if self.holds(of, &types[slot], path) => {
                    self.fields(&self.record(path), fields, way, out)?;
                }
                part => {
                    let ty = self.aliases.resolve_with_imports(&types[slot]);
                    let Some(test) = test(part, &ty) else {
                        return refuse(format!(
                            "the field `{field}` of a struct pattern takes a new name, `_`, the \
                             pattern of its struct or a literal of its integer, `bool` or \
                             `String` type: test another value in a guard (`{of} {{ {field}: v \
                             }} if v == ..`)"
                        ));
                    };
                    out.tests.push((way.clone(), test));
                }
            }
            way.pop();
        }
        Ok(())
    }

    /// Is `path` the struct that a field of type `ty` in the struct `of` holds? The type is read in
    /// the module that declares `of`.
    fn holds(&self, of: &str, ty: &TypeAnn, path: &str) -> bool {
        let TypeAnn::Named(name) = ty else {
            return false;
        };
        let (name, path) = (self.record(name), self.record(path));
        let layout = |name: &str| self.schemas.fields(name, self.module.as_deref());
        let beside = of
            .rsplit_once('.')
            .and_then(|(module, _)| layout(&format!("{module}.{name}")));
        let declared = beside.or_else(|| layout(&name));
        declared.is_some()
            && declared == layout(&path)
            && name.rsplit('.').next() == path.rsplit('.').next()
    }

    /// A name of an enum variant, which is a test and no new name.
    fn is_variant(&self, name: &str) -> bool {
        name.contains('.') || self.schemas.is_variant(name)
    }
}

/// The test of the literal `part` on a field of type `ty`, `None` when it is no literal of that
/// type. The parser gives `true` as 1 and `false` as 0.
fn test(part: &Pattern, ty: &TypeAnn) -> Option<Test> {
    let Pattern::Literal(literal) = part else {
        return None;
    };
    let named = |names: &[&str]| matches!(ty, TypeAnn::Named(n) if names.contains(&n.as_str()));
    let word = named(&["u64", "usize"]);
    let integer = matches!(ty, TypeAnn::ScalarI64)
        || narrow_scalar_kind(ty).is_some()
        || named(&["i64"])
        || word;
    match literal {
        Literal::Int(value @ 0..=1) if matches!(ty, TypeAnn::ScalarBool) => {
            Some(Test::Bool(*value == 1))
        }
        // A literal of a `u64` above `i64::MAX` is a negative word, and no number below zero.
        Literal::Int(value) if integer && *value < 0 && !word => {
            Some(Test::Minus(value.wrapping_neg()))
        }
        Literal::Int(_) if integer => Some(Test::Equal(literal.clone())),
        Literal::Str(_) if named(&["String", "string"]) => Some(Test::Equal(literal.clone())),
        _ => None,
    }
}
