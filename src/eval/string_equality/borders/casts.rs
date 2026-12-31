// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The casts. A value that the table of casts does not list for its type is `E2016`. A number has
//! no cast to a `bool`: where the type check does not look, it is read as `n != 0` with a warning.

use super::super::facts::{Decls, Env, Fact, generic};
use super::super::kinds::Num;
use super::super::kinds::number_class::Of;
use super::super::slots::is_record;
use super::super::{Refused, RefusedKind};
use super::{is_struct, named, plain, refused, takes};
use crate::ast::{Node, Span, TypeAnn};

impl Decls {
    pub(super) fn cast(&self, expr: &Node, ty: &TypeAnn, span: Span, env: &Env) -> Option<Refused> {
        let from = self.of_cast(self.value_fact(expr, env));
        self.note_cast(&from, &self.typed_fact(ty));
        let to_truth = self.fact_in(ty, env).num() == Num::Is("bool");
        if to_truth && matches!(Of::fact(&from), Some(Of::Integer | Of::Float)) {
            self.warn_class("a `bool` has no cast from a number, read as `n != 0`", span);
        }
        // A type parameter hides a type of its name.
        if !matches!(ty, TypeAnn::Named(name) if env.contains_key(&generic("", name))) {
            if let TypeAnn::Named(name) = self.resolve(ty) {
                if let Some(to) = self.enum_fact(&name) {
                    let name = named(&to)?;
                    let name = match takes(&to, &from, self.constant(expr, env)) {
                        Ok(true) => return None,
                        _ if self.keeps(&to, &from, expr, env) => return None,
                        Ok(false) => name,
                        Err(value) => {
                            format!("{name} from {value}, which is the number of no variant")
                        }
                    };
                    return Some(refused(RefusedKind::CastTo, span, name));
                }
            }
        }
        let to = self.fact_in(ty, env);
        if let Some(refused) = self.cast_record(&to, &from, span) {
            return Some(refused);
        }
        // An `i64` may hold the address of a struct; a number that the source gives is none.
        let given = self.constant(expr, env).is_some_and(|number| number != 0);
        if matches!(to, Fact::Record(_)) && from.is_number() && given {
            return Some(refused(RefusedKind::CastTo, span, named(&to)?));
        }
        // The address of a record is a number of 64 bits: `(p as i64) + 8` is the one of a part.
        let address = match from {
            Fact::Record(_) => is_struct(&from),
            _ => !matches!(from, Fact::Boxed(_) | Fact::Enums | Fact::Mixed(_)),
        };
        let holds = self.is_address(expr) || (address && to.num().is_wide());
        let whole = !holds && is_record(&from) && to.is_number();
        let ty = self.resolve(ty);
        let float = matches!(ty, TypeAnn::ScalarF64 | TypeAnn::ScalarF32) && plain(&from).is_some();
        let unit = matches!(from, Fact::Enum(..)) && !is_integer(&ty) && !float;
        (whole || unit)
            .then(|| named(&from))?
            .map(|name| refused(RefusedKind::CastFrom, span, name))
    }
}

fn is_integer(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32 | TypeAnn::ScalarI64 | TypeAnn::ScalarU32 => true,
        TypeAnn::Named(name) => matches!(
            name.as_str(),
            "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "usize" | "isize"
        ),
        _ => false,
    }
}
