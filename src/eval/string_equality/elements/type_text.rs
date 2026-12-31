// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The words of a refusal by the name of a type (see [`super::type_names`]): the declared type, the
//! type of the value, and the form to write.

use super::super::facts::{CLOSURE_RECORD, Decls, Fact};
use super::super::kinds::{Family, Num};
use super::super::misfit::shown;
use super::same_layout::{MANY, OTHER};
use super::type_names::is_collection;
use super::unseen;

/// How the text names one of the ways of a value of several types.
fn shown_way(way: &str) -> String {
    match way {
        OTHER => "another type".to_string(),
        MANY => "one of many records".to_string(),
        way => shown(way),
    }
}

/// How a program writes the type of a value with `fact`.
fn written(fact: &Fact) -> String {
    let of = |parts: &[Fact]| parts.iter().map(written).collect::<Vec<_>>().join(", ");
    match fact {
        Fact::Str(_) => "String".to_string(),
        Fact::NotStr(_) => match fact.num() {
            Num::Is(name) => name.to_string(),
            Num::Float => "f64".to_string(),
            Num::NoValue(_) => "()".to_string(),
            _ => "i64".to_string(),
        },
        Fact::Record(name) if name.starts_with(CLOSURE_RECORD) => "closure".to_string(),
        Fact::Record(name) | Fact::Boxed(name) => shown(name),
        Fact::Enum(of, _) => shown(&of.name),
        Fact::Elems(element, _) if **element == Fact::Never => "bytes".to_string(),
        Fact::Elems(element, _) => format!("array<{}>", written(element)),
        Fact::Vec(element) => format!("Vec<{}>", written(element)),
        Fact::Map(value, key) => format!("map<{}, {}>", written(&key.0), written(value)),
        Fact::Tuple(parts, _) => format!("({})", of(parts)),
        Fact::Sum(ok, err, family) => match family.0.0 {
            Family::Result => format!("Result<{}, {}>", written(ok), written(err)),
            _ => format!("Option<{}>", written(ok)),
        },
        Fact::Pointer(_) => "fn".to_string(),
        Fact::Mixed(ways) if !ways.is_empty() => {
            let ways: Vec<String> = ways.iter().map(|way| shown_way(way)).collect();
            ways.join("` or `")
        }
        _ => "_".to_string(),
    }
}

impl Decls {
    /// The fields of the record `found` as a tuple of `count` parts: ``write each part, `(p.x, p.y)` ``.
    fn fields_as_parts(&self, found: &Fact, count: usize) -> String {
        let fields = match found {
            Fact::Record(of) => self.layout(of).unwrap_or_default(),
            _ => Vec::new(),
        };
        let mut parts: Vec<_> = (fields.iter().take(count))
            .map(|(field, _)| format!("p.{field}"))
            .collect();
        if parts.len() < count {
            parts.push("..".to_string());
        }
        format!("write each part, `({})`", parts.join(", "))
    }

    /// The two types, and the form to write.
    pub(super) fn other_text(&self, want: &Fact, found: &Fact) -> String {
        let (name, given) = (written(want), written(found));
        if let Some(way) = unseen::way([found, want]) {
            return format!("the type `{name}` here, and this is the type `{given}`: {way}");
        }
        let way = match want {
            Fact::Record(of) if !is_collection(of) => {
                let fields = self.layout(of).unwrap_or_default();
                let mut fields: Vec<_> = (fields.iter().take(3))
                    .map(|(field, _)| format!("{field}: .."))
                    .collect();
                if self.layout(of).is_some_and(|all| all.len() > 3) {
                    fields.push("..".to_string());
                }
                let literal = format!("write `{name} {{ {} }}`", fields.join(", "));
                match found.num() {
                    Num::Literal(low, high) if low == high => {
                        format!("{literal}, or `0 as {name}` for no record")
                    }
                    num if found.is_number() && num.is_wide() => format!(
                        "{literal}, or the cast `x as {name}` where the number is the address of \
                         a `{name}`"
                    ),
                    _ if self.other_field_in(want, found).is_some() => literal,
                    _ if matches!(found, Fact::Record(_) | Fact::Mixed(_)) => {
                        format!("{literal}, or the cast `x as {name}` where the value is one")
                    }
                    _ => literal,
                }
            }
            Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..) => format!(
                "a collection has one element type: declare this one as `{name}`, or write each \
                 element into a new `{name}` in a loop"
            ),
            Fact::Tuple(parts, _) if matches!(found, Fact::Record(_)) => {
                self.fields_as_parts(found, parts.len())
            }
            Fact::Str(_) if found.is_number() && found.num().is_wide() => {
                "write a text, or the cast `x as String` \
                 where the number is the handle of a text"
                    .to_string()
            }
            _ => format!("a type is the same by its name, so make a value of the type `{name}`"),
        };
        let place = match self.other_field_in(want, found) {
            Some(field) => format!("the field `{field}` is not at its place with its type there; "),
            None => String::new(),
        };
        format!("the type `{name}` here, and this is the type `{given}`: {place}{way}")
    }
}
