// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Enum-variant payload pattern matching in the tree-walking evaluator.

use std::slice::from_ref;

use super::{EvalError, Value, enum_cmp, result_variants};

/// `E.V`, `E::V` and `module.E::V` name one variant.
fn same_path(a: &str, b: &str) -> bool {
    let (a, b) = (a.replace("::", "."), b.replace("::", "."));
    a == b || a.ends_with(&format!(".{b}")) || b.ends_with(&format!(".{a}"))
}

/// Does the pattern path name the variant of the value by another spelling? `left.Kind.Fast`
/// and `Kind::Fast` differ by the module. A bare `Ci` names `Sh::Ci`, as the compiled build
/// reads it; `Ok`, `Err`, `Some` and `None` stay the prelude ones.
fn other_spelling(variant: &str, path: &str) -> bool {
    if path.contains(['.', ':']) {
        return variant.contains(['.', ':']) && same_path(variant, path);
    }
    let tail = variant.rsplit_once("::").map(|(_, tail)| tail);
    !matches!(path, "Ok" | "Err" | "Some" | "None") && tail == Some(path)
}

/// Does the pattern path name the variant of the value?
fn names_variant(variant: &str, path: &str) -> bool {
    result_variants::same_variant(variant, path)
        || other_spelling(variant, path)
        || own_sum(variant, path)
}

/// A file spells a variant of its own `Result` or `Option` bare, another file with its enum.
fn own_sum(variant: &str, path: &str) -> bool {
    let (value, name) = (
        result_variants::qualified(variant),
        result_variants::qualified(path),
    );
    (value != variant || name != path) && same_path(value, name)
}

/// The names of the fields of the variant that `path` names. A bare path has no enum: the value
/// gives it.
fn names_of(variant: &str, path: &str) -> Result<Vec<String>, EvalError> {
    let bare = !path.contains(['.', ':']);
    enum_cmp::field_names(if bare { variant } else { path })
}

/// Is the whole arm `pattern` a bare name of another variant of the enum of `value`? As in a
/// build, the name is that variant and takes no other one.
fn other_variant(pattern: &crate::ast::Pattern, value: &Value) -> bool {
    let crate::ast::Pattern::Ident(name) = pattern else {
        return false;
    };
    let Value::Enum { variant, .. } = value else {
        return false;
    };
    let parts = variant.rsplit_once("::");
    parts.is_some_and(|(owner, own)| {
        own != name && enum_cmp::is_declared_variant(&format!("{owner}::{name}"))
    })
}

/// Does the pattern of an arm match `value`? What it binds is appended to `out`.
pub(super) fn match_arm(
    pattern: &crate::ast::Pattern,
    value: &Value,
    out: &mut Vec<(String, Value)>,
) -> Result<bool, EvalError> {
    if let crate::ast::Pattern::Literal(lit) = pattern {
        return super::string_record::literal_matches(lit, value);
    }
    if other_variant(pattern, value) {
        return Ok(false);
    }
    match_enum_payload(from_ref(pattern), from_ref(value), out)
}

/// Phase 10.7: bind an enum-variant pattern's payload sub-patterns against the
/// matched payload values. Returns `false` (no match) if any sub-pattern fails;
/// successful bindings are appended to `out`. Ident sub-patterns bind the
/// corresponding payload element; literals must compare equal; nested
/// enum-variant sub-patterns recurse; wildcard always matches.
fn match_enum_payload(
    patterns: &[crate::ast::Pattern],
    values: &[Value],
    out: &mut Vec<(String, Value)>,
) -> Result<bool, EvalError> {
    for (pat, value) in patterns.iter().zip(values.iter()) {
        match pat {
            crate::ast::Pattern::Wildcard => {}
            crate::ast::Pattern::Ident(name) => out.push((name.clone(), value.clone())),
            // The same test as for an arm that is the literal itself: a string is also a record.
            crate::ast::Pattern::Literal(lit) => {
                if !matches!(super::string_record::literal_matches(lit, value), Ok(true)) {
                    return Ok(false);
                }
            }
            crate::ast::Pattern::EnumVariant { path, args } => match value {
                Value::Enum { variant, payload }
                    if names_variant(variant, path) && payload.len() == args.len() =>
                {
                    if !match_enum_payload(args, payload, out)? {
                        return Ok(false);
                    }
                }
                // The value was written with names: each place reads the field declared there.
                Value::Struct { name, fields: own }
                    if name.contains("::") && names_variant(name, path) =>
                {
                    let names = names_of(name, path)?;
                    let parts: Vec<Value> = names.iter().filter_map(|n| own.get(n)).collect();
                    let whole = parts.len() == args.len();
                    if !whole || !match_enum_payload(args, &parts, out)? {
                        return Ok(false);
                    }
                }
                Value::Int(number) if args.is_empty() && enum_cmp::is_number_of(*number, path) => {}
                _ => return Ok(false),
            },
            // Tuple sub-pattern `(a, b)` destructures a tuple value of equal
            // arity, recursing each element (enum_match #9, e.g.
            // `Ok((p1, decorators))`).
            crate::ast::Pattern::Tuple(elems) => match value {
                Value::Tuple(items) if items.len() == elems.len() => {
                    if !match_enum_payload(elems, items, out)? {
                        return Ok(false);
                    }
                }
                _ => return Ok(false),
            },
            // `E::V { f, g: p }`: the literal made a record with the name of the variant, and each
            // sub-pattern reads the field of its name.
            crate::ast::Pattern::EnumStruct { path, fields } => match value {
                Value::Struct { name, fields: own } if same_path(name, path) => {
                    for (field, part) in fields {
                        let Some(value) = own.get(field) else {
                            return Ok(false);
                        };
                        if !match_enum_payload(from_ref(part), &[value], out)? {
                            return Ok(false);
                        }
                    }
                }
                // `E::V(3, 7)` has no names: a field reads the place where it is declared.
                Value::Enum { variant, payload }
                    if !fields.is_empty() && names_variant(variant, path) =>
                {
                    let names = names_of(variant, path)?;
                    for (field, part) in fields {
                        let at = names.iter().position(|name| name == field);
                        let Some(value) = at.and_then(|at| payload.get(at)) else {
                            return Ok(false);
                        };
                        if !match_enum_payload(from_ref(part), from_ref(value), out)? {
                            return Ok(false);
                        }
                    }
                }
                // `E::V { }` of a variant without a value is `E::V`.
                Value::Enum { variant, payload }
                    if payload.is_empty() && names_variant(variant, path) => {}
                Value::Int(number)
                    if fields.is_empty() && enum_cmp::is_number_of(*number, path) => {}
                _ => return Ok(false),
            },
        }
    }
    Ok(true)
}
