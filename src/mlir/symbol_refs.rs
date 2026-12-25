// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `@name` symbol references of an MLIR text: which names it defines, and a rename of
//! them. Text in a string literal or in a `//` comment is not a reference, and a quoted
//! symbol stays as written.

use std::collections::BTreeSet;

pub(crate) fn is_symbol_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$')
}

/// The symbol of a `func.func` header line (definition or declaration).
pub(crate) fn func_symbol(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix("func.func ")?;
    let rest = rest.strip_prefix("private ").unwrap_or(rest);
    let rest = rest.strip_prefix('@')?;
    rest.find('(').map(|paren| &rest[..paren])
}

#[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
/// The names that `mlir` defines with a `func.func` body.
pub(crate) fn defined_symbols(mlir: &str) -> BTreeSet<&str> {
    let definition = |line: &&str| line.trim_end().ends_with('{');
    mlir.lines()
        .filter(definition)
        .filter_map(func_symbol)
        .collect()
}

/// The names that `mlir` declares or defines as C functions (`llvm.func`).
pub(crate) fn c_symbols(mlir: &str) -> BTreeSet<&str> {
    let symbol = |line| {
        let (_, rest) = str::trim_start(line)
            .strip_prefix("llvm.func ")?
            .split_once('@')?;
        rest.find('(').map(|paren| &rest[..paren])
    };
    mlir.lines().filter_map(symbol).collect()
}

/// `mlir` with every reference `@name` replaced by the `Some(new)` that `rename(name, c_form)`
/// gives. `c_form` is true in an `llvm.` operation: there the name is that of a C function.
pub(crate) fn rename_refs(mlir: &str, rename: impl Fn(&str, bool) -> Option<String>) -> String {
    let bytes = mlir.as_bytes();
    let mut out = String::with_capacity(mlir.len() + mlir.len() / 16);
    let (mut i, mut copied, mut line, mut in_string) = (0, 0, 0, false);
    while i < bytes.len() {
        match bytes[i] {
            b'\n' => line = i + 1,
            b'\\' if in_string => i += 1,
            b'"' => in_string = !in_string,
            b'/' if !in_string && bytes.get(i + 1) == Some(&b'/') => {
                i += bytes[i..].iter().take_while(|b| **b != b'\n').count();
                continue;
            }
            b'@' if !in_string => {
                let start = i + 1;
                let symbol = bytes[start..].iter().take_while(|b| is_symbol_byte(**b));
                let end = start + symbol.count();
                let c_form = mlir[line..i].contains("llvm.");
                if let Some(new) = rename(&mlir[start..end], c_form) {
                    out.push_str(&mlir[copied..start]);
                    out.push_str(&new);
                    copied = end;
                }
                i = end;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out.push_str(&mlir[copied..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_c_function_and_a_mind_function_of_one_name_stay_apart() {
        let text = "llvm.func @malloc(i64) -> !llvm.ptr\n\
                    func.func @malloc(%a: i64) -> i64 {\n\
                    %0 = llvm.call @malloc(%a) : (i64) -> !llvm.ptr\n\
                    %1 = func.call @malloc(%a) : (i64) -> i64 // @malloc\n";
        let keep = BTreeSet::new();
        let got = crate::mlir::nobuiltin::namespace_mind_symbols(text, &keep);
        assert_eq!(got.matches("@mind.malloc(").count(), 2, "{got}");
        assert!(got.contains("llvm.func @malloc("), "{got}");
        assert!(got.contains("llvm.call @malloc("), "{got}");
        assert!(got.ends_with("// @malloc\n"), "{got}");
    }
}
