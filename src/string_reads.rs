// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Where a string is only read: the argument places of the runtime functions,
//! and the parameters of a source function. The MLIR lowering gives a String
//! literal a record of its own at every other place (`mlir::str_records`).

/// Argument places at which a runtime function only reads the record.
pub(crate) const STRING_READS: [(&str, &[usize]); 19] = [
    ("__mind_string_eq", &[0, 1]),
    ("big_parse", &[0]),
    ("big_parse_hex", &[0]),
    // It frees a text with a capacity; the record of a literal has none.
    ("big_text_free", &[0]),
    ("rat_parse", &[0]),
    ("string_addr", &[0]),
    ("string_cap", &[0]),
    ("string_contains", &[0, 1]),
    ("string_eq", &[0, 1]),
    ("string_get_byte", &[0]),
    ("string_len", &[0]),
    ("string_push_str", &[1]),
    ("string_slice", &[0]),
    ("string_slice_from", &[0]),
    ("string_split", &[0, 1]),
    ("string_starts_with", &[0, 1]),
    ("string_to_utf8_bytes", &[0]),
    ("string_trim", &[0]),
    ("string_validate_utf8", &[0]),
];

/// Whether the runtime function `name` only reads its argument `index`.
pub(crate) fn reads_string(name: &str, index: usize) -> bool {
    STRING_READS
        .iter()
        .any(|(known, places)| *known == name && places.contains(&index))
}

/// For each parameter of `function`: whether its body only compares it, reads
/// a field or the length of it, prints it, or hands it to a runtime function
/// at a place that only reads. Every other occurrence of the name counts as a
/// change, also one that a second binding of the name makes.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn read_only_params(function: &crate::ast::FnDefData) -> Vec<bool> {
    let reads = |name: &str| function.body.iter().all(|node| only_reads(node, name));
    function.params.iter().map(|p| reads(&p.name)).collect()
}

#[cfg(feature = "cross-module-imports")]
fn only_reads(node: &crate::ast::Node, name: &str) -> bool {
    use crate::ast::{BinOp, Literal, Node};
    let is = |node: &Node| matches!(node, Node::Lit(Literal::Ident(n), _) if n == name);
    let or_reads = |node: &Node| is(node) || only_reads(node, name);
    match node {
        Node::Lit(Literal::Ident(n), _) => n != name,
        Node::Binary {
            op: BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne,
            left,
            right,
            ..
        } => or_reads(left) && or_reads(right),
        Node::FieldAccess { receiver, .. } => or_reads(receiver),
        Node::MethodCall {
            receiver,
            method,
            args,
            ..
        } if method == "len" => or_reads(receiver) && args.iter().all(|a| only_reads(a, name)),
        Node::Print { args, .. } => args.iter().all(or_reads),
        Node::Call { callee, args, .. } => args
            .iter()
            .enumerate()
            .all(|(i, a)| (is(a) && reads_string(callee, i)) || only_reads(a, name)),
        other => {
            let mut all = true;
            crate::type_checker::nerve_walk::for_each_child(other, &mut |child| {
                all = all && only_reads(child, name);
            });
            all
        }
    }
}

#[cfg(all(test, feature = "cross-module-imports", feature = "std-surface"))]
mod tests {
    use super::*;

    fn params(source: &str) -> Vec<bool> {
        let module = crate::parser::parse(source).expect("parse");
        let functions = module.items.iter().filter_map(|item| match item {
            crate::ast::Node::FnDef(function, _) => Some(read_only_params(function)),
            _ => None,
        });
        functions.last().expect("a function")
    }

    #[test]
    fn a_parameter_that_is_only_read() {
        for body in [
            "return string_len(s);",
            "return s.len();",
            "if s == \"a\" { return 1; }\n return 0;",
            "return __mind_load_i8(s.addr);",
            "print(s);\n return 0;",
            "string_push_str(t, s);\n return 0;",
            "return rat_parse(s).ok + big_parse(s).ok + big_parse_hex(s).ok;",
            "return big_text_free(s);",
        ] {
            let source = format!("fn f(s: String, t: String) -> i64 {{\n {body}\n}}\n");
            assert!(params(&source)[0], "{body}");
        }
    }

    #[test]
    fn a_parameter_that_a_change_can_reach() {
        for body in [
            "string_push_byte(s, 97);\n return 0;",
            "let u: String = s;\n return string_len(u);",
            "s.len = 0;\n return 0;",
            "return g(s);",
            "return __mind_store_i64(s as i64, 0);",
            "string_push_str(s, t);\n return 0;",
            "while string_len(s) < 9 { string_push_byte(s, 97); }\n return 0;",
        ] {
            let source = format!("fn f(s: String, t: String) -> i64 {{\n {body}\n}}\n");
            assert!(!params(&source)[0], "{body}");
        }
        assert!(!params("fn f(s: String) -> String {\n return s;\n}\n")[0]);
    }
}
