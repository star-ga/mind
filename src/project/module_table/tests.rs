// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use super::*;
use crate::parser::parse;
use std::path::PathBuf;

#[test]
fn empty_program_yields_no_exports() {
    let m = parse("1 + 2").expect("parse");
    let ex = collect_module_exports("crate.x", &m);
    assert_eq!(ex.module_path, "crate.x");
    assert!(ex.exported.is_empty());
}

#[test]
fn export_block_names_are_collected_sorted() {
    let m = parse("export { zeta, alpha, mid }").expect("parse");
    let ex = collect_module_exports("crate.lex", &m);
    assert_eq!(ex.exported, vec!["alpha", "mid", "zeta"]);
}

#[test]
fn table_resolves_exact_path_and_symbol() {
    let a = parse("export { tokenize }").expect("parse");
    let b = parse("export { parse_expr }").expect("parse");
    let table = build_module_table(&[
        ("crate.lexer".to_string(), &a),
        ("crate.parser".to_string(), &b),
    ]);
    assert_eq!(table.len(), 2);
    assert!(table.resolves(&["crate".into(), "lexer".into()], "tokenize"));
    assert!(table.resolves(&["crate".into(), "parser".into()], "parse_expr"));
    // wrong module
    assert!(!table.resolves(&["crate".into(), "lexer".into()], "parse_expr"));
    // unknown module
    assert!(!table.resolves(&["crate".into(), "nope".into()], "tokenize"));
}

#[test]
fn module_path_derivation() {
    let root = PathBuf::from("/p/src");
    assert_eq!(
        module_path_of(&PathBuf::from("/p/src/lexer/token.mind"), &root),
        "crate.lexer.token"
    );
    assert_eq!(
        module_path_of(&PathBuf::from("/p/src/main.mind"), &root),
        "crate"
    );
    assert_eq!(
        module_path_of(&PathBuf::from("/p/src/lib.mind"), &root),
        "crate"
    );
    assert_eq!(
        module_path_of(&PathBuf::from("/p/src/util.mind"), &root),
        "crate.util"
    );
}

// Phase 17.8: `lib` (and `main`/`mod`) is a RESERVED crate-root stem, not an
// importable module name. `src/lib.mind` collapses to `crate` — so `use lib;`
// can never resolve to a `crate.lib` module; the byte-identical file under any
// other name (`mylib.mind`) becomes `crate.mylib` and resolves. This
// documents the collision by name so the driver can diagnose it.
#[test]
fn lib_is_a_reserved_root_stem_not_an_importable_module() {
    let root = PathBuf::from("/p/src");
    // Reserved: collapses to the crate root.
    assert_eq!(
        module_path_of(&PathBuf::from("/p/src/lib.mind"), &root),
        "crate"
    );
    assert!(is_reserved_root_stem("lib"));
    assert!(is_reserved_root_stem("main"));
    assert!(is_reserved_root_stem("mod"));
    // NOT reserved: resolves as a named module.
    assert_eq!(
        module_path_of(&PathBuf::from("/p/src/mylib.mind"), &root),
        "crate.mylib"
    );
    assert!(!is_reserved_root_stem("mylib"));
}

#[test]
fn auto_export_path_captures_fn_signatures() {
    // RFC 0005 Phase B — when no `export { ... }` block is present,
    // every top-level `pub fn` is auto-exported AND its full
    // signature lands in `exported_fns`.
    let src = "pub fn vec_get(v: i64, i: i64) -> i64 { v }\n\
               pub fn vec_new() -> i64 { 0 }\n";
    let ast = parse(src).expect("parse");
    let ex = collect_module_exports("std.vec", &ast);
    assert_eq!(ex.exported, vec!["vec_get", "vec_new"]);
    assert_eq!(ex.exported_fns.len(), 2);
    // Sorted by name.
    assert_eq!(ex.exported_fns[0].name, "vec_get");
    assert_eq!(ex.exported_fns[0].param_types.len(), 2);
    assert_eq!(ex.exported_fns[1].name, "vec_new");
    assert!(ex.exported_fns[1].param_types.is_empty());
    assert!(ex.exported_fns[1].ret_type.is_some());
}

#[test]
fn exported_fn_signatures_resolve_owner_aliases() {
    let src = "struct Item { value: i64 }\n\
               type Items = [Item; 2]\n\
               pub fn make() -> Items { [Item { value: 7 }, Item { value: 9 }] }\n";
    let ast = parse(src).expect("parse");
    let ex = collect_module_exports("crate.items", &ast);
    let make = ex
        .exported_fns
        .iter()
        .find(|f| f.name == "make")
        .expect("make signature");
    assert_eq!(
        make.ret_type,
        Some(TypeAnn::Array {
            element: Box::new(TypeAnn::Named("Item".to_string())),
            length: 2,
        })
    );
}

#[test]
fn explicit_export_block_captures_local_fn_signatures() {
    // An `export { ... }` block declares names; when an exported name
    // resolves to a module-LOCAL `fn`, its signature is captured in
    // `exported_fns` too — so a sibling module's call to that fn resolves
    // (with arity/type info) instead of staying undefined (E2003). An
    // exported name with no local `fn` (a re-exported symbol / const)
    // contributes a NAME only, no signature.
    let src = "export { foo, bar, aconst }\nfn foo() {}\nfn bar(x: i64) {}\n";
    let ast = parse(src).expect("parse");
    let ex = collect_module_exports("crate.x", &ast);
    assert_eq!(ex.exported, vec!["aconst", "bar", "foo"]);
    // Both local fns get signatures; `aconst` (no local fn) does not.
    assert_eq!(ex.exported_fns.len(), 2);
    assert_eq!(ex.exported_fns[0].name, "bar");
    assert_eq!(ex.exported_fns[0].param_types.len(), 1);
    assert_eq!(ex.exported_fns[1].name, "foo");
    assert!(ex.exported_fns[1].param_types.is_empty());
}

#[test]
fn explicit_exports_do_not_publish_unlisted_enum_types() {
    let ast = parse(
        "export { make }\nenum Color { Red(i64), Blue }\nfn make() -> Color { Color.Red(1) }\n",
    )
    .expect("parse");
    let ex = collect_module_exports("crate.defs", &ast);
    assert!(ex.exported_enums.is_empty());

    let public = parse("enum Color { Red(i64), Blue }\n").expect("parse");
    let ex = collect_module_exports("crate.defs", &public);
    assert_eq!(ex.exported_enums.len(), 1);
    assert_eq!(ex.exported_enums[0].name, "Color");
}

#[test]
fn module_block_form_exports_are_collected() {
    // A `module NAME { export fn f  fn f() {} }` block parses to a
    // transparent top-level `Node::Block`; its nested exports must be
    // collected (previously dropped, leaving the surface empty → every
    // cross-module call to `f` unresolved).
    let src = "module m {\n  export fn f\n  fn f(x: i64) -> i64 { x }\n}\n";
    let ast = parse(src).expect("parse");
    let ex = collect_module_exports("crate.m", &ast);
    assert_eq!(ex.exported, vec!["f"]);
    assert_eq!(ex.exported_fns.len(), 1);
    assert_eq!(ex.exported_fns[0].name, "f");
}

#[test]
fn lookup_imported_fn_searches_every_module() {
    // The cross-module Phase-B resolver needs to find `vec_new` by
    // name from any consumer file that issued `use std.vec`.  The
    // lookup walks every module in deterministic order.
    let vec_ast = parse("pub fn vec_new() -> i64 { 0 }").expect("parse");
    let io_ast = parse("pub fn stdout() -> i64 { 1 }").expect("parse");
    let table = build_module_table(&[
        ("std.vec".to_string(), &vec_ast),
        ("std.io".to_string(), &io_ast),
    ]);
    assert!(table.lookup_imported_fn("vec_new").is_some());
    assert!(table.lookup_imported_fn("stdout").is_some());
    assert!(table.lookup_imported_fn("not_a_fn").is_none());
}

#[test]
fn lookup_imported_fn_refuses_same_name_from_multiple_owners() {
    let a = parse("fn f(x: i64) -> i64 { x }").expect("parse");
    let b = parse("fn f(x: f64) -> f64 { x }").expect("parse");
    let table = build_module_table(&[("crate.a".into(), &a), ("crate.b".into(), &b)]);
    assert!(table.lookup_imported_fn("f").is_none());
}

#[test]
fn reinsert_is_last_write_wins() {
    let mut t = ModuleTable::new();
    t.insert(ModuleExports {
        module_path: "crate.a".into(),
        exported: vec!["old".into()],
        ..Default::default()
    });
    t.insert(ModuleExports {
        module_path: "crate.a".into(),
        exported: vec!["new".into()],
        ..Default::default()
    });
    assert!(t.resolves(&["crate".into(), "a".into()], "new"));
    assert!(!t.resolves(&["crate".into(), "a".into()], "old"));
}
