// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record with a field and a method of one name: `p.get()` calls the method, `p.get` reads the
//! field. A field without such a method keeps its short form `p.x()`.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test method_over_field_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "common/scope_rows.rs"]
mod scope_rows;

use common::project_parity::{Modules, assert_both, assert_build};
use common::project_parity::{check, eval_passes};
use libmind::ast::{Literal, Module, Node, TypeAnn};
use libmind::eval::lower::lower_to_ir;
use libmind::ir::Instr;
use scope_rows::values;

/// The method `get` gives the field and 1 more, `both` calls it from inside.
const DECLS: &str = "struct P { a: i64, get: i64 }\n\
    struct O { a: i64, p: P }\n\
    trait Get { fn get(self) -> i64 fn both(self) -> i64 }\n\
    impl Get for P { fn get(self) -> i64 { return self.get + 1; }\n\
    fn both(self) -> i64 { return self.get() * 100 + self.get; } }\n\
    fn mk(n: i64) -> P { return P { a: 5, get: n }; }\n\
    fn held(p: P) -> i64 { return p.get(); }\nfn lent(p: &P) -> i64 { return p.get(); }\n\
    struct Wide { get: i64 }\nfn wide_get(w: &Wide) -> i64 { return w.get + 2; }\n\
    struct Own { get: i64 }\ntrait Fixed { fn get(o: Self) -> i64 }\n\
    impl Fixed for Own { fn get(o: Self) -> i64 { return 23; } }\n";

#[test]
fn a_call_calls_the_method_and_a_name_reads_the_field() {
    values(
        DECLS,
        "
20 21 let p = mk(c); return p.get();
20 20 let p = mk(c); return p.get;
20 41 let p = mk(c); return p.get() + p.get;
20 2120 let p = mk(c); return p.both();
20 21 return mk(c).get();
20 21 return held(mk(c));
20 21 let p = mk(c); return lent(&p);
20 21 let o = O { a: 1, p: mk(c) }; return o.p.get();
20 21 let a: [P; 1] = [mk(c)]; return a[0].get();
20 43 let mut p = mk(c); p.get = p.get(); return p.get() + p.get;
20 63 let p = mk(c); let mut s: i64 = 0; for i in 0..3 { if i < 5 { s = s + p.get(); } } return s;
20 21 let p = mk(c); return match c { 20 => p.get(), _ => 0 };
// A plain function `wide_get` is the method `get` of `Wide` too.
20 22 let w = Wide { get: c }; return w.get();
// The parameter of a method of an impl may be `Self`.
20 24 let v = Own { get: c }; return v.get() + 1;
",
    );
}

/// The value has the type of the method and not that of the field.
#[test]
fn the_type_is_that_of_the_method() {
    values(
        "struct F { x: f64 }\nfn f_x(f: F) -> i64 { return 7; }\n\
         struct I { x: i64 }\nfn i_x(i: I) -> f64 { return 1.5; }\n\
         struct B { on: bool }\nfn b_on(b: B) -> i64 { return 9; }\n\
         struct U { n: u8 }\nfn u_n(u: U) -> i64 { return 300; }\n\
         struct V { n: i64 }\nfn v_n(v: V) -> u8 { return 200; }\n\
         struct W { n: i64 }\nfn w_n(w: W) -> u64 { return 18446744073709551615; }\n\
         struct S { name: String }\nfn s_name(s: S) -> i64 { return 5; }\n\
         struct N { name: i64 }\nfn n_name(n: N) -> String { return \"abcd\"; }\n\
         struct X { u: i64, v: i64 }\nstruct Y { v: i64, u: i64 }\nstruct Z { next: X }\n\
         fn z_next(z: Z) -> Y { return Y { v: 7, u: 9 }; }\n",
        "
20 27 let f = F { x: 2.5 }; return f.x() + c;
20 30 let i = I { x: c }; let r: f64 = i.x(); return (r * 20.0) as i64;
20 30 let i = I { x: c }; let r = i.x(); return (r * 20.0) as i64;
20 29 let b = B { on: true }; return b.on() + c;
3 303 let u = U { n: 3 }; return u.n() + c;
20 144 let v = V { n: c }; return (v.n() + v.n()) as i64;
20 1 let w = W { n: 1 }; if w.n() > 5 { return 1; } return 0;
20 1 let s = S { name: \"abc\" }; if s.name() == 5 { return 1; } return 0;
20 8 let s = S { name: \"abc\" }; return s.name() + s.name.len();
20 1 let n = N { name: c }; if n.name() == \"abcd\" { return 1; } return 0;
20 24 let n = N { name: c }; let t: String = n.name(); return t.len() + n.name;
20 7 let z = Z { next: X { u: 1, v: 2 } }; return z.next().v;
20 7 let z = Z { next: X { u: 1, v: 2 } }; let y = z.next(); return y.v;
",
    );
}

/// None of these functions is a method of `P`, so the call reads the field as before.
#[test]
fn another_function_does_not_hide_the_field() {
    for function in [
        "",
        "fn get(n: i64) -> i64 { return 7; }",
        "fn p_get(n: i64) -> i64 { return 7; }",
        "fn p_get(n: i32) -> i64 { return 7; }",
        "fn p_get(p: Q) -> i64 { return 7; }",
        "fn p_get(p: [P; 1]) -> i64 { return 7; }",
        "fn p_get(p: P, k: i64) -> i64 { return 7; }",
        "fn q_get(q: Q) -> i64 { return 7; }",
        "fn p_a(p: P) -> i64 { return 7; }",
    ] {
        values(
            &format!("struct P {{ a: i64, get: i64 }}\nstruct Q {{ get: i64 }}\n{function}\n"),
            "20 20 let p = P { a: 1, get: c }; return p.get();",
        );
    }
    // Nor does the result of such a function give the call its type.
    values(
        "struct X { u: i64, v: i64 }\nstruct Y { v: i64, u: i64 }\nstruct Z { next: X, n: i64 }\n\
         fn z_next(z: Z, k: i64) -> Y { return Y { v: 7, u: 9 }; }\n\
         fn z_n(z: Z, k: i64) -> u8 { return 7; }\n",
        "
20 2 let z = Z { next: X { u: 1, v: 2 }, n: c }; let y = z.next(); return y.v;
20 1000 let z = Z { next: X { u: 1, v: 2 }, n: 25 * c }; return (z.n() + z.n()) as i64;
",
    );
}

/// `mindc test` runs no trait, so the method is a plain function here.
#[test]
fn the_interpreter_and_the_build_agree() {
    let main = "struct P { get: i64 }\nfn p_get(p: P) -> i64 { return p.get + 1; }\n\
        struct R { get: String }\nfn r_get(r: &R) -> i64 { return 100; }\n\
        fn score() -> i64 { let p = P { get: 20 }; let r = R { get: \"abc\" };\n\
        return p.get() + p.get + r.get(); }";
    assert_both("one_file", main, &[], 141);
}

/// The method stands in another module, with the record.
#[test]
fn a_method_of_an_imported_record() {
    let record = "pub struct P { a: i64, get: i64, name: i64 }\n\
        pub fn mk(n: i64) -> P { return P { a: 5, get: n, name: 3 }; }\n";
    let main = "import rec;\nfn score() -> i64 { let p = rec.mk(20); return p.get() + p.get; }";
    let plain = format!("{record}pub fn p_get(p: P) -> i64 {{ return p.get + 1; }}\n");
    let modules: Modules = &[("rec", &plain)];
    assert_both("imported_function", main, modules, 41);
    // `mindc test` runs no trait: only the build has a value here.
    let method = format!(
        "{record}trait Get {{ fn get(self) -> i64 fn name(self) -> String fn half(self) -> f64 }}\n\
         impl Get for P {{ fn get(self) -> i64 {{ return self.get + 1; }}\n\
         fn name(self) -> String {{ return \"abcd\"; }}\n\
         fn half(self) -> f64 {{ return 2.5; }} }}\n"
    );
    let modules: Modules = &[("rec", &method)];
    assert_build("imported_trait", main, modules, 41);
    // The type of the result is known in the other module too.
    let main = "import rec;\nfn score() -> i64 { let p = rec.mk(20); let r: f64 = p.half();\n\
        if p.name() == \"abcd\" { return (r * 2.0) as i64; } return 1; }";
    assert_build("imported_trait_types", main, modules, 5);
    let listed = format!("export {{ P, mk }}\n{method}");
    let main = "import rec;\nfn score() -> i64 { let p = rec.mk(20); return p.get(); }";
    assert_build("imported_trait_listed", main, &[("rec", &listed)], 21);
}

/// The record `P` of the reader has the name of a record with a method in the other module.
#[test]
fn a_method_of_another_module_is_not_of_the_own_record() {
    let other = "struct P { get: i64 }\nfn p_get(p: P) -> i64 { return p.get + 1; }\n\
        pub fn one() -> i64 { let p = P { get: 0 }; return p_get(p); }\n";
    let modules: Modules = &[("rec", other)];
    for fields in ["get: i64", "a: i64, get: i64"] {
        let first = if fields.starts_with('a') {
            "a: 1, "
        } else {
            ""
        };
        let main = format!(
            "import rec;\nstruct P {{ {fields} }}\n\
             fn score() -> i64 {{ let q = rec.one(); let p = P {{ {first}get: 19 + q }}; return p.get(); }}"
        );
        assert_build(&format!("own_{}", first.len()), &main, modules, 20);
    }
}

fn parsed(source: &str) -> Module {
    libmind::parser::parse(source).expect("the source parses")
}

/// The names of the functions that `f` calls, in order.
fn calls(source: &str) -> Vec<String> {
    let mut module = parsed(source);
    let refused = libmind::eval::desugar_traits(&mut module, source, None);
    assert!(refused.is_empty(), "{refused:?}");
    let ir = lower_to_ir(&module).expect("the program lowers");
    let body = ir.instrs.iter().find_map(|instr| match instr {
        Instr::FnDef { name, body, .. } if name == "f" => Some(body),
        _ => None,
    });
    let called = body.expect("the function f").iter();
    let called = called.filter_map(|instr| match instr {
        Instr::Call { name, .. } => Some(name.clone()),
        _ => None,
    });
    called.collect()
}

/// A method that only gives back its field has the value of the field: the call stays the read of
/// the field, and the bytes of such a program stay the same.
#[test]
fn a_method_that_reads_its_field_makes_no_call() {
    let used = "fn f(p: P) -> i64 { return p.len(); }\n";
    let read = vec!["__mind_load_i64".to_string()];
    let method = vec!["p_len".to_string()];
    let p = "struct P { len: i64, other: i64 }\n";
    for (decls, want) in [
        ("", &read),
        ("fn p_len(p: P) -> i64 { return p.len; }\n", &read),
        ("fn p_len(p: &P) -> i64 { p.len }\n", &read),
        (
            "trait Len { fn len(self) -> i64 }\n\
             impl Len for P { fn len(self) -> i64 { return self.len; } }\n",
            &read,
        ),
        ("fn p_len(p: P) -> i64 { return p.other; }\n", &method),
        ("fn p_len(p: P) -> i64 { return p.len + 0; }\n", &method),
        ("fn p_len(p: P) -> i64 { p.len; return 1; }\n", &method),
        ("fn p_len(p: P) -> i32 { return p.len; }\n", &method),
    ] {
        assert_eq!(calls(&format!("{p}{decls}{used}")), *want, "{decls}");
    }
    // The text of std stands in front: a lone file that only imports it does not know `Vec`.
    let std_vec = include_str!("../std/vec.mind");
    assert_eq!(
        calls(&format!(
            "{std_vec}\nfn f(v: Vec) -> i64 {{ return v.len(); }}\n"
        )),
        read
    );
}

/// Each function of std with the name of a field of its record gives back that field: that is why
/// `v.len()` needs no call.
#[test]
fn a_function_of_std_with_the_name_of_a_field_reads_it() {
    let mut seen = Vec::new();
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/std");
    for entry in std::fs::read_dir(root).expect("the folder std") {
        let path = entry.expect("an entry").path();
        if path.extension().is_none_or(|ending| ending != "mind") {
            continue;
        }
        let module = parsed(&std::fs::read_to_string(&path).expect("a module of std"));
        let fields = module.items.iter().flat_map(|item| match item {
            Node::StructDef { name, fields, .. } => {
                fields.iter().map(|f| (name, &f.name)).collect::<Vec<_>>()
            }
            _ => Vec::new(),
        });
        for (owner, field) in fields {
            let name = format!("{}_{field}", owner.to_lowercase());
            for item in &module.items {
                let Node::FnDef(function, _) = item else {
                    continue;
                };
                let record = |ty: &TypeAnn| matches!(ty, TypeAnn::Named(n) if n == owner);
                if function.name != name || !matches!(&function.params[..], [p] if record(&p.ty)) {
                    continue;
                }
                let value = match &function.body[..] {
                    [Node::Return { value: Some(v), .. }] => v.as_ref(),
                    [v] => v,
                    _ => panic!("{name}: more than one statement"),
                };
                let reads = matches!(value, Node::FieldAccess { receiver, field: read, .. }
                    if read == field && matches!(&**receiver, Node::Lit(Literal::Ident(n), _)
                        if *n == function.params[0].name));
                assert!(reads, "{name} does not give back the field `{field}`");
                seen.push(name.clone());
            }
        }
    }
    for name in ["vec_len", "string_len", "map_len", "file_fd"] {
        assert!(seen.iter().any(|n| n == name), "{name} is not in {seen:?}");
    }
}

const HELD: &str = "pub struct P { a: i64, v: i64 }\npub struct Q { get: P }\n";
const TAKES_HELD: &str = "fn q_get(p: P) -> i64 { return p.v; }\n";

fn held(head: &str, binding: &str) -> String {
    format!(
        "{head}{TAKES_HELD}fn score() -> i64 {{\n    let q = Q {{ get: P {{ a: 1, v: 6 }} }}\n    \
         {binding} = q.get()\n    return x.v\n}}"
    )
}

/// `q.get()` reads the field `get`, a record: `q_get` takes another record and is not called.
#[test]
fn a_record_field_that_is_called_beside_a_function_of_another_record() {
    let util: Modules = &[("util", HELD)];
    for (stem, head, modules, binding) in [
        ("held_typed", HELD, &[] as Modules, "let x: P"),
        ("held_untyped", HELD, &[], "let x"),
        ("held_imported", "import util;\n", util, "let x: P"),
    ] {
        let main = held(head, binding);
        let (rc, log) = check(stem, &main, modules);
        assert_eq!(rc, 0, "{stem}: mindc check refused the program:\n{log}");
        assert_build(stem, &main, modules, 6);
    }
}

/// `mindc test` runs no function of the program as a method: it never gives another value.
#[test]
fn mindc_test_of_a_called_record_field_gives_no_other_value() {
    let main = held(HELD, "let x: P");
    let (ok, log) = eval_passes("held_test", &main, &[], 6);
    assert!(ok || log.contains("unknown method .get()"), "{log}");
}

/// The value of the call is the field: a record of another layout, or a number, is no `P`.
/// Known limit: a number of a variable or a field is taken as the address of a record, also by the
/// plain read `q.get`, so it gets no word here. The literal is refused.
#[test]
fn a_called_field_of_another_type_is_refused_as_the_record() {
    let literal = "struct P { a: i64, v: i64 }\n\
        fn score() -> i64 { let x: P = 5; return x.v; }\n";
    let (rc, log) = check("held_literal", literal, &[]);
    assert!(rc != 0 && log.contains("E2026"), "{log}");
    let other = held(
        "struct P { a: i64, v: i64 }\nstruct R { a: i64, v: string }\nstruct Q { get: R }\n",
        "let x: P",
    )
    .replace("get: P { a: 1, v: 6 }", "get: R { a: 1, v: \"s\" }");
    // The text of `R` is read as the number of `P`: the way out of its address is named.
    let (_, log) = check("held_other", &other, &[]);
    let named = log.contains("this is the type `R`") || log.contains("value_change");
    assert!(named, "silent:\n{log}");
}

/// The address of the record goes out as a number: the call is judged as the plain field read.
#[test]
fn a_called_record_field_as_a_number_is_judged_as_the_field() {
    for (stem, body) in [
        ("held_return", "return q.get"),
        ("held_bound", "let x: i64 = q.get\n    return x"),
    ] {
        let program = |body: &str| {
            format!(
                "{HELD}{TAKES_HELD}fn score() -> i64 {{\n    \
                 let q = Q {{ get: P {{ a: 1, v: 6 }} }}\n    {body}\n}}"
            )
        };
        let (plain, log) = check(stem, &program(body), &[]);
        assert!(plain != 0 || log.contains("warn: "), "{stem}:\n{log}");
        let called = program(&body.replace("q.get", "q.get()"));
        let (rc, log) = check(&format!("{stem}_called"), &called, &[]);
        assert_eq!(rc, plain, "{stem}: not as the field read:\n{log}");
        assert!(rc != 0 || log.contains("warn: "), "{stem}: silent:\n{log}");
    }
    let part = held(HELD, "let x: P").replace("return x.v", "return q.get().v");
    assert_build("held_part", &part, &[], 6);
}

/// A record of another layout given as the receiver: the call reads its field, and never in
/// silence.
#[test]
fn a_called_record_field_is_a_read_of_the_field() {
    let records = "struct P { a: i64, v: i64 }\nstruct Q { get: P }\nstruct R { n: i64 }\n";
    let main = format!(
        "{records}{TAKES_HELD}fn take(q: Q) -> i64 {{\n    let x: P = q.get()\n    return x.v\n}}\n\
         fn score() -> i64 {{\n    return take(R {{ n: 5 }})\n}}"
    );
    let (rc, log) = check("held_given", &main, &[]);
    assert!(rc != 0 || log.contains("warn: "), "silent:\n{log}");
}
