// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A signature in a `trait` ends with `;`, and what `mindc check` and `mindc fmt` do with it.

mod common;

use std::path::Path;
use std::process::Command;

const P: &str = "struct P {\n    a: i64,\n}\n\n";
const MAIN: &str = "\nfn main() -> i64 {\n    return 0;\n}\n";
const LOOSE: &[&str] = &["check", "--no-fmt", "--no-lint"];
/// The code of a call with a wrong number of arguments, for a function as for a method.
#[cfg(feature = "std-surface")]
const ARITY: &str = "E2005";

/// Run `mindc` with `args` on `src`, which is `t.mind` in a folder of its own.
fn mindc(name: &str, args: &[&str], src: &str) -> (bool, String) {
    let dir = common::scratch_dir(&format!("trait_signature_{name}"));
    std::fs::write(dir.join("t.mind"), src).unwrap();
    run(&dir, args, "t.mind")
}

fn run(dir: &Path, args: &[&str], path: &str) -> (bool, String) {
    let out = Command::new(common::require_mindc())
        .current_dir(dir)
        .args(args)
        .arg(path)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    (out.status.success(), text.into_owned())
}

fn accepted(name: &str, items: &str) {
    let (ok, out) = mindc(name, LOOSE, &format!("{P}{items}{MAIN}"));
    assert!(ok, "{items}\n{out}");
}

/// The first error is `code` at `at` (`line:column`; `items` starts at line 5).
fn refused(name: &str, items: &str, at: &str, code: &str) {
    let (ok, out) = mindc(name, LOOSE, &format!("{P}{items}{MAIN}"));
    let first = out.lines().find(|l| l.contains(": error")).unwrap_or("");
    let here = first.starts_with(&format!("t.mind:{at}:")) && first.contains(code);
    assert!(!ok && here, "{items}\nwant {code} at {at}\n{out}");
}

#[test]
fn a_signature_that_ends_with_a_semicolon_is_accepted() {
    accepted(
        "forms",
        "trait T {\n    fn get(p: P) -> i64 // c\n    ;\n    fn show(self, k: [i64; 4]);\n}\n\
         pub trait U { fn get(p: P, t: (i64, i64),) -> [i64; 2]; }\ntrait Empty { }\n",
    );
    accepted(
        "impl",
        "impl T for P {\n    fn get(q: P, v: i64) -> i64 {\n        return q.a + v;\n    }\n}\n\
         trait T {\n    fn get(p: P, k: i64) -> i64;\n}\n",
    );
}

#[test]
fn the_formatter_keeps_each_form() {
    let text = format!("{P}trait T {{\n    fn get(p: P) -> i64;\n    fn put(p: P);\n}}\n{MAIN}");
    let older = text.replace(";\n    fn put(p: P);", "\n    fn put(p: P)");
    assert_ne!(text, older);
    for (name, text) in [("canonical", &text), ("canonical_older", &older)] {
        // The plain check refuses a file that the formatter would change.
        let (ok, out) = mindc(name, &["check"], text);
        assert!(ok, "{out}");
        let dir = common::scratch_dir(name);
        let joined = text.replace("    fn", "  fn");
        assert_ne!(*text, joined);
        std::fs::write(dir.join("t.mind"), joined).unwrap();
        let (ok, out) = run(&dir, &["fmt"], "t.mind");
        assert!(ok, "{out}");
        assert_eq!(std::fs::read_to_string(dir.join("t.mind")).unwrap(), *text);
    }
}

#[test]
fn a_signature_with_no_parameter_is_refused() {
    refused(
        "none",
        "trait T {\n    fn zero() -> i64;\n}\n",
        "6:5",
        "E1105",
    );
    refused(
        "none_second",
        "trait T {\n    fn get(p: P) -> i64;\n    // fn old();\n    fn zero(\n    );\n}\n",
        "8:5",
        "E1105",
    );
}

#[test]
fn a_second_signature_of_one_name_is_refused_at_its_name() {
    refused(
        "twice",
        "trait T {\n    fn get(p: P) -> i64;\n    fn get(p: P, k: i64);\n}\n",
        "7:8",
        "E2720",
    );
    accepted(
        "two_lists",
        "trait T { fn get(p: P) -> i64; }\ntrait U { fn get(p: P) -> i64; }\n\
         fn get(p: P) -> i64 {\n    return p.a;\n}\n",
    );
}

#[test]
fn a_function_of_an_impl_has_the_types_of_its_signature() {
    let one = |signature: &str, function: &str| {
        format!(
            "trait T {{\n    fn get{signature};\n}}\nimpl T for P {{\n    fn get{function} {{\n        return 5;\n    }}\n}}\n"
        )
    };
    let sig = "(p: P, k: i64) -> i64";
    // The type that differs is the place; a wrong number of parameters is at the function.
    refused(
        "result",
        &one(sig, "(p: P, k: i64) -> i32"),
        "9:29",
        "E2001",
    );
    refused(
        "parameter",
        &one(sig, "(p: P, k: bool) -> i64"),
        "9:21",
        "E2001",
    );
    refused(
        "nested",
        &one("(p: P, k: [u8; 4])", "(p: P, k: [u8; 5])"),
        "9:21",
        "E2001",
    );
    refused(
        "receiver",
        &one(sig, "(p: i64, k: i64) -> i64"),
        "9:15",
        "E2001",
    );
    refused("count", &one(sig, "(p: P) -> i64"), "9:5", "E2001");
    refused("no_receiver", &one(sig, "() -> i64"), "9:5", "E2001");
    refused("no_result", &one(sig, "(p: P, k: i64)"), "9:5", "E2001");
    refused(
        "comment",
        &one(sig, "(p: P, k: // a: b\n  bool) -> i64"),
        "10:3",
        "E2001",
    );
}

#[test]
fn another_way_to_write_a_type_is_the_same_type() {
    accepted(
        "alias",
        "type Num = i64;\ntrait T {\n    fn add(p: P, k: Num, v: Vec<Num>) -> Num;\n}\n\
         impl T for P {\n    fn add(p: P, k: i64, v: Vec<i64>) -> i64 {\n        return k;\n    }\n}\n",
    );
    accepted(
        "self_type",
        "trait T {\n    fn twin(self, o: Self) -> Self;\n}\n\
         impl T for P {\n    fn twin(self, o: P) -> P {\n        return o;\n    }\n}\n",
    );
    // The receiver has the type of the `impl`, whatever type the signature names there.
    accepted(
        "receiver_type",
        "struct Q {\n    a: i64,\n}\ntrait T {\n    fn get(p: P, o: P) -> i64;\n}\n\
         impl T for Q {\n    fn get(p: Q, o: P) -> i64 {\n        return o.a;\n    }\n}\n",
    );
    let dims = |size: &str| {
        format!(
            "const N: i64 = 2 * 2;\ntrait T {{\n    fn sum(p: P, t: Tensor<f64, [N]>) -> unit;\n}}\n\
             impl T for P {{\n    fn sum(p: P, t: Tensor<f64, [{size}]>) {{\n    }}\n}}\n"
        )
    };
    accepted("size", &dims("4"));
    // The name of a constant stands for its value, also through another constant.
    accepted("size_chain", &format!("{}const M: i64 = N;\n", dims("M")));
    // A size that this module can not compute refuses nothing.
    accepted("size_unknown", &dims("other"));
    // A tensor with no axis is its element type.
    let scalar = |found: &str| {
        format!(
            "type D = f64;\ntrait T {{\n    fn t(p: P, k: Vec<Tensor<D, []>>) -> Tensor<f64, []>;\n}}\n\
             impl T for P {{\n    fn t(p: P, k: Vec<f64>) -> {found} {{\n        return 1.0;\n    }}\n}}\n"
        )
    };
    accepted("no_axis", &scalar("f64"));
    let alias = "type Num = i64;\ntrait T {\n    fn get(p: P) -> Num;\n}\n\
                 impl T for P {\n    fn get(p: P) -> i32 {\n        return 5;\n    }\n}\n";
    refused("alias_result", alias, "10:21", "E2001");
    refused("one_axis", &scalar("Tensor<f64, [1]>"), "10:32", "E2001");
    refused("other_size", &dims("5"), "10:21", "E2001");
}

#[test]
fn one_signature_without_the_semicolon_beside_one_with_it_is_refused() {
    let first = "trait T {\n    fn a(p: P) -> i64 // c\n    fn b(p: P) -> i64;\n}\n";
    refused("mixed_first", first, "6:22", "E1103");
    let last = "trait T {\n    fn a(p: P) -> i64;\n    fn b(p: P)\n}\n";
    refused("mixed_last", last, "7:15", "E1103");
}

#[test]
fn a_type_that_the_module_does_not_know_is_refused_in_a_signature() {
    refused(
        "qualified",
        "trait T {\n    fn get(p: P, k: defs.No);\n}\n",
        "6:18",
        "E2002",
    );
    refused(
        "too_wide",
        "trait T {\n    fn get(p: P) -> i128;\n}\n",
        "6:5",
        "E2002",
    );
}

/// A `trait` with no `;` at all is read as before where the function has the types of the
/// signature, also where the two are written in another way. A real difference is refused.
#[test]
fn a_trait_in_the_older_form_is_read_as_before() {
    accepted(
        "older",
        "trait T {\n    fn get(p: P) -> i64\n    fn get(p: P) -> i64\n    fn zero()\n}\n\
         trait U {\n    fn five(p: P) -> i64\n}\nimpl U for P {\n    fn five(p: P) -> i64 {\n        \
         return 5;\n    }\n}\n",
    );
    accepted(
        "older_size",
        "const N: i64 = 2 * 2;\ntrait T {\n    fn sum(p: P, t: Tensor<f64, [N]>) -> unit\n}\n\
         impl T for P {\n    fn sum(p: P, t: Tensor<f64, [4]>) {\n    }\n}\n",
    );
    let (ok, out) = mindc(
        "older_result",
        LOOSE,
        &format!(
            "{P}trait U {{\n    fn five(p: P) -> i64\n}}\nimpl U for P {{\n    fn five(p: P) -> i32 {{\n        \
             return 5;\n    }}\n}}\n{MAIN}"
        ),
    );
    let said = "differs from the method of the trait";
    assert!(!ok && out.contains("E2001") && out.contains(said), "{out}");
}

/// A `trait` is an item: its form with `;` is not taken in the body of a function.
#[test]
fn a_trait_in_a_body_stays_refused() {
    let body = "trait T {\n        fn get(p: i64) -> i64;\n    }\n    return 0;\n}\n";
    for (name, head) in [
        ("body", "fn f() -> i64 {\n    "),
        ("unit", "fn f() {\n    "),
    ] {
        let (ok, out) = mindc(name, LOOSE, &format!("{head}{body}{MAIN}"));
        assert!(!ok && out.contains("t.mind:3:30:"), "{out}");
    }
}

/// The receiver is the first parameter and no argument.
#[cfg(feature = "std-surface")]
#[test]
fn a_method_call_has_the_number_of_arguments_of_its_function() {
    let one = |semi: &str, call: &str| {
        format!(
            "trait T {{\n    fn g(p: P, k: i64) -> i64{semi}\n}}\nimpl T for P {{\n    fn g(p: P, k: i64) -> i64 {{\n        \
             return k;\n    }}\n}}\nfn mk() -> P {{\n    return P {{ a: 1 }};\n}}\nfn f(p: P) -> i64 {{\n    return {call};\n}}\n"
        )
    };
    for (form, semi) in [("text", ";"), ("older", "")] {
        accepted(&format!("one_{form}"), &one(semi, "p.g(p.g(4))"));
        for (name, call) in [
            ("none", "p.g()"),
            ("two", "p.g(4, 5)"),
            ("result", "mk().g()"),
        ] {
            refused(&format!("{name}_{form}"), &one(semi, call), "17:12", ARITY);
        }
    }
}

/// The faults of an imported module stop the check of the project and its build.
#[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
#[test]
fn a_fault_in_an_imported_module_is_refused() {
    let dir = common::scratch_dir("trait_signature_imported");
    std::fs::create_dir_all(dir.join("src")).unwrap();
    let toml = "[package]\nname = \"p\"\nversion = \"1.0.0\"\nedition = \"2026\"\n";
    std::fs::write(dir.join("Mind.toml"), toml).unwrap();
    let main = "import defs;\n\nfn main() -> i64 {\n    return defs.five();\n}\n";
    std::fs::write(dir.join("src/main.mind"), main).unwrap();
    let rest = "impl T for P { fn get(p: P) -> i64 { return p.a; } }\n\
                pub fn five() -> i64 { return 5; }\n";
    let judge = |signatures: &str| {
        let defs = format!("pub struct P {{ a: i64 }}\ntrait T {{ {signatures} }}\n{rest}");
        std::fs::write(dir.join("src/defs.mind"), defs).unwrap();
        let build = ["build", "--backend", "mlir", "--no-cache", "--out", "x"];
        let built = Command::new(common::require_mindc())
            .current_dir(&dir)
            .args(build)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&built.stderr).into_owned();
        (run(&dir, LOOSE, "."), (built.status.success(), text))
    };
    let (check, build) = judge("fn get(p: P) -> i64;");
    assert!(check.0 && build.0, "{}\n{}", check.1, build.1);
    for (signatures, code) in [
        ("fn get(p: P) -> i64; fn get(p: P) -> i64;", "E2720"),
        ("fn get(p: P) -> i32;", "E2001"),
        ("fn get() -> i64;", "E1105"),
    ] {
        let (check, build) = judge(signatures);
        assert!(
            !check.0 && check.1.contains(code),
            "{signatures}\n{}",
            check.1
        );
        assert!(
            !build.0 && build.1.contains(code),
            "{signatures}\n{}",
            build.1
        );
    }
}

/// A method of the `impl` of an imported module has the number of arguments of its function.
#[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
#[test]
fn a_method_of_an_imported_impl_has_the_number_of_arguments_of_its_function() {
    let dir = common::scratch_dir("trait_signature_imported_method");
    std::fs::create_dir_all(dir.join("src")).unwrap();
    let toml = "[package]\nname = \"p\"\nversion = \"1.0.0\"\nedition = \"2026\"\n";
    std::fs::write(dir.join("Mind.toml"), toml).unwrap();
    let judge = |export: &str, semi: &str, call: &str| {
        let defs = format!(
            "{export}pub struct P {{ a: i64, }}\ntrait T {{ fn g(p: P, k: i64) -> i64{semi} }}\n\
             impl T for P {{ fn g(p: P, k: i64) -> i64 {{ return p.a * 10 + k; }} }}\n\
             pub fn mk(n: i64) -> P {{ return P {{ a: n }}; }}\n"
        );
        std::fs::write(dir.join("src/defs.mind"), defs).unwrap();
        let main = format!(
            "import defs;\n\nfn main() -> i64 {{\n    let p = defs.mk(2);\n    return {call};\n}}\n"
        );
        std::fs::write(dir.join("src/main.mind"), main).unwrap();
        let _ = std::fs::remove_file(dir.join("x"));
        let build = ["build", "--backend", "mlir", "--no-cache", "--out", "x"];
        let built = Command::new(common::require_mindc())
            .current_dir(&dir)
            .args(build)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&built.stderr).into_owned();
        (run(&dir, LOOSE, "."), (built.status.success(), text))
    };
    // A module that names its exports gives a method with the record or with a function of it.
    for export in ["", "export { P, mk }\n", "export { mk }\n"] {
        for semi in [";", ""] {
            let (check, build) = judge(export, semi, "p.g(3)");
            assert!(check.0 && build.0, "{export}{}\n{}", check.1, build.1);
            let ran = Command::new(dir.join("x")).status().unwrap();
            assert_eq!(ran.code(), Some(23), "{export}{semi}");
            for call in ["p.g()", "p.g(3, 99)", "defs.mk(2).g()"] {
                let (check, build) = judge(export, semi, call);
                assert!(
                    !check.0 && check.1.contains(ARITY),
                    "{export}{semi} {call}\n{}",
                    check.1
                );
                assert!(
                    !build.0 && build.1.contains(ARITY),
                    "{export}{semi} {call}\n{}",
                    build.1
                );
            }
        }
    }
}
