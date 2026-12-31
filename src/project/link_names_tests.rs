// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use super::super::link::LinkedUnitScope;
use super::*;
use crate::ast::Span;

/// Open a unit of `sources` that links `closure`; the scope ends the unit.
fn unit(sources: &[(&str, &str)], closure: &[&'static str]) -> LinkedUnitScope {
    let scope = LinkedUnitScope::open();
    let sources = sources.iter().map(|(m, t)| (m.to_string(), *t));
    open(sources, &closure.iter().copied().collect());
    scope
}

/// The symbol of the bare call `written`, as `f(0)`, in `crate` beside `crate.util`.
fn meant(main: &str, util: &str, written: &str, closure: &[&'static str]) -> String {
    let name = written.split('(').next().expect("a call");
    let text = format!("{main}fn main() -> i64 {{ return {written}; }}\n");
    let _unit = unit(&[("crate", text.as_str()), ("crate.util", util)], closure);
    callees(&text, name).remove(0)
}

/// The symbols of the calls of `name` in `text`, compiled as the module `crate`.
fn callees(text: &str, name: &str) -> Vec<String> {
    let module = crate::parser::parse(text).expect("parse");
    let _file = FileScope::install(&module);
    let mut spans: Vec<Span> = Vec::new();
    for item in &module.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            if let Node::Call { callee, span, .. } = node {
                if callee == name {
                    spans.push(*span);
                }
            }
        });
    }
    assert!(!spans.is_empty(), "no call of {name}");
    let symbol = |span| call(name.to_string(), name, span);
    spans.into_iter().map(symbol).collect()
}

#[test]
fn a_unit_without_a_contested_name_changes_nothing() {
    let _unit = unit(&[("crate", "fn helper() -> i64 { return 1; }")], &[]);
    assert!(!contested_unit());
    assert_eq!(runtime_call("print_bytes".into()), "print_bytes");
    assert!(runtime_defines().is_empty());
}

#[test]
fn outside_a_unit_nothing_is_contested() {
    open(
        [(
            String::new(),
            "fn print_bytes(a: i64, n: i64) -> i64 { return 0; }",
        )],
        &BTreeSet::new(),
    );
    assert!(!contested_unit());
}

#[test]
fn the_runtime_yields_a_contested_name_and_no_other() {
    let own = "fn print_bytes(a: i64, n: i64) -> i64 { return 0; }";
    let _unit = unit(&[("crate", own)], &[]);
    assert_eq!(runtime_call("print_bytes".into()), "__mind_rt_print_bytes");
    assert_eq!(runtime_call("vec_len".into()), "vec_len");
    assert_eq!(
        runtime_defines(),
        ["-Dprint_bytes=__mind_rt_print_bytes".to_string()]
    );
}

#[test]
fn a_std_object_renames_its_contested_symbols() {
    let own = "pub fn sha256(a: i64) -> i64 { return 0; }\nfn is_dir_fd() -> i64 { return 0; }";
    let _unit = unit(&[("crate", own)], &["std.hkdf", "std.sha256"]);
    let text = "func.func private @sha256(i64, i64, i64) -> i64\n\
                llvm.func @is_dir_fd(i64) -> i64\n\
                func.func @hmac_sha256() -> i64 {\n\
                  %0 = func.call @sha256(%a, %b, %c) : (i64, i64, i64) -> i64\n\
                  %1 = llvm.call @is_dir_fd(%0) : (i64) -> i64\n\
                }\n";
    assert_eq!(std_objects_yield(text.into()), text, "a program object");
    let _std = StdObjects::enter();
    let got = std_objects_yield(text.into());
    assert_eq!(got.matches("@mind.std.sha256(").count(), 2, "{got}");
    assert_eq!(got.matches("@__mind_rt_is_dir_fd(").count(), 2, "{got}");
    assert!(got.contains("func.func @hmac_sha256("), "{got}");
}

#[test]
fn a_std_object_finds_a_contested_function_of_std_vec_in_the_runtime() {
    let own = "fn vec_push(a: i64) -> i64 { return 0; }";
    let _unit = unit(&[("crate", own)], &["std.toml"]);
    let _std = StdObjects::enter();
    let text = "func.func private @vec_push(i64, i64) -> i64\n";
    let got = std_objects_yield(text.into());
    assert_eq!(got, text.replace("@vec_push", "@__mind_rt_vec_push"));
}

#[test]
fn an_import_names_the_module_with_that_end_of_its_path() {
    let util = "pub fn sha256(a: i64, n: i64, o: i64) -> i64 { return 42; }";
    let text = "import std.sha256;\nimport util;\n\
                fn f() -> i64 { return util.sha256(0, 0, 0) + std.sha256.sha256(0, 0, 0); }";
    let sources = [("crate.src.main", text), ("crate.src.util", util)];
    let _unit = unit(&sources, &["std.sha256"]);
    assert_eq!(callees(text, "sha256"), ["sha256", "mind.std.sha256"]);
}

#[test]
fn a_shipped_module_as_the_entry_contests_nothing() {
    let vec = crate::project::stdlib::std_source("std.vec").expect("std.vec");
    let _unit = unit(&[("", vec)], &[]);
    assert!(!contested_unit());
}

#[test]
fn a_call_means_the_function_of_its_file() {
    let text = "fn vec_len(x: i64) -> i64 { return x; }\nfn f() -> i64 { return vec_len(1); }";
    let _unit = unit(&[("crate", text)], &[]);
    assert_eq!(callees(text, "vec_len"), ["vec_len"]);
}

/// An `i64` can hold a handle, so the type of a name does not decide against std. A written
/// number is no handle.
#[test]
fn a_function_that_no_import_brings_does_not_stand_before_std() {
    let other = "pub fn vec_len(x: i64) -> i64 { return x; }";
    let text = "fn f(v: Vec<i64>, n: i64) -> i64 { return vec_len(v) + vec_len(n); }";
    let _unit = unit(&[("crate", text), ("crate.a", other)], &[]);
    let std = "__mind_rt_vec_len";
    assert_eq!(callees(text, "vec_len"), [std, std]);
}

#[test]
fn a_written_number_for_a_handle_means_the_function_that_another_file_gives() {
    for number in ["41", "-41", "(41)", "40 + 1"] {
        let call = format!("vec_len({number})");
        let given = "pub fn vec_len(x: i64) -> i64 { return x; }";
        assert_eq!(meant("", given, &call, &[]), "vec_len", "{number}");
        // Std takes no number: a function without `pub` answers it too.
        let kept = "fn vec_len(x: i64) -> i64 { return x; }";
        assert_eq!(meant("", kept, &call, &[]), "vec_len", "{number}");
    }
}

#[test]
fn an_imported_function_of_the_program_is_meant_also_when_a_type_differs() {
    let other = "pub fn vec_len(x: i64) -> i64 { return x; }";
    let text = "import a;\nfn f(v: Vec<i64>) -> i64 { return vec_len(41) + vec_len(v); }";
    let _unit = unit(&[("crate", text), ("crate.a", other)], &[]);
    assert_eq!(callees(text, "vec_len"), ["vec_len", "vec_len"]);
}

#[test]
fn a_private_function_of_another_file_is_not_meant() {
    let other = "fn vec_len(x: i64) -> i64 { return x; }";
    let text = "fn f(v: Vec<i64>) -> i64 { return vec_len(v); }";
    let _unit = unit(&[("crate", text), ("crate.a", other)], &[]);
    assert_eq!(callees(text, "vec_len"), ["__mind_rt_vec_len"]);
}

#[test]
fn a_contested_posix_function_keeps_its_link_name() {
    let other = "pub fn close(x: i64) -> i64 { return x; }";
    let text = "import std.posix;\nfn f() -> i64 { return close(3); }";
    let _unit = unit(&[("crate", text), ("crate.a", other)], &["std.posix"]);
    assert_eq!(callees(text, "close"), ["mind_posix_close"]);
}

#[test]
fn a_method_of_a_string_means_the_runtime_and_one_of_a_struct_the_program() {
    let own = "struct Print { v: i64 }\ntrait T { fn bytes(self) -> i64 }\n\
               impl T for Print { fn bytes(self) -> i64 { return self.v; } }\n\
               fn string_len(s: i64) -> i64 { return 9; }";
    let _unit = unit(&[("crate", own)], &[]);
    assert!(contested_unit());
    assert_eq!(method_call("print_bytes".into(), "Print"), "print_bytes");
    assert_eq!(
        method_call("string_len".into(), "String"),
        "__mind_rt_string_len"
    );
}

/// The programs of a bare call beside another file with a function of the name. `main`, the
/// function of `util`, and the symbol that the call means.
#[test]
fn a_bare_call_means_the_module_that_the_file_imports() {
    const OWN: &str = "fn string_push_capacity(v: i64, w: i64) -> i64 { return 77; }\n";
    let public = format!("pub {OWN}");
    let public = public.as_str();
    let (program, std) = ("string_push_capacity", "__mind_rt_string_push_capacity");
    let table = [
        // The function without `pub` of another module is not the one of the imported std module.
        ("import std.string;\nimport util;\n", OWN, std),
        // A public one of the only import that gives it.
        ("import util;\n", public, program),
        // The file names the item, with or without `pub`.
        (
            "import std.string;\nuse util.string_push_capacity;\n",
            public,
            program,
        ),
        (
            "import std.string;\nuse util.string_push_capacity;\n",
            OWN,
            program,
        ),
        // Two modules give it: the function of the program.
        ("import std.string;\nimport util;\n", public, program),
        // A function without `pub` never answers for a name that std gives with no import.
        ("import util;\n", OWN, std),
        ("", OWN, std),
    ];
    for (main, util, want) in table {
        let got = meant(main, util, "string_push_capacity(0, 0)", &[]);
        assert_eq!(got, want, "{main}{util}");
    }
    // Std does not take a call with another number of arguments: the function of the program
    // does, also without `pub`.
    let one = "fn string_push_capacity(v: i64) -> i64 { return 77; }\n";
    for main in ["import std.string;\nimport util;\n", "import util;\n", ""] {
        let got = meant(main, one, "string_push_capacity(0)", &[]);
        assert_eq!(got, program, "{main}");
    }
    let own = format!("import std.string;\nimport util;\n{OWN}");
    let got = meant(&own, public, "string_push_capacity(0, 0)", &[]);
    assert_eq!(got, program);
}

#[test]
fn a_private_function_is_meant_where_std_gives_no_such_name() {
    let util = "fn sha256(x: i64, y: i64, z: i64) -> i64 { return x; }";
    let (closure, call) = (["std.sha256"], "sha256(0, 0, 0)");
    // The file imports no std module that gives the name.
    assert_eq!(meant("import util;\n", util, call, &closure), "sha256");
    let both = "import util;\nimport std.sha256;\n";
    assert_eq!(meant(both, util, call, &closure), "mind.std.sha256");
}

#[test]
fn a_function_that_the_runtime_got_late_does_not_hide_one_of_the_program() {
    let util = "pub fn vec_zeroed(n: i64) -> i64 { return n; }";
    assert_eq!(meant("", util, "vec_zeroed(0)", &[]), "vec_zeroed");
}

#[test]
fn an_import_of_another_item_does_not_bring_the_name() {
    let util = "pub fn string_push_capacity(v: i64, w: i64) -> i64 { return 77; }\n\
                pub fn other() -> i64 { return 1; }";
    let text = "import std.string;\nuse util.other;\n\
                fn f() -> i64 { return string_push_capacity(1, 2); }";
    let _unit = unit(&[("crate", text), ("crate.util", util)], &[]);
    let got = callees(text, "string_push_capacity");
    assert_eq!(got, ["__mind_rt_string_push_capacity"]);
}

#[test]
fn an_extern_function_of_the_file_is_meant() {
    let main = "extern \"C\" { fn vec_len(v: i64) -> i64 }\nimport util;\n";
    let util = "pub fn vec_len(v: i64) -> i64 { return 77; }";
    assert_eq!(meant(main, util, "vec_len(0)", &[]), "vec_len");
}

#[test]
fn a_std_module_that_the_project_supplies_keeps_its_symbols() {
    let main = "import std.vec;\nfn main() -> i64 { return vec_len(0); }";
    let vec = "pub fn vec_len(v: i64) -> i64 { return 77; }";
    let _unit = unit(&[("crate", main), ("crate.std.vec", vec)], &[]);
    assert!(!contested_unit());
}

#[test]
fn a_method_of_an_own_vec_means_the_program_and_one_of_an_array_the_runtime() {
    let text = "struct Vec { v: i64 }\ntrait L { fn len(self) -> i64 }\n\
                impl L for Vec { fn len(self) -> i64 { return 9; } }";
    let _unit = unit(&[("crate", text)], &[]);
    assert!(contested_unit());
    let _file = FileScope::install(&crate::parser::parse(text).expect("parse"));
    assert_eq!(method_call("vec_len".into(), "Vec"), "vec_len");
    assert_eq!(method_call("vec_len".into(), "vec"), "__mind_rt_vec_len");
}

#[test]
fn a_bare_call_that_means_std_is_no_reference_to_a_private_function() {
    use super::super::private_linkage::{LinkSurface, plan};
    let own = "fn string_len(s: String) -> i64 { return 40; }";
    let main = "fn f(s: String) -> i64 { return string_len(s); }";
    let sources = [("crate", main), ("crate.a", own), ("crate.b", own)];
    let native = BTreeSet::new();
    let internal = || {
        let sources = sources.iter().map(|(m, t)| (std::path::Path::new(*m), *t));
        plan(sources, &LinkSurface::executable(Some(&native))).len()
    };
    // Without the names of a unit the call may mean each of the two: both stay global.
    assert_eq!(internal(), 0);
    let _unit = unit(&sources, &[]);
    assert_eq!(internal(), 2);
}

/// A qualified call of a `std.posix` name means std, behind an alias and with the whole path
/// too; the bare name means the function of the file. Red when `resolve` skips the qualifier.
#[test]
fn a_call_behind_a_std_module_means_std_by_alias_and_whole_path() {
    let own = "fn umask(m: i64) -> i64 { return m; }\n";
    for (import, qualifier) in [("std.posix as p", "p"), ("std.posix", "std.posix")] {
        let text = format!(
            "import {import};\n{own}fn f() -> i64 {{ return {qualifier}.umask(1) + umask(2); }}"
        );
        let _unit = unit(&[("crate", text.as_str())], &["std.posix"]);
        let got = callees(&text, "umask");
        assert_eq!(got, ["mind_posix_umask", "umask"], "{qualifier}");
    }
}

/// `std.vec` only declares `vec_len`: a call behind it means the runtime. Red when `member`
/// does not look at std.
#[test]
fn a_call_behind_std_of_a_runtime_name_means_the_runtime() {
    let text = "import std.vec;\nfn vec_len(x: i64) -> i64 { return x; }\n\
                fn f(v: Vec<i64>) -> i64 { return vec.vec_len(v) + vec_len(1); }";
    let _unit = unit(&[("crate", text)], &[]);
    let got = callees(text, "vec_len");
    assert_eq!(got, ["__mind_rt_vec_len", "vec_len"]);
}

/// Nothing changes for a call behind a module of the program. Red when a contested name
/// behind any module means std.
#[test]
fn a_call_behind_a_module_of_the_program_stays() {
    let util = "pub fn umask(m: i64) -> i64 { return m; }";
    let text = "import std.posix;\nimport util;\nfn f() -> i64 { return util.umask(1); }";
    let sources = [("crate", text), ("crate.util", util)];
    let _unit = unit(&sources, &["std.posix"]);
    assert_eq!(callees(text, "umask"), ["umask"]);
}

/// The definition and the bare calls of a file's own `umask` keep the name, also when its
/// export list leaves it out; a file without one still gets the link name of std. The first
/// row is red when `kept_own` is always false, the second when it is always true.
#[cfg(feature = "cross-module-imports")]
#[test]
fn an_own_function_that_is_not_exported_has_no_link_name_of_std_posix() {
    use crate::project::active_module_table as table;
    use crate::project::module_table::build_module_table;
    let std = crate::project::stdlib::std_source("std.posix").expect("std.posix");
    let own = "import std.posix;\nexport { f }\nfn umask(m: i64) -> i64 { return m; }\n\
               fn f() -> i64 { return umask(1); }";
    let other = "import std.posix;\nfn g() -> i64 { return umask(1); }";
    let parsed = [
        ("std.posix", std),
        ("crate.own", own),
        ("crate.other", other),
    ]
    .map(|(path, text)| (path, crate::parser::parse(text).expect("parse")));
    let refs: Vec<_> = parsed.iter().map(|(p, m)| (p.to_string(), m)).collect();
    let _table = table::Guard::install(build_module_table(&refs));
    let rows = ["umask", "mind_posix_umask"];
    for ((path, module), want) in parsed[1..].iter().zip(rows) {
        let _file = table::FileScopeGuard::install(module);
        assert_eq!(table::link_name(Some(path), "umask"), want, "{path}");
    }
}

/// A call in a constant of another module is lowered where the constant is read. No line of the
/// reader holds it, and it is not a call that the compiler makes.
#[test]
fn a_call_in_a_constant_of_another_module_means_the_function_of_its_file() {
    let rates = "fn string_len(x: i64) -> i64 { let y: i64 = x * 2; return y; }\n\
                 const BASE: i64 = string_len(20);";
    let main = "import rates;\nfn f() -> i64 { return rates.BASE; }";
    let _unit = unit(&[("crate", main), ("crate.rates", rates)], &[]);
    let written = crate::parser::parse(rates).expect("parse");
    let mut spans: Vec<Span> = Vec::new();
    for item in &written.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            if let Node::Call { span, .. } = node {
                spans.push(*span);
            }
        });
    }
    let module = crate::parser::parse(main).expect("parse");
    let _file = FileScope::install(&module);
    let symbol = |span| call("string_len".to_string(), "string_len", span);
    assert_eq!(symbol(spans[0]), "string_len");
    // A call that no file holds is one that the compiler makes.
    assert_eq!(symbol(Span::new(0, 1)), "__mind_rt_string_len");
}

/// A check without types finds the names with the first question. Here it comes from the middle of a
/// parse: `side` is an import and a local, and the local holds what a function of another file gives.
/// That parse reads all files. The tree of the outer file and the names are those of an early opening.
// Mutants: the late names are found without `ModuleGuard::none`: `pick` is that of `asks` then, `Mode`
// a number, and `Mode.A` the variant, so the constant calls std. The guard does not give the module
// back: nobody knows then which `r_make` the file means.
#[test]
fn names_that_a_parse_asks_for_are_those_of_an_early_opening() {
    use crate::project::link::names_wait;
    use crate::project::single_file_scope::{install_for_check, shared_names};
    let asks = "import side;\nstruct R {\n    a: i64,\n}\n\
        trait Makes {\n    fn make(a: i64) -> i64;\n}\n\
        impl Makes for R {\n    fn make(a: i64) -> i64 {\n        return a;\n    }\n}\n\
        fn pick(a: i64) -> i64 {\n    return a;\n}\n\
        fn f(n: i64) -> i64 {\n    let side = eprint_bytes(n, n);\n    return side.len();\n}\n\
        fn g(n: i64) -> i64 {\n    let side = r_make(n);\n    return side.len();\n}\n";
    let side = "pub fn len() -> i64 {\n    return 7;\n}\n\
        fn eprint_bytes(a: i64, n: i64) -> i64 {\n    return a - n;\n}\n";
    let other = "pub fn pick(a: i64) -> string {\n    return \"text\";\n}\n\
        pub fn r_make(a: i64) -> string {\n    return \"text\";\n}\n\
        pub fn vec_len(x: Inner) -> i64 {\n    return x.a;\n}\n";
    let holds = "enum Mode {\n    A,\n    B,\n}\nstruct Inner {\n    a: i64,\n}\n\
        struct Outer {\n    A: Inner,\n}\n\
        const K: i64 = if 1 < 2 {\n    let Mode = pick(1);\n    vec_len(Mode.A)\n} else {\n    0\n};\n";
    let files = [
        ("asks", asks),
        ("side", side),
        ("other", other),
        ("holds", holds),
    ];
    let files = files.map(|(name, text)| (format!("late/{name}.mind").into(), text.to_string()));
    let opened = |types: bool| {
        let _shared = install_for_check(&files, types).expect("a folder");
        assert_eq!(names_wait(), !types);
        let names = shared_names(&files);
        let _name = names(&files[0].0);
        let tree = crate::parser::parse(&files[0].1).expect("it parses");
        assert!(!names_wait(), "the parse has asked");
        let names = active().expect("contested names");
        assert_eq!(
            names.in_constants.len(),
            1,
            "the constant calls the program"
        );
        (tree, format!("{names:?}"))
    };
    let (early, late) = (opened(true), opened(false));
    assert_eq!(late.0, early.0, "the tree of the file that asks");
    assert_eq!(late.1, early.1, "the names");
    let alone = crate::parser::parse(asks).expect("it parses");
    assert_ne!(alone, early.0, "the names have a say in the tree");
}
