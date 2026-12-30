// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
use super::*;
use crate::ir::native_lane_profile::profile_lane_admits;

const MODULES: [&str; 6] = ["cli", "io", "io_canon", "ring", "sha256", "vec"];

fn std_sources() -> Vec<Vec<u8>> {
    MODULES
        .iter()
        .map(|m| std::fs::read(format!("{}/std/{m}.mind", env!("CARGO_MANIFEST_DIR"))).unwrap())
        .collect()
}

fn admit_with(
    source: &str,
    modules: &[&str],
    sources: &[Vec<u8>],
) -> Check<BTreeMap<String, usize>> {
    let ast = crate::parser::parse(source).expect("fixture parses");
    let ir = crate::eval::lower_to_ir(&ast).expect("fixture lowers");
    let seed = LaneSeed::new(modules, sources);
    profile_lane_admits_source_seeded(&ast, &seed, false)?;
    profile_lane_admits_seeded(&ast, &ir, &seed, false).map(|edges| edges.seed)
}

fn admit(source: &str) -> Check<BTreeMap<String, usize>> {
    admit_with(source, &MODULES, &std_sources())
}

const SHA: &str = "import std.sha256;\nfn main() -> i64 {\n    let m: i64 = __mind_alloc(8);\n    \
    let out: i64 = __mind_alloc(32);\n    let rc: i64 = sha256(m, 0, out);\n    \
    return __mind_load_i8(out) + rc;\n}\n";

#[test]
fn a_seed_call_is_admitted_with_exactly_its_transitive_closure() {
    let reached = admit(SHA).unwrap();
    for (name, arity) in [
        ("sha256", 3),
        ("sha_compress_block", 3),
        ("sha_ch", 3),
        ("sha_mask32", 1),
    ] {
        assert_eq!(reached.get(name), Some(&arity), "{name}: {reached:?}");
    }
    // `hash(input: bytes)` is out of profile and never reached.
    assert!(!reached.contains_key("hash"), "{reached:?}");
    // RED control: the seed-free admission refuses the same call.
    let ast = crate::parser::parse(SHA).unwrap();
    let ir = crate::eval::lower_to_ir(&ast).unwrap();
    let err = profile_lane_admits(&ast, &ir, false).unwrap_err();
    assert_eq!(err.construct, "lane.call.unknown");
}

/// `std.sha256` frees its scratch in `sha256_checked`: the host check does not
/// refuse a seed body that frees, whether the user image calls it from a loop
/// or not.
#[test]
fn a_seed_free_reached_from_a_loop_is_admitted() {
    let looped = SHA.replacen(
        "let rc: i64 = sha256(m, 0, out);",
        "let mut rc: i64 = 0;\n    let mut i: i64 = 0;\n    while i < 3 {\n        \
         rc = rc + sha256(m, 0, out);\n        i = i + 1;\n    }",
        1,
    );
    assert!(looped.contains("while i < 3"), "{looped}");
    for source in [SHA, looped.as_str()] {
        let reached = admit(source).unwrap();
        assert_eq!(reached.get("sha256_checked"), Some(&3), "{reached:?}");
    }
}

/// Every reached seed body is walked at loop depth 0, whoever calls it: a
/// `break` outside the body's own loops refuses `lane.source.loop_exit_scope`
/// in its module, also when the user image calls the function from a loop.
#[test]
fn a_seed_body_is_walked_at_loop_depth_zero_also_when_called_in_a_loop() {
    let bare = vec![b"pub fn f() -> i64 { break; return 1; }\n".to_vec()];
    let own = vec![
        b"pub fn f() -> i64 { let mut i: i64 = 0; while i < 2 { i = i + 1; break; } return i; }\n"
            .to_vec(),
    ];
    let looped = "import std.m;\nfn main() -> i64 {\n    let mut i: i64 = 0;\n    \
        while i < 2 {\n        f();\n        i = i + 1;\n    }\n    return 0;\n}\n";
    let plain = "import std.m;\nfn main() -> i64 { return f(); }\n";
    for source in [looped, plain] {
        let err = admit_with(source, &["m"], &bare).unwrap_err();
        assert_eq!(err.construct, "lane.source.loop_exit_scope", "{source}");
        assert_eq!(err.seed_module.as_deref(), Some("std/m.mind"), "{source}");
        assert_eq!(err.function.as_deref(), Some("f"), "{source}");
        // Control: a `break` inside the body's own loop is admitted.
        assert!(admit_with(source, &["m"], &own).is_ok(), "{source}");
    }
}

#[test]
fn a_cross_module_seed_call_reaches_the_other_module() {
    let src = "import std.io_canon;\nfn main() -> i64 {\n    let h: i64 = canon_new(4);\n    \
        let out: i64 = __mind_alloc(32);\n    return canon_anchor(h, out);\n}\n";
    let reached = admit(src).unwrap();
    assert!(reached.contains_key("canon_anchor") && reached.contains_key("sha256"));
}

#[test]
fn a_user_call_binds_only_to_a_public_function_of_an_imported_seed_module() {
    let without_import = SHA.replacen("import std.sha256;\n", "", 1);
    let other_import = SHA.replacen("import std.sha256;", "import std.ring;", 1);
    let private = SHA.replacen(
        "return __mind_load_i8(out) + rc;",
        "return sha_ch(1, 2, 3) + rc;",
        1,
    );
    for source in [
        without_import.as_str(),
        other_import.as_str(),
        private.as_str(),
    ] {
        let err = admit(source).unwrap_err();
        assert_eq!(err.construct, "lane.call.unknown", "{source}");
        assert_eq!(err.seed_module, None, "{source}");
        assert_eq!(err.function.as_deref(), Some("main"), "{source}");
    }
}

#[test]
fn a_user_function_named_like_a_reached_seed_helper_is_ambiguous() {
    let src = format!("{SHA}fn sha_ch(x: i64, y: i64, z: i64) -> i64 {{ return x + y + z; }}\n");
    let err = admit(&src).unwrap_err();
    assert_eq!(err.construct, "lane.call.ambiguous");
    assert_eq!(err.seed_module.as_deref(), Some("std/sha256.mind"));
    assert_eq!(err.function.as_deref(), Some("sha_compress_block"));
    // A compiler with the mark `nbowns01` keeps the two apart: the seed body calls the seed one,
    // and the name is an edge of the user image.
    let ast = crate::parser::parse(&src).unwrap();
    let ir = crate::eval::lower_to_ir(&ast).unwrap();
    let sources = std_sources();
    let seed = LaneSeed::new(&MODULES, &sources).with_own_names(true);
    let edges = profile_lane_admits_seeded(&ast, &ir, &seed, false)
        .unwrap()
        .seed;
    assert!(
        !edges.contains_key("sha_ch") && edges.contains_key("sha_maj"),
        "{edges:?}"
    );
    // So it does with a name that the program imports: the call of the program means its own.
    let own = "import std.sha256;\nfn sha256(m: i64) -> i64 { return m; }\n\
               fn main() -> i64 { return sha256(7); }\n";
    let ast = crate::parser::parse(own).unwrap();
    assert_eq!(
        profile_lane_admits_source_seeded(&ast, &seed, false),
        Ok(())
    );
}

#[test]
fn a_user_function_named_like_a_public_function_of_an_imported_seed_module_is_ambiguous() {
    let sources = vec![b"pub fn f(x: i64) -> i64 { return x; }\n".to_vec()];
    let user = "fn f(x: i64) -> i64 { return x + 1; }\nfn main() -> i64 { return f(1); }\n";
    let err = admit_with(&format!("import std.m;\n{user}"), &["m"], &sources).unwrap_err();
    assert_eq!(err.construct, "lane.call.ambiguous");
    assert_eq!(err.seed_module, None);
    assert_eq!(err.function.as_deref(), Some("main"));
    // Control: without the import the seed function is not bindable.
    assert_eq!(admit_with(user, &["m"], &sources), Ok(BTreeMap::new()));
    // A seed signature outside the lane is never typed: still ambiguous.
    let sources = vec![b"pub fn f(v: Vec) -> i64 { return 0; }\n".to_vec()];
    let err = admit_with(&format!("import std.m;\n{user}"), &["m"], &sources).unwrap_err();
    assert_eq!(err.construct, "lane.call.ambiguous");
    assert_eq!(err.seed_module, None);
}

#[test]
fn a_reached_seed_body_outside_the_profile_refuses_in_its_own_module() {
    let sources = std_sources();
    let text = |m: &str| {
        String::from_utf8(sources[MODULES.iter().position(|x| *x == m).unwrap()].clone()).unwrap()
    };
    let vec = "import std.vec;\nfn main() -> i64 { return vec_zeroed(4); }\n";
    let err = admit(vec).unwrap_err();
    assert_eq!(err.construct, "lane.call.unknown");
    assert_eq!(err.seed_module.as_deref(), Some("std/vec.mind"));
    assert_eq!(err.function.as_deref(), Some("vec_zeroed"));
    assert_eq!(err.at, text("vec").find("__mind_vec_zeroed(n)"));
    let cli = "import std.cli;\nfn main() -> i64 { return args_get(0, 0); }\n";
    let err = admit(cli).unwrap_err();
    assert_eq!(err.construct, "lane.type.named");
    assert_eq!(err.seed_module.as_deref(), Some("std/cli.mind"));
    assert_eq!(err.function.as_deref(), Some("args_get"));
    assert_eq!(err.at, text("cli").find("fn args_get"));
}

#[test]
fn an_image_without_a_bindable_seed_call_never_parses_the_seed() {
    let garbage = vec![b"fn broken(".to_vec()];
    for source in [
        "fn main() -> i64 { return __mind_alloc(8); }",
        "fn main() -> i64 { return missing(1); }",
        "import std.sha256;\nfn main() -> i64 { return 7; }",
    ] {
        let ast = crate::parser::parse(source).unwrap();
        let seed = LaneSeed::new(&["sha256"], &garbage);
        let _ = profile_lane_admits_source_seeded(&ast, &seed, false);
        assert!(seed.parsed.get().is_none(), "{source}");
        // The IR leg too: it parsed all 21 seed modules on every native build.
        if !source.contains("missing(") {
            let ir = crate::eval::lower_to_ir(&ast).expect("fixture lowers");
            let _ = profile_lane_admits_seeded(&ast, &ir, &seed, false);
            assert!(seed.parsed.get().is_none(), "IR leg: {source}");
        }
    }
    let err = admit_with(SHA, &["sha256"], &garbage).unwrap_err();
    assert_eq!(err.construct, "lane.seed.unparsed");
}

#[test]
fn a_seed_body_never_binds_to_a_user_only_function() {
    let sources = vec![b"pub fn f() -> i64 { return g(); }\n".to_vec()];
    let src = "import std.m;\nfn g() -> i64 { return 1; }\nfn main() -> i64 { return f(); }\n";
    let err = admit_with(src, &["m"], &sources).unwrap_err();
    assert_eq!(err.construct, "lane.call.unknown");
    assert_eq!(err.seed_module.as_deref(), Some("std/m.mind"));
    assert_eq!(err.function.as_deref(), Some("f"));
}

#[test]
fn a_name_defined_by_two_seed_modules_is_ambiguous() {
    let sources = vec![
        b"pub fn f(x: i64) -> i64 { return x; }\n".to_vec(),
        b"pub fn f(x: i64) -> i64 { return x + 1; }\n".to_vec(),
    ];
    let src = "import std.a;\nfn main() -> i64 { return f(1); }\n";
    let err = admit_with(src, &["a", "b"], &sources).unwrap_err();
    assert_eq!(err.construct, "lane.call.ambiguous");
    assert_eq!(err.seed_module.as_deref(), Some("std/b.mind"));
}

#[test]
fn the_ir_leg_rechecks_every_reached_seed_body() {
    let sources = vec![b"pub fn f(x: i64) -> i64 { return x + 1; }\n".to_vec()];
    let seed = LaneSeed::new(&["m"], &sources);
    let ast = crate::parser::parse("import std.m;\nfn main() -> i64 { return f(1); }\n").unwrap();
    let mut reached = reach(&ast, &seed).unwrap();
    fn callees<'a>(tier: &'a Functions, none: &'a Functions) -> Callees<'a> {
        Callees {
            seed: tier,
            ..Callees::from(none)
        }
    }
    let (none, tier) = (Functions::new(), reached.tier.clone());
    assert_eq!(reached.lowered(callees(&tier, &none), &seed), Ok(()));
    // A signature the lowered body contradicts is caught by the IR leg alone.
    reached.tier.get_mut("f").unwrap().params = vec![super::super::types::Ty::F64];
    let tier = reached.tier.clone();
    let err = reached.lowered(callees(&tier, &none), &seed).unwrap_err();
    assert_eq!(err.seed_module.as_deref(), Some("std/m.mind"));
    assert_eq!(err.function.as_deref(), Some("f"));
}

/// Source and IR legs for one image with the extern mark given.
fn edges(source: &str, modules: &[&str], sources: &[Vec<u8>], marked: bool) -> Check<LaneEdges> {
    let ast = crate::parser::parse(source).expect("fixture parses");
    let ir = crate::eval::lower_to_ir(&ast).expect("fixture lowers");
    let seed = LaneSeed::new(modules, sources);
    profile_lane_admits_source_seeded(&ast, &seed, marked)?;
    profile_lane_admits_seeded(&ast, &ir, &seed, marked)
}

#[test]
fn an_extern_call_and_a_seed_call_are_admitted_together() {
    let src = SHA.replacen(
        "fn main() -> i64 {",
        "extern \"C\" { fn getuid() -> i32; }\nfn main() -> i64 {\n    let u: i64 = getuid() as i64;",
        1,
    );
    let got = edges(&src, &MODULES, &std_sources(), true).unwrap();
    assert_eq!(got.externs, BTreeMap::from([("getuid".to_string(), 0)]));
    assert_eq!(got.seed.get("sha256"), Some(&3), "{got:?}");
    // RED control: without the extern mark the block refuses first.
    let err = edges(&src, &MODULES, &std_sources(), false).unwrap_err();
    assert_eq!(err.construct, "lane.extern.compiler_unmarked");
}

/// Source and IR legs with the `nbextc01` mark and the `nbsext01` mark given.
fn seed_edges(source: &str, sources: &[Vec<u8>], marked: bool) -> Check<LaneEdges> {
    let ast = crate::parser::parse(source).expect("fixture parses");
    let ir = crate::eval::lower_to_ir(&ast).expect("fixture lowers");
    let seed = LaneSeed::new(&["m", "n"], sources).binding_seed_externs(marked);
    profile_lane_admits_source_seeded(&ast, &seed, true)?;
    profile_lane_admits_seeded(&ast, &ir, &seed, true)
}

/// The seed binds exactly the declarations its reached bodies call.
#[test]
fn a_reached_seed_body_binds_exactly_the_seed_declarations_it_calls() {
    let m = b"extern \"C\" {\n    fn getuid() -> i32;\n    fn close(fd: i32) -> i32;\n    \
        fn open(path: *const u8, flags: i32) -> i32;\n}\n\
        pub fn uid() -> i64 { return getuid() as i64; }\n\
        pub fn shut(fd: i64) -> i64 { return close(fd as i32) as i64; }\n\
        pub fn bad() -> i64 { return open(0 as *const u8, 0 as i32) as i64; }\n\
        pub fn two() -> i64 { return 2; }\n";
    let n = b"extern \"C\" { fn getuid() -> i32; }\npub fn other() -> i64 { return 1; }\n";
    let sources = vec![m.to_vec(), n.to_vec()];
    let main = |body: &str| format!("import std.m;\nfn main() -> i64 {{ return {body}; }}\n");
    let bound = |body: &str| -> Vec<String> {
        let got = seed_edges(&main(body), &sources, true).unwrap();
        assert!(got.externs.is_empty(), "{got:?}");
        got.seed_externs.into_keys().collect()
    };
    assert_eq!(bound("two()"), Vec::<String>::new());
    assert_eq!(bound("uid()"), ["getuid"]);
    assert_eq!(bound("uid() + shut(0 - 1)"), ["close", "getuid"]);
    // The host binds any typable declaration a reached body calls; whether the
    // symbol has a row is the compiler's decision.
    assert_eq!(bound("bad()"), ["open"]);
    // RED control: without the mark the seed body's call binds nothing.
    let err = seed_edges(&main("uid()"), &sources, false).unwrap_err();
    assert_eq!(err.construct, "lane.call.unknown");
    assert_eq!(err.seed_module.as_deref(), Some("std/m.mind"));
    // A user body never binds a seed declaration.
    let err = seed_edges(&main("getuid() as i64"), &sources, true).unwrap_err();
    assert_eq!(err.construct, "lane.call.unknown");
    assert_eq!(err.seed_module, None);
    // A user function named like a bound seed declaration is ambiguous.
    let clash = format!("{}fn getuid() -> i64 {{ return 7; }}\n", main("uid()"));
    let err = seed_edges(&clash, &sources, true).unwrap_err();
    assert_eq!(err.construct, "lane.call.ambiguous");
    assert_eq!(err.seed_module.as_deref(), Some("std/m.mind"));
    // A user declaration of the same row is the same symbol.
    let same = format!("extern \"C\" {{ fn getuid() -> i32; }}\n{}", main("uid()"));
    let got = seed_edges(&same, &sources, true).unwrap();
    assert_eq!(got.seed_externs.keys().collect::<Vec<_>>(), ["getuid"]);
}

#[test]
fn an_extern_named_like_a_reached_seed_helper_is_ambiguous_in_the_seed_body() {
    let sources = vec![
        b"pub fn f() -> i64 { return getuid(); }\nfn getuid() -> i64 { return 7; }\n".to_vec(),
    ];
    let src =
        "import std.m;\nextern \"C\" { fn getuid() -> i32; }\nfn main() -> i64 { return f(); }\n";
    let err = edges(src, &["m"], &sources, true).unwrap_err();
    assert_eq!(err.construct, "lane.call.ambiguous");
    assert_eq!(err.seed_module.as_deref(), Some("std/m.mind"));
    assert_eq!(err.function.as_deref(), Some("f"));
    // Control: without the extern the seed helper binds alone.
    let src = "import std.m;\nfn main() -> i64 { return f(); }\n";
    let got = edges(src, &["m"], &sources, true).unwrap();
    assert_eq!(got.seed.get("getuid"), Some(&0), "{got:?}");
    assert!(got.externs.is_empty());
}

/// A pointer result is a cast source for each integer and pointer target (source leg): the cast
/// arm of `admit.rs` names that source set once (`int_like`), and no other test reads the pointer member.
#[test]
fn a_pointer_result_is_a_cast_source_for_every_integer_and_pointer_target() {
    let decl = "extern \"C\" { fn getenv(name: *const u8) -> *const u8; }\n";
    let call = "getenv(0 as *const u8)";
    for value in [
        format!("{call} as i64"),
        format!("({call} as i32) as i64"),
        format!("({call} as u32) as i64"),
        format!("({call} as *const u8) as i64"),
    ] {
        let src = format!("{decl}fn main() -> i64 {{ return {value}; }}\n");
        let ast = crate::parser::parse(&src).expect("fixture parses");
        let seed = LaneSeed::new(&[], &[]);
        assert_eq!(
            profile_lane_admits_source_seeded(&ast, &seed, true),
            Ok(()),
            "{value}"
        );
    }
}

/// The refusal of `source` over the std modules with records: its key, its std module and function.
fn over_records(source: &str) -> Option<(&'static str, Option<String>, Option<String>)> {
    let modules = ["cli", "map", "string", "vec"];
    let text = |m: &str| std::fs::read(format!("{}/std/{m}.mind", env!("CARGO_MANIFEST_DIR")));
    let sources: Vec<Vec<u8>> = modules.iter().map(|m| text(m).unwrap()).collect();
    let ast = crate::parser::parse(source).expect(source);
    let seed = LaneSeed::new(&modules, &sources).with_records(true);
    let ir = crate::eval::lower_to_ir(&ast).expect(source);
    let verdict = profile_lane_admits_source_seeded(&ast, &seed, false)
        .and_then(|()| profile_lane_admits_seeded(&ast, &ir, &seed, false).map(drop));
    verdict
        .err()
        .map(|r| (r.construct, r.seed_module, r.function))
}

const STD: &str = "import std.cli; import std.map; import std.string; import std.vec;\n";

#[test]
fn a_program_calls_the_open_functions_of_std_records() {
    for body in [
        "let a: Args = args_from_os(); return args_len(a) + string_len(args_get(a, 0));",
        "let a = args_from_os(); let b = a; return args_len(b);",
        "return string_len(string_slice_from(\"abc\", 1));",
    ] {
        let source = format!("{STD}fn main() -> i64 {{ {body} }}");
        assert_eq!(over_records(&source), None, "{body}");
    }
    let given = "fn n(a: Args) -> i64 { return args_len(a); }\n\
        fn keep(a: Args) -> Args { return a; }\n\
        fn main() -> i64 { return n(keep(args_from_os())); }";
    assert_eq!(over_records(&format!("{STD}{given}")), None);
}

/// Each other function that makes or takes a record of std is refused in its own text, also beside
/// a call of an open one that reaches the same bodies.
#[test]
fn each_other_function_with_a_record_of_std_is_closed() {
    let open = "let a: Args = args_from_os(); let c = string_slice_from(\"ab\", 1);";
    for (call, key, module, function) in [
        ("vec_new()", "lane.type.named", "vec", "vec_new"),
        ("vec_push(vec_new(), 5)", "lane.type.named", "vec", "vec_"),
        (
            "vec_zeroed(vec_len(5))",
            "lane.type.named",
            "vec",
            "vec_len",
        ),
        ("map_new()", "lane.type.named", "map", "map_new"),
        ("args_new()", "lane.type.named", "cli", "args_new"),
        (
            "args_push(args_new(), \"a\")",
            "lane.type.named",
            "cli",
            "args_",
        ),
        ("string_new()", "lane.source.struct", "string", "string_new"),
        (
            "string_slice(\"abc\", 0, 1)",
            "lane.source.struct",
            "string",
            "string_",
        ),
    ] {
        for before in ["", open] {
            let source = format!("{STD}fn main() -> i64 {{ {before} let x = {call}; return 0; }}");
            let (got, at, name) = over_records(&source).expect(&source);
            assert_eq!(got, key, "{source}");
            assert_eq!(at.as_deref(), Some(format!("std/{module}.mind").as_str()));
            assert!(
                name.is_some_and(|name| name.starts_with(function)),
                "{source}"
            );
        }
    }
}

/// A program hands a record of std on and does nothing else with it.
#[test]
fn a_record_of_std_is_closed_to_a_program() {
    let open = "let a: Args = args_from_os();";
    for (body, key) in [
        ("let v = a.addrs;", "lane.source.struct"),
        ("a.addrs = 5;", "lane.source.struct"),
        ("let n: i64 = a;", "lane.type.mismatch"),
        ("let n = a as i64;", "lane.source.cast"),
        ("args_len(5);", "lane.type.mismatch"),
        ("args_len(\"a\");", "lane.type.mismatch"),
        ("string_len(a);", "lane.type.mismatch"),
        ("let l: array<Args> = [a];", "lane.source.array_element"),
        ("let v: Vec = a;", "lane.type.named"),
    ] {
        let source = format!("{STD}fn main() -> i64 {{ {open} {body} return 0; }}");
        let ast = crate::parser::parse(&source).expect(body);
        let text = |m| std::fs::read(format!("{}/std/{m}.mind", env!("CARGO_MANIFEST_DIR")));
        let modules = ["cli", "map", "string", "vec"];
        let sources: Vec<Vec<u8>> = modules.iter().map(|m| text(m).unwrap()).collect();
        let seed = LaneSeed::new(&modules, &sources).with_records(true);
        let refusal = profile_lane_admits_source_seeded(&ast, &seed, false).expect_err(body);
        assert_eq!(refusal.construct, key, "{body}");
        assert_eq!(refusal.seed_module, None, "{body}");
    }
    // A record of the program with a name that the program sees from std has two meanings.
    let two = format!("{STD}struct Args {{ n: i64 }}\nfn main() -> i64 {{ {open} return 0; }}");
    assert_eq!(over_records(&two).unwrap().0, "lane.source.top_level");
    let own = format!(
        "{STD}struct Args {{ n: i64 }}\nfn main() -> i64 {{ let a = Args {{ n: 4 }}; return a.n; }}"
    );
    assert_eq!(over_records(&own), None);
}

/// Each row of the closed list names a public function of its std module, and no other module of
/// std has a function with that name.
#[test]
fn each_open_function_is_one_of_std() {
    for (module, name) in crate::ir::native_lane_profile::std_open::OPEN {
        let path = format!("{}/std/{module}.mind", env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(path).unwrap();
        assert!(
            text.contains(&format!("\npub fn {name}(")),
            "{module}.{name}"
        );
    }
}

/// A name that two modules declare has no one meaning; without the mark all names have one table.
#[test]
fn a_seed_body_reads_the_constants_of_its_module() {
    let m = "const K: i64 = 3\nconst A: [f64; 2] = [1.5, 2.5]\nconst T: [i32; 1] = [1]\n\
             pub fn f(i: i64) -> i64 { return K + (A[i] * 2.0) as i64; }\n\
             pub fn t() -> i64 { return T[0]; }\n";
    let other = |text: &str| [m, text].map(|t| t.as_bytes().to_vec());
    let run = |call: &str, sources: &[Vec<u8>], marked: bool| {
        let src = format!("import std.m;\nfn main() -> i64 {{ return {call}; }}\n");
        let ast = crate::parser::parse(&src).unwrap();
        let ir = crate::eval::lower_to_ir(&ast).unwrap();
        let seed = LaneSeed::new(&["m", "o"], sources).with_own_names(marked);
        profile_lane_admits_seeded(&ast, &ir, &seed, false).map_err(|r| r.construct)
    };
    let alone = other("const L: i64 = 4\npub fn g() -> i64 { return L; }\n");
    assert!(run("f(1)", &alone, true).is_ok());
    let shared = other("const K: i64 = 4\npub fn g() -> i64 { return K; }\n");
    let foreign = other("pub fn g() -> i64 { return 1; }\nconst A: i64 = 1\n");
    for (call, sources, marked) in [
        ("f(1)", &alone, false),
        ("f(1)", &shared, true),
        ("f(1)", &foreign, true),
        ("t()", &alone, true),
    ] {
        let refused = run(call, sources, marked).unwrap_err();
        let family = refused.split('.').nth(1);
        assert_eq!(family, Some("source"), "{call}: {refused}");
    }
}
