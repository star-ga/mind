// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `evidence_chain.origins`: the evidence names each function that the body calls and does
//! not hold, and `mindc verify` refuses every text that is not the one of the body.
//!
//! A compiler that was built from a tree with changes is no release: its own std is then
//! not followed by `verify`, and the cases that need that expect the answer `outside`.

#![cfg(all(feature = "std-surface", feature = "cross-module-imports"))]

mod common;
#[path = "support/evidence_file.rs"]
mod evidence_file;
#[path = "support/mic3_map.rs"]
mod mic3_map;

use evidence_file::{File, KEY, STD_LIST, STD_PROGRAM, TOOLCHAIN, emit, one};
use mic3_map::{Val, mindc, scratch};

const NO_FORM: &str = "is malformed (fail-closed)";
const NO_CALL: &str = "is no call out of the body (fail-closed)";
const NO_ORDER: &str = "an entry is double or not sorted (fail-closed)";

#[test]
fn each_form_of_the_text_gets_its_answer() {
    let file = one("origins-forms", STD_PROGRAM);
    assert_eq!(file.text(KEY), STD_LIST);
    let module = libmind::ir::compact::parse_mic3_envelope(&file.body).unwrap();
    let called = libmind::ir::reach::called_names(&module.instrs);
    let conv = called.iter().find(|n| n.starts_with("__mind_conv_"));
    let conv = conv.expect("the body has a conversion call");
    let last = |origin: &str| STD_LIST.replace("http2_type_ping std.http2_frame", origin);
    let released = file.released();
    file.verify().by_std("control", released, STD_LIST);
    // Refused: the text is not the one of the body.
    let refused = [
        ("empty", String::new(), "entry \"\" is malformed"),
        (
            "missing",
            STD_LIST.replace(",http2_type_ping std.http2_frame", ""),
            "the called function \"http2_type_ping\" is missing",
        ),
        (
            "additional",
            format!("{STD_LIST},zz std.http2_frame"),
            "\"zz std.http2_frame\" is no call out of the body",
        ),
        (
            "double",
            format!("{STD_LIST},http2_type_ping std.http2_frame"),
            NO_ORDER,
        ),
        (
            "exchanged",
            STD_LIST.replace(
                "http2_type_data std.http2_frame,http2_type_goaway std.http2_frame",
                "http2_type_goaway std.http2_frame,http2_type_data std.http2_frame",
            ),
            NO_ORDER,
        ),
        ("comma", format!("{STD_LIST},"), NO_FORM),
        ("no form", last("http2_type_ping vec"), NO_FORM),
        ("line end", format!("{STD_LIST}\n"), NO_FORM),
        (
            "not called",
            format!("main std.http2_frame,{STD_LIST}"),
            NO_CALL,
        ),
        ("held", format!("own std.http2_frame,{STD_LIST}"), NO_CALL),
        ("no std module", last("http2_type_ping std."), NO_FORM),
        (
            "no project module",
            last("http2_type_ping project:"),
            NO_FORM,
        ),
        (
            "two spaces",
            last("http2_type_ping  std.http2_frame"),
            NO_FORM,
        ),
        ("quote", last("http2_type_ping \"std.http2_frame"), NO_FORM),
    ];
    for (tag, text, why) in &refused {
        file.origins(text).verify().refused(tag, why);
    }
    for val in [Val::Int(1), Val::Bytes(STD_LIST.into())] {
        file.with(KEY, Some(val))
            .verify()
            .refused("value type", "is malformed");
    }
    // Good, and one function that this compiler can not judge.
    let conv_first = format!("{conv} std.http2_frame");
    let outside = [
        (
            "other std module",
            last("http2_type_ping std.io"),
            "http2_type_ping std.io",
        ),
        (
            "no such std module",
            last("http2_type_ping std.nope"),
            "http2_type_ping std.nope",
        ),
        (
            "project",
            last("http2_type_ping project:crate.a"),
            "http2_type_ping project:crate.a",
        ),
        (
            "other std",
            last("http2_type_ping other:std.http2_frame"),
            "http2_type_ping other:std.http2_frame",
        ),
        (
            "unknown",
            last("http2_type_ping unknown"),
            "http2_type_ping unknown",
        ),
        (
            "ours",
            format!("{conv_first},{STD_LIST}"),
            conv_first.as_str(),
        ),
    ];
    for (tag, text, open) in &outside {
        let answer = file.origins(text).verify();
        match released {
            true => answer.outside(tag, &[open]),
            false => answer.outside(tag, &text.split(',').collect::<Vec<_>>()),
        }
    }
    println!(
        "origin texts: {} refused, {} outside",
        refused.len() + 2,
        outside.len()
    );
}

/// A file without the key: every release before the key wrote such files.
#[test]
fn a_file_without_the_key_names_each_function_as_unknown() {
    let file = one("origins-old", STD_PROGRAM).with(KEY, None);
    let list = [
        "http2_type_continuation unknown",
        "http2_type_data unknown",
        "http2_type_goaway unknown",
        "http2_type_ping unknown",
    ];
    file.verify().outside("no key", &list);
}

/// A body that does not match its hash is refused for that, with a report that proves nothing.
#[test]
fn a_wrong_hash_is_named_before_the_origins() {
    let file = one("origins-hash", STD_PROGRAM).origins("");
    let hash = Some(Val::Bytes(vec![0; 32]));
    let answer = file.with("evidence_chain.trace_hash", hash).verify();
    assert_eq!((answer.plain, answer.require), (1, 1), "{answer:?}");
    assert!(answer.text.contains("trace_hash MISMATCH"), "{answer:?}");
    assert_eq!(answer.json["determinism"], "not_proven", "{answer:?}");
}

/// Only the clean commit that made the file is the same release.
#[test]
fn std_of_another_release_is_not_followed() {
    let file = one("origins-release", STD_PROGRAM);
    let list: Vec<&str> = STD_LIST.split(',').collect();
    let own = file.text(TOOLCHAIN);
    let version = own.split_once('+').unwrap().0;
    let commit = "5a".repeat(20);
    let clean = own.trim_end_matches("-dirty");
    for toolchain in [
        format!("{version}+{commit}"),
        format!("{version}.1+{}", clean.split_once('+').unwrap().1),
        format!("{version}+{commit}-dirty"),
        format!("{version}+unknown"),
    ] {
        let edited = file.with(TOOLCHAIN, Some(Val::Str(toolchain.clone().into())));
        edited.verify().outside(&toolchain, &list);
    }
}

/// The name of a std function gives its module: no name is public in two of them.
#[test]
fn a_public_std_name_has_one_module() {
    use libmind::project::{module_table::collect_module_exports, stdlib};
    let mut owner = std::collections::BTreeMap::new();
    for (module, _) in stdlib::STDLIB_MIND_SOURCES {
        let ast = stdlib::bundled_module_ast(module).expect("std parses");
        for f in collect_module_exports(module, ast).exported_fns {
            let before = owner.insert(f.name.clone(), module);
            assert_eq!(before, None, "`{}` is public in two modules", f.name);
        }
    }
    assert!(owner.len() > 1_000, "{} names", owner.len());
}

/// Ten thousand names, one of 100,000 bytes and one with a quote: bounded, no panic.
#[test]
fn a_hostile_list_is_read_once() {
    use libmind::ir::{Instr, ValueId, compact::emit_mic3, origin};
    let mut module = libmind::ir::IRModule::new();
    let mut names: Vec<String> = (0..10_000).map(|i| format!("n{i:05}")).collect();
    names.push("\"quote\"\nline".into());
    names.push("z".repeat(100_000));
    names.sort();
    for (i, name) in names.iter().enumerate() {
        module.instrs.push(Instr::Call {
            dst: ValueId(i),
            name: name.clone(),
            args: Vec::new(),
            resolved_callee: None,
        });
    }
    module.next_id = names.len();
    let body = emit_mic3(&module);
    let hash = libmind::ir::ir_trace_hash(&module);
    let list: Vec<String> = names.iter().map(|n| format!("{n} std.vec")).collect();
    let map = one("origins-hostile", STD_PROGRAM);
    let file = File {
        dir: map.dir,
        body,
        map: map.map,
    }
    .with("evidence_chain.trace_hash", Some(Val::Bytes(hash.to_vec())))
    .origins(&list.join(","));
    let answer = file.verify();
    assert_eq!((answer.plain, answer.require), (0, 1), "{}", answer.refusal);
    assert_eq!(answer.json["outside_count"], names.len());
    assert_eq!(
        answer.json["outside"].as_array().unwrap().len(),
        names.len()
    );
    assert!(
        answer.text.lines().all(|l| l.len() < 2_600),
        "a line of the text is bounded"
    );
    let origins = origin::read_origins(&list.join(","), &module).unwrap();
    assert_eq!(origin::origins_text(&origins), list.join(","));
}

/// The walk gives one module that holds every body, and each call in it, in every nested
/// stream, has the name of one of them.
#[test]
fn the_completed_module_holds_every_call() {
    use libmind::ir::{origin::outside_names, reach::called_names, reach::held_names};
    use libmind::project::single_file_scope::world_reach::follow;
    let lower = |text: &str| {
        let opts = libmind::pipeline::CompileOptions::default();
        let made = libmind::pipeline::compile_source_with_name(text, Some("main.mind"), &opts);
        made.expect("the program compiles").ir
    };
    let nested = "import std.vec;\n\nfn main() -> i64 {\n    let v: Vec = vec_new();\n    let mut i: i64 = 0;\n    while i < vec_len(v) + 2 {\n        vec_push(v, i);\n        i = i + 1;\n    }\n    if vec_cap(v) > 0 {\n        i = vec_get(v, 0);\n    } else {\n        i = vec_set(v, 0, 1);\n    }\n    region {\n        i = i + vec_addr(v);\n    }\n    return i;\n}\n";
    let entry = lower(nested);
    let program = follow(&entry, None, None, true, &Default::default());
    let bare: Vec<String> = outside_names(&entry).into_iter().collect();
    assert!(bare.len() >= 6, "{bare:?}");
    assert!(program.open.is_empty(), "{:?}", program.open);
    let calls = called_names(&program.module.instrs);
    let held = held_names(&program.module);
    for name in &bare {
        assert_eq!(program.origins[name], "std.vec");
        assert!(!calls.contains(name), "`{name}` kept its bare name");
        let new = format!("std.vec/{name}");
        assert!(
            calls.contains(&new) && held.contains(new.as_str()),
            "`{new}`"
        );
    }
    assert!(outside_names(&program.module).is_empty());
    // A std module that does not lower alone is code from outside.
    let clock = lower("import std.time;\n\nfn main() -> i64 {\n    return time.now_ns();\n}\n");
    let program = follow(&clock, None, None, true, &Default::default());
    let open: Vec<_> = program
        .open
        .iter()
        .map(|(n, o)| format!("{n} {o}"))
        .collect();
    assert_eq!(open, ["now_ns std.time"]);
    // The declarations of a followed module come with its bodies.
    let tty = "import std.io;\n\nfn main() -> i64 {\n    return io_isatty(stdout());\n}\n";
    let program = follow(&lower(tty), None, None, true, &Default::default());
    let call = libmind::ir::ir_first_nondeterministic_call(&program.module);
    assert_eq!(call.as_deref(), Some("isatty"));
    let mut instrs = program.module.instrs.iter();
    let tty = |i: &libmind::ir::Instr| matches!(i, libmind::ir::Instr::ExternFnDecl { name, .. } if name == "isatty");
    assert!(instrs.any(tty), "no declaration of isatty");
}

/// The producer follows the bodies of the project: what they call can be other code too.
#[test]
fn a_call_of_a_followed_body_that_can_reach_other_code_loses_the_word() {
    let main = "import w;\n\nfn main() -> i64 {\n    return w.f(1);\n}\n";
    let print = "pub fn f(x: i64) -> i64 {\n    print(7);\n    return x;\n}\n";
    let std = "import std.json;\n\npub fn f(x: i64) -> i64 {\n    return json.jv_kind_bool();\n}\n";
    let copy = scratch("origins-replaced");
    for (module, text) in libmind::project::stdlib::STDLIB_MIND_SOURCES {
        let name = module.trim_start_matches("std.").to_string() + ".mind";
        std::fs::write(copy.join(name), format!("{text}\n// changed\n")).unwrap();
    }
    for (w, other, path, word) in [
        (
            print,
            "fn go() -> i64 {\n    return 1;\n}\n",
            None,
            "deterministic",
        ),
        (
            print,
            "fn printI64(x: i64) -> i64 {\n    return 1;\n}\n",
            None,
            "nondeterministic",
        ),
        (
            std,
            "fn go() -> i64 {\n    return 1;\n}\n",
            None,
            "deterministic",
        ),
        (
            std,
            "fn jv_kind_bool() -> i64 {\n    return 1;\n}\n",
            None,
            "nondeterministic",
        ),
        (std, "", Some(copy.as_path()), "nondeterministic"),
    ] {
        let files = [("main.mind", main), ("w.mind", w), ("o.mind", other)];
        let made = emit("origins-behind", &files, path);
        assert_eq!(made.text(KEY), "f project:crate.w");
        assert_eq!(made.text("evidence_chain.determinism"), word, "{w}{other}");
    }
}

/// No build links these neighbours, so the entry alone keeps its evidence: a source that is
/// no text, and a second program that defines a name of the runtime.
#[test]
fn a_neighbour_that_stops_the_build_leaves_the_evidence_alone() {
    let made = one(
        "origins-bytes",
        "fn main() -> i64 {\n    print(7);\n    return 0;\n}\n",
    );
    let second = b"fn main() -> i64 { 0 }\nfn printI64(x: i64) -> i64 { x }\n";
    let read = |name: &str| std::fs::read(made.dir.join(name)).unwrap();
    for text in [&b"// \xff\nfn printI64(x: i64) -> i64 { x }\n"[..], second] {
        std::fs::write(made.dir.join("bad.mind"), text).unwrap();
        let mut again = mindc();
        let args = ["main.mind", "--emit-evidence", "again.ev"];
        let run = again.current_dir(&made.dir).args(args).output().unwrap();
        assert!(run.status.success(), "{run:?}");
        assert_eq!(read("again.ev"), read("x.ev"));
    }
}
