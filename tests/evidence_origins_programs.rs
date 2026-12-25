// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Programs whose evidence names code outside of the body: which origin each function gets
//! at emission, and what `mindc verify` says of it (docs/determinism.md).

#![cfg(all(feature = "std-surface", feature = "cross-module-imports"))]

mod common;
#[path = "support/evidence_file.rs"]
mod evidence_file;
#[path = "support/mic3_map.rs"]
mod mic3_map;

use evidence_file::{Answer, File, KEY, STD_LIST, STD_PROGRAM, emit, one};
use mic3_map::{Val, mindc, scratch};
use std::path::Path;

const HELPER_K1: &str = "pub fn k(x: i64) -> i64 {\n    return x + 1;\n}\n";
const HELPER_K2: &str = "pub fn k(x: i64) -> i64 {\n    return x + 2;\n}\n";
const CALL_K: &str = "import helper;\n\nfn main() -> i64 {\n    return helper.k(1);\n}\n";

/// Two programs that differ in an imported body have the same file, and `verify` says for
/// both that the body of `k` is not covered.
#[test]
fn an_imported_body_is_named_and_not_covered() {
    let project = |name, helper| {
        emit(
            name,
            &[("main.mind", CALL_K), ("helper.mind", helper)],
            None,
        )
    };
    let (one, two) = (
        project("origins-k1", HELPER_K1),
        project("origins-k2", HELPER_K2),
    );
    assert_eq!(
        (&one.body, &one.map),
        (&two.body, &two.map),
        "the file holds no body of `k`"
    );
    for file in [one, two] {
        file.verify().outside("k", &["k project:crate.helper"]);
    }
}

/// The list holds the direct calls of the file: `deep` is called by `k` only.
#[test]
fn functions_of_two_modules_are_both_named() {
    let main = "import a;\nimport b;\n\nfn main() -> i64 {\n    return a.k(1) + b.j(2);\n}\n";
    let a = "import b;\n\npub fn k(x: i64) -> i64 {\n    return b.deep(x);\n}\n";
    let b = "pub fn j(x: i64) -> i64 {\n    return x;\n}\n\npub fn deep(x: i64) -> i64 {\n    return x;\n}\n";
    let files = [("main.mind", main), ("a.mind", a), ("b.mind", b)];
    let file = emit("origins-two", &files, None);
    file.verify()
        .outside("two", &["j project:crate.b", "k project:crate.a"]);
}

#[test]
fn the_text_shows_twenty_names_and_the_json_report_all() {
    let mut main = "import helper;\n\nfn main() -> i64 {\n    let mut s: i64 = 0;\n".to_string();
    let (mut helper, mut list) = (String::new(), Vec::new());
    for i in 0..25 {
        main += &format!("    s = s + helper.k{i:02}(1);\n");
        helper += &format!("pub fn k{i:02}(x: i64) -> i64 {{\n    return x;\n}}\n\n");
        list.push(format!("k{i:02} project:crate.helper"));
    }
    main += "    return s;\n}\n";
    let files = [
        ("main.mind", main.as_str()),
        ("helper.mind", helper.as_str()),
    ];
    let answer = emit("origins-many", &files, None).verify();
    let list: Vec<&str> = list.iter().map(String::as_str).collect();
    answer.outside("25", &list);
    assert!(
        answer
            .text
            .contains("k19 (project:crate.helper), and 5 more\n")
    );
}

/// The origin is the function that the compiler links, whatever its name is.
#[test]
fn a_project_function_with_the_name_of_a_std_function_is_of_the_project() {
    for (name, origin) in [
        ("sha256", "sha256 project:crate.helper"),
        ("print_bytes", "print_bytes project:crate.helper"),
    ] {
        let main =
            format!("import helper;\n\nfn main() -> i64 {{\n    return helper.{name}(1, 2);\n}}\n");
        let helper = format!("pub fn {name}(a: i64, n: i64) -> i64 {{\n    return a + n;\n}}\n");
        let files = [
            ("main.mind", main.as_str()),
            ("helper.mind", helper.as_str()),
        ];
        emit("origins-name", &files, None)
            .stated()
            .verify()
            .outside(name, &[origin]);
    }
    let own = "fn sha256(a: i64) -> i64 {\n    return a;\n}\n\nfn main() -> i64 {\n    return sha256(4);\n}\n";
    let own = one("origins-own", own);
    assert_eq!(own.text(KEY), "", "the body holds its own function");
    own.verify().proven("own function");
}

/// The key is absent when the body holds all that it calls, conversions of the compiler
/// included. A print gives entries: a program can define a function with that name.
#[test]
fn no_call_out_of_the_body_leaves_the_map_as_it_was() {
    let file = one(
        "origins-none",
        "fn main() -> i64 {\n    let a: i64 = 300;\n    let b: u8 = a as u8;\n    return b as i64;\n}\n",
    );
    let keys: Vec<&[u8]> = file.map.iter().map(|e| e.key.as_slice()).collect();
    assert!(
        !keys.contains(&KEY.as_bytes()),
        "an empty list writes no key"
    );
    assert_eq!(keys.len(), 6, "{} entries", keys.len());
    file.verify().proven("no call out");
    let file = one(
        "origins-print",
        "fn main() -> i64 {\n    print(7);\n    return 0;\n}\n",
    );
    let list = "printI64 runtime,printNewline runtime";
    assert_eq!(file.text(KEY), list);
    file.verify().proven("print");
    // No statement of the producer says which code these two reach.
    let open = ["printI64 unknown", "printNewline unknown"];
    file.with(KEY, None)
        .verify()
        .outside("print, no key", &open);
    for (text, why) in [
        (
            "printI64 runtime",
            "the called function \"printNewline\" is missing",
        ),
        (
            "+native_sources linked:0,printI64 runtime,printNewline runtime",
            "is malformed",
        ),
        ("printI64 linked:1,printNewline runtime", "is malformed"),
        (
            "+native_sources runtime,printI64 runtime,printNewline runtime",
            "is malformed",
        ),
    ] {
        file.origins(text).verify().refused(text, why);
    }
}

/// `MIND_STDLIB_PATH` replaces std for the emission and is named; `verify` never reads it.
#[test]
fn a_replaced_std_is_named_and_verify_reads_its_own() {
    let dir = scratch("origins-std");
    for (module, text) in libmind::project::stdlib::STDLIB_MIND_SOURCES {
        let name = module.trim_start_matches("std.").to_string() + ".mind";
        std::fs::write(dir.join(name), text).unwrap();
    }
    let program = [("main.mind", STD_PROGRAM)];
    let same = emit("origins-std-same", &program, Some(&dir));
    assert_eq!(
        same.text(KEY),
        STD_LIST,
        "an equal copy is the std of the release"
    );
    let json = std::fs::read_to_string(dir.join("json.mind")).unwrap();
    std::fs::write(dir.join("json.mind"), json + "\n// changed\n").unwrap();
    let changed = emit("origins-std-changed", &program, Some(&dir));
    let other = STD_LIST.replace("std.http2_frame", "other:std.http2_frame");
    changed
        .stated()
        .verify()
        .outside("changed", &other.split(',').collect::<Vec<_>>());
    for path in [dir.as_path(), Path::new("/nonexistent")] {
        same.verify_with(Some(path))
            .by_std("verify", same.released(), STD_LIST);
    }
}

/// `verify` judges std by the bodies of this compiler: a label is not enough.
#[test]
fn a_std_body_that_reads_the_world_refuses_the_label() {
    let read = "import std.fs;\n\nfn main() -> i64 {\n    let p: i64 = __mind_alloc(16);\n    return fs.read_file_native(p, p, 8);\n}\n";
    let file = one("origins-world", read);
    assert_eq!(file.text("evidence_chain.determinism"), "nondeterministic");
    let honest = file.verify();
    assert_eq!((honest.plain, honest.require), (0, 1), "{honest:?}");
    // The body without the witness call of the emitter, with the other label.
    let dir = scratch("origins-world-plain");
    let src = common::scratch_src_in(&dir, "main.mind", read);
    let out = dir.join("plain.mic3");
    let run = mindc()
        .arg(&src)
        .arg("--emit-mic3")
        .arg(&out)
        .output()
        .unwrap();
    assert!(run.status.success(), "{run:?}");
    let body = std::fs::read(&out).unwrap();
    let module = libmind::ir::compact::parse_mic3_envelope(&body).unwrap();
    let hash = libmind::ir::ir_trace_hash(&module);
    let forged = File {
        dir,
        body,
        map: file.map.clone(),
    }
    .with("evidence_chain.trace_hash", Some(Val::Bytes(hash.to_vec())))
    .with(
        "evidence_chain.determinism",
        Some(Val::Str("deterministic".into())),
    );
    let answer = forged.verify();
    if file.released() {
        assert_eq!((answer.plain, answer.require), (1, 1), "{answer:?}");
        assert!(
            answer
                .text
                .contains("a std function that the body calls reads the world"),
            "{answer:?}"
        );
    } else {
        answer.outside("world", &["read_file_native std.fs"]);
    }
}

/// Not proven, never `deterministic` for `verify`. The method is followed: its body sets the word.
#[test]
fn a_call_that_the_file_does_not_hold_is_not_proven() {
    let call = "import w;\n\npub fn f(d: w.Pair) -> i64 {\n    return d.mix(3);\n}\n";
    let method = |name: &str, body: &str| {
        let w = format!(
            "pub struct Pair {{\n    x: i64\n}}\n\ntrait Mix {{\n    fn mix(self, k: i64) -> i64\n}}\n\nimpl Mix for Pair {{\n    fn mix(self, k: i64) -> i64 {{\n        {body}\n    }}\n}}\n"
        );
        emit(name, &[("main.mind", call), ("w.mind", &w)], None)
    };
    let plain = method("origins-method", "return k;");
    let shows = method("origins-method-address", "return __mind_alloc(16) + k;");
    let clock = one(
        "origins-clock",
        "import std.time;\n\nfn main() -> i64 {\n    return time.now_ns();\n}\n",
    );
    for (file, origin, word, require) in [
        (plain, "pair_mix project:crate.w", "deterministic", 0),
        (shows, "pair_mix project:crate.w", "nondeterministic", 1),
        (clock, "now_ns std.time", "nondeterministic", 1),
    ] {
        assert_eq!(file.text(KEY), origin);
        assert_eq!(file.text("evidence_chain.determinism"), word, "{origin}");
        let answer = file.verify();
        assert_eq!((answer.plain, answer.require), (0, require), "{answer:?}");
        assert!(
            !answer.text.contains("\ndeterminism:      deterministic\n"),
            "{answer:?}"
        );
    }
}

/// A build links each source of the project and its C files, imported or not. A function there
/// that has the name of a runtime or std function takes its place, so the word is not given.
#[test]
fn a_linked_source_can_take_the_place_of_a_runtime_or_std_function() {
    let print = "fn main() -> i64 {\n    print(7);\n    return 0;\n}\n";
    let kind = "import std.json;\n\nfn main() -> i64 {\n    return json.jv_kind_bool();\n}\n";
    let own = |name: &str| format!("fn {name}(a: i64) -> i64 {{\n    return a;\n}}\n");
    let toml = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"a.c\", \"b.c\"]\n";
    let library = "extern \"C\" bind(\"libz.so.1\") {\n    fn zlibVersion() -> i64;\n}\n";
    let (print_i64, bool_kind, other) = (own("printI64"), own("jv_kind_bool"), own("free_name"));
    let prints = "printI64 runtime,printNewline runtime";
    for (tag, main, file, origins, reason) in [
        ("other", print, ("o.mind", other.as_str()), prints, None),
        (
            "runtime name",
            print,
            ("o.mind", print_i64.as_str()),
            "printI64 project:crate.o,printNewline runtime",
            Some("for code this body calls"),
        ),
        (
            "std name",
            kind,
            ("o.mind", bool_kind.as_str()),
            "jv_kind_bool project:crate.o",
            Some("for code this body calls"),
        ),
        (
            "C files",
            print,
            ("Mind.toml", toml),
            "+native_sources linked:2,printI64 runtime,printNewline runtime",
            Some("for linked code that this file does not hold"),
        ),
        (
            "library",
            print,
            ("o.mind", library),
            "+native_sources linked:1,printI64 runtime,printNewline runtime",
            Some("for linked code that this file does not hold"),
        ),
    ] {
        let made = emit("origins-linked", &[("main.mind", main), file], None);
        assert_eq!(made.text(KEY), origins, "{tag}");
        let word = made.text("evidence_chain.determinism");
        let answer = made.verify();
        let Some(reason) = reason else {
            assert_eq!(word, "deterministic", "{tag}");
            answer.proven(tag);
            continue;
        };
        assert_eq!(word, "nondeterministic", "{tag}");
        assert_eq!((answer.plain, answer.require), (0, 1), "{tag}: {answer:?}");
        assert!(answer.text.contains(reason), "{tag}: {answer:?}");
        let answer = made.stated().verify();
        taken_word(&answer, tag);
        if tag == "C files" {
            let line =
                "not proven, links code that this file does not hold (2 C files or libraries)";
            assert!(answer.text.contains(line), "{answer:?}");
        }
    }
}

/// A file without `main` is a library: the result of each of its functions is read outside.
#[test]
fn each_function_of_a_file_without_main_can_show_an_address() {
    let get = "pub fn get() -> i64 {\n    return __mind_alloc(16);\n}\n";
    let with_main =
        format!("{get}\nfn main() -> i64 {{\n    let p: i64 = get();\n    return 0;\n}}\n");
    let library = one("origins-library", get).verify();
    assert_eq!((library.plain, library.require), (0, 1), "{library:?}");
    let reason = "it can show a memory address, in function `get`";
    assert!(library.text.contains(reason), "{library:?}");
    one("origins-program", &with_main).verify().proven("main");
}

/// The stored word is the statement of the producer, `verify` proves it for no file here. The
/// word `nondeterministic` always refuses.
fn producer(files: &[(&str, &str)], word: &str) {
    let made = emit("origins-producer", files, None);
    let stored = made.text("evidence_chain.determinism");
    assert_eq!(stored, word, "{files:?}");
    let answer = made.verify();
    let refused = i32::from(word == "nondeterministic" || !only_project(&answer));
    assert_eq!((answer.plain, answer.require), (0, refused), "{answer:?}");
    taken_word(&made.stated().verify(), "producer");
}

/// Is the code that was not judged that of the project alone? For such a file
/// `--require-deterministic` takes the word of the producer.
fn only_project(answer: &Answer) -> bool {
    let list = answer.json["outside"].as_array().unwrap();
    let project = |entry: &serde_json::Value| entry.as_str().unwrap().contains(" project:");
    !list.is_empty() && list.iter().all(project)
}

/// A file that states `deterministic` and is not proven.
fn taken_word(answer: &Answer, tag: &str) {
    let refused = i32::from(!only_project(answer));
    assert_eq!(
        (answer.plain, answer.require),
        (0, refused),
        "{tag}: {answer:?}"
    );
    assert_eq!(answer.json["determinism"], "not_proven", "{tag}");
}

fn pair(main: &str, helper: &str, word: &str) {
    producer(&[("main.mind", main), ("helper.mind", helper)], word);
}

const GO: &str = "pub fn go(x: i64) -> i64 {\n    return x;\n}\n";
const PRINT_GO: &str = "import helper;\n\nfn main() -> i64 {\n    print(\"abc\");\n    print(helper.go(1));\n    return 0;\n}\n";

/// `go` is followed and clean; the print of the text reaches the function of `deep`.
#[test]
fn a_function_named_print_bytes_behind_a_followed_body_loses_the_word() {
    let go = "import deep;\n\npub fn go(x: i64) -> i64 {\n    return deep.k(x);\n}\n";
    let deep = "pub fn put(a: i64, n: i64) -> i64 {\n    print(a);\n    return 0;\n}\n\npub fn k(x: i64) -> i64 {\n    return x;\n}\n";
    let taken = deep.replace("put", "print_bytes");
    let files = |deep| {
        [
            ("main.mind", PRINT_GO),
            ("helper.mind", go),
            ("deep.mind", deep),
        ]
    };
    producer(&files(deep), "deterministic");
    producer(&files(&taken), "nondeterministic");
}

#[test]
fn a_method_with_the_lowered_name_print_bytes_loses_the_word() {
    let method = "pub struct Page {\n    a: i64\n}\n\npub trait T {\n    fn bytes(self, k: i64) -> i64\n}\n\nimpl T for Page {\n    fn bytes(self, k: i64) -> i64 {\n        return 0;\n    }\n}\n";
    let (other, taken) = (
        method.to_string() + GO,
        method.replace("Page", "Print") + GO,
    );
    pair(PRINT_GO, &other, "deterministic");
    pair(PRINT_GO, &taken, "nondeterministic");
}

/// The body holds one name for the print of the runtime and for the function of the project.
#[test]
fn a_print_name_of_the_project_that_gives_an_address_loses_the_word() {
    let main =
        "import helper;\n\nfn main() -> i64 {\n    print(helper.printI64(3));\n    return 0;\n}\n";
    let gives =
        "#[raw_memory(sealed)]\npub fn printI64(x: i64) -> i64 {\n    return __mind_alloc(8);\n}\n";
    pair(main, gives, "nondeterministic");
}

#[test]
fn an_address_that_a_print_name_of_the_project_takes_loses_the_word() {
    let main = "import helper;\n\n#[raw_memory(sealed)]\nfn main() -> i64 {\n    helper.printI64(1);\n    print(__mind_alloc(8));\n    return 0;\n}\n";
    let takes = GO.replace("go", "printI64");
    pair(main, &takes, "nondeterministic");
}
