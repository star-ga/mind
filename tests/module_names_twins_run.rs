// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two files that share a module name, each refusal beside the near program that keeps its value
//! (`E2046`): a folder module, a name that tells no two files apart, and a method.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
#[path = "common/module_rows.rs"]
mod module_rows;
use module_rows::*;

const MAIN: &str = "app/src/main.mind";
const UTIL: &str = "app/src/util/mod.mind";
const NET: &str = "app/src/net/util.mind";

/// A module with `imports` and the function `name`, which gives `value`.
fn module(imports: &[&str], name: &str, value: &str) -> String {
    let lines: String = imports.iter().map(|i| format!("{i};\n")).collect();
    lines + &format!("pub fn {name}() -> i64 {{\n    return {value};\n}}\n")
}

#[test]
fn a_file_with_the_name_of_a_folder_module_is_an_answer_for_its_functions() {
    let main = main_of(&["util", "h"], "util.wrap_one() + h()");
    let reach = module(&["import net.util"], "h", "0");
    let mut files = [
        (MAIN, main.as_str()),
        ("app/src/h.mind", reach.as_str()),
        (UTIL, ONE),
        (NET, TWO),
    ];
    refused(&files, &[UTIL, NET, "`import net.util;`"]);
    files[2].0 = "app/src/util/lib.mind";
    refused(&files, &[files[2].0, NET]);
    let whole = main_of(&["crate.util", "h"], "util.wrap_one() + h()");
    (files[0].1, files[2].0) = (whole.as_str(), UTIL);
    refused(&files, &[UTIL, NET]);
    files[0].1 = main.as_str();
    // The folder module passes the function on.
    let passes = module(&["pub import inner"], "own", "0");
    files[2].1 = passes.as_str();
    refused(
        &[&files[..], &[("app/src/inner.mind", ONE)]].concat(),
        &[UTIL, NET],
    );
    files[2].1 = ONE;
    // A file with the name says its module itself, and one without the function is no answer.
    files[2].0 = "app/src/util.mind";
    gives(&files, &[], 1);
    (files[2].0, files[3].1) = (UTIL, EXTRA);
    gives(&files, &[], 1);
    // A constant is found by its module.
    let (one, two) = (
        "pub const K: i64 = 1;\n".to_string(),
        "pub const K: i64 = 2;\n".to_string(),
    );
    let main = main_of(&["util", "h"], "util.K + h()");
    (files[0].1, files[2].1, files[3].1) = (main.as_str(), one.as_str(), two.as_str());
    gives(&files, &[], 1);
    // Both sides have one code, and it reads no other name.
    let near = [ONE, "pub const K: i64 = 1;\n"].concat();
    let main = main_of(&["util", "h"], "util.wrap_one() + h()");
    (files[0].1, files[2].1, files[3].1) = (main.as_str(), near.as_str(), ONE);
    gives(&files, &[], 1);
    // The folder module passes the other file on: that is one function.
    let main = main_of(&["util"], "util.wrap_one()");
    let on = module(&["pub import net.util"], "own", "0");
    gives(&[(MAIN, &main), (UTIL, &on), (NET, ONE)], &[], 1);
}

#[test]
fn a_folder_module_is_named_by_more_than_one_word_or_from_a_dependency() {
    let main = main_of(&["web.codec", "h"], "codec.wrap_one() + h()");
    let reach = module(&["import old.web.codec"], "h", "0");
    let mut files = [
        (MAIN, main.as_str()),
        ("app/src/h.mind", reach.as_str()),
        ("app/src/web/codec/mod.mind", ONE),
        ("app/src/old/web/codec.mind", TWO),
    ];
    refused(&files, &[files[2].0, files[3].0]);
    files[2].0 = "app/src/web/codec.mind";
    gives(&files, &[], 1);
    // The other file stands in a dependency, or the import does.
    let main = main_of(&["util", "x"], "util.wrap_one() + x()");
    let reach = module(&["import net.util"], "x", "0");
    let of_dep = [
        (MAIN, main.as_str()),
        (UTIL, ONE),
        ("lib/src/x.mind", reach.as_str()),
        ("lib/src/net/util.mind", TWO),
    ];
    refused(&of_dep, &[UTIL, of_dep[3].0]);
    let main = main_of(&["x", "net.util as q"], "x()");
    let user = module(&["import util"], "x", "util.wrap_one()");
    let mut in_dep = [
        (MAIN, main.as_str()),
        (NET, TWO),
        ("lib/src/x.mind", user.as_str()),
        ("lib/src/util/mod.mind", ONE),
    ];
    refused(&in_dep, &[NET, in_dep[3].0, "path dependency `lib`"]);
    in_dep[1].1 = EXTRA;
    gives(&in_dep, &[], 1);
    // The project has a file with the word that nothing else imports: each kind of name counts.
    let main = main_of(&["util"], "util.K");
    let foreign = [
        (MAIN, main.as_str()),
        (NET, "pub const K: i64 = 1;\n"),
        ("lib/src/util/mod.mind", "pub const K: i64 = 2;\n"),
    ];
    refused(&foreign, &[NET, foreign[2].0]);
}

#[test]
fn a_name_that_a_folder_module_gives_is_not_taken_from_the_other_import() {
    let main = main_of(&["codec", "util"], "codec.own() + wrap_one()");
    let own = module(&[], "own", "9");
    let mut files = [
        (MAIN, main.as_str()),
        ("app/src/util.mind", ONE),
        ("app/src/net/codec.mind", TWO),
        ("lib/src/codec.mind", own.as_str()),
    ];
    for file in ["app/src/util.mind", UTIL, "app/src/util/lib.mind"] {
        files[1].0 = file;
        gives(&files, &[], 10);
    }
    // The name comes from the import with two answers.
    files[1].1 = EXTRA;
    let both = [files[2].0, files[3].0];
    let far = [
        own.as_str(),
        "pub fn wrap_one() -> i64 {\n    return 3;\n}\n",
    ]
    .concat();
    files[3].1 = far.as_str();
    refused(&files, &both);
}

#[test]
fn a_name_with_one_code_tells_no_two_files_apart() {
    let port = "pub const PORT: i64 = 8080;\n";
    let (near, far) = (
        [port, EXTRA].concat(),
        [port, "pub const HOST: i64 = 2;\n"].concat(),
    );
    let main = main_of(&["config"], "config.PORT - 8000");
    let mut files = [
        (MAIN, main.as_str()),
        ("app/src/old/config.mind", near.as_str()),
        ("lib/src/config.mind", far.as_str()),
    ];
    gives(&files, &[], 80);
    let both = [files[1].0, files[2].0];
    let other = far.replace("8080", "8081");
    files[2].1 = other.as_str();
    refused(&files, &both);
    // The code is one, and it reads a name that is another one behind each file.
    let read = main_of(&["config"], "shown(300) - 299");
    files[0].1 = read.as_str();
    let head = "pub fn shown(x: i64) -> i64 {\n    ";
    for (body, one, two) in [
        (
            "return x + K;\n}\n",
            "pub const K: i64 = 0;\n",
            "pub const K: i64 = 1;\n",
        ),
        (
            "let t: T = x as T;\n    return t as i64;\n}\n",
            "pub type T = i64;\n",
            "pub type T = u8;\n",
        ),
        (
            "return x.rank();\n}\n",
            "pub fn i64_rank(x: i64) -> i64 {\n    return x;\n}\n",
            "pub fn i64_rank(x: i64) -> i64 {\n    return 2;\n}\n",
        ),
    ] {
        let texts = [one, two].map(|other| [head, body, other].concat());
        let near = (files[1].0, texts[0].as_str());
        refused(&[files[0], near, (files[2].0, &texts[1])], &both);
    }
    // The methods of a type, and an attribute, give it more than its code says.
    let go = "\nfn go() -> i64 {\n    let n: N = N { a: 300 };\n    return n.shown();\n}\n";
    let made = main_of(&["config"], "go() - 299") + go;
    let item = "pub struct N { a: i64 }\n";
    let methods = ["self.a", "2"].map(|value| {
        format!(
            "{item}trait Show {{\n    fn shown(self) -> i64;\n}}\nimpl Show for N {{\n    fn shown(self) \
             -> i64 {{\n        return {value};\n    }}\n}}\n"
        )
    });
    let far = (files[2].0, methods[1].as_str());
    refused(&[(MAIN, &made), (files[1].0, &methods[0]), far], &both);
    let tag = "\nfn go() -> i64 {\n    let e: E = E::B;\n    return e as i64;\n}\n";
    let main = main_of(&["config"], "go()") + tag;
    let plain = "pub enum E { A, B }\n";
    let near = [plain, EXTRA].concat();
    let near = (files[1].0, near.as_str());
    gives(&[(MAIN, &main), near, (files[2].0, plain)], &[], 1);
    let far = ["#[bimap]\n", plain].concat();
    refused(&[(MAIN, &main), near, (files[2].0, &far)], &both);
    let texts = [EXTRA, ONE].map(|other| [head, "return x;\n}\n", other].concat());
    (files[1].1, files[2].1) = (texts[0].as_str(), texts[1].as_str());
    gives(&files, &[], 1);
}

#[test]
fn a_name_of_one_file_of_the_build_says_its_file() {
    // A type of one name with another order of its fields.
    let go = "\nfn go() -> i64 {\n    let p: N = N { a: 3, b: 4 };\n    return p.b;\n}\n";
    let main = main_of(&["types", "b"], "go() + b.own()") + go;
    let both = module(
        &["import net.types as n", "import web.types as o"],
        "own",
        "0",
    );
    let near = "pub struct N { a: i64, b: i64 }\n";
    let mut files = [
        (MAIN, main.as_str()),
        ("app/src/b.mind", both.as_str()),
        ("app/src/net/types.mind", near),
        ("app/src/web/types.mind", near),
    ];
    for file in ["app/src/web/types.mind", "app/src/web/types/mod.mind"] {
        files[3] = (file, "pub struct W { b: i64, a: i64 }\n");
        gives(&files, &[], 4);
        files[3].1 = "pub struct N { b: i64, a: i64 }\n";
        refused(&files, &[files[2].0, file, "reads `N`"]);
    }
    // A function, which a check of the file alone does not find.
    let main = main_of(&["types", "b"], "types.wrap_one() + b.own()");
    let files = [
        (MAIN, main.as_str()),
        files[1],
        ("app/src/net/types/mod.mind", ONE),
        ("app/src/web/types/mod.mind", EXTRA),
    ];
    let td = made(&files, &[]);
    for (dir, args, _) in [COMMANDS[0], COMMANDS[4]] {
        let out = mindc(td.path(), dir, args);
        assert!(out.status.success(), "{args:?}\n{}", log(&out));
    }
    let ran = std::process::Command::new(td.path().join("app/t")).status();
    assert_eq!(ran.expect("run").code(), Some(1));
}

#[test]
fn the_text_says_what_a_method_can_mean() {
    let rank =
        |x: &str| format!("pub fn other_rank(p: i64) -> i64 {{\n    return {x};\n}}\n{EXTRA}");
    let (near, far) = (rank("1"), rank("2"));
    let go = "\npub struct Pair {\n    a: i64,\n}\n\npub fn pair_rank(p: &Pair) -> i64 {\n    return \
              p.a + 6;\n}\n\nfn go() -> i64 {\n    let p: Pair = Pair { a: 1 };\n    return p.rank();\n}\n";
    let main = main_of(&["codec"], "go()") + go;
    let mut files = [
        (MAIN, main.as_str()),
        ("app/src/net/codec.mind", near.as_str()),
        ("lib/src/codec.mind", far.as_str()),
    ];
    let means = "The program calls a method `rank`, which may mean the function `other_rank` of one \
                 of the two files, and nothing says which file gives it";
    refused(&files, &[files[1].0, files[2].0, means]);
    let main = main_of(&["codec"], "other_rank(1)");
    files[0].1 = main.as_str();
    let reads = "The program reads `other_rank`, and nothing says which file gives it";
    refused(&files, &[reads]);
}
