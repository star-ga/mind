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
