// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function without `pub` of one file never answers a bare call of another file when std
//! gives that name with no import: the built program and `mindc test` call the function of std.
//!
//! Mutants: with a `link_names::hides_private` that is always false the built values are wrong;
//! with an empty `yielding` the `mindc test` verdicts are wrong.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::{Command, Output};

/// A file whose own `string_len` answers 40, with a public function that calls it.
const SIDE: &str = "fn string_len(s: String) -> i64 {\n    return 40;\n}\npub fn forty() -> i64 {\n    let s: String = \"ab\";\n    return string_len(s);\n}\n";
/// The entry's text of five bytes.
const TEXT: &str = "    let s: String = \"abcde\";\n";

fn mindc(dir: &std::path::Path, args: &[&str]) -> Output {
    Command::new(common::mindc_bin())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run mindc")
}

/// Write the project whose entry imports `head` and computes `body`, with `files` beside it.
/// Build and run it, and ask `mindc test` whether the value is `claim`.
/// `None` when the build was routed through the capability-skip gate.
fn outcome(
    tag: &str,
    head: &str,
    body: &str,
    files: &[(&str, &str)],
    claim: i32,
) -> Option<(i32, String)> {
    let dir = common::scratch_dir(tag);
    let main = format!(
        "{head}fn value() -> i64 {{\n{body}}}\nfn main() -> i64 {{\n    return value()\n}}\n\
         #[test]\nfn value_is_right() {{\n    assert(value() == {claim}, \"value\");\n}}\n"
    );
    let toml = "[package]\nname = \"psn\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    std::fs::write(dir.join("Mind.toml"), toml).expect("write Mind.toml");
    std::fs::write(dir.join("main.mind"), main).expect("write main");
    for (name, text) in files {
        std::fs::write(dir.join(name), text).expect("write source");
    }
    let built = mindc(
        &dir,
        &[
            "build",
            "--backend",
            "mlir",
            "--emit=binary",
            "--out=p.bin",
            "main.mind",
        ],
    );
    if !common::gate::compiled("private_fn_std_name_run", &built) {
        return None;
    }
    let run = Command::new(dir.join("p.bin"))
        .current_dir(&dir)
        .output()
        .expect("run the built executable");
    let tested = mindc(&dir, &["test", "main.mind"]);
    let report = String::from_utf8_lossy(&tested.stdout).into_owned();
    // `None` is a signal: no value of a program here.
    Some((run.status.code().unwrap_or(-1), report))
}

/// The program and `mindc test` both give `right`.
fn right(tag: &str, head: &str, body: &str, files: &[(&str, &str)], right: i32) {
    let Some((value, report)) = outcome(tag, head, body, files, right) else {
        return;
    };
    assert_eq!(value, right, "{tag}: the built program");
    assert!(report.contains("1 passed; 0 failed"), "{tag}: {report}");
}

#[test]
fn a_private_function_does_not_answer_a_bare_call_of_a_std_name() {
    let body = format!("{TEXT}    return string_len(s) + side.forty();\n");
    let unimported = "pub fn string_len(s: String) -> i64 {\n    return 70;\n}\n";
    let files = [("side.mind", SIDE), ("unused.mind", unimported)];
    // std counts 5, the call inside of side.mind keeps side's own function (40).
    right("psn_len", "import side;\n", &body, &files, 45);
}

#[test]
fn vec_len_and_map_len_of_std_stay_beside_private_ones() {
    let side = "fn vec_len(n: i64) -> i64 {\n    return n + 10;\n}\nfn map_len(n: i64) -> i64 {\n    return n * 2;\n}\npub fn go(n: i64) -> i64 {\n    return vec_len(n) + map_len(n);\n}\n";
    let body = "    let mut v = vec_new();\n    v = vec_push(v, 1);\n    v = vec_push(v, 2);\n    v = vec_push(v, 3);\n    let mut m = map_new();\n    m = map_insert(m, 1, 10);\n    m = map_insert(m, 2, 20);\n    return side.go(5) * 10 + vec_len(v) + map_len(m);\n";
    right(
        "psn_vec_map",
        "import side;\n",
        body,
        &[("side.mind", side)],
        255,
    );
}

#[test]
fn another_reader_and_two_private_functions_of_the_name_mean_std() {
    let other = "import side;\npub fn three() -> i64 {\n    let s: String = \"abc\";\n    return string_len(s);\n}\n";
    let more = "fn string_len(s: String) -> i64 {\n    return 50;\n}\npub fn fifty() -> i64 {\n    let s: String = \"ab\";\n    return string_len(s);\n}\n";
    let files = [
        ("side.mind", SIDE),
        ("other.mind", other),
        ("more.mind", more),
    ];
    let head = "import other;\nimport side;\nimport more;\n";
    let body = "    return other.three() + side.forty() + more.fifty();\n";
    right("psn_readers", head, body, &files, 93);
}

#[test]
fn a_private_function_with_other_parameters_does_not_judge_the_call() {
    let side = "fn string_len(a: i64, b: i64) -> i64 {\n    return a + b;\n}\npub fn forty() -> i64 {\n    return string_len(30, 10);\n}\n";
    let body = format!("{TEXT}    return string_len(s) + side.forty();\n");
    right(
        "psn_arity",
        "import side;\n",
        &body,
        &[("side.mind", side)],
        45,
    );
}

#[test]
fn a_name_that_the_runtime_support_gives_means_the_runtime() {
    // The runtime's `is_dir_fd` answers 0 for a descriptor that is not open.
    let side = "fn is_dir_fd(fd: i64) -> i64 {\n    return 9;\n}\npub fn go() -> i64 {\n    return is_dir_fd(1);\n}\n";
    let body = "    return is_dir_fd(0 - 1) * 10 + side.go();\n";
    right(
        "psn_runtime",
        "import side;\n",
        body,
        &[("side.mind", side)],
        9,
    );
    // With other parameters the private function does not judge the call either.
    let side = "fn is_dir_fd(a: i64, b: i64) -> i64 {\n    return a + b;\n}\npub fn go() -> i64 {\n    return is_dir_fd(4, 5);\n}\n";
    right(
        "psn_runtime_arity",
        "import side;\n",
        body,
        &[("side.mind", side)],
        9,
    );
}

#[test]
fn own_and_public_functions_and_other_names_keep_their_meaning() {
    let public = format!("pub {SIDE}");
    let body = format!("{TEXT}    return string_len(s) + side.forty();\n");
    let files = [("side.mind", public.as_str())];
    right("psn_pub", "import side;\n", &body, &files, 80);
    let own = "import side;\nfn string_len(s: String) -> i64 {\n    return 7;\n}\n";
    right("psn_own", own, &body, &[("side.mind", SIDE)], 47);
    let open = "pub fn string_len(s: String) -> i64 {\n    return 90;\n}\n";
    let files = [("side.mind", SIDE), ("open.mind", open)];
    right(
        "psn_one_pub",
        "import side;\nimport open;\n",
        &body,
        &files,
        130,
    );
    // `use side.string_len` names the item: it keeps the meaning that it had, on both routes.
    let head = "use side.string_len;\nimport side;\n";
    right("psn_item", head, &body, &[("side.mind", SIDE)], 80);
    // std has no `twice`: the private function still answers, as before.
    let side = "fn twice(n: i64) -> i64 {\n    return n * 2;\n}\npub fn forty() -> i64 {\n    return 40;\n}\n";
    let body = "    return twice(2) + side.forty();\n";
    right(
        "psn_no_std_name",
        "import side;\n",
        body,
        &[("side.mind", side)],
        44,
    );
}

#[test]
fn mindc_test_refutes_a_wrong_claim() {
    let body = format!("{TEXT}    return string_len(s) + side.forty();\n");
    let files = [("side.mind", SIDE)];
    let Some((_, report)) = outcome("psn_control", "import side;\n", &body, &files, 80) else {
        return;
    };
    assert!(report.contains("0 passed; 1 failed"), "{report}");
}

/// A call written behind `std.posix` means the function of std, also where an `export { .. }`
/// list keeps a function of that name to its file. Mutant: with a `kept_own` that is always
/// false the own function takes the link name of std and the program returns another value.
#[test]
fn a_call_behind_std_posix_reaches_std_beside_an_own_function_of_the_name() {
    let lib = "import std.posix;\nexport { own, real }\nfn umask(mask: i64) -> i64 {\n    return 7000 + mask;\n}\nfn own() -> i64 {\n    return umask(1);\n}\nfn real() -> i64 {\n    let old: i64 = posix.umask(18);\n    return posix.umask(old);\n}\n";
    // Each pair of calls reads back 18 and puts the mask of the run back.
    let body = "    let old: i64 = posix.umask(18);\n    let seen: i64 = posix.umask(old);\n    if lib_io.own() == 7001 {\n        return lib_io.real() + seen;\n    }\n    return 1;\n";
    let head = "import std.posix;\nimport lib_io;\n";
    let files = [("lib_io.mind", lib)];
    let Some((value, _)) = outcome("psn_posix", head, body, &files, 36) else {
        return;
    };
    assert_eq!(value, 36, "the built program");
}

/// The check reads the declarations of the function that the call means (`link_names`): in the
/// file of a private function its own one, in each other file the one of std.
#[test]
fn the_check_reads_the_function_that_the_call_means() {
    let own = "import std.bignum;\nimport std.bignum_text;\nfn big_to_string(x: i64) -> i64 {\n    return x + 6;\n}\n";
    right(
        "psn_link_own",
        own,
        "    return big_to_string(1);\n",
        &[],
        7,
    );
    // The own function takes a number, so the call with a record is wrong.
    let dir = common::scratch_dir("psn_link_record");
    let main = format!(
        "{own}fn main() -> i64 {{\n    let b = big_from_i64(123);\n    return big_to_string(b);\n}}\n"
    );
    std::fs::write(dir.join("main.mind"), main).expect("write main");
    let checked = mindc(&dir, &["check", "--no-fmt", "main.mind"]);
    let log = String::from_utf8_lossy(&checked.stderr).into_owned()
        + &String::from_utf8_lossy(&checked.stdout);
    assert!(!checked.status.success() && log.contains("E2001"), "{log}");
    let side = "fn big_to_string(x: i64) -> i64 {\n    return 7;\n}\npub fn seven() -> i64 {\n    return big_to_string(1);\n}\n";
    let head = "import side;\nimport std.bignum;\nimport std.bignum_text;\n";
    let far = "    let b = big_from_i64(123);\n    let s = big_to_string(b);\n    return s.len() * 10 + side.seven();\n";
    // Only the built program: `mindc test` has no link names.
    if let Some((value, _)) = outcome("psn_link_far", head, far, &[("side.mind", side)], 37) {
        assert_eq!(value, 37, "psn_link_far: the built program");
    }
}

/// A std module that needs no import has the MIND body of some runtime names (`std.io`,
/// `std.fs`). Such a name is no name of `std.vec`, `std.map` or `std.string`, so the function of
/// the program answers it, with or without `pub`, as it does any other name.
///
/// Mutant: with a `program_names::given_without_import` that asks only for the declaration, the
/// call reaches the runtime helper of the same name.
#[test]
fn a_private_function_answers_a_name_of_a_std_module_that_is_not_imported() {
    let body = "    return side.go() * 0 + print_bytes(3, 4);\n";
    for (tag, public) in [("psn_bytes", ""), ("psn_bytes_pub", "pub ")] {
        let side = format!(
            "{public}fn print_bytes(a: i64, b: i64) -> i64 {{\n    return a * 10 + b;\n}}\npub fn go() -> i64 {{\n    return print_bytes(1, 2);\n}}\n"
        );
        right(tag, "import side;\n", body, &[("side.mind", &side)], 34);
    }
    let side = "fn string_trim(n: i64) -> i64 {\n    return n + 1;\n}\n";
    let (head, trim) = ("import side;\n", "    return string_trim(40);\n");
    right("psn_trim", head, trim, &[("side.mind", side)], 41);
    let own = "import side;\nfn print_bytes(a: i64, b: i64) -> i64 {\n    return a * 10 + b;\n}\n";
    let side = "pub fn go() -> i64 {\n    return 0;\n}\n";
    right("psn_bytes_own", own, body, &[("side.mind", side)], 34);
    let side = "fn read_to_string(a: i64, b: i64) -> i64 {\n    return a * 10 + b;\n}\npub fn go() -> i64 {\n    return 0;\n}\n";
    let body = "    return read_to_string(3, 4);\n";
    right(
        "psn_read",
        "import side;\n",
        body,
        &[("side.mind", side)],
        34,
    );
    let side = "fn print_bytes(a: i64) -> i64 {\n    return a + 30;\n}\npub fn go() -> i64 {\n    return 0;\n}\n";
    let body = "    return print_bytes(4);\n";
    right(
        "psn_bytes_arity",
        "import side;\n",
        body,
        &[("side.mind", side)],
        34,
    );
}

/// A file that imports the std module means its function, in the build and in `mindc test`.
#[test]
fn an_imported_std_module_answers_before_a_private_function() {
    let side = "fn print_bytes(a: i64, b: i64) -> i64 {\n    return a * 10 + b + 9;\n}\npub fn go() -> i64 {\n    return 0;\n}\n";
    let head = "import std.io;\nimport side;\n";
    let body = "    return print_bytes(0, 0) + 5;\n";
    // `mindc test` has no `print_bytes` of std: it must not grade the private one (14) as right.
    let Some((value, report)) = outcome("psn_bytes_std", head, body, &[("side.mind", side)], 14)
    else {
        return;
    };
    assert_eq!(value, 5, "psn_bytes_std: the built program");
    assert!(!report.contains("1 passed"), "psn_bytes_std: {report}");
}

/// `mindc test` gives a call the function of an imported std module too, also where the runtime
/// has no function of the name.
#[test]
fn mindc_test_means_the_imported_std_function_as_the_build_does() {
    let side =
        "fn jv_kind_bool() -> i64 {\n    return 99;\n}\npub fn one() -> i64 {\n    return 1;\n}\n";
    let head = "import std.json;\nimport side;\n";
    let body = "    return jv_kind_bool() + side.one();\n";
    right("psn_json", head, body, &[("side.mind", side)], 2);
}

/// The runtime helper takes one argument. A call with two does not mean it.
#[test]
fn a_call_with_another_arity_than_the_runtime_helper_means_the_own_function() {
    let side = "fn is_dir_fd(a: i64, b: i64) -> i64 {\n    return a * 10 + b;\n}\npub fn go() -> i64 {\n    return 0;\n}\n";
    let body = "    return is_dir_fd(3, 4);\n";
    right(
        "psn_fd_two",
        "import side;\n",
        body,
        &[("side.mind", side)],
        34,
    );
}

/// A call that no function takes is refused as for any other name. The runtime helper does not
/// take it in silence.
///
/// Mutant: with the runtime helper beside a private function in `candidates`, the program builds.
#[test]
fn a_call_with_fewer_arguments_than_the_own_function_is_refused() {
    for name in ["print_bytes", "read_to_string", "is_dir_fd"] {
        let dir = common::scratch_dir("psn_short");
        let toml =
            "[package]\nname = \"psn\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
        let main = format!("import side;\nfn main() -> i64 {{\n    return {name}(3, 4);\n}}\n");
        let side = format!(
            "fn {name}(a: i64, b: i64, c: i64) -> i64 {{\n    return 30 + c;\n}}\npub fn go() -> i64 {{\n    return 0;\n}}\n"
        );
        std::fs::write(dir.join("Mind.toml"), toml).expect("write Mind.toml");
        std::fs::write(dir.join("main.mind"), main).expect("write main");
        std::fs::write(dir.join("side.mind"), side).expect("write side");
        let built = mindc(
            &dir,
            &[
                "build",
                "--backend",
                "mlir",
                "--emit=binary",
                "--out=p.bin",
                "main.mind",
            ],
        );
        let log = format!(
            "{}{}",
            String::from_utf8_lossy(&built.stdout),
            String::from_utf8_lossy(&built.stderr)
        );
        assert!(
            !built.status.success() && log.contains("E2005"),
            "{name}:\n{log}"
        );
    }
}

/// A runtime name that no file of the program declares keeps its meaning.
#[test]
fn a_runtime_name_without_an_own_function_stays_the_runtime() {
    let side = "pub fn go() -> i64 {\n    return 7;\n}\n";
    let body = "    return is_dir_fd(0 - 1) * 100 + print_bytes(0, 0) * 10 + side.go();\n";
    // Only the built program: `mindc test` has no `print_bytes` of the runtime.
    if let Some((value, _)) = outcome(
        "psn_no_own",
        "import side;\n",
        body,
        &[("side.mind", side)],
        7,
    ) {
        assert_eq!(value, 7, "psn_no_own: the built program");
    }
}

/// A file with an `export { .. }` list gives out what the list names: a `pub` function that it
/// leaves out does not stand before std, in the build and in `mindc test`.
#[test]
fn a_pub_function_that_the_export_list_leaves_out_does_not_stand_before_std() {
    let side = "export { other }\nfn other() -> i64 {\n    return 1;\n}\npub fn string_len(s: String) -> i64 {\n    return 40;\n}\n";
    let body = format!("{TEXT}    return string_len(s) + side.other();\n");
    let files = [("side.mind", side)];
    right("psn_unlisted", "import side;\n", &body, &files, 6);
}
