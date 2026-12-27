// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! The MAP server finds the target of `patch.delete`, `patch.replace` and
//! `query.node` by its whole name, in the line form and in the heredoc form.
//!
//! Each case starts `mind-ai`, loads a module, sends one request and dumps the
//! module. The whole output is compared, so a line that must stay is checked
//! in every case.
//!
//! The last cases hold the byte limit of a module, the text of an answer, the
//! mode words and what `check`, `verify` and `lint` say.

use std::io::Write;
use std::process::{Command, Stdio};

const HEAD: &str = "\
mic@1
S0 \"x\"
T0 f32
N0 const.i64 5 T0
N100 const.i64 7 T0
N10 relu N0 T0
";
const N1: &str = "N1 add N0 N0 T0\n";
const N2: &str = "N2 mul N0 N0 T0\n";
const NEW_N1: &str = "N1 const.i64 9 T0\n";

/// A module with the given lines for `N1` and `N2`. `N100` and `N10` stand in
/// front of `N1`, so a search by the start of a line meets them first.
fn module(n1: &str, n2: &str) -> String {
    format!("{HEAD}{n1}{n2}O N2")
}

fn answers(requests: &str) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_mind-ai"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("start mind-ai");
    let mut stdin = child.stdin.take().expect("stdin of mind-ai");
    stdin
        .write_all(requests.as_bytes())
        .expect("send the requests");
    drop(stdin);
    let out = child.wait_with_output().expect("wait for mind-ai");
    assert!(out.status.success(), "mind-ai ended with {}", out.status);
    String::from_utf8(out.stdout).expect("the answers are UTF-8")
}

/// `request` gets `answer` and leaves the module `after` behind.
#[track_caller]
fn check(before: &str, request: &str, answer: &str, after: &str) {
    let got = answers(&format!(
        "@1 load.mic <<EOF\n{before}\nEOF\n@2 {request}\n@3 dump\n"
    ));
    let loaded = "=1 ok nodes=5 types=1 symbols=1";
    let want = format!("{loaded}\n=2 {answer}\n=3 ok <<EOF\n{after}\nEOF\n");
    assert_eq!(got, want, "request {request:?}");
}

#[test]
fn delete_removes_the_named_node_only() {
    let before = module(N1, N2);
    let after = module("", N2);
    check(&before, "patch.delete N1", "ok", &after);
    check(&before, "patch.delete  N1", "ok", &after);
    check(&before, "patch.delete N1 <<EOF\nEOF", "ok", &after);
    check(&before, "patch.delete  N1 <<EOF\nEOF", "ok", &after);
    check(&before, "patch.delete <<EOF\nN1\nEOF", "ok", &after);
    check(&before, "patch.delete <<EOF\n  N1\nEOF", "ok", &after);
}

#[test]
fn an_indented_line_is_found() {
    let before = module("  N1 add N0 N0 T0\n", N2);
    let after = module("", N2);
    check(&before, "patch.delete N1", "ok", &after);
}

#[test]
fn a_line_that_names_n10_does_not_depend_on_n1() {
    let n2 = "N2 mul N10 N100 T0\n";
    let before = module(N1, n2);
    let after = module("", n2);
    check(&before, "patch.delete N1", "ok", &after);
    check(&before, "patch.delete <<EOF\nN1\nEOF", "ok", &after);
}

#[test]
fn a_node_with_dependents_stays() {
    let refused = "err msg=\"N1 has dependents\"";
    let before = module(N1, "N2 mul N10 N1 T0\n");
    check(&before, "patch.delete N1", refused, &before);
    check(&before, "patch.delete <<EOF\nN1\nEOF", refused, &before);
    // The name of the dependent can begin with the name of the target.
    let before = module(N1, N2).replace("N10 relu N0", "N10 relu N1");
    check(&before, "patch.delete N1", refused, &before);

    let refused = "err msg=\"N2 has dependents\"";
    let before = module(N1, N2);
    check(&before, "patch.delete N2", refused, &before);
    let before = module(N1, "N3 mul N0 N0 T0\n");
    check(&before, "patch.delete N2", refused, &before);
}

#[test]
fn replace_changes_the_named_node_only() {
    let before = module(N1, N2);
    let after = module(NEW_N1, N2);
    let new = "N1 const.i64 9 T0";
    check(&before, &format!("patch.replace N1 {new}"), "ok", &after);
    check(&before, &format!("patch.replace  N1 {new}"), "ok", &after);
    check(&before, &format!("patch.replace N1  {new}"), "ok", &after);
    let request = format!("patch.replace N1 <<EOF\n{new}\nEOF");
    check(&before, &request, "ok", &after);
    let request = format!("patch.replace  N1 <<EOF\n{new}\nEOF");
    check(&before, &request, "ok", &after);
    let request = format!("patch.replace <<EOF\nN1 {new}\nEOF");
    check(&before, &request, "ok", &after);
    let request = format!("patch.replace <<EOF\nN1\n{new}\nEOF");
    check(&before, &request, "ok", &after);
}

#[test]
fn replace_without_a_new_line_is_refused() {
    let before = module(N1, N2);
    let refused = "err msg=\"missing node content\"";
    check(&before, "patch.replace N1", refused, &before);
    check(&before, "patch.replace N1   ", refused, &before);
    check(&before, "patch.replace N1 <<EOF\nEOF", refused, &before);
    check(
        &before,
        "patch.replace <<EOF\nN1\n  \nEOF",
        refused,
        &before,
    );
}

#[test]
fn replace_without_a_line_for_the_node_is_refused() {
    // N10 names N1, so N1 must stay in the module.
    let before = module(N1, N2).replace("N10 relu N0", "N10 relu N1");
    let refused = "err msg=\"missing node content\"";
    for text in ["const.i64 9 T0", "N2 add N0 N0 T0", "N10 relu N1 T0"] {
        let request = format!("patch.replace N1 {text}");
        check(&before, &request, refused, &before);
        let request = format!("patch.replace N1 <<EOF\n{text}\nEOF");
        check(&before, &request, refused, &before);
    }
}

#[test]
fn replace_takes_more_lines_with_one_for_the_node() {
    let before = module(N1, N2);
    let new = "N5 const.i64 1 T0\nN1 add N5 N0 T0\n";
    let after = module(new, N2);
    let request = format!("patch.replace N1 <<EOF\n{new}EOF");
    check(&before, &request, "ok", &after);
}

#[test]
fn query_answers_for_the_named_node() {
    let before = module(N1, N2);
    let answer = "ok kind=add inputs=[N0,N0] type=T0";
    check(&before, "query.node N1", answer, &before);
    check(&before, "query.node  N1", answer, &before);
    check(&before, "query.node N1 <<EOF\nEOF", answer, &before);
    check(&before, "query.node  N1 <<EOF\nEOF", answer, &before);
    check(&before, "query.node <<EOF\nN1\nEOF", answer, &before);
    let answer = "ok kind=relu inputs=[N0] type=T0";
    check(&before, "query.node N10", answer, &before);
}

#[test]
fn a_request_without_a_target_is_refused() {
    let before = module(N1, N2);
    let refused = "err code=E006 msg=\"missing node id\"";
    for command in ["patch.delete", "patch.replace", "query.node"] {
        check(&before, command, refused, &before);
        check(&before, &format!("{command}   "), refused, &before);
        let request = format!("{command} <<EOF\nEOF");
        check(&before, &request, refused, &before);
        let request = format!("{command}   <<EOF\n  \n\nEOF");
        check(&before, &request, refused, &before);
    }
}

#[test]
fn a_target_outside_the_module_is_refused() {
    let before = module(N1, N2);
    for command in ["patch.delete", "patch.replace", "query.node"] {
        for target in ["N7", "N", "N1000"] {
            let refused = format!("err msg=\"node {target} not found\"");
            let request = format!("{command} {target}");
            check(&before, &request, &refused, &before);
            let request = format!("{command} <<EOF\n{target}\nEOF");
            check(&before, &request, &refused, &before);
        }
    }
    let refused = "err msg=\"node N7 not found\"";
    let request = "patch.replace N7 <<EOF\nN7 const.i64 9 T0\nEOF";
    check(&before, request, refused, &before);
}

#[test]
fn insert_keeps_the_heredoc_body() {
    let before = module(N1, N2);
    let after = format!("{before}\nN3 const.i64 3 T0\n");
    let request = "patch.insert <<EOF\nN3 const.i64 3 T0\nEOF";
    check(&before, request, "ok id=N3", &after);
}

/// Load `module` and send `requests`; the answers after the one of the load.
fn after_load(module: &str, requests: &str) -> String {
    let got = answers(&format!("@1 load.mic <<EOF\n{module}\nEOF\n{requests}"));
    got.split_once('\n')
        .expect("the answer of the load")
        .1
        .to_string()
}

#[test]
fn a_replace_keeps_one_line_for_the_target() {
    let module = "mic@1\nT0 f32";
    let request = "@2 patch.replace T0 <<EOF\nT0 f32\nT0 f32\nEOF\n";
    let got = after_load(module, &format!("{}@3 query.stats\n", request.repeat(3)));
    assert!(!got.contains(" ok\n"), "{got}");
    assert!(got.ends_with("=3 ok nodes=0 types=1 symbols=0\n"), "{got}");
    // A target that two lines of the module define is not replaced.
    let got = after_load("mic@1\nT0 f32\nT0 f32", "@2 patch.replace T0 T0 i64\n");
    assert!(got.starts_with("=2 err "), "{got}");
}

#[test]
fn a_module_has_a_byte_limit() {
    let body = format!("#{}\n", "a".repeat(1_000_000)).repeat(15);
    let insert = format!("@2 patch.insert <<EOF\n{body}EOF\n");
    let got = after_load("mic@1", &format!("{}@3 query.stats\n", insert.repeat(5)));
    assert_eq!(got.matches("=2 ok id=N?").count(), 4, "{got}");
    assert!(got.contains("=2 err code=E105 "), "{got}");
}

#[test]
fn an_answer_holds_no_line_end_and_no_end_mark_of_a_request() {
    let module = "mic@1\nT0 f32";
    for command in ["query.node", "patch.delete"] {
        let got = after_load(module, &format!("@2 {command} <<EOF\nX\nY\nEOF\n"));
        assert_eq!(got, "=2 err msg=\"node not found\"\n", "{command}");
    }
    let got = after_load(module, "@2 say\"it now\n");
    assert_eq!(got, "=2 err code=E005 msg=\"unknown command\"\n");
    for request in ["patch.insert EOF", "patch.insert <<EOF\nx\rEOF\nEOF"] {
        let got = after_load(module, &format!("@2 {request}\n@3 dump\n"));
        assert!(got.starts_with("=2 err "), "{request}: {got}");
        assert!(got.ends_with("=3 ok <<EOF\nmic@1\nT0 f32\nEOF\n"), "{got}");
    }
}

#[test]
fn a_mode_word_that_the_server_does_not_know_is_refused() {
    let status = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_mind-ai"))
            .args(args)
            .stdin(Stdio::null())
            .output()
            .expect("run mind-ai")
            .status
            .code()
    };
    assert_eq!(status(&["--mode", "no_io,no_unsafe,pure_only"]), Some(0));
    for args in [&["--mode", "noio"][..], &["--mode"], &["--mode=no_io"]] {
        assert_eq!(status(args), Some(2), "{args:?}");
    }
    assert!(answers("@1 hello mode=no_io\n").starts_with("=1 ok "));
    assert!(answers("@1 hello mode=no_io,no_net\n").starts_with("=1 err "));
}

#[test]
fn every_mode_holds_because_no_command_reaches_outside() {
    let source = [
        include_str!("../src/bin/mind-ai.rs"),
        include_str!("../src/bin/mind-ai/guards.rs"),
        include_str!("../src/bin/mind-ai/check.rs"),
        include_str!("../src/bin/mind-ai/capped_line.rs"),
    ];
    for text in source {
        let product = text.split("#[cfg(test)]").next().expect("product lines");
        for reach in [
            "fs::",
            "net::",
            "use std::{",
            "process::Command",
            "File::",
            "unsafe {",
        ] {
            assert!(!product.contains(reach), "the server uses {reach}");
        }
    }
}

#[test]
fn check_and_verify_read_the_module() {
    for module in [
        "mic@1\nN0 add N7 N7 T9\nO N0",
        "mic@1\nN0 const.i64 1 T0\nN0 const.i64 2 T0\nO N0",
        "mic@1\nT0 [f32;LONG]\nN0 const.tensor T0\nO N0",
    ] {
        let module = module.replace("LONG", &"d".repeat(300));
        for command in ["check", "verify"] {
            let got = after_load(&module, &format!("@2 {command}\n"));
            assert!(
                got.starts_with("=2 ok diags=1 <<EOF\nE:"),
                "{command}: {got}"
            );
            assert!(got.ends_with("\nEOF\n") && got.len() < 400, "{got}");
        }
    }
    // A node whose number holds the text of another one is defined.
    let module = "mic@1\nN99 const.i64 1 T0\nN0 add N99 N99 T0\nO N0";
    assert_eq!(after_load(module, "@2 check\n"), "=2 ok diags=0\n");
}

#[test]
fn lint_names_the_nodes_without_a_use() {
    let module = "mic@1\nN0 const.i64 1 T0\nN1 const.i64 2 T0\nO N0";
    let hint = "=2 ok hints=1 <<EOF\nH:line 3:node N1 has no use\nEOF\n";
    assert_eq!(after_load(module, "@2 lint\n"), hint);
    let used = module.replace("O N0", "O N0\nO N1");
    assert_eq!(after_load(&used, "@2 lint\n"), "=2 ok hints=0\n");
    let got = after_load("mic@1\nN0 nothing", "@2 lint\n");
    assert!(got.starts_with("=2 err "), "{got}");
}
