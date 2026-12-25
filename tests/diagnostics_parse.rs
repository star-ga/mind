// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the “License”);
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an “AS IS” BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

use libmind::parser;

#[path = "diagnostics_parse/chains.rs"]
mod chains;
#[path = "diagnostics_parse/rows.rs"]
mod rows;
use chains::arms_main;
use rows::{MINDC, depth_shape, run};

/// Writes a program with a list of the given length.
type Program = Box<dyn Fn(usize) -> String>;

#[test]
fn shows_pretty_error_for_unexpected_paren() {
    let src = ")";
    let Err(diags) = parser::parse_with_diagnostics(src) else {
        panic!("expected error");
    };
    let joined = diags
        .iter()
        .map(|d| libmind::diagnostics::render(src, d))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("error"));
    assert!(joined.contains("line 1"));
    assert!(joined.contains("^")); // caret present
}

#[test]
fn shows_error_for_unclosed_paren() {
    let src = "(";
    let Err(diags) = parser::parse_with_diagnostics(src) else {
        panic!("expected error");
    };
    let s = libmind::diagnostics::render(src, &diags[0]);
    assert!(s.contains("line 1"));
    assert!(s.contains("^"));
}

// Issue #200: an unsupported prefix token must be reported AT that token's own
// span, naming the token — never unwound to an earlier expression checkpoint in
// a different, well-formed function. The `@` below sits on line 6, column 5.
#[test]
fn unsupported_prefix_token_reports_at_token_span() {
    let src = "fn aaa() -> i64 {\n    let a = 1\n    a\n}\nfn bbb() -> i64 {\n    @foo\n}\n";
    let Err(diags) = parser::parse_with_diagnostics(src) else {
        panic!("expected a parse error");
    };
    let span = diags[0]
        .span
        .as_ref()
        .expect("diagnostic must carry a span");
    assert_eq!(span.line, 6, "error must point at the `@` line, not unwind");
    assert_eq!(span.column, 5, "error must point at the `@` column");
    assert!(
        diags[0].message.contains("unexpected `@`"),
        "message should name the offending token, got: {}",
        diags[0].message
    );
}

// Issue #200: same guarantee inside a deeper `else if` block-expression — the
// historical failure mode re-reported at an earlier `else if` checkpoint. The
// `@` below is on line 7, column 9.
#[test]
fn unsupported_prefix_in_else_if_branch_reports_at_token() {
    let src = concat!(
        "fn f(n: i64) -> i64 {\n",
        "    if n == 0 {\n",
        "        10\n",
        "    } else if n == 1 {\n",
        "        20\n",
        "    } else if n == 2 {\n",
        "        @bad\n",
        "    } else {\n",
        "        40\n",
        "    }\n",
        "}\n",
    );
    let Err(diags) = parser::parse_with_diagnostics(src) else {
        panic!("expected a parse error");
    };
    let span = diags[0].span.as_ref().expect("span");
    assert_eq!(span.line, 7);
    assert_eq!(span.column, 9);
    assert!(diags[0].message.contains("unexpected `@`"));
}

// A duplicate enum variant name must be rejected loud at parse. Without this the
// resolver collects variants into a `BTreeSet`, which silently absorbs the dup —
// leaving the enum with fewer distinct tags than written (a fail-open the
// downstream discriminant / niceness machinery can only catch at runtime).
#[test]
fn rejects_duplicate_enum_variant() {
    let src = "enum Currency {\n    AUD,\n    JPY,\n    AUD,\n    USD,\n}\n";
    let Err(diags) = parser::parse_with_diagnostics(src) else {
        panic!("expected a parse error for the duplicate variant");
    };
    let joined = diags
        .iter()
        .map(|d| d.message.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        joined.contains("duplicate enum variant") && joined.contains("AUD"),
        "expected a duplicate-variant diagnostic naming `AUD`, got: {joined}"
    );
}

// A well-formed enum with distinct variant names must still parse cleanly.
#[test]
fn accepts_distinct_enum_variants() {
    let src = "enum Currency {\n    AUD,\n    JPY,\n    USD,\n}\n";
    assert!(
        parser::parse_with_diagnostics(src).is_ok(),
        "a distinct-variant enum must parse without error"
    );
}

/// `mindc check` over `src` with a deadline: a retry or a rescan that grows faster
/// than the input shows as a hang, not as a result.
fn check_within(secs: u64, src: &str) -> (Option<i32>, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("probe.mind");
    std::fs::write(&path, src).expect("write source");
    let mut child = std::process::Command::new(MINDC)
        .args(["check", path.to_str().expect("utf-8 path")])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn");
    let end = std::time::Instant::now() + std::time::Duration::from_secs(secs);
    while child.try_wait().expect("wait").is_none() {
        assert!(
            std::time::Instant::now() < end,
            "the parse did not finish in time"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let out = child.wait_with_output().expect("output");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code(), text)
}

// The `tensor.*` calls try a dedicated form and re-parse as a generic call when
// it fails. Every level doubled the work, so a short source never finished.
#[test]
fn tensor_call_retry_does_not_double_per_level() {
    let wrap = |k: usize, inner: &str| {
        format!(
            "fn f(x: i64) -> i64 {{\n    return {}{inner}{}\n}}\n",
            "tensor.sum(".repeat(k),
            ")".repeat(k)
        )
    };
    // 20 calls around 300 parentheses: past the nesting limit at the bottom.
    let bomb = wrap(20, &format!("{}x{}", "(".repeat(300), ")".repeat(300)));
    let refused = [
        ("bomb k=20", bomb),
        ("bomb k=24", wrap(24, &"(".repeat(300))),
        // The same calls, nested past the limit with nothing else in them.
        ("calls k=300", wrap(300, "x")),
    ];
    for (name, src) in refused {
        let (code, text) = check_within(60, &src);
        assert_eq!(code, Some(1), "{name}: {text}");
        assert!(text.contains("E1108"), "{name}: {text}");
    }
    // A plain syntax error at the bottom is refused without 2^30 re-parses.
    let (code, text) = check_within(60, &wrap(30, "x +"));
    assert_eq!(code, Some(1), "syntax error must be refused: {text}");
    assert!(!text.contains("E1108"), "{text}");
}

#[test]
fn tensor_call_that_fails_its_form_still_parses_as_a_call() {
    // `tensor.sum(a, b)` is not the reduction form (the second argument is no
    // `axes=`/`keepdims=`), so it is an ordinary two-argument call, nested or not.
    let src = "fn f(a: i64, b: i64) -> i64 {\n    return tensor.sum(tensor.sum(a, b), b)\n}\n";
    let (code, text) = check_within(60, src);
    assert!(code.is_some() && !text.contains("E1108"), "{text}");
    let module = parser::parse(src).expect("a generic tensor.sum call parses");
    let dump = format!("{module:?}");
    assert_eq!(dump.matches("tensor.sum").count(), 2, "{dump}");
    assert!(!dump.contains("CallTensorSum"), "{dump}");
}

/// The sibling lists a later pass nests into a chain (the arms of a `match`, the
/// links of an `else if`) never show in the nesting depth: the first one a
/// parser limit misses aborts a later pass, and so does a list that a pass
/// handles in a loop but allocates in per element. Probe each list at 500 and
/// 5,000 elements: a result is a refusal or a compile, never a signal. Extend
/// `lists` with every new list-shaped production, and gate a list that only some
/// feature sets lower. It runs on both profiles: the binary's stack is fixed.
#[test]
fn sibling_lists_do_not_abort_a_later_pass() {
    let rep = |n: usize, item: &dyn Fn(usize) -> String| (0..n).map(item).collect::<String>();
    let main = |body: String| format!("fn main() -> i64 {{\n{body}}}\n");
    let mut lists: Vec<(&str, Program)> = vec![
        ("arms", Box::new(arms_main)),
        (
            "arm_blocks",
            Box::new(move |n| {
                let arms = rep(n, &|i| format!("        {i} => {{ {i} }},\n"));
                main(format!(
                    "    let x = 3\n    return match x {{\n{arms}        _ => {{ 0 }},\n    }}\n"
                ))
            }),
        ),
        (
            "else_if",
            Box::new(move |n| {
                let links = rep(n, &|i| format!(" else if x == {i} {{ return {i} }}"));
                main(format!(
                    "    let x = 3\n    if x == 0 {{ return 0 }}{links}\n    return 1\n"
                ))
            }),
        ),
        (
            "statements",
            Box::new(move |n| {
                let lets = rep(n, &|i| format!("    let a{i} = {i}\n"));
                main(format!("{lets}    return a0\n"))
            }),
        ),
        (
            "call_arguments",
            Box::new(move |n| {
                let params = rep(n, &|i| format!("a{i}: i64, "));
                let args = rep(n, &|i| format!("{i}, "));
                format!(
                    "fn f({params}) -> i64 {{ return a0 }}\nfn main() -> i64 {{ return f({args}) }}\n"
                )
            }),
        ),
    ];
    // An array or struct literal in value position lowers only with `std-surface`.
    if cfg!(feature = "std-surface") {
        lists.push((
            "array_elements",
            Box::new(move |n| {
                let items = rep(n, &|i| format!("{i}, "));
                main(format!("    let a = [{items}]\n    return a[0]\n"))
            }),
        ));
        lists.push((
            "struct_fields",
            Box::new(move |n| {
                let decl = rep(n, &|i| format!("    f{i}: i64,\n"));
                let init = rep(n, &|i| format!("f{i}: {i}, "));
                format!(
                    "struct S {{\n{decl}}}\nfn main() -> i64 {{\n    let s = S {{ {init} }}\n    return s.f0\n}}\n"
                )
            }),
        ));
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out.mic3");
    let out = out.to_str().expect("utf-8 path");
    for (name, source) in &lists {
        for n in [500, 5000] {
            let path = dir.path().join(format!("{name}_{n}.mind"));
            std::fs::write(&path, source(n)).expect("write source");
            let path = path.to_str().expect("utf-8 path");
            for args in [vec!["check", path], vec![path, "--emit-mic3", out]] {
                let (code, text) = run(MINDC, None, &args);
                let what = format!("{name} n={n} {args:?}\n{text}");
                assert!(code.is_some(), "killed by a signal: {what}");
                assert!(!text.contains("panicked"), "{what}");
            }
        }
    }
    // Positive control: the probe sees a refusal when there is one.
    let bomb = dir.path().join("control.mind");
    std::fs::write(&bomb, arms_main(5000)).expect("write source");
    let (_, text) = run(MINDC, None, &["check", bomb.to_str().expect("utf-8 path")]);
    assert!(text.contains("E1108"), "{text}");
}

/// `fmt` and `check` name the code of a parse refusal.
#[test]
fn fmt_and_check_name_the_parse_code() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("bomb.mind");
    std::fs::write(&path, (depth_shape("paren").1)(100_000)).expect("write source");
    let path = path.to_str().expect("utf-8 path");
    let (code, text) = run(MINDC, None, &["fmt", path]);
    assert_eq!(code, Some(1), "{text}");
    assert!(text.contains("[E1108]"), "fmt names no code: {text}");
    let (_, text) = run(MINDC, None, &["check", path]);
    assert!(text.contains("E1108"), "{text}");
}

/// `build` of a source with the word `raw_memory` in a comment and a syntax error ends with
/// E1001, exit 1, no image and no hint to the MLIR back end, in each profile. With the resolver
/// the mark step runs first, so that build holds the result only where the host gate passes.
#[test]
fn build_of_a_syntax_error_beside_the_mark_word_ends_with_e1001() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("main.mind");
    let source = "// raw_memory is only a word in this comment\nfn main( -> i64 { return 7; }\n";
    std::fs::write(&path, source).expect("write source");
    let image = dir.path().join("main.bin");
    let p = path.to_str().expect("utf-8 path");
    let i = image.to_str().expect("utf-8 path");
    let (code, text) = run(MINDC, None, &["build", p, "--emit", "binary", "--out", i]);
    let resolver = cfg!(feature = "std-surface") && cfg!(feature = "cross-module-imports");
    if !resolver || cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        assert_eq!(code, Some(1), "{text}");
        assert!(text.contains("E1001"), "{text}");
        assert!(!text.contains("--backend"), "{text}");
        assert!(!image.exists(), "a refusal must not emit an artifact");
    }
}
