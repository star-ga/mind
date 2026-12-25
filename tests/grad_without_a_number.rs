// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A gradient that is not provided is refused at the operation, by its name, and
//! is never an entry without a value.

mod common;

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

use libmind::parser::parse;
use libmind::type_checker::check_module_types_in_file;
use libmind::{ast, eval};

const X: &str = "let x: Tensor[f32,(3)] = 2;\n";
const C: &str = "let c: Tensor[f32,(3)] = 5;\n";
const IDS: &str = "let ids: Tensor[i32,(2)] = 0;\n";
const IMG: &str = "let x: Tensor[f32,(1,4,4,1)] = 2;\nlet k: Tensor[f32,(3,3,1,1)] = 2;\n";
const MM: &str = "let a: Tensor[f32,(2,2,3)] = 2;\nlet b: Tensor[f32,(3,2)] = 2;\n";
const INDEX: &str = "tensor.index(x, axis=0, i=1)";
const CONV: &str = "tensor.conv2d(x, k, stride_h=1, stride_w=1, padding=\"valid\")";

fn reports(src: &str) -> Vec<(&'static str, usize, usize, String)> {
    let module = parse(src).expect("parse");
    check_module_types_in_file(&module, src, Some("t.mind"), &Default::default())
        .into_iter()
        .map(|d| {
            let at = d.span.expect("a place");
            (d.code, at.line, at.column, d.message)
        })
        .collect()
}

/// `^^` stands before the operation whose gradient is not provided. The check
/// gives its name and its place, and the evaluator alone its name.
#[track_caller]
fn refused(marked: &str, operation: &str) {
    let at = marked.find("^^").expect("a mark");
    let src = marked.replacen("^^", "", 1);
    let line = src[..at].matches('\n').count() + 1;
    let column = at - src[..at].rfind('\n').map_or(0, |n| n + 1) + 1;
    let got = reports(&src);
    assert_eq!(got.len(), 1, "{src}{got:?}");
    let (code, l, c, message) = &got[0];
    assert_eq!((*code, *l, *c), ("E5001", line, column), "{src}{got:?}");
    let name = format!("`{operation}`");
    assert!(message.contains(&name), "{src}{got:?}");
    if !src.contains("fn ") {
        let error = evaluated(&src).map(|v| format!("{v:?}")).unwrap_err();
        assert!(
            error.contains("[E5001]") && error.contains(&name),
            "{src}{error}"
        );
    }
}

/// The evaluator without the type check, as the test command runs it.
fn evaluated(src: &str) -> Result<eval::Value, String> {
    let module: ast::Module = parse(src).expect("parse");
    eval::eval_module_value_with_env(&module, &mut HashMap::new(), None).map_err(|e| e.to_string())
}

fn slope(src: &str, name: &str) -> Option<f64> {
    match evaluated(src) {
        Ok(eval::Value::GradMap(map)) => map[&eval::VarId(name.to_string())].fill,
        other => panic!("{src}{other:?}"),
    }
}

#[test]
fn each_operation_without_a_gradient_is_refused_at_its_place() {
    let sum = |lets: &str, op: &str, name: &str| {
        format!("{lets}grad(tensor.sum(^^{op}), wrt=[{name}])\n")
    };
    refused(&sum(X, INDEX, "x"), "tensor.index");
    refused(
        &sum(X, "tensor.slice(x, axis=0, start=0, end=2)", "x"),
        "tensor.slice",
    );
    let stride = "tensor.slice_stride(x, axis=0, start=0, end=3, step=2)";
    refused(&sum(X, stride, "x"), "tensor.slice_stride");
    let gather = "tensor.gather(x, axis=0, idx=ids)";
    refused(&sum(&format!("{X}{IDS}"), gather, "x"), "tensor.gather");
    refused(&sum(IMG, CONV, "k"), "tensor.conv2d");
    refused(&sum(IMG, CONV, "x"), "tensor.conv2d");
    refused(&sum(MM, "tensor.dot(a, b)", "b"), "tensor.dot");
    let named = "let x: Tensor[f32,(N)] = 2;\n";
    refused(
        &format!("{named}grad(^^tensor.mean(x), wrt=[x])\n"),
        "tensor.mean",
    );
    let one = "let one: Tensor[f32,(1)] = 2;\n";
    refused(
        &format!("{named}{one}grad(tensor.sum((one) ^^* x), wrt=[one])\n"),
        "*",
    );
    refused(
        &format!("{named}{one}grad(tensor.sum((one) // * +\n  ^^- x), wrt=[one])\n"),
        "-",
    );
    // The check refuses `tensor.matmul` with a batch for another reason; the evaluator is reached.
    let batch = evaluated(&format!(
        "{MM}grad(tensor.sum(tensor.matmul(a, b)), wrt=[b])\n"
    ));
    assert!(batch.is_err_and(|e| e.contains("[E5001]") && e.contains("`tensor.matmul`")));
}

#[test]
fn the_operation_is_found_behind_names_and_in_every_scope() {
    refused(
        &format!("{X}let y = ^^{INDEX};\ngrad(tensor.sum(y), wrt=[x])\n"),
        "tensor.index",
    );
    refused(
        &format!(
            "{X}let y = ^^{INDEX};\nlet z = y * 2 + 1;\nlet g = grad(tensor.sum(z), wrt=[y, x]);\n"
        ),
        "tensor.index",
    );
    refused(
        &format!("{X}grad(tensor.sum(\n    ^^{INDEX}),\n    wrt=[x])\n"),
        "tensor.index",
    );
    refused(
        &format!("{X}grad(tensor.sum(x) + tensor.sum(^^{INDEX}), wrt=[x])\n"),
        "tensor.index",
    );
    // A factor that is zero does not give the operation a rule.
    refused(
        &format!("{X}grad(tensor.sum(0 * ^^{INDEX}), wrt=[x])\n"),
        "tensor.index",
    );
    refused(
        &format!("{X}{C}grad(tensor.sum(c * ^^{INDEX}), wrt=[c, x])\n"),
        "tensor.index",
    );
    let grad = format!("let g = grad(tensor.sum(^^{INDEX}), wrt=[x]);");
    let body = |inner: &str| {
        format!("fn f(x: Tensor[f32,(3)], n: i64) -> i64 {{\n    {inner}\n    return 0;\n}}\n")
    };
    refused(&body(&grad), "tensor.index");
    refused(&body(&format!("if n > 0 {{ {grad} }}")), "tensor.index");
    refused(
        &body(&format!("if n > 0 {{ return 1; }} else {{ {grad} }}")),
        "tensor.index",
    );
    refused(
        &body(&format!("for i in 0..n {{ {grad} }}")),
        "tensor.index",
    );
    refused(
        &body(&format!("match n {{ 0 => {{ {grad} 1 }}, _ => 2, }};")),
        "tensor.index",
    );
}

#[test]
fn what_has_a_gradient_stays_accepted() {
    let part = "tensor.slice(c, axis=0, start=0, end=2)";
    for (lets, loss, wrt, value) in [
        (X.to_string(), "tensor.sum(x * x)".to_string(), "x", 4.0),
        (
            X.to_string(),
            "tensor.sum(tensor.slice(x, axis=0, start=0, end=3))".into(),
            "x",
            1.0,
        ),
        (
            format!("{X}{C}"),
            "tensor.sum(x * tensor.index(c, axis=0, i=1))".into(),
            "x",
            5.0,
        ),
        (
            format!("{X}{C}"),
            format!("tensor.sum(x) + tensor.sum({part})"),
            "x",
            1.0,
        ),
        (
            format!("{X}let y = {INDEX};\n"),
            "tensor.sum(x)".into(),
            "x",
            1.0,
        ),
        // The wanted name stands above the operation.
        (
            format!("{X}let y = {INDEX};\n"),
            "tensor.sum(y * 3)".into(),
            "y",
            3.0,
        ),
        // The loss does not use the name: its gradient is truly zero.
        (format!("{X}{C}"), format!("tensor.sum({INDEX})"), "c", 0.0),
        (
            MM.to_string(),
            "tensor.sum(tensor.dot(a, b))".into(),
            "a",
            4.0,
        ),
        (
            "let x: Tensor[f32,(N)] = 2;\n".into(),
            "tensor.sum(x)".into(),
            "x",
            1.0,
        ),
    ] {
        let src = format!("{lets}grad({loss}, wrt=[{wrt}])\n");
        assert_eq!(reports(&src), Vec::new(), "{src}");
        assert_eq!(slope(&src, wrt), Some(value), "{src}");
    }
    let nothing = format!("{X}grad(tensor.sum({INDEX}), wrt=[])\n");
    assert_eq!(reports(&nothing), Vec::new());
    assert_eq!(reports(&format!("{X}let y = {INDEX};\n")), Vec::new());
}

/// A name that was hidden or bound again is not the one that the operation read.
#[test]
fn a_name_that_is_another_one_is_not_followed() {
    for src in [
        format!("{X}let y = {INDEX};\nlet x: Tensor[f32,(3)] = 5;\nlet g = grad(tensor.sum(y), wrt=[x]);\n"),
        format!("{X}let y = {INDEX};\nfn f(y: Tensor[f32,(3)], x: Tensor[f32,(3)]) -> i64 {{\n    let g = grad(tensor.sum(y), wrt=[y, x]);\n    return 0;\n}}\n"),
        "fn f(x: Tensor[f32,(3)], n: i64) -> i64 {\n    let mut y = x * x;\n    if n > 0 { let y = tensor.index(x, axis=0, i=1); }\n    let g = grad(tensor.sum(y), wrt=[x]);\n    return 0;\n}\n".to_string(),
    ] {
        assert_eq!(reports(&src), Vec::new(), "{src}");
    }
}

#[test]
fn a_gradient_without_a_value_is_an_error() {
    for (lets, loss) in [
        (X, "tensor.sum(x / (x - x))"),
        ("let x: Tensor[f32,(3)] = 2.5;\n", "tensor.sum(x * x)"),
    ] {
        let got = evaluated(&format!("{lets}grad({loss}, wrt=[x])\n"));
        let refused =
            matches!(&got, Err(e) if e.contains("[E5001]") && e.contains("`x` has no value"));
        assert!(refused, "{loss} gave {got:?}");
    }
    // Twin: the value of `x` does not matter here.
    let twin = "let x: Tensor[f32,(3)] = 2.5;\ngrad(tensor.sum(x + 1), wrt=[x])\n";
    assert_eq!(slope(twin, "x"), Some(1.0));
}

/// Status and output of `mindc <command> <file>`, without the layout of the source.
fn mindc(dir: &Path, command: &str, file: &str) -> (Option<i32>, String) {
    let mut run = Command::new(common::mindc_bin());
    run.current_dir(dir).args([command, file]);
    if command == "check" {
        run.args(["--no-fmt", "--no-lint"]);
    }
    let out = run.output().unwrap();
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.code(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

#[test]
fn the_commands_refuse_it_with_a_status() {
    let dir = common::scratch_dir("grad-without-a-number");
    let tail = "\n#[test]\nfn t() {\n    assert(true);\n}\n";
    let program = |loss: &str| format!("{X}let g = grad({loss}, wrt=[x]);\n{tail}");
    std::fs::write(
        dir.join("bad.mind"),
        program(&format!("tensor.sum({INDEX})")),
    )
    .unwrap();
    std::fs::write(dir.join("good.mind"), program("tensor.sum(x * x)")).unwrap();
    std::fs::write(dir.join("zero.mind"), program("tensor.sum(x / (x - x))")).unwrap();
    for (command, place) in [("check", ":2:25:"), ("test", "line 2 column 25")] {
        let (status, text) = mindc(&dir, command, "bad.mind");
        assert_eq!(status, Some(1), "{command}: {text}");
        for part in ["E5001", "`tensor.index`", place] {
            assert!(text.contains(part), "{command}: {part} is not in {text}");
        }
        let (status, text) = mindc(&dir, command, "good.mind");
        assert_eq!(status, Some(0), "{command}: {text}");
    }
    let (status, text) = mindc(&dir, "test", "zero.mind");
    assert_eq!(status, Some(1), "{text}");
    assert!(text.contains("`x` has no value"), "{text}");
}
