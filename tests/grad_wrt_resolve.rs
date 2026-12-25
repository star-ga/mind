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

//! An unknown name in `grad(..., wrt=[typo])` is reported exactly once, with E2001 "unknown
//! tensor `X` in `wrt`", at the top of a script and in a function; a name that the function or
//! the module binds is clean.

#![cfg(feature = "std-surface")]

use libmind::parser::parse;
use libmind::type_checker::check_module_types_in_file;

fn diagnostics(src: &str) -> Vec<String> {
    let module = parse(src).expect("parse");
    check_module_types_in_file(&module, src, Some("t.mind"), &Default::default())
        .iter()
        .map(|e| format!("{e:?}"))
        .collect()
}

fn has_e2002(errs: &[String]) -> bool {
    errs.iter().any(|e| e.contains("E2002"))
}

#[test]
fn grad_wrt_undefined_var_reported_exactly_once() {
    // `nonexistent_var` is never declared. It MUST be reported — and exactly
    // once. Type-checking already flags it as E2001 ("unknown tensor in wrt");
    // the resolve pass must not ALSO emit a second (E2002) diagnostic for the
    // same name, which would be confusing duplicate output.
    let errs =
        diagnostics("let x: Tensor[f32,(2,3)] = 0; grad(tensor.sum(x), wrt=[nonexistent_var])");
    let mentions: Vec<&String> = errs
        .iter()
        .filter(|e| e.contains("nonexistent_var"))
        .collect();
    assert!(
        !mentions.is_empty(),
        "a bogus wrt target must be reported; got {errs:?}"
    );
    assert_eq!(
        mentions.len(),
        1,
        "a bogus wrt target must be reported exactly once (no duplicate \
         resolve+type-check diagnostic); got {mentions:?}"
    );
}

#[test]
fn grad_wrt_defined_var_is_clean() {
    // `x` is declared — a valid wrt target must NOT be flagged (additive: no
    // new false positives).
    let errs = diagnostics("let x: Tensor[f32,(2,3)] = 0; grad(tensor.sum(x), wrt=[x])");
    assert!(
        !has_e2002(&errs),
        "a valid wrt target must not flag E2002; got {errs:?}"
    );
}

fn unknown(body: &str) -> usize {
    let errs = diagnostics(body);
    errs.iter()
        .filter(|e| e.contains("E2001") && e.contains("unknown tensor `y` in `wrt`"))
        .count()
}

#[test]
fn an_unknown_name_in_a_function_is_reported_once() {
    let x = "let x: Tensor[f32,(2,3)] = 0;";
    for source in [
        format!("fn f() -> i64 {{ {x} let g = grad(tensor.sum(x), wrt=[y]); return 7; }}"),
        format!("fn f() -> i64 {{ {x} let g = grad(tensor.sum(x), wrt=[x, y]); return 7; }}"),
        format!("fn f() -> i64 {{ {x} if 1 == 1 {{ grad(tensor.sum(x), wrt=[y]); }} return 7; }}"),
        format!("{x}\nfn f() -> i64 {{ let g = grad(tensor.sum(x), wrt=[y]); return 7; }}"),
        // The `y` of another function is not in sight.
        format!(
            "fn h(y: i64) -> i64 {{ return y; }}\n\
             fn f() -> i64 {{ {x} let g = grad(tensor.sum(x), wrt=[y]); return 7; }}"
        ),
    ] {
        assert_eq!(unknown(&source), 1, "{source}: {:?}", diagnostics(&source));
    }
}

#[test]
fn a_name_that_the_function_or_the_module_binds_is_clean() {
    let grad = "let g = grad(tensor.sum(y), wrt=[y]); return 7;";
    for source in [
        format!("fn f(y: Tensor[f32,(2,3)]) -> i64 {{ {grad} }}"),
        format!("fn f() -> i64 {{ let y: Tensor[f32,(2,3)] = 0; {grad} }}"),
        format!(
            "fn f() -> i64 {{ if 1 == 1 {{ let y: Tensor[f32,(2,3)] = 0; {grad} }} return 7; }}"
        ),
        format!("let y: Tensor[f32,(2,3)] = 0;\nfn f() -> i64 {{ {grad} }}"),
    ] {
        assert_eq!(unknown(&source), 0, "{source}: {:?}", diagnostics(&source));
    }
}
