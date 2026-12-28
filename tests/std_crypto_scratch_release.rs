// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Source rules for the scratch buffers of the std crypto and TLS modules.
//!
//! These modules hold keys, key schedules, cipher state and secret products in
//! heap scratch buffers. One helper zeroes a buffer and then releases it:
//! `std_wipe_free` of std/arena.mind, or the module's own `<prefix>_wipe_free`
//! where the module imports nothing. In every other function:
//!
//! 1. the count of `__mind_alloc(` equals the count of helper calls,
//! 2. no bare `__mind_free(` appears (the helper always zeroes first),
//! 3. no `return` follows the first allocation (a single exit releases all).
//!
//! std/aes_gcm.mind and std/mlkem768.mind have their own rule files
//! (tests/std_aes_gcm_source_rules.rs, tests/std_mlkem768_ct.rs); the lengths of
//! the first and the order of each helper are held here. The runtime half is
//! tests/std_crypto_scratch_runtime.rs.

use std::path::PathBuf;

/// The helper that the modules share, and the module that defines it.
const SHARED: (&str, &str) = ("arena", "std_wipe_free");

/// (module, helper) pairs under the rule.
const MODULES: &[(&str, &str)] = &[
    ("chacha20_poly1305", SHARED.1),
    ("hkdf", SHARED.1),
    ("keccak", "keccak_wipe_free"),
    ("sha256", "sha256_wipe_free"),
    ("sha512", "sha512_wipe_free"),
    ("rsa_pss", SHARED.1),
    ("ecdsa_p256", SHARED.1),
    ("x509_p384", SHARED.1),
    ("tls13_keyschedule", SHARED.1),
    ("tls13_client_hello", SHARED.1),
    ("tls13_client_kex", SHARED.1),
    ("tls13_finished", SHARED.1),
    ("p256_ecdh", SHARED.1),
    ("tls13_record", SHARED.1),
];

fn source(module: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("std/{module}.mind"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// Drop `//` comments so prose never counts as code.
fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// (name, body) of every top-level `fn` / `pub fn`; the body runs to the
/// closing `}` at column 0.
fn functions(src: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cur: Option<(String, String)> = None;
    for line in src.lines() {
        let head = line
            .strip_prefix("pub fn ")
            .or_else(|| line.strip_prefix("fn "));
        if let Some(rest) = head {
            let name = rest.split('(').next().unwrap_or("").trim().to_string();
            cur = Some((name, String::new()));
            continue;
        }
        if line == "}" {
            if let Some(f) = cur.take() {
                out.push(f);
            }
            continue;
        }
        if let Some((_, body)) = cur.as_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    out
}

fn has_word(text: &str, word: &str) -> bool {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|t| t == word)
}

/// The rule violations of one function body (empty = clean).
fn check_fn(name: &str, body: &str, helper: &str) -> Vec<String> {
    let mut bad = Vec::new();
    let allocs = body.matches("__mind_alloc(").count();
    let wipes = body.matches(&format!("{helper}(")).count();
    let frees = body.matches("__mind_free(").count();
    if name == helper {
        // No store stands behind the free: that memory can be another buffer by then.
        let stores = ["__mind_store_i8(", "__mind_store_i64("];
        let last = stores.iter().filter_map(|store| body.rfind(store)).max();
        let zeroes_first = last.is_some_and(|last| body.find("__mind_free(") > Some(last));
        if frees != 1 || !zeroes_first || allocs != 0 {
            bad.push(format!("{name}: must zero, then free exactly once"));
        }
        return bad;
    }
    if allocs != wipes {
        bad.push(format!("{name}: {allocs} alloc vs {wipes} {helper}"));
    }
    if frees != 0 {
        bad.push(format!("{name}: bare __mind_free (use {helper})"));
    }
    bad.extend(wrong_sizes(name, body, helper));
    if let Some(first) = body.find("__mind_alloc(") {
        if has_word(&body[first..], "return") {
            bad.push(format!(
                "{name}: a return after an allocation skips the release"
            ));
        }
    }
    bad
}

/// Each buffer is wiped over the length that was allocated.
fn wrong_sizes(name: &str, body: &str, helper: &str) -> Vec<String> {
    let mut bad = Vec::new();
    for line in body.lines() {
        let Some((lhs, rhs)) = line.split_once("= __mind_alloc(") else {
            continue;
        };
        let var = lhs
            .trim()
            .trim_start_matches("let ")
            .trim_start_matches("mut ");
        let var = var.split(':').next().unwrap_or("").trim();
        let size = rhs
            .trim()
            .trim_end_matches(';')
            .strip_suffix(')')
            .unwrap_or("");
        // A buffer with no wipe at all is found by the count of the calls.
        let wiped = body.contains(&format!("{helper}({var}, "));
        if wiped && !body.contains(&format!("{helper}({var}, {size})")) {
            bad.push(format!("{name}: {var} is not wiped over {size} bytes"));
        }
    }
    bad
}

fn check_module(module: &str, helper: &str) -> (usize, Vec<String>) {
    let fns = functions(&strip_comments(&source(module)));
    let mut bad = Vec::new();
    let mut allocs = 0;
    let helpers = fns.iter().filter(|(n, _)| n == helper).count();
    let want = usize::from(helper != SHARED.1);
    if helpers != want {
        bad.push(format!(
            "{module}: {helpers} definitions of {helper}, want {want}"
        ));
    }
    for (name, body) in &fns {
        allocs += body.matches("__mind_alloc(").count();
        bad.extend(
            check_fn(name, body, helper)
                .into_iter()
                .map(|b| format!("{module}::{b}")),
        );
    }
    (allocs, bad)
}

#[test]
fn rule_positive_controls() {
    // A leaking body, a bare free, and a return after an allocation must each fail.
    let leak = "    let t: i64 = __mind_alloc(16);\n    0\n";
    assert_eq!(check_fn("f", leak, "x_wipe_free").len(), 1);
    let bare =
        "    let t: i64 = __mind_alloc(16);\n    x_wipe_free(t, 16);\n    __mind_free(t);\n    0\n";
    assert_eq!(check_fn("f", bare, "x_wipe_free").len(), 1);
    let early = "    let t: i64 = __mind_alloc(16);\n    if a { return 1; }\n    x_wipe_free(t, 16);\n    0\n";
    assert_eq!(check_fn("f", early, "x_wipe_free").len(), 1);
    let clean = "    if a { return 1; }\n    let t: i64 = __mind_alloc(16);\n    x_wipe_free(t, 16);\n    0\n";
    assert!(check_fn("f", clean, "x_wipe_free").is_empty());
    let short = "    let t: i64 = __mind_alloc(16);\n    x_wipe_free(t, 8);\n    0\n";
    assert_eq!(check_fn("f", short, "x_wipe_free").len(), 1);
    let no_zero = "    __mind_free(p);\n    0\n";
    assert_eq!(check_fn("x_wipe_free", no_zero, "x_wipe_free").len(), 1);
    // The free must stand behind the last zero.
    let zero = "    while i < n {\n        __mind_store_i8(p + i, 0);\n        i = i + 1;\n    }\n";
    let first = format!("    __mind_free(p);\n{zero}    0\n");
    assert_eq!(check_fn("x_wipe_free", &first, "x_wipe_free").len(), 1);
    let last = format!("{zero}    __mind_free(p);\n    0\n");
    assert!(check_fn("x_wipe_free", &last, "x_wipe_free").is_empty());
    // The parser sees the functions of a real module.
    let fns = functions(&strip_comments(&source("hkdf")));
    assert!(
        fns.iter().any(|(n, _)| n == "hmac_sha256"),
        "parser missed hmac_sha256"
    );
}

#[test]
fn the_shared_helper_zeroes_then_frees() {
    let fns = functions(&strip_comments(&source(SHARED.0)));
    let found: Vec<_> = fns.iter().filter(|(n, _)| n == SHARED.1).collect();
    assert_eq!(found.len(), 1, "one definition of {}", SHARED.1);
    let bad = check_fn(&found[0].0, &found[0].1, SHARED.1);
    assert!(bad.is_empty(), "{bad:?}");
    let users = MODULES.iter().filter(|(_, h)| *h == SHARED.1).count();
    assert_eq!(users, 11, "the modules that share the helper");
}

#[test]
fn every_scratch_buffer_is_wiped_and_freed() {
    let mut all = Vec::new();
    for (module, helper) in MODULES {
        let (allocs, bad) = check_module(module, helper);
        assert!(
            allocs > 0,
            "positive control: {module} allocates scratch buffers"
        );
        all.extend(bad);
    }
    assert!(
        all.is_empty(),
        "scratch-buffer violations:\n{}",
        all.join("\n")
    );
}

/// std/aes_gcm.mind: the round keys, the S-box and each other buffer are zeroed over the length
/// that was allocated, and the helpers of the modules with a rule file of their own free last.
#[test]
fn the_buffers_of_aes_gcm_are_wiped_over_their_length() {
    let (allocs, bad) = check_module("aes_gcm", "gcm_wipe_free");
    assert!(allocs > 0 && bad.is_empty(), "{allocs} buffers: {bad:?}");
    let code = strip_comments(&source("aes_gcm"));
    // The round keys of AES-128: 11 of 16 bytes, for the block function, seal and open.
    assert_eq!(code.matches("gcm_wipe_free(rk, 176)").count(), 3);
    let fns = functions(&strip_comments(&source("mlkem768")));
    let (name, body) = fns.iter().find(|(n, _)| n == "mlkem_wipe").unwrap();
    // It zeroes with a function of its own.
    let zero = body.replace("mlkem_mem_zero(", "__mind_store_i8(");
    assert!(check_fn(name, &zero, "mlkem_wipe").is_empty(), "{body}");
}

/// The functions of larger modules that hold a secret block: each call that
/// releases it, with the number of places.
const BLOCKS: &[(&str, &str, &str, usize)] = &[
    ("tls13_client_core", "tls13ci_record_seal", "(nonce, 12)", 1),
    (
        "tls13_client_core",
        "tls13ci_record_seal",
        "(inner, inner_len)",
        1,
    ),
    ("tls13_client_core", "tls13ci_record_open", "(nonce, 12)", 1),
    (
        "tls13_client_core",
        "tls13ci_record_open",
        "(inner, ct_len)",
        3,
    ),
    ("https", "tls13c_consume_hs_messages", "(fin, 36)", 2),
    ("https", "https_session", "(app, 16384)", 1),
    ("https", "https_over_socket", "(ent, need)", 2),
    (
        "https",
        "https_over_socket",
        "(state, tls13c_state_size())",
        1,
    ),
    (
        "https",
        "https_request",
        "(__mind_load_i64(req), __mind_load_i64(req + 8))",
        1,
    ),
    (
        "https_record",
        "tls13rl_pend_release",
        "(plain, tls13ci_max_record())",
        1,
    ),
    (
        "https_http1",
        "https_free",
        "(raw, __mind_load_i64(r + 40))",
        1,
    ),
];

/// No way out between the place that makes the request of the caller and the one that zeroes it.
#[test]
fn the_request_of_the_caller_has_one_way_out() {
    let fns = functions(&strip_comments(&source("https")));
    let body = &fns.iter().find(|(n, _)| n == "https_request").unwrap().1;
    let made = body.find("hx_build_request(").expect("the request is made");
    let zeroed = body.find("std_wipe_free(").expect("the request is zeroed");
    assert!(made < zeroed && !has_word(&body[made..zeroed], "return"));
}

#[test]
fn each_secret_block_is_wiped_over_its_length() {
    for (module, name, call, places) in BLOCKS {
        let fns = functions(&strip_comments(&source(module)));
        let body = &fns
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("std/{module}.mind has no fn {name}"))
            .1;
        let found = body.matches(&format!("{}{call}", SHARED.1)).count();
        assert_eq!(found, *places, "{module}::{name}: {}{call}", SHARED.1);
        let var = call.trim_start_matches('(').split(',').next().unwrap_or("");
        assert!(
            !body.contains(&format!("__mind_free({var})")),
            "{module}::{name}: {var} is released without a wipe"
        );
    }
}
