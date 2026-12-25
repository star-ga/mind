// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Source rules for std/aes_gcm.mind that need no toolchain.
//!
//! 1. `ghash_mul` multiplies the secret hash key by the running GHASH value, so
//!    its body holds no `if`: both conditional steps use the mask form that
//!    `gf_mul` uses.
//! 2. Every scratch buffer is zeroed and released: in each function the count
//!    of `__mind_alloc(` equals the count of `gcm_wipe_free(`, no bare
//!    `__mind_free(` appears outside that helper, and a function that allocates
//!    has no early `return`.
//!
//! The runtime half (known answers and resident-set growth) is
//! tests/std_aes_gcm_runtime.rs.

use std::path::PathBuf;

fn source() -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("std/aes_gcm.mind");
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// Drop `//` comments so prose never counts as code.
fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// (name, body) of every top-level `fn` / `pub fn`, body = text up to the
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

#[test]
fn parser_positive_control() {
    let fns = functions(&strip_comments(&source()));
    let names: Vec<&str> = fns.iter().map(|(n, _)| n.as_str()).collect();
    for want in [
        "gf_mul",
        "ghash_mul",
        "aes128_gcm_encrypt",
        "aes128_gcm_decrypt",
    ] {
        assert!(names.contains(&want), "parser missed fn {want}: {names:?}");
    }
    // The rule below must be able to see an `if`: ghash_update has one.
    let upd = fns
        .iter()
        .find(|(n, _)| n == "ghash_update")
        .expect("ghash_update");
    assert!(
        has_word(&upd.1, "if"),
        "word scan cannot see `if` in ghash_update"
    );
}

#[test]
fn ghash_mul_has_no_data_dependent_branch() {
    let fns = functions(&strip_comments(&source()));
    let (_, body) = fns
        .iter()
        .find(|(n, _)| n == "ghash_mul")
        .expect("std/aes_gcm.mind defines ghash_mul");
    assert!(
        !has_word(body, "if"),
        "ghash_mul must use the branch-free mask form (no `if`):\n{body}"
    );
    assert!(
        body.contains("(0 - bit)"),
        "ghash_mul must mask the Z update by its bit"
    );
    assert!(
        body.contains("(0 - carry)"),
        "ghash_mul must mask the reduction by its carry"
    );
}

#[test]
fn every_scratch_buffer_is_wiped_and_freed() {
    let code = strip_comments(&source());
    let fns = functions(&code);
    let mut bad = Vec::new();
    let mut total_alloc = 0;
    for (name, body) in &fns {
        let allocs = body.matches("__mind_alloc(").count();
        let wipes = body.matches("gcm_wipe_free(").count();
        let frees = body.matches("__mind_free(").count();
        total_alloc += allocs;
        if name == "gcm_wipe_free" {
            if frees != 1 || !body.contains("__mind_store_i8(") {
                bad.push(format!("{name}: must zero then free exactly once"));
            }
            continue;
        }
        if allocs != wipes {
            bad.push(format!("{name}: {allocs} alloc vs {wipes} gcm_wipe_free"));
        }
        if frees != 0 {
            bad.push(format!("{name}: bare __mind_free (use gcm_wipe_free)"));
        }
        if allocs > 0 && has_word(body, "return") {
            bad.push(format!("{name}: early return skips the release"));
        }
    }
    assert!(
        total_alloc > 0,
        "positive control: the module allocates scratch buffers"
    );
    assert!(
        bad.is_empty(),
        "scratch-buffer hygiene violations:\n{}",
        bad.join("\n")
    );
}
