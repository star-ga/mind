// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The crypto modules of std that import nothing, and the shared release of a
//! secret buffer, run on both back ends.
//!
//! - std.sha512, std.keccak, std.aes_gcm and std.x509_bignum check their
//!   lengths themselves: a length outside its range ends the program with the
//!   exit status 77 and a right one does not. The native std text does not hold
//!   these modules, so each program carries the text of its module.
//! - `std_wipe_free` of std.arena zeroes all of its bytes and no other one, and
//!   the zeroes are in the memory after the release.
//!
//! Gated: `cargo test --features "mlir-build std-surface cross-module-imports"
//!         --test std_crypto_leaves_run`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::mindc_bin;

use std::path::{Path, PathBuf};
use std::process::Command;

const TARGET: &str = "std_crypto_leaves_run";
const OUT_OF_RANGE: i32 = 77;
const RIGHT: i32 = 42;

/// (module, the calls on the 4096-byte blocks `p` and `q`). The first call has
/// right lengths and gives 0, each other one has a length outside its range.
const LEAVES: &[(&str, &[&str])] = &[
    (
        "sha512",
        &[
            "sha512(p, 3, q)",
            "sha512(p, 0 - 1, q)",
            "sha512(p, 1152921504606846976, q)",
            "sha384(p, 0 - 9223372036854775807 - 1, q)",
            "sha384(p, 9223372036854775807, q)",
        ],
    ),
    (
        "keccak",
        &[
            "keccak_shake128(p, 0, q, 0)",
            "keccak_sha3_256(p, 0 - 1, q)",
            "keccak_sha3_512(p, 1152921504606846976, q)",
            "keccak_shake128(p, 1, q, 0 - 1)",
            "keccak_shake256(p, 1, q, 1152921504606846976)",
        ],
    ),
    (
        "aes_gcm",
        &[
            "aes128_gcm_encrypt(p, p, p, 0, p, 0, q, q + 16)",
            "aes128_gcm_encrypt(p, p, p, 0 - 1, p, 0, q, q + 16)",
            "aes128_gcm_encrypt(p, p, p, 68719476705, p, 0, q, q + 16)",
            "aes128_gcm_encrypt(p, p, p, 3, p, 0 - 1, q, q + 16)",
            "aes128_gcm_decrypt(p, p, p, 3, p, 1152921504606846976, p, q)",
            "aes128_gcm_decrypt(p, p, p, 9223372036854775807, p, 0, p, q)",
        ],
    ),
    (
        "x509_bignum",
        &[
            "modexp_rsa(p, 3, m, q, 1)",
            "modexp_rsa(m, 3, m, q, 0 - 1)",
            "modexp_rsa(m, 3, m, q, 0 - 1048577)",
            "modexp_rsa(m, 3, m, q, 1048577)",
        ],
    ),
];

fn std_text(module: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("std/{module}.mind"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// Build `src` and run it with 0 to `runs - 1` arguments: the exit of each run.
fn exits(mindc: &Path, name: &str, src: &str, native: bool, runs: usize) -> Vec<i32> {
    let dir = common::scratch_dir(TARGET).join(format!("{name}_{native}"));
    std::fs::create_dir_all(&dir).expect("scratch folder");
    let (file, out) = (dir.join("main.mind"), dir.join("main.bin"));
    std::fs::write(&file, src).expect("write the program");
    let back_end = if native { "native" } else { "mlir" };
    let c = Command::new(mindc)
        .args(["build", "--emit=binary", "--backend", back_end])
        .arg(format!("--out={}", out.display()))
        .arg(&file)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("run mindc build");
    assert!(
        c.status.success() && out.exists(),
        "{name} does not build with {back_end}:\n{}",
        String::from_utf8_lossy(&c.stderr)
    );
    let run = |n: usize| Command::new(&out).args(vec!["x"; n]).output().expect("run");
    (0..runs)
        .map(|n| run(n).status.code().unwrap_or(-1))
        .collect()
}

/// MLIR on each host, and the native back end where it runs.
fn back_ends() -> &'static [bool] {
    if common::native_backend_host() {
        &[false, true]
    } else {
        &[false]
    }
}

fn mindc() -> Option<PathBuf> {
    let m = mindc_bin();
    if m.exists() {
        return Some(m);
    }
    common::gate::skipped(TARGET, &format!("{TARGET}: mindc not found"));
    None
}

#[test]
fn a_leaf_ends_the_program_for_a_length_outside_its_range() {
    let Some(mindc) = mindc() else { return };
    let mut wrong = Vec::new();
    for (module, calls) in LEAVES {
        let text = std_text(module);
        assert!(!text.contains("\nimport "), "std.{module} is a leaf");
        let picks: String = (calls.iter().enumerate())
            .map(|(i, c)| format!("    if argc == {} {{ return {c} + 42; }}\n", i + 1))
            .collect();
        // `m` holds the one-limb number 65521 with its room for the carry.
        let src = format!(
            "{text}\nfn main(argc: i64, argv: i64) -> i64 {{\n    let p: i64 = __mind_alloc(4096);\n    \
             let q: i64 = __mind_alloc(4096);\n    let m: i64 = __mind_alloc(64);\n    \
             let mut z: i64 = 0;\n    while z < 64 {{ __mind_store_i8(p + z, 0); __mind_store_i8(m + z, 0); z = z + 1; }}\n    \
             __mind_store_i64(m, 65521);\n    if argv == 0 {{ return 99; }}\n{picks}    98\n}}\n"
        );
        let mut want = vec![OUT_OF_RANGE; calls.len()];
        want[0] = RIGHT;
        for &native in back_ends() {
            let got = exits(&mindc, module, &src, native, calls.len());
            if got != want {
                wrong.push(format!("{module} native={native}: {got:?}, want {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// `dirty` counts the bytes of a range that are not `v`. `probe` fills a block
/// with 165, lets go of its first `n` bytes and looks at it again.
const LOOK: &str = "fn dirty(p: i64, from: i64, to: i64, v: i64) -> i64 {
    let mut c: i64 = 0;
    let mut i: i64 = from;
    while i < to {
        if __mind_load_i8(p + i) & 255 != v { c = c + 1; }
        i = i + 1;
    }
    c
}
fn block(n: i64) -> i64 {
    let p: i64 = __mind_alloc(n);
    let mut i: i64 = 0;
    while i < n { __mind_store_i8(p + i, 165); i = i + 1; }
    p
}
";

/// Each size from 0 to 41: the helper without its release zeroes the bytes
/// below `n` and leaves the eight behind them.
#[test]
fn the_shared_release_zeroes_each_byte_and_no_other_one() {
    let Some(mindc) = mindc() else { return };
    let text = std_text("arena");
    let function = |name: &str| {
        let head = format!("pub fn {name}(");
        let from = text.find(&head).expect("the function");
        let len = text[from..].find("\n}\n").expect("its end") + 3;
        &text[from..from + len]
    };
    // The helper asks the range check of the module for its length. A program has names of its own.
    let own = |text: &str| {
        text.replace("pub fn std_", "fn own_")
            .replace("std_b", "own_b")
    };
    let checks = own(&[function("std_bounds_stop"), function("std_bounds_count")].concat());
    let helper = own(function("std_wipe_free")).replace("own_wipe_free", "wipe_only");
    assert_eq!(helper.matches("    __mind_free(p);\n").count(), 1);
    let helper = helper.replace("    __mind_free(p);\n", "");
    let program = |body: &str| {
        format!(
            "{LOOK}{checks}{body}\nfn main() -> i64 {{\n    let mut n: i64 = 0;\n    while n < 42 {{\n        \
             let p: i64 = block(n + 8);\n        wipe_only(p, n);\n        \
             if dirty(p, 0, n, 0) != 0 {{ return 1; }}\n        \
             if dirty(p, n, n + 8, 165) != 0 {{ return 2; }}\n        n = n + 1;\n    }}\n    42\n}}\n"
        )
    };
    let short = helper.replace("while i < n {", "while i < n - 1 {");
    let long = helper.replace("i + 8 <= n", "i < n");
    assert!(short != helper && long != helper);
    for &native in back_ends() {
        let run = |name: &str, body: &str| exits(&mindc, name, &program(body), native, 1)[0];
        assert_eq!(run("wipe", &helper), RIGHT, "native={native}");
        // The program sees a byte that is left and a byte that is too many.
        assert_eq!(run("wipe_short", &short), 1, "native={native}");
        assert_eq!(run("wipe_long", &long), 2, "native={native}");
    }
}

/// A record that no peer may receive ends the program of its writer. An empty
/// record of application data and one with content have their length.
#[test]
fn the_record_writer_stops_for_a_record_that_no_peer_may_receive() {
    let Some(mindc) = mindc() else { return };
    let rows = [
        (0, 23, 22),
        (3, 22, 25),
        (3, 21, 25),
        (3, 24, OUT_OF_RANGE),
        (3, 20, OUT_OF_RANGE),
        (0, 22, OUT_OF_RANGE),
        (0, 21, OUT_OF_RANGE),
        (16_385, 23, OUT_OF_RANGE),
    ];
    let picks: String = (rows.iter().enumerate())
        .map(|(i, (len, kind, _))| {
            let call = format!("tls13_record_seal(p, p, 0, p, {len}, {kind}, q)");
            format!("    if argc == {} {{ return {call}; }}\n", i + 1)
        })
        .collect();
    let src = format!(
        "import std.tls13_record;\n\nfn main(argc: i64, argv: i64) -> i64 {{\n    \
         let p: i64 = __mind_alloc(20000);\n    let q: i64 = __mind_alloc(20000);\n    \
         if argv == 0 {{ return 99; }}\n{picks}    98\n}}\n"
    );
    let want: Vec<i32> = rows.iter().map(|row| row.2).collect();
    assert_eq!(exits(&mindc, "record", &src, false, rows.len()), want);
}

/// The zeroes are in the memory after the release, so no optimiser took them
/// away as stores that nothing reads. The allocator writes its own words into
/// the first 16 bytes of a free block, so the look begins behind them.
#[test]
fn the_zeroes_stay_after_the_shared_release() {
    let Some(mindc) = mindc() else { return };
    let program = |release: &str| {
        format!(
            "import std.arena;\n\n{LOOK}fn main() -> i64 {{\n    let mut n: i64 = 17;\n    \
             while n < 1000 {{\n        let p: i64 = block(n);\n        {release};\n        \
             if dirty(p, 16, n, 0) != 0 {{ return 1; }}\n        n = n + 61;\n    }}\n    42\n}}\n"
        )
    };
    for &native in back_ends() {
        let run = |name: &str, r: &str| exits(&mindc, name, &program(r), native, 1)[0];
        assert_eq!(run("kept", "std_wipe_free(p, n)"), RIGHT, "native={native}");
        // A plain release leaves the old bytes, and the program sees them.
        assert_eq!(run("plain", "__mind_free(p)"), 1, "native={native}");
    }
}
