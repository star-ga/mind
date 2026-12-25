// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `ARRAY_OOB_CONTRACT=DETERMINISTIC_BOUNDS_TRAP` executable regression gate.
//!
//! A runtime out-of-bounds array index is a DETERMINISTIC BOUNDS TRAP — never a
//! clamp to `[0, len-1]`, never a silent wrong value. This gate compiles small
//! programs whose index is a genuine RUNTIME value (a function parameter, so the
//! compiler cannot fold it), runs the real artifact, and asserts:
//!   * OOB (negative, `== len`, and `> len`) exits with the pinned OOB code 77
//!     on BOTH the MLIR/clang backend AND the pure-MIND native-ELF backend
//!     (OOB_RUST_MLIR_NATIVE_PARITY);
//!   * an in-bounds index returns the correct element (the trap adds no
//!     behavioural change on the happy path);
//!   * OOB is NOT CLAMPED — a negative index does not return element 0 and a
//!     `>= len` index does not return element `len-1` (the exact regression a
//!     re-introduced `arith.maxsi/minsi` clamp would cause);
//!   * an index outside a container of the standard library (`vec_get`, `vec_set`,
//!     `string_get_byte`, `map_key_at`, `map_value_at` and the `array<T>` forms that
//!     reach them) is the same stop, with `E6001` on stderr;
//!   * a COMPILE-TIME-PROVABLE OOB (a literal constant index) is REJECTED by
//!     `mindc check` (deterministic compile-time rejection, E2621), never lowered.
//!
//! The clamp lived in `src/mlir/lowering.rs` (`ArrayLoad`); it was replaced by a
//! call to the single trap authority `__mind_oob_check` (runtime-support), which
//! is emitted BEFORE the `tensor.extract` and whose result the extract consumes,
//! so the trap strictly dominates the memory access.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports"
//!                   --test array_oob_trap_run`

#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;
#[path = "array_oob_trap_run/containers.rs"]
mod containers;
use common::mindc_bin;

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

const OOB_CODE: i32 = 77;

/// `at(k)` indexes a LOCAL `[i64;3]` by the runtime parameter `k`, so the index
/// is never a compile-time constant (never const-folded / never compile-rejected)
/// and always exercises the runtime bounds-trap path. `main` calls `at(<k>)`, so
/// the process exit is the in-range element for a valid `k`, or the trap for OOB.
fn runtime_src(k: i64) -> String {
    format!(
        "fn at(k: i64) -> i64 {{\n    let a: [i64; 3] = [10, 20, 30];\n    return a[k];\n}}\n\
         fn main() -> i64 {{ return at({k}); }}\n"
    )
}

/// Compile a cleanly-compiling program and run it; returns its real exit code.
/// `native` selects the pure-MIND native-ELF backend, else the MLIR/clang path.
/// Panics with the compiler diagnostics if the artifact is not produced (a
/// masked compile failure — build emits a JIT launcher stub — is caught here so
/// it can never be mistaken for a clean run).
fn build_and_run(mindc: &Path, src: &str, native: bool) -> i32 {
    let dir = common::scratch_dir("array_oob_trap_run").join(format!(
        "mind_oob_{}_{}",
        if native { "nat" } else { "mlir" },
        // vary by content so parallel cases never collide on one path
        {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            src.hash(&mut h);
            h.finish()
        }
    ));
    let _ = std::fs::create_dir_all(&dir);
    let srcf = dir.join("main.mind");
    let out = dir.join("p.bin");
    let _ = std::fs::remove_file(&out);
    std::fs::write(&srcf, src).expect("write src");

    let mut cmd = Command::new(mindc);
    cmd.arg("build");
    if native {
        cmd.arg("--backend=native");
    } else {
        cmd.args(["--backend=mlir", "--emit=binary"]);
    }
    // Run from the repo root so the native backend resolves `std/` modules.
    cmd.current_dir(env!("CARGO_MANIFEST_DIR"))
        .arg(format!("--out={}", out.display()))
        .arg(&srcf);
    let c = cmd.output().expect("run mindc build");
    let blob = format!(
        "{}{}",
        String::from_utf8_lossy(&c.stderr),
        String::from_utf8_lossy(&c.stdout)
    );
    // A build that could not natively compile emits a launcher stub, not a real
    // binary — treat that as a hard failure, never a clean run.
    assert!(
        !blob.contains("not natively compiled")
            && out.exists()
            && out.metadata().unwrap().len() > 0,
        "compile did not produce a real binary (native={native}):\n{blob}"
    );
    let mut perm = std::fs::metadata(&out).unwrap().permissions();
    perm.set_mode(0o755);
    std::fs::set_permissions(&out, perm).unwrap();

    let r = Command::new(&out).output().expect("run artifact");
    r.status.code().unwrap_or(-1)
}

/// True iff `mindc check` rejects the program with an out-of-bounds diagnostic.
fn check_rejects(mindc: &Path, src: &str) -> (bool, String) {
    let dir = common::scratch_dir("array_oob_trap_run").join(format!("mind_oob_chk_{}", src.len()));
    let _ = std::fs::create_dir_all(&dir);
    let srcf = dir.join("main.mind");
    std::fs::write(&srcf, src).expect("write src");
    let c = Command::new(mindc)
        .arg("check")
        .arg(&srcf)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("run mindc check");
    let blob = format!(
        "{}{}",
        String::from_utf8_lossy(&c.stderr),
        String::from_utf8_lossy(&c.stdout)
    );
    (
        !c.status.success() && blob.to_lowercase().contains("out of bounds"),
        blob,
    )
}

#[test]
fn array_oob_is_a_deterministic_trap_not_a_clamp() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "array_oob_trap_run",
            "array-oob-trap: mindc not found; skipping",
        );
        return;
    }

    // Runtime OOB on BOTH backends -> pinned trap code, identical (parity).
    for k in [-1i64, 3, 5] {
        let src = runtime_src(k);
        let mlir = build_and_run(&mindc, &src, false);
        let native = build_and_run(&mindc, &src, true);
        assert_eq!(
            mlir, OOB_CODE,
            "MLIR OOB k={k} should trap {OOB_CODE}, got {mlir}"
        );
        assert_eq!(
            native, OOB_CODE,
            "native OOB k={k} should trap {OOB_CODE}, got {native}"
        );
        assert_eq!(mlir, native, "OOB_RUST_MLIR_NATIVE_PARITY broken at k={k}");
    }

    // In-bounds -> correct element, both backends (happy path unchanged).
    for (k, want) in [(0i64, 10i32), (1, 20), (2, 30)] {
        let src = runtime_src(k);
        assert_eq!(
            build_and_run(&mindc, &src, false),
            want,
            "MLIR in-bounds k={k}"
        );
        assert_eq!(
            build_and_run(&mindc, &src, true),
            want,
            "native in-bounds k={k}"
        );
    }

    // NOT-CLAMPED: a clamp would make a[-1] read a[0]==10 and a[5] read
    // a[len-1]==30. The trap makes both 77 instead — assert they are NOT the
    // clamped values on either backend.
    for native in [false, true] {
        let neg = build_and_run(&mindc, &runtime_src(-1), native);
        let high = build_and_run(&mindc, &runtime_src(5), native);
        assert_ne!(
            neg, 10,
            "negative index was CLAMPED to a[0] (native={native})"
        );
        assert_ne!(
            high, 30,
            "high index was CLAMPED to a[len-1] (native={native})"
        );
    }

    // Compile-time-provable OOB (literal index) -> deterministic compile-time
    // rejection, never a runnable artifact.
    for k in [3i64, 5, -1] {
        let src = format!(
            "fn main() -> i64 {{\n    let a: [i64; 3] = [10, 20, 30];\n    return a[{k}];\n}}\n"
        );
        let (rejected, blob) = check_rejects(&mindc, &src);
        assert!(
            rejected,
            "constant OOB a[{k}] must be rejected by `mindc check`:\n{blob}"
        );
    }
}

/// Array literal elements that are integer constant expressions (spec 3.2
/// fold): `[0 - 1, ...]` builds and runs with the same value on both routes as
/// the literal `[-1, ...]`. An index held in a `let mut` loop variable reads
/// each element (positive control), and stepping it past the end traps 77.
#[test]
fn folded_array_elements_run_on_both_routes() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "array_oob_trap_run",
            "array-oob-trap: mindc not found; skipping",
        );
        return;
    }
    let cases: [(&str, i32); 6] = [
        // Control: the literal spelling.
        (
            "fn main() -> i64 { let a = [-1, 2, 3]; return a[0] + 10; }\n",
            9,
        ),
        (
            "fn main() -> i64 { let a = [0 - 1, 2, 3]; return a[0] + 10; }\n",
            9,
        ),
        (
            "fn main() -> i64 {\n    let a: [i64; 3] = [5, 0 - 1, (2 * 3) - 7];\n    return a[0] + a[1] + a[2] + 100;\n}\n",
            103,
        ),
        // A `let mut` index inside a loop reads every element: 5 - 1 + 3 + 2 = 9.
        (
            "fn main() -> i64 {\n    let a = [5, 0 - 1, 3, 4 / 2];\n    let mut s = 0;\n    let mut i = 0;\n    while i < 4 {\n        s = s + a[i];\n        i = i + 1;\n    }\n    return s;\n}\n",
            9,
        ),
        // The same index stepped one past the end is the bounds trap.
        (
            "fn main() -> i64 {\n    let a = [5, 0 - 1, 3];\n    let mut s = 0;\n    let mut i = 0;\n    while i < 4 {\n        s = s + a[i];\n        i = i + 1;\n    }\n    return s;\n}\n",
            OOB_CODE,
        ),
        // A negative runtime index traps; it never reads a folded element.
        (
            "fn at(k: i64) -> i64 { let a = [0 - 7, 8]; return a[k]; }\nfn main() -> i64 { return at(0 - 1); }\n",
            OOB_CODE,
        ),
    ];
    for (src, want) in cases {
        let mlir = build_and_run(&mindc, src, false);
        let native = build_and_run(&mindc, src, true);
        assert_eq!(mlir, want, "MLIR route:\n{src}");
        assert_eq!(native, want, "native route:\n{src}");
    }
}

/// A typed dense tensor literal stores the folded element value: the old
/// encoder stored 0 for `0 - 1` (a silent wrong value). An element with no
/// constant value is refused by name on the MLIR route, never stored as 0.
/// Route A refuses the tensor annotation by name (`lane.type.tensor`).
#[test]
fn dense_tensor_literal_stores_folded_values_or_refuses() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "array_oob_trap_run",
            "array-oob-trap: mindc not found; skipping",
        );
        return;
    }
    let folded =
        "fn main() -> i64 {\n    let t: tensor<i64[2]> = [0 - 1, 2];\n    return t[0] + 10;\n}\n";
    // 10 + (-1) = 9; the old encoder gave 10 + 0 = 10.
    assert_eq!(
        build_and_run(&mindc, folded, false),
        9,
        "MLIR route:\n{folded}"
    );
    let runtime = "fn main() -> i64 {\n    let x: i64 = 3;\n    let t: tensor<i64[2]> = [x, 2];\n    return t[0] + 10;\n}\n";
    for (src, native, want) in [
        (runtime, false, "is not a constant"),
        (folded, true, "lane.type.tensor"),
    ] {
        let (built, blob) = build_only(&mindc, src, native);
        assert!(
            !built && blob.contains(want),
            "want refusal `{want}` (native={native}):\n{blob}"
        );
    }
}

/// Spec 3.3 on the CLI: every REFUSE row of the spec's table exits non-zero
/// with `Q16ConstantOutOfRange` and writes no artifact; `as q16` and an inexact
/// integer fill refuse by name; a Q16.16 fill `1.5` emits Q(1.5) = 98304 and
/// never a `: q16` constant. Positive control: an exact integer fill runs.
#[test]
fn q16_and_integer_fill_constants_refuse_by_name() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "array_oob_trap_run",
            "array-oob-trap: mindc not found; skipping",
        );
        return;
    }
    let dense = |lit: &str| {
        format!("fn main() -> i64 {{\n    let t: Tensor<q16, [1]> = [{lit}];\n    return 0;\n}}\n")
    };
    let mut cases: Vec<(String, &str)> = [
        "32767.999992370605",
        "32768.0",
        "-32768.0000076294",
        "-32768.00001525879",
        "1e999",
        "-1e999",
        "1e+30",
        "-1e+30",
        "1.7976931348623157e+308",
    ]
    .iter()
    .map(|lit| (dense(lit), "Q16ConstantOutOfRange"))
    .collect();
    cases.push((
        "fn main() -> i64 {\n    return (1.5 as q16) as i64;\n}\n".into(),
        "Q16Unsupported",
    ));
    cases.push((
        "fn main() -> i64 {\n    let t: tensor<i32[2]> = 1.5;\n    return t[0];\n}\n".into(),
        "InexactIntegerFill",
    ));
    for (src, name) in &cases {
        let (built, blob) = build_only(&mindc, src, false);
        assert!(
            !built && blob.contains(name),
            "want refusal `{name}`:\n{src}\n{blob}"
        );
    }
    let exact = "fn main() -> i64 {\n    let t: tensor<i32[2]> = 3;\n    return t[0] + 10;\n}\n";
    assert_eq!(
        build_and_run(&mindc, exact, false),
        13,
        "integer fill control"
    );
    let dir = common::scratch_dir("array_oob_trap_run").join("mind_q16_fill_emit");
    let _ = std::fs::create_dir_all(&dir);
    let srcf = dir.join("main.mind");
    std::fs::write(
        &srcf,
        "fn main() -> i64 {\n    let t: Tensor<q16, [2]> = 1.5;\n    return 0;\n}\n",
    )
    .unwrap();
    let out = Command::new(&mindc)
        .arg(&srcf)
        .arg("--emit-mlir")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("run mindc --emit-mlir");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && text.contains("98304") && !text.contains(": q16"),
        "Q16 fill 1.5 must emit 98304 and no `: q16`:\n{text}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// An i64 tensor fill passes through the IR's binary64 fill, so an integer
/// fill that binary64 rounds (2^53 + 1 became 2^53) must refuse by name with
/// no artifact; an integer binary64 holds builds and reads back exactly. Each
/// program returns `t[1] - fill + 10`, so the exact value exits 10.
#[test]
fn integer_fill_beyond_binary64_refuses_by_name() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "array_oob_trap_run",
            "array-oob-trap: mindc not found; skipping",
        );
        return;
    }
    let src = |fill: &str| {
        let back = match fill.strip_prefix('-') {
            Some(mag) => format!("+ {mag}"),
            None => format!("- {fill}"),
        };
        format!(
            "fn main() -> i64 {{\n    let t: tensor<i64[2]> = {fill};\n    return t[1] {back} + 10;\n}}\n"
        )
    };
    // 2^53, 2^53 - 1, -2^53, and i64::MIN + 2^53 (exact in binary64) build exactly.
    for fill in [
        "9007199254740992",
        "9007199254740991",
        "-9007199254740992",
        "-9214364837600034816",
    ] {
        assert_eq!(
            build_and_run(&mindc, &src(fill), false),
            10,
            "exact fill {fill}"
        );
    }
    // 2^53 + 1, i64::MAX, i64::MIN + 1, and the u64-range literal 2^63 + 1
    // (its i64 bits are i64::MIN + 1) have no binary64 value: refuse.
    for fill in [
        "9007199254740993",
        "9223372036854775807",
        "-9223372036854775807",
        "9223372036854775809",
    ] {
        let (built, blob) = build_only(&mindc, &src(fill), false);
        if built {
            let got = build_and_run(&mindc, &src(fill), false);
            panic!("fill {fill} built and exits {got} (exact is 10); want InexactIntegerFill");
        }
        assert!(blob.contains("InexactIntegerFill"), "fill {fill}:\n{blob}");
    }
}

/// `mindc --emit-ir` on a program: (exit 0, compiler output).
fn emit_ir(mindc: &Path, src: &str) -> (bool, String) {
    let dir =
        common::scratch_dir("array_oob_trap_run").join(format!("mind_nested_lit_{}", src.len()));
    let _ = std::fs::create_dir_all(&dir);
    let srcf = dir.join("main.mind");
    std::fs::write(&srcf, src).expect("write src");
    let c = Command::new(mindc)
        .arg(&srcf)
        .arg("--emit-ir")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("run mindc --emit-ir");
    let blob = format!(
        "{}{}",
        String::from_utf8_lossy(&c.stderr),
        String::from_utf8_lossy(&c.stdout)
    );
    (c.status.success(), blob)
}

/// A nested constant literal of a dense binding compiles (the `linear_regression`
/// weights), and a ragged, miscounted or non-constant nest is refused by name on
/// the CLI with no IR text. The element values are exact in the IR test
/// `nested_dense_literals_flatten_row_major`.
#[test]
fn nested_dense_literal_compiles_or_refuses_by_name() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "array_oob_trap_run",
            "array-oob-trap: mindc not found; skipping",
        );
        return;
    }
    let prog = |ty: &str, lit: &str| {
        format!(
            "fn main() -> i64 {{\n    let x: i64 = 3;\n    let t: {ty} = {lit};\n    return 0;\n}}\n"
        )
    };
    let ok = [
        ("diff tensor<f32[4, 1]>", "[[0.1], [0.2], [-0.1], [0.3]]"),
        (
            "tensor<i64[2, 2, 2]>",
            "[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]",
        ),
    ];
    for (ty, lit) in ok {
        let (built, blob) = emit_ir(&mindc, &prog(ty, lit));
        assert!(built, "{ty} {lit} must compile:\n{blob}");
    }
    let refused = [
        ("tensor<i64[2, 1]>", "[[x], [2]]", "NonConstantElement"),
        ("tensor<i64[2, 3]>", "[[1, 2], [3, 4]]", "DenseLeafCount"),
        ("tensor<i64[2, 2]>", "[[1, 2], [3]]", "RaggedNest"),
    ];
    for (ty, lit, name) in refused {
        let (built, blob) = emit_ir(&mindc, &prog(ty, lit));
        assert!(
            !built && blob.contains(name),
            "{ty} {lit}: want {name}:\n{blob}"
        );
    }
}

/// Build without running: (exit 0 or an artifact written, compiler output).
fn build_only(mindc: &Path, src: &str, native: bool) -> (bool, String) {
    let key = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        src.hash(&mut h);
        h.finish()
    };
    let dir =
        common::scratch_dir("array_oob_trap_run").join(format!("mind_oob_ref_{native}_{key}"));
    let _ = std::fs::create_dir_all(&dir);
    let (srcf, out) = (dir.join("main.mind"), dir.join("p.bin"));
    let _ = std::fs::remove_file(&out);
    std::fs::write(&srcf, src).expect("write src");
    let mut cmd = Command::new(mindc);
    cmd.arg("build");
    if native {
        cmd.arg("--backend=native");
    } else {
        cmd.args(["--backend=mlir", "--emit=binary"]);
    }
    let c = cmd
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .arg(format!("--out={}", out.display()))
        .arg(&srcf)
        .output()
        .expect("run mindc build");
    let blob = format!(
        "{}{}",
        String::from_utf8_lossy(&c.stderr),
        String::from_utf8_lossy(&c.stdout)
    );
    // Any exit 0 or any file at --out counts as built: a refusal writes nothing.
    (c.status.success() || out.exists(), blob)
}

/// Build `src` once and run it with `runs` argument counts: the exit of each.
fn build_and_run_args(mindc: &Path, name: &str, src: &str, native: bool, runs: i32) -> Vec<i32> {
    let key = format!("std_range_{name}_{native}");
    let dir = common::scratch_dir("array_oob_trap_run").join(key);
    let _ = std::fs::create_dir_all(&dir);
    let (srcf, out) = (dir.join("main.mind"), dir.join("p.bin"));
    let _ = std::fs::remove_file(&out);
    std::fs::write(&srcf, src).expect("write src");
    let route: &[&str] = if native {
        &["build", "--backend=native"]
    } else {
        // The rows of std.net, std.process and std.iouring call the system.
        &[
            "--allow-nondeterministic",
            "build",
            "--backend=mlir",
            "--emit=binary",
        ]
    };
    let c = Command::new(mindc)
        .args(route)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .arg(format!("--out={}", out.display()))
        .arg(&srcf)
        .output()
        .expect("run mindc build");
    let text = String::from_utf8_lossy(&c.stderr).into_owned();
    assert!(
        c.status.success() && out.exists() && !text.contains("not natively compiled"),
        "{name} (native={native}) did not build:\n{text}\n{src}"
    );
    let _ = std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o755));
    (0..runs)
        .map(|n| {
            let args = (0..n).map(|_| "x");
            let r = Command::new(&out).args(args).output().expect("run");
            r.status.code().unwrap_or(-1)
        })
        .collect()
}

/// (function, imports, body of `at(i)`, last right index, its exit, native too).
/// `false` in the last column: the module is not in the native std text, or the
/// native build refuses the program by name (a `Vec`, a `Map`, a `String { .. }`).
/// testdata/native_std_range/ROWS.tsv runs those records on the native compiler.
type IndexRow = (&'static str, &'static str, &'static str, i64, i32, bool);

const TWO_SLOTS: &str = "let t: i64 = __mind_alloc(16); __mind_store_i64(t, 21); \
     __mind_store_i64(t + 8, 22); let h: i64 = __mind_alloc(56); ";
const JSON_LIST: &str = "let s: String = \"[4, 5]\"; \
     let h: i64 = jv_parse(string_addr(s), string_len(s)); ";
const JSON_OBJECT: &str = "let s: String = \"{\\\"a\\\": 4, \\\"b\\\": 5}\"; \
     let h: i64 = jv_parse(string_addr(s), string_len(s)); ";
const EVENTS: &str = "let h: i64 = canon_new(4); canon_push(h, 1, 2, 3, 4); \
     canon_push(h, 11, 12, 13, 14); ";
const VEC: &str = "let v: Vec = vec_push(vec_push(vec_new(), 7), 9); ";
const MAP: &str = "let m: Map = map_insert(map_insert(map_new(), 3, 30), 4, 40); ";

#[rustfmt::skip]
const INDEX_ROWS: &[(&str, IndexRow)] = &[
    ("", ("string_get_byte", "string", "let s: String = \"ab\"; return string_get_byte(s, i);", 1, 98, true)),
    (VEC, ("vec_get", "vec", "return vec_get(v, i);", 1, 9, false)),
    (VEC, ("vec_set", "vec", "let r: i64 = vec_set(v, i, 5); return r + vec_get(v, 1);", 1, 5, false)),
    (MAP, ("map_key_at", "map", "return map_key_at(m, i);", 1, 4, false)),
    (MAP, ("map_value_at", "map", "return map_value_at(m, i);", 1, 40, false)),
    (EVENTS, ("canon_conn", "io_canon", "return canon_conn(h, i);", 1, 11, true)),
    (EVENTS, ("canon_req", "io_canon", "return canon_req(h, i);", 1, 12, true)),
    (EVENTS, ("canon_op", "io_canon", "return canon_op(h, i);", 1, 13, true)),
    (EVENTS, ("canon_result", "io_canon", "return canon_result(h, i);", 1, 14, true)),
    (JSON_LIST, ("jv_arr_get", "json string", "return jv_n_int(jv_arr_get(h, i));", 1, 5, false)),
    (JSON_OBJECT, ("jv_tbl_key", "json string", "return __mind_load_i8(__mind_load_i64(jv_tbl_key(h, i)));", 1, 98, false)),
    (JSON_OBJECT, ("jv_tbl_val", "json string", "return jv_n_int(jv_tbl_val(h, i));", 1, 5, false)),
    ("", ("tv_arr_get", "toml string", "let s: String = \"a = [4, 5]\\n\"; let k: String = \"a\"; \
        let h: i64 = toml_get(toml_parse(string_addr(s), string_len(s)), string_addr(k), 1); \
        return tv_ival(tv_arr_get(h, i));", 1, 5, false)),
    (TWO_SLOTS, ("dir_vec_get", "fs", "__mind_store_i64(h, t); __mind_store_i64(h + 8, 2); \
        __mind_store_i64(h + 16, 2); return dir_vec_get(h, i);", 1, 22, false)),
    (TWO_SLOTS, ("http_header_name", "http", "__mind_store_i64(h + 32, t); \
        __mind_store_i64(h + 48, 2); return http_header_name(h, i);", 1, 22, false)),
    (TWO_SLOTS, ("http_header_value", "http", "__mind_store_i64(h + 40, t); \
        __mind_store_i64(h + 48, 2); return http_header_value(h, i);", 1, 22, false)),
    (TWO_SLOTS, ("x509_blob_off", "x509_path", "__mind_store_i64(h, 2); \
        __mind_store_i64(h + 24, 31); return x509_blob_off(h, i);", 1, 31, false)),
    (TWO_SLOTS, ("x509_blob_len", "x509_path", "__mind_store_i64(h, 2); \
        __mind_store_i64(h + 32, 32); return x509_blob_len(h, i);", 1, 32, false)),
];

fn imports(modules: &str) -> String {
    modules
        .split_whitespace()
        .map(|m| format!("import std.{m};\n"))
        .collect()
}

/// Each index function of std: the last right index gives its value, and the
/// length, -1 and the two ends of i64 end the program with 77, on both back
/// ends. The index comes through a call, so no constant is refused earlier.
#[test]
fn a_std_index_outside_its_container_ends_the_program() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped("array_oob_trap_run", "std index rows: mindc not found");
        return;
    }
    let mut wrong = Vec::new();
    for (setup, (name, modules, body, last, value, both)) in INDEX_ROWS {
        let src = format!(
            "{}\nfn at(i: i64) -> i64 {{\n    {setup}\n    {body}\n}}\n\
             fn main(argc: i64, argv: i64) -> i64 {{\n    if argv == 0 {{ return 99; }}\n    \
             if argc == 1 {{ return at({last}); }}\n    if argc == 2 {{ return at({last} + 1); }}\n    \
             if argc == 3 {{ return at(0 - 1); }}\n    \
             if argc == 4 {{ return at(0 - 9223372036854775807 - 1); }}\n    \
             if argc == 5 {{ return at(9223372036854775807); }}\n    return 98;\n}}\n",
            imports(modules)
        );
        for native in [false, true] {
            if native && !both {
                continue;
            }
            let got = build_and_run_args(&mindc, name, &src, native, 5);
            let want = [*value, OOB_CODE, OOB_CODE, OOB_CODE, OOB_CODE];
            if got != want {
                wrong.push(format!(
                    "{name} native={native}: got {got:?}, want {want:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

const BUF: &str = "let p: i64 = __mind_alloc(64); let q: i64 = __mind_alloc(128); \
     let mut z: i64 = 0; while z < 64 { __mind_store_i8(p + z, 0); z = z + 1; } ";

/// (name, imports, body of `main` behind BUF, exit, native too). An exit of 42
/// is the documented result of the call, compared inside the program.
#[rustfmt::skip]
const RANGE_ROWS: &[(&str, &str, &str, i32, bool)] = &[
    ("push_len_above_cap", "string", "let s: String = String { addr: p, len: 9, cap: 8 }; return string_len(string_push_byte(s, 1));", 77, false),
    ("push_len_below_0", "string", "let s: String = String { addr: p, len: 0 - 1, cap: 0 }; return string_len(string_push_byte(s, 1));", 77, false),
    ("push_borrowed_right", "string", "let s: String = String { addr: p, len: 3, cap: 0 }; return string_len(string_push_byte(s, 1)) + 38;", 42, false),
    ("join_src_below_0", "string", "let a: String = \"ab\"; let s: String = String { addr: p, len: 0 - 1, cap: 0 }; return string_len(string_push_str(a, s));", 77, false),
    ("join_sum_above_i64", "string", "let a: String = \"ab\"; let s: String = String { addr: p, len: 9223372036854775806, cap: 0 }; return string_len(string_push_str(a, s));", 77, false),
    ("join_right", "string", "let a: String = \"ab\"; let s: String = String { addr: p, len: 40, cap: 0 }; return string_len(string_push_str(a, s));", 42, false),
    ("vec_right", "vec", "let v: Vec = Vec { addr: p, len: 7, cap: 8 }; return vec_len(vec_push(v, 1)) + 34;", 42, false),
    ("vec_len_above_cap", "vec", "let v: Vec = Vec { addr: p, len: 9, cap: 8 }; return vec_len(vec_push(v, 1));", 77, false),
    ("map_len_above_cap", "map", "let m: Map = Map { keys_addr: p, vals_addr: p, len: 9, cap: 8 }; return map_len(map_insert(m, 1, 1));", 77, false),
    ("map_scan_above_cap", "map", "let m: Map = Map { keys_addr: p, vals_addr: p, len: 9, cap: 8 }; return map_contains_key(m, 5);", 77, false),
    ("vec_get_len_below_0", "vec", "let v: Vec = Vec { addr: p, len: 0 - 1, cap: 0 }; return vec_get(v, 0);", 77, false),
    ("vec_cap_above_2_59", "vec", "let v: Vec = Vec { addr: p, len: 1, cap: 576460752303423488 }; return vec_len(vec_push(v, 1));", 77, false),
    ("vec_cap_at_0", "vec", "let v: Vec = Vec { addr: 0, len: 0, cap: 8 }; return vec_len(vec_push(v, 1));", 77, false),
    ("map_values_at_0", "map", "let m: Map = Map { keys_addr: p, vals_addr: 0, len: 0, cap: 8 }; return map_len(map_insert(m, 1, 1));", 77, false),
    ("map_scan_at_0", "map", "let m: Map = Map { keys_addr: 0, vals_addr: p, len: 1, cap: 8 }; return map_get(m, 5);", 77, false),
    ("push_cap_at_0", "string", "let s: String = String { addr: 0, len: 0, cap: 8 }; return string_len(string_push_byte(s, 1));", 77, false),
    ("join_dst_at_0", "string", "let s: String = String { addr: 0, len: 3, cap: 0 }; return string_len(string_push_str(s, \"ab\"));", 77, false),
    ("join_src_at_0", "string", "let s: String = String { addr: 0, len: 3, cap: 0 }; return string_len(string_push_str(\"ab\", s));", 77, false),
    ("join_empty_at_0", "string", "let s: String = String { addr: 0, len: 0, cap: 0 }; return string_len(string_push_str(\"ab\", s)) + 40;", 42, false),
    ("sha384_below_0", "sha512", "return sha384(p, 0 - 1, q);", 77, false),
    ("sha512_above_2_60", "sha512", "return sha512(p, 1152921504606846976, q);", 77, false),
    ("sha3_below_0", "keccak", "return keccak_sha3_256(p, 0 - 1, q);", 77, false),
    ("shake_out_below_0", "keccak", "return keccak_shake128(p, 1, q, 0 - 1);", 77, false),
    ("hmac_msg_below_0", "hkdf", "return hmac_sha256(p, 1, p, 0 - 1, q);", 77, false),
    ("hkdf_info_below_0", "hkdf", "return hkdf_expand(p, 32, p, 0 - 20, 32, q);", 77, false),
    ("hkdf_length_above_8160", "hkdf", "return hkdf_expand(p, 32, p, 0, 8161, q);", 77, false),
    ("label_above_249", "tls13_keyschedule", "return tls13_hkdf_expand_label(p, 32, p, 250, p, 0, 16, q);", 77, false),
    ("gcm_below_0", "aes_gcm", "return aes128_gcm_encrypt(p, p, p, 0 - 1, p, 0, q, q);", 77, false),
    ("chacha_aad_below_0", "chacha20_poly1305", "return chacha20_poly1305_encrypt(p, p, p, 0, p, 0 - 20, q, q);", 77, false),
    ("gcm_above_2_36", "aes_gcm", "return aes128_gcm_encrypt(p, p, p, 68719476705, p, 0, q, q);", 77, false),
    ("gcm_open_above_2_36", "aes_gcm", "return aes128_gcm_decrypt(p, p, p, 68719476705, p, 0, q, q);", 77, false),
    ("chacha_above_2_38", "chacha20_poly1305", "return chacha20_poly1305_encrypt(p, p, p, 274877906881, p, 0, q, q);", 77, false),
    ("chacha_open_above_2_38", "chacha20_poly1305", "return chacha20_poly1305_decrypt(p, p, p, 274877906881, p, 0, q, q);", 77, false),
    ("record_above_2_14", "tls13_record", "return tls13_record_seal(p, p, 0, p, 16385, 23, q);", 77, false),
    ("settings_below_0", "http2_frame", "return http2_settings_write(p, 0 - 1, q);", 77, false),
    ("goaway_above_24_bits", "http2_frame", "return http2_goaway_write(0, 0, p, 16777208, q);", 77, false),
    ("modexp_limbs_below_0", "x509_bignum", "return modexp_rsa(p, 3, p, q, 0 - 1);", 77, false),
    ("ring_publish_above_entries", "iouring", "__mind_store_i64(p + 56, 3); return io_ring_publish(p, 5);", 77, false),
    ("ring_fixed_refused", "iouring", "if io_ring_submit_fixed(0, 0, 0, 0, 0, 0, 0, 0) == 0 - 22 { return 42; } return 1;", 42, false),
    ("ring_provided_refused", "iouring", "if io_ring_submit_recv_provided(0, 0 - 1, 0, 0, 0, 0) == 0 - 22 { return 42; } return 1;", 42, false),
    ("ring_files_above_limit", "iouring", "if io_ring_register_files_sparse(p, 4611686018427387905) == 0 - 22 { return 42; } return 1;", 42, false),
    ("ring_demo_above_page", "iouring", "if io_uring_fixed_buffer_echo(p, 4097) == 0 - 22 { return 42; } return 1;", 42, false),
    ("write_string_below_0", "fs string", "let a: String = \"/dev/null\"; let mut i: i64 = 0; while i < 9 { __mind_store_i8(p + i, string_get_byte(a, i)); i = i + 1; } return write_string(p, q, 0 - 1) + 42;", 42, false),
    ("tcp_read_below_0", "net string", "let a: String = \"127.0.0.1\"; let mut i: i64 = 0; while i < 9 { __mind_store_i8(p + i, string_get_byte(a, i)); i = i + 1; } let l: i64 = tcp_listen(p, 0); let c: i64 = tcp_connect(p, tcp_listen_port(l)); let s: i64 = tcp_accept(l); if tcp_write(c, p, 4) != 4 { return 2; } if tcp_read(s, q, 0 - 1) != 0 - 1 { return 1; } return tcp_read(s, q, 128) + 38;", 42, false),
    ("spawn_count_below_0", "process", "__mind_store_i8(p, 120); if child_spawn_errno(spawn(p, q, 0 - 2)) == 22 { return 42; } return 1;", 42, false),
    ("hpack_pos_below_0", "hpack", "if hpack_int_decode(p, 8, 0 - 1, 7, q) == 1 { return 42; } return 1;", 42, false),
    // The name `a` with a raw value of 65536 bytes: the u16 field cannot hold it.
    ("hpack_value_above_65535", "hpack", "let b: i64 = __mind_alloc(65552); let mut i: i64 = 0; while i < 65552 { __mind_store_i8(b + i, 97); i = i + 1; } __mind_store_i8(b, 0); __mind_store_i8(b + 1, 1); __mind_store_i8(b + 3, 127); __mind_store_i8(b + 4, 129); __mind_store_i8(b + 5, 255); __mind_store_i8(b + 6, 3); hpack_dyn_init(q, 0); if hpack_decode(b, 65543, q, __mind_alloc(70000), 70000) == 0 - 1 { return 42; } return 1;", 42, false),
    // A ring of 4 whose tail is 2^31 + 1: slot 0 is the entry 1.
    ("ring_tail_above_2_31", "iouring", "let e: i64 = __mind_alloc(512); __mind_store_i64(p + 8, q); __mind_store_i64(p + 16, e + 256); __mind_store_i64(p + 40, 0); __mind_store_i64(p + 48, 8); __mind_store_i64(p + 56, 3); __mind_store_i32(q, 0 - 2147483647); __mind_store_i8(e + 320, 0); io_ring_submit_raw(p, 0, 42, 0, 0, 0, 0, 0); return __mind_load_i8(e + 320);", 42, false),
    // The head is 2^32 - 1 and the tail 1: the entries 3 and 0.
    ("ring_reap_across_2_32", "iouring", "let e: i64 = __mind_alloc(256); __mind_store_i64(q + 8, e); __mind_store_i64(q + 64, 0); __mind_store_i64(q + 72, 8); __mind_store_i64(q + 80, 64); __mind_store_i64(q + 88, 3); __mind_store_i32(e, 0 - 1); __mind_store_i32(e + 8, 1); __mind_store_i32(e + 120, 20); __mind_store_i32(e + 72, 22); if io_ring_reap(q, p, p + 16, 8) != 2 { return 1; } return __mind_load_i64(p + 16) + __mind_load_i64(p + 24);", 42, false),
    ("feed_below_0", "https_http1", "if hx_feed(hx_resp_new(), p, 0 - 1) == 0 - 15 { return 42; } return 1;", 42, false),
    ("em_of_0_bytes", "x509_sig", "if pkcs1_v15_check_len(0, 0, p, 1) == 0 { return 42; } return 1;", 42, false),
    ("http_path_below_0", "http", "if http_get(p, 9, 80, p, 0 - 1, p, 0) == 0 { return 42; } return 1;", 42, false),
    ("transcript_below_0", "tls13_client_core", "let t: i64 = __mind_alloc(200000); __mind_store_i64(t + 208, 0); if tls13c_transcript_append(t, p, 0 - 1) < 0 { return 42; } return 1;", 42, false),
    ("der_pos_at_end_of_i64", "x509_der", "if der_tlv(p, 9223372036854775807, 8, q) == 1 { return 42; } return 1;", 42, false),
    ("sub_tlv_pos_below_0", "x509_name", "if x509_sub_tlv(p, 0 - 1, 8, q) == 1 { return 42; } return 1;", 42, false),
    ("blob_entry_above_size", "tls13_client_api", "__mind_store_i8(p + 3, 1); __mind_store_i8(p + 7, 9); if tls13c_x509_blob(p, 16) == 0 { return 42; } return 1;", 42, false),
    ("blob_right", "tls13_client_api", "__mind_store_i8(p + 3, 1); __mind_store_i8(p + 7, 8); return __mind_load_i64(tls13c_x509_blob(p, 16) + 16) + 34;", 42, false),
    ("q16_rows_1x1", "blas", "let n: i64 = 1 * 1; let w: i64 = __mind_alloc(n * 8); let x: i64 = __mind_alloc(1 * 8); let y: i64 = __mind_alloc(1 * 8); let u: i64 = __mind_alloc(n * 4); let t: i64 = __mind_alloc(1 * 4); let mut i: i64 = 0; while i < n { let v: i64 = ((i * 7919 + 13) % 1000 - 500) * 4099; __mind_store_i64(w + i * 8, v); __mind_store_i32(u + i * 4, v); i = i + 1; } let mut j: i64 = 0; while j < 1 { let v2: i64 = ((j * 6007 + 5) % 900 - 450) * 4099; __mind_store_i64(x + j * 8, v2); __mind_store_i32(t + j * 4, v2); j = j + 1; } if matmul_rmajor_q16_v(w, x, y, 1, 1) != 0 { return 1; } let mut m: i64 = 0; while m < 1 { if __mind_load_i64(y + m * 8) != dot_q16(u + m * 1 * 4, t, 1) { return m + 2; } m = m + 1; } return 42;", 42, false),
    ("q16_rows_2x1", "blas", "let n: i64 = 2 * 1; let w: i64 = __mind_alloc(n * 8); let x: i64 = __mind_alloc(1 * 8); let y: i64 = __mind_alloc(2 * 8); let u: i64 = __mind_alloc(n * 4); let t: i64 = __mind_alloc(1 * 4); let mut i: i64 = 0; while i < n { let v: i64 = ((i * 7919 + 13) % 1000 - 500) * 4099; __mind_store_i64(w + i * 8, v); __mind_store_i32(u + i * 4, v); i = i + 1; } let mut j: i64 = 0; while j < 1 { let v2: i64 = ((j * 6007 + 5) % 900 - 450) * 4099; __mind_store_i64(x + j * 8, v2); __mind_store_i32(t + j * 4, v2); j = j + 1; } if matmul_rmajor_q16_v(w, x, y, 2, 1) != 0 { return 1; } let mut m: i64 = 0; while m < 2 { if __mind_load_i64(y + m * 8) != dot_q16(u + m * 1 * 4, t, 1) { return m + 2; } m = m + 1; } return 42;", 42, false),
    ("q16_rows_2x2", "blas", "let n: i64 = 2 * 2; let w: i64 = __mind_alloc(n * 8); let x: i64 = __mind_alloc(2 * 8); let y: i64 = __mind_alloc(2 * 8); let u: i64 = __mind_alloc(n * 4); let t: i64 = __mind_alloc(2 * 4); let mut i: i64 = 0; while i < n { let v: i64 = ((i * 7919 + 13) % 1000 - 500) * 4099; __mind_store_i64(w + i * 8, v); __mind_store_i32(u + i * 4, v); i = i + 1; } let mut j: i64 = 0; while j < 2 { let v2: i64 = ((j * 6007 + 5) % 900 - 450) * 4099; __mind_store_i64(x + j * 8, v2); __mind_store_i32(t + j * 4, v2); j = j + 1; } if matmul_rmajor_q16_v(w, x, y, 2, 2) != 0 { return 1; } let mut m: i64 = 0; while m < 2 { if __mind_load_i64(y + m * 8) != dot_q16(u + m * 2 * 4, t, 2) { return m + 2; } m = m + 1; } return 42;", 42, false),
    ("q16_rows_3x5", "blas", "let n: i64 = 3 * 5; let w: i64 = __mind_alloc(n * 8); let x: i64 = __mind_alloc(5 * 8); let y: i64 = __mind_alloc(3 * 8); let u: i64 = __mind_alloc(n * 4); let t: i64 = __mind_alloc(5 * 4); let mut i: i64 = 0; while i < n { let v: i64 = ((i * 7919 + 13) % 1000 - 500) * 4099; __mind_store_i64(w + i * 8, v); __mind_store_i32(u + i * 4, v); i = i + 1; } let mut j: i64 = 0; while j < 5 { let v2: i64 = ((j * 6007 + 5) % 900 - 450) * 4099; __mind_store_i64(x + j * 8, v2); __mind_store_i32(t + j * 4, v2); j = j + 1; } if matmul_rmajor_q16_v(w, x, y, 3, 5) != 0 { return 1; } let mut m: i64 = 0; while m < 3 { if __mind_load_i64(y + m * 8) != dot_q16(u + m * 5 * 4, t, 5) { return m + 2; } m = m + 1; } return 42;", 42, false),
    ("q16_rows_4x17", "blas", "let n: i64 = 4 * 17; let w: i64 = __mind_alloc(n * 8); let x: i64 = __mind_alloc(17 * 8); let y: i64 = __mind_alloc(4 * 8); let u: i64 = __mind_alloc(n * 4); let t: i64 = __mind_alloc(17 * 4); let mut i: i64 = 0; while i < n { let v: i64 = ((i * 7919 + 13) % 1000 - 500) * 4099; __mind_store_i64(w + i * 8, v); __mind_store_i32(u + i * 4, v); i = i + 1; } let mut j: i64 = 0; while j < 17 { let v2: i64 = ((j * 6007 + 5) % 900 - 450) * 4099; __mind_store_i64(x + j * 8, v2); __mind_store_i32(t + j * 4, v2); j = j + 1; } if matmul_rmajor_q16_v(w, x, y, 4, 17) != 0 { return 1; } let mut m: i64 = 0; while m < 4 { if __mind_load_i64(y + m * 8) != dot_q16(u + m * 17 * 4, t, 17) { return m + 2; } m = m + 1; } return 42;", 42, false),
    ("q16_rows_values", "blas", "let w: i64 = __mind_alloc(32); let x: i64 = __mind_alloc(16); let y: i64 = __mind_alloc(16); __mind_store_i64(w, 65536); __mind_store_i64(w + 8, 131072); __mind_store_i64(w + 16, 196608); __mind_store_i64(w + 24, 262144); __mind_store_i64(x, 65536); __mind_store_i64(x + 8, 65536); matmul_rmajor_q16_v(w, x, y, 2, 2); return (__mind_load_i64(y) * 10 + __mind_load_i64(y + 8)) / 65536;", 37, false),
    ("q16_rows_negative", "blas", "let w: i64 = __mind_alloc(32); let x: i64 = __mind_alloc(16); let y: i64 = __mind_alloc(16); __mind_store_i64(w, 65536); __mind_store_i64(w + 8, 131072); __mind_store_i64(w + 16, 196608); __mind_store_i64(w + 24, 262144); __mind_store_i64(x, 65536); __mind_store_i64(x + 8, 0 - 65536); matmul_rmajor_q16_v(w, x, y, 2, 2); return (__mind_load_i64(y) + __mind_load_i64(y + 8)) / 65536 + 44;", 42, false),
    ("q16_rows_cut_to_32_bits", "blas", "let w: i64 = __mind_alloc(16); let x: i64 = __mind_alloc(16); let y: i64 = __mind_alloc(8); __mind_store_i64(w, 1073741824); __mind_store_i64(w + 8, 1073741824); __mind_store_i64(x, 131072); __mind_store_i64(x + 8, 65536); matmul_rmajor_q16_v(w, x, y, 1, 2); if __mind_load_i64(y) == 0 - 1073741824 { return 42; } return 1;", 42, false),
    ("dot_q16_v_packed", "blas", "let p: i64 = __mind_alloc(8); let q: i64 = __mind_alloc(8); __mind_store_i32(p, 131072); __mind_store_i32(p + 4, 0 - 196608); __mind_store_i32(q, 1638400); __mind_store_i32(q + 4, 0 - 262144); return dot_q16_v(p, q, 2) / 65536;", 62, false),
    ("dot_i16_v_packed", "", "let p: i64 = __mind_alloc(8); let q: i64 = __mind_alloc(8); __mind_store_i16(p, 6); __mind_store_i16(p + 2, 0 - 3); __mind_store_i16(q, 9); __mind_store_i16(q + 2, 4); return __mind_blas_dot_i16_v(p, q, 2);", 42, false),
    ("argv_first", "", "if __mind_argv(0) == 0 { return 1; } return 42;", 42, false),
    ("argv_below_0", "", "if __mind_argv(0 - 1) == 5 { return 1; } return 2;", 77, false),
    ("argv_at_the_count", "", "if __mind_argv(__mind_argc()) == 0 { return 42; } return 1;", 42, false),
    ("argv_above_the_count", "", "if __mind_argv(__mind_argc() + 1) == 5 { return 1; } return 2;", 77, false),
    ("argv_far", "", "if __mind_argv(100000000) == 5 { return 1; } return 2;", 77, false),
    ("argv_lowest", "", "let m: i64 = 0 - 9223372036854775807 - 1; if __mind_argv(m) == 5 { return 1; } return 2;", 77, false),
];

/// A length, a count or a self-made record outside its range gives the result
/// that the description of the function names, or ends the program with 77.
#[test]
fn a_std_length_outside_its_range_reaches_no_memory() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped("array_oob_trap_run", "std range rows: mindc not found");
        return;
    }
    let mut wrong = Vec::new();
    for (name, modules, body, want, both) in RANGE_ROWS {
        let src = format!(
            "{}\nfn main() -> i64 {{\n    {BUF}\n    {body}\n}}\n",
            imports(modules)
        );
        for native in [false, true] {
            if native && !both {
                continue;
            }
            let got = build_and_run_args(&mindc, name, &src, native, 1);
            if got != [*want] {
                wrong.push(format!("{name} native={native}: got {got:?}, want {want}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

// The tree-evaluator's substrate representation of the SAME bounds-trap event —
// `EvalError::BoundsTrap` — is proven directly in a `src/eval/mod.rs` unit test
// (`eval_array_index_oob_is_bounds_trap`), which evaluates an out-of-bounds index
// and asserts the typed error. It is NOT exercised through `mindc test` here: the
// `mindc test` assert-condition evaluator has a pre-existing scope limitation
// (function-body locals are "unknown variable" inside an `assert` condition),
// orthogonal to the bounds-trap contract, that prevents reaching the index sites.
