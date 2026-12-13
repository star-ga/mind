// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One width for every `bool` value form on the MLIR back end.
//!
//! A `bool` parameter, field, call result or `let` is an `i64` (0/1) in the
//! uniform ABI; a comparison or a bitwise bool result is a physical `i1`. A
//! value-`if` (also a `match` arm, an `&&` / `||` operand, a branch-assigned
//! `let mut`) merges both into one block argument. The merge widened every
//! `bool`-kinded arm as if it were `i1`, so an `i64` bool parameter reached
//! `arith.extui %0 : i1 to i64` (or `cf.br ^after(%0 : i1)`) and mlir-opt
//! refused the whole function: "use of value '%0' expects different type than
//! prior uses: 'i1' vs 'i64'".
//!
//! Tiers: an SSA-width check on the emitted MLIR text (no toolchain, so it also
//! runs in the no-MLIR twin build) with its own positive control; and, under
//! `mlir-build`, a build + run of every probe against its `i64` control and a
//! Rust oracle.

#![cfg(feature = "std-surface")]

mod common;
#[allow(dead_code)]
#[path = "mlir_bool_merge_width_run/probes.rs"]
mod probes;
#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
#[path = "mlir_bool_merge_width_run/widths.rs"]
mod widths;

/// Twin row for a build with no MLIR feature: the reproducer is refused with the
/// capability code, never compiled, so this row cannot read as a width pass.
#[cfg(not(any(feature = "mlir-lowering", feature = "mlir-build")))]
#[test]
fn without_mlir_the_reproducer_is_refused_by_capability() {
    let dir = common::scratch_dir("mlir_bool_merge_width_run_twin");
    let src = dir.join("repro.mind");
    std::fs::write(&src, probes::REPRO).expect("write source");
    let out = std::process::Command::new(common::mindc_bin())
        .arg(&src)
        .arg("--emit-shared")
        .arg(dir.join("repro.so"))
        .output()
        .expect("run mindc");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "a no-MLIR build produced a library: {err}"
    );
    assert!(
        common::gate::is_capability_gap(&err),
        "not a capability refusal: {err}"
    );
    assert!(
        err.contains("E5003"),
        "capability code E5003 missing: {err}"
    );
}

#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
mod lowered {
    #[allow(unused_imports)]
    use super::common;
    use super::probes::{CONTROL, OPEN_WHILE_CARRY, PROBES, Probe, REPRO};
    use super::widths::check_ssa_widths;

    fn bool_src(p: &Probe) -> String {
        format!(
            "{}pub fn f(a: bool, b: bool, x: i64) -> i64 {{ {} }}\n",
            p.pre, p.body
        )
    }

    fn control_src(p: &Probe) -> String {
        format!(
            "{}pub fn f(a: i64, b: i64, x: i64) -> i64 {{ {} }}\n",
            p.cpre, p.cbody
        )
    }

    /// Inputs in a fixed order: x in (7, 2), a in (0, 1), b in (0, 1).
    fn inputs() -> Vec<(bool, bool, i64)> {
        let mut v = Vec::new();
        for x in [7, 2] {
            for a in [false, true] {
                for b in [false, true] {
                    v.push((a, b, x));
                }
            }
        }
        v
    }

    fn expected(p: &Probe) -> Vec<i64> {
        inputs()
            .into_iter()
            .map(|(a, b, x)| if (p.oracle)(a, b, x) { x } else { -x })
            .collect()
    }

    // ---------------------------------------------------------------- SSA widths

    fn lower(src: &str) -> String {
        let module = libmind::parser::parse(src).unwrap_or_else(|e| panic!("parse: {e:?}\n{src}"));
        let ir = libmind::eval::lower::lower_to_ir(&module).expect("lower to IR");
        libmind::mlir::lower_ir_to_mlir(&ir)
            .unwrap_or_else(|e| panic!("lower to MLIR: {e:?}\n{src}"))
            .text
    }

    #[test]
    fn width_checker_flags_a_seeded_fault() {
        // Positive control: the very fault of the reproducer, written by hand.
        let bad = "func.func @f(%0: i64) -> i64 {\n    %1 = arith.extui %0 : i1 to i64\n    return %1 : i64\n}\n";
        let (checked, faults) = check_ssa_widths(bad);
        assert_eq!(checked, 2, "the checker must see both uses: {faults:?}");
        assert_eq!(
            faults.len(),
            1,
            "a seeded i1-vs-i64 use must be flagged: {faults:?}"
        );
        let ok = "func.func @f(%0: i64) -> i64 {\n    %1 = arith.trunci %0 : i64 to i1\n    %2 = arith.extui %1 : i1 to i64\n    return %2 : i64\n}\n";
        let (checked, faults) = check_ssa_widths(ok);
        assert_eq!((checked, faults.len()), (3, 0), "{faults:?}");
    }

    #[test]
    fn ssa_names_are_scoped_per_function() {
        // `%2` is an i1 result in `g` and an i64 parameter in `f`: no fault.
        let two = "func.func @g(%0: i64) -> i64 {\n    %2 = arith.cmpi \"eq\", %0, %0 : i64\n    %3 = arith.extui %2 : i1 to i64\n    return %3 : i64\n}\nfunc.func @f(%0: i64, %1: i64, %2: i64) -> i64 {\n    return %2 : i64\n}\n";
        let (checked, faults) = check_ssa_widths(two);
        assert_eq!((checked, faults.len()), (5, 0), "{faults:?}");
    }

    #[test]
    fn width_checker_flags_a_seeded_fault_in_the_second_function() {
        // Two functions in a module, as mindc prints them; the fault sits in `f`, the second.
        // A checker that stops early (also after the module header chunk) misses it.
        let g = "func.func @g(%0: i64) -> i64 {\n    %1 = arith.cmpi \"eq\", %0, %0 : i64\n    %2 = arith.extui %1 : i1 to i64\n    return %2 : i64\n}\n";
        let bad = "func.func @f(%0: i64) -> i64 {\n    %1 = arith.extui %0 : i1 to i64\n    return %1 : i64\n}\n";
        let ok = "func.func @f(%0: i64) -> i64 {\n    %1 = arith.trunci %0 : i64 to i1\n    %2 = arith.extui %1 : i1 to i64\n    return %2 : i64\n}\n";
        let (checked, faults) = check_ssa_widths(&format!("module {{\n{g}{bad}}}\n"));
        assert_eq!(checked, 6, "both functions must be read: {faults:?}");
        assert_eq!(
            faults.len(),
            1,
            "the second-function fault is lost: {faults:?}"
        );
        assert!(
            faults[0].contains("arith.extui %0 : i1 to i64"),
            "{faults:?}"
        );
        let (checked, faults) = check_ssa_widths(&format!("module {{\n{g}{ok}}}\n"));
        assert_eq!((checked, faults.len()), (7, 0), "{faults:?}");
    }

    #[test]
    fn reproducer_lowers_to_consistent_widths() {
        for (name, src) in [("repro", REPRO), ("control", CONTROL)] {
            let text = lower(src);
            let (checked, faults) = check_ssa_widths(&text);
            assert!(checked > 10, "{name}: only {checked} uses checked:\n{text}");
            assert!(faults.is_empty(), "{name}: {faults:#?}\n{text}");
        }
    }

    #[test]
    fn every_bool_value_form_lowers_to_consistent_widths() {
        let mut bad = Vec::new();
        for p in PROBES {
            let text = lower(&bool_src(p));
            let (checked, faults) = check_ssa_widths(&text);
            assert!(
                checked > 5,
                "{}: only {checked} uses checked:\n{text}",
                p.name
            );
            if !faults.is_empty() {
                bad.push(format!("{}: {faults:?}", p.name));
            }
        }
        assert!(
            bad.is_empty(),
            "{} of {} probes have width faults:\n{}",
            bad.len(),
            PROBES.len(),
            bad.join("\n")
        );
    }

    // deferred: row I1-WHILE-BOOL-CARRY (release 0.10.7, owner mind-mlir-lowering): this test
    // pins the open loop back-edge fault; upgrade path: fix the `while` lowering, move the
    // source into `PROBES` as `while_carry`, delete this test.
    #[test]
    fn open_loop_carried_negated_bool_back_edge_is_still_open() {
        let text = lower(OPEN_WHILE_CARRY);
        let (checked, faults) = check_ssa_widths(&text);
        assert!(checked > 5, "only {checked} uses checked:\n{text}");
        assert!(
            faults.iter().any(|f| f.contains("cf.br ^while_header")),
            "the loop back-edge width fault is gone: the row is fixed, move it into PROBES \
         (`while_carry`) and delete this test. faults: {faults:?}\n{text}"
        );
    }

    // ------------------------------------------------------------- build and run

    #[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
    fn build_so(dir: &std::path::Path, stem: &str, src: &str) -> Option<std::path::PathBuf> {
        use std::process::Command;
        let path = dir.join(format!("{stem}.mind"));
        let so = dir.join(format!("{stem}.so"));
        std::fs::write(&path, src).expect("write source");
        let out = Command::new(common::mindc_bin())
            .arg(&path)
            .arg("--emit-shared")
            .arg(&so)
            .output()
            .expect("run mindc");
        if !common::gate::compiled("mlir_bool_merge_width_run", &out) {
            return None;
        }
        assert!(so.exists(), "{stem}: mindc rc 0 but no {so:?}");
        Some(so)
    }

    /// Call `sym(a, b, x)` over `inputs()` in one python process.
    #[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
    fn run_so(so: &std::path::Path, sym: &str) -> Vec<i64> {
        let ins: Vec<String> = inputs()
            .iter()
            .map(|(a, b, x)| format!("({},{},{})", *a as i64, *b as i64, x))
            .collect();
        let py = format!(
            "import ctypes\nf = getattr(ctypes.CDLL(r'{}'), '{}')\nf.restype = ctypes.c_int64\nf.argtypes = [ctypes.c_int64] * 3\nprint(' '.join(str(f(*t)) for t in [{}]))\n",
            so.to_string_lossy(),
            sym,
            ins.join(",")
        );
        let out = std::process::Command::new("python3")
            .args(["-c", &py])
            .output()
            .expect("python3");
        assert!(
            out.status.success(),
            "{sym}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .split_whitespace()
            .map(|t| t.parse().expect("integer result"))
            .collect()
    }

    #[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
    #[test]
    fn reproducer_builds_and_matches_its_control() {
        let dir = common::scratch_dir("mlir_bool_merge_width_run_repro");
        let (Some(r), Some(c)) = (
            build_so(&dir, "repro", REPRO),
            build_so(&dir, "control", CONTROL),
        ) else {
            return;
        };
        // `pick(fault, sel, x)` over the same 8 inputs (fault = a, sel = b).
        let (rv, cv) = (run_so(&r, "pick"), run_so(&c, "pick"));
        assert_eq!(rv, cv, "bool reproducer disagrees with its i64 control");
        // Independent oracle: sel ? !fault : fault picks -1, else x.
        let want: Vec<i64> = inputs()
            .into_iter()
            .map(|(a, b, x)| {
                let c = if b { !a } else { a };
                if c { -1 } else { x }
            })
            .collect();
        assert_eq!(rv, want, "reproducer disagrees with the Rust oracle");
    }

    #[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
    #[test]
    fn every_bool_value_form_builds_and_matches_its_control() {
        use std::sync::Mutex;
        let dir = common::scratch_dir("mlir_bool_merge_width_run");
        let failures = Mutex::new(Vec::<String>::new());
        let ran = Mutex::new(0usize);
        // Four workers: each probe is two mlir-opt + clang runs.
        std::thread::scope(|s| {
            for w in 0..4 {
                let (dir, failures, ran) = (&dir, &failures, &ran);
                s.spawn(move || {
                    for p in PROBES.iter().skip(w).step_by(4) {
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let b = build_so(dir, &format!("{}_bool", p.name), &bool_src(p))?;
                            let c = build_so(dir, &format!("{}_ctl", p.name), &control_src(p))?;
                            Some((run_so(&b, "f"), run_so(&c, "f")))
                        }));
                        match res {
                            Ok(Some((bv, cv))) => {
                                *ran.lock().unwrap() += 1;
                                let want = expected(p);
                                if cv != want {
                                    failures.lock().unwrap().push(format!(
                                        "{}: CONTROL {cv:?} != oracle {want:?}",
                                        p.name
                                    ));
                                } else if bv != cv {
                                    failures
                                        .lock()
                                        .unwrap()
                                        .push(format!("{}: bool {bv:?} != control {cv:?}", p.name));
                                }
                            }
                            Ok(None) => {}
                            Err(e) => {
                                let m = e
                                    .downcast_ref::<String>()
                                    .cloned()
                                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                                    .unwrap_or_default();
                                failures.lock().unwrap().push(format!(
                                    "{}: {}",
                                    p.name,
                                    m.lines().take(3).collect::<Vec<_>>().join(" | ")
                                ));
                            }
                        }
                    }
                });
            }
        });
        let failures = failures.into_inner().unwrap();
        let ran = ran.into_inner().unwrap();
        assert!(
            failures.is_empty(),
            "{} of {} probes failed ({ran} ran):\n{}",
            failures.len(),
            PROBES.len(),
            failures.join("\n")
        );
        // A toolchain skip must not read as a pass: either every probe ran or the
        // gate printed its own marker (and MIND_BENCH_REQUIRE=1 makes it a failure).
        assert!(
            ran == PROBES.len() || ran == 0,
            "{ran} of {} probes ran",
            PROBES.len()
        );
    }
}
