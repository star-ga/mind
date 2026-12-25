// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The allocation trap of `runtime-support/mind_alloc_guard.h` prints ONE fixed
//! line and exits 70.
//!
//! For each trap cause the runtime has (an allocator NULL at a runtime caller, a
//! growth or a copy that no memory can hold, a size overflow in
//! `__mind_vec_zeroed`) the harness checks, over three runs of one binary:
//!  - the exit status is exactly 70 (a signal is a failure, not a status),
//!  - stderr is exactly `error: runtime allocation trap` and one newline
//!    (31 bytes),
//!  - stdout holds only the marker the harness wrote itself before the trap,
//!  - the status, stdout and stderr bytes of the three runs are equal.
//!
//! Each mutant of the trap (the write dropped, one byte of the line changed, the
//! line sent to stdout, the exit code changed) turns the sweep red on every case.
//! The direct contract of `__mind_alloc` (0, no output) is checked beside it, and
//! that a record that cannot be real ends with 77 and no output (BOUNDS).
//! A case that requests more than the address-space cap first proves the cap: a
//! probe above it must fail. A host where the probe gets memory gives status
//! `NO_CAP` with a proof and no request above the cap: a failure on Linux, a lost
//! case elsewhere for the row `ABOVE_CAP` only (with no cap, it zero-fills 8 TiB).
//! A mutant edit counts only when its first hit is code: `first_hit_is_code`
//! refuses a hit in a comment (the Windows branch has its own file,
//! `alloc_trap_win.rs`).
//!
//! Gate: `cargo test --no-default-features --test alloc_trap_line`

#![cfg(unix)]

mod alloc_trap_support;
use alloc_trap_support::{first_hit_is_code, read_runtime, runtime_dir};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// The fixed line: 30 text bytes and one newline.
const LINE: &[u8] = b"error: runtime allocation trap\n";
/// What the harness writes to stdout itself, before the trap fires.
const MARKER: &[u8] = b"M\n";
/// The harness status of a case above the address-space cap when a probe above the cap got
/// memory: the host does not enforce the cap, and the harness made no request above it.
const NO_CAP: i32 = 5;
/// The stdout of `NO_CAP`: the marker, then the harness proof. A runtime exit 5 has no proof.
const NO_CAP_OUT: &[u8] = b"M\nNO_CAP\n";
/// The ONE row that may give `NO_CAP`: the 2^40 count asks 8 TiB, above the cap.
const ABOVE_CAP: &[&str] = &["vec_zeroed", "1099511627776"];

/// Harness for the runtime C: it `#include`s the runtime, so the static record
/// helpers are in reach. Built with `-DNULLINJ` and the `--wrap` flags (Linux),
/// the first allocator call after `ARM()` returns NULL.
const HARNESS_C: &str = r#"
#include MIND_RT_C
#include <sys/resource.h>
static int64_t r3(int64_t a, int64_t l, int64_t c) {
    int64_t r = __mind_alloc(24);
    __mind_store_i64(r, a); __mind_store_i64(r + 8, l); __mind_store_i64(r + 16, c);
    return r;
}
static int64_t r4(int64_t a, int64_t b, int64_t l, int64_t c) {
    int64_t r = __mind_alloc(32);
    __mind_store_i64(r, a); __mind_store_i64(r + 8, b); __mind_store_i64(r + 16, l); __mind_store_i64(r + 24, c);
    return r;
}
static int64_t B(void) { return __mind_calloc(64); }
static void cap_as(rlim_t mb) { struct rlimit rl = { mb << 20, mb << 20 }; setrlimit(RLIMIT_AS, &rl); }
/* 1 when the cap of mb MiB holds: a probe of twice the cap must fail. A probe that gets memory is freed. */
static int cap_holds(rlim_t mb) { void *p = malloc((size_t)(mb << 21)); if (!p) return 1; free(p); return 0; }
#ifdef NULLINJ
void *__real_malloc(size_t); void *__real_realloc(void *, size_t); void *__real_calloc(size_t, size_t);
static int armed = 0;
static int hit(void) { return armed ? (armed = 0, 1) : 0; }
void *__wrap_malloc(size_t n) { return hit() ? NULL : __real_malloc(n); }
void *__wrap_calloc(size_t a, size_t b) { return hit() ? NULL : __real_calloc(a, b); }
void *__wrap_realloc(void *p, size_t n) { return hit() ? NULL : __real_realloc(p, n); }
#define ARM() (armed = 1)
#endif
#define IS(n) (!strcmp(m, n))
int main(int argc, char **argv) {
    struct rlimit nocore = { 0, 0 };
    setrlimit(RLIMIT_CORE, &nocore);
    if (argc < 2) return 2;
    const char *m = argv[1];
    int64_t h = ((int64_t)1 << 60) + 1, big = ((int64_t)1 << 62) + 1, top = INT64_MAX / 16;
    volatile int64_t r = 0;
    if (IS("quiet")) {
        int64_t v = vec_new();
        for (int i = 0; i < 9; i++) vec_push(v, i);
        return __mind_alloc(0) != 0 || __mind_alloc(-1) != 0 || __mind_calloc(0) != 0 || __mind_vec_zeroed(0) != 0;
    }
    if (IS("direct")) {
#ifdef __linux__
        cap_as(256);
        if (__mind_alloc((int64_t)1 << 40) != 0 || __mind_calloc((int64_t)1 << 40) != 0) return 20;
#endif
        return __mind_alloc(0) != 0 || __mind_calloc(-1) != 0 ? 21 : 0;
    }
    if (write(1, "M\n", 2) != 2) return 4;
    if (IS("vec_zeroed")) {
        int64_t n = strtoll(argv[2], NULL, 0);
        cap_as(256);
        if (n <= INT64_MAX / 8 && n * 8 > ((int64_t)256 << 20) && !cap_holds(256))
            return write(1, "NO_CAP\n", 7) == 7 ? 5 : 4;
        r = __mind_vec_zeroed(n);
        return r == 0 ? 99 : 0;
    }
    if (IS("vp_len_gt_cap")) vec_push(r3(B(), 5, 4), 7);
    else if (IS("vp_len_neg")) vec_push(r3(B(), -1, 4), 7);
    else if (IS("mi_len_gt_cap")) map_insert(r4(B(), B(), 5, 4), 1, 2);
    else if (IS("ps_len_gt_cap")) string_push_str(r3(B(), 100, 16), r3(B(), 0, 0));
    else if (IS("vp_cap_huge")) vec_push(r3(B(), h, h), 7);
    else if (IS("mi_cap_huge")) map_insert(r4(B(), B(), h, h), 1, 2);
    else if (IS("ps_sum_wrap")) string_push_str(r3(B(), (int64_t)1 << 62, 0), r3(B(), big + 7, big + 7));
    else if (IS("vg_end")) r = vec_get(r3(B(), 1, 8), 1);
    else if (IS("vp_grow_top")) vec_push(r3(B(), top, top), 7);
    else if (IS("mi_grow_top")) map_insert(r4(B(), B(), top, top), 1, 2);
    else if (IS("sb_grow_top")) string_push_byte(r3(B(), big, big), 'x');
    else if (IS("ps_grow_top")) string_push_str(r3(B(), big, big), r3(B(), 16, 16));
    else if (IS("split_len")) string_split(r3(B(), INT64_MAX, 0), r3(0, 0, 0));
#ifdef NULLINJ
    else if (IS("vec_new")) { ARM(); r = __mind_load_i64(vec_new() + 8); }
    else if (IS("vec_push_grow")) { int64_t v = vec_new(); for (int i = 0; i < 4; i++) vec_push(v, i); ARM(); vec_push(v, 5); }
    else if (IS("map_new")) { ARM(); r = __mind_load_i64(map_new() + 8); }
    else if (IS("string_new")) { ARM(); r = __mind_load_i64(string_new() + 8); }
    else if (IS("region_enter")) { ARM(); __mind_region_enter(); r = __mind_region_track((int64_t)(uintptr_t)&r); }
#endif
    else return 3;
    return 0;
}
"#;

/// (cause, harness args) of the cases that need no allocator injection.
#[rustfmt::skip]
const PORTABLE: &[(&str, &[&str])] = &[
    ("growth above all memory (vec)", &["vp_grow_top"]), ("growth above all memory (map)", &["mi_grow_top"]),
    ("growth above all memory (string byte)", &["sb_grow_top"]), ("growth above all memory (string)", &["ps_grow_top"]),
    ("copy above all memory (split)", &["split_len"]),
    ("vec_zeroed size overflow 2^60+1", &["vec_zeroed", "0x1000000000000001"]),
    ("vec_zeroed size overflow 2^61+1", &["vec_zeroed", "0x2000000000000001"]),
    ("vec_zeroed size overflow 2^62+1", &["vec_zeroed", "0x4000000000000001"]),
    ("vec_zeroed size overflow 3*2^61+1", &["vec_zeroed", "0x6000000000000001"]),
    ("vec_zeroed over the address cap", ABOVE_CAP),
];

/// Harness args of the bounds trap: an index, a record or a size sum outside its range.
#[rustfmt::skip]
const BOUNDS: &[&str] = &[
    "vg_end", "vp_len_gt_cap", "vp_len_neg", "mi_len_gt_cap", "ps_len_gt_cap", "vp_cap_huge", "mi_cap_huge", "ps_sum_wrap",
];

/// The cases where the first allocator call returns NULL (Linux, `--wrap`).
#[cfg(target_os = "linux")]
#[rustfmt::skip]
const NULL_CASES: &[(&str, &[&str])] = &[
    ("NULL at vec_new", &["vec_new"]), ("NULL at the vec_push growth", &["vec_push_grow"]),
    ("NULL at map_new", &["map_new"]), ("NULL at string_new", &["string_new"]),
    ("NULL at region_enter", &["region_enter"]),
];
#[cfg(not(target_os = "linux"))]
const NULL_CASES: &[(&str, &[&str])] = &[];

#[derive(Debug, PartialEq)]
struct Seen {
    code: Option<i32>,
    out: Vec<u8>,
    err: Vec<u8>,
}

fn once(bin: &Path, args: &[&str]) -> Seen {
    let o = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("run harness");
    Seen {
        code: o.status.code(),
        out: o.stdout,
        err: o.stderr,
    }
}

/// One trap case over three runs: `Ok(true)` the trap as wanted, `Ok(false)` a case this host
/// cannot run (see `no_cap`), else the first broken expectation. `linux`: the host rule.
fn verdict(bin: &Path, args: &[&str], linux: bool) -> Result<bool, String> {
    let runs: Vec<Seen> = (0..3).map(|_| once(bin, args)).collect();
    let first = &runs[0];
    if first.code == Some(NO_CAP) {
        return no_cap(&runs, args, linux);
    }
    if first.code != Some(70) {
        return Err(format!("status {:?}, want Some(70)", first.code));
    }
    if first.err != LINE {
        return Err(format!("stderr {:?}", String::from_utf8_lossy(&first.err)));
    }
    if first.out != MARKER {
        return Err(format!("stdout {:?}", String::from_utf8_lossy(&first.out)));
    }
    if runs[1] != runs[0] || runs[2] != runs[0] {
        return Err("the three runs differ".to_string());
    }
    Ok(true)
}

/// `NO_CAP` is a lost case only off Linux, from the row `ABOVE_CAP`, with the proof in 3 runs.
fn no_cap(runs: &[Seen], args: &[&str], linux: bool) -> Result<bool, String> {
    let first = &runs[0];
    let proof = first.out == NO_CAP_OUT && first.err.is_empty() && runs.iter().all(|r| r == first);
    let why = match (args == ABOVE_CAP, proof, linux) {
        (false, ..) => " from a row with no request above the cap",
        (true, false, _) => " with no harness proof of the probe",
        (true, true, true) => ": a probe above the address-space cap got memory",
        (true, true, false) => return Ok(false),
    };
    Err(format!("status {NO_CAP}{why}"))
}

/// A private copy of `runtime-support/*.c|h` with `edit` applied to `file`.
fn runtime_copy(dir: &Path, name: &str, file: &str, edit: &dyn Fn(&str) -> String) -> PathBuf {
    let rt = dir.join(name);
    std::fs::create_dir_all(&rt).expect("mkdir");
    for e in std::fs::read_dir(runtime_dir()).expect("read runtime-support") {
        let p = e.expect("entry").path();
        if matches!(p.extension().and_then(|x| x.to_str()), Some("c" | "h")) {
            std::fs::copy(&p, rt.join(p.file_name().unwrap())).expect("copy");
        }
    }
    let path = rt.join(file);
    let text = std::fs::read_to_string(&path).expect("read runtime file");
    std::fs::write(&path, edit(&text)).expect("write mutant");
    rt
}

fn build(dir: &Path, rt: &Path, name: &str) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, HARNESS_C).expect("write harness");
    let bin = dir.join(name);
    let mut cmd = Command::new(which::which("clang").expect("clang required on unix"));
    cmd.args(["-O2", "-fno-builtin", "-I", rt.to_str().unwrap()]);
    cmd.arg(format!(
        "-DMIND_RT_C=\"{}\"",
        rt.join("mind_intrinsics.c").display()
    ));
    if cfg!(target_os = "linux") {
        cmd.args([
            "-DNULLINJ",
            "-Wl,--wrap=malloc",
            "-Wl,--wrap=realloc",
            "-Wl,--wrap=calloc",
        ]);
    }
    let out = cmd.arg(&src).arg("-o").arg(&bin).output().expect("clang");
    assert!(
        out.status.success(),
        "clang failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin
}

/// Every broken case of the sweep as `cause: why`, and the count of cases this host cannot run.
fn sweep(bin: &Path, linux: bool) -> (Vec<String>, usize) {
    let (mut red, mut lost) = (Vec::new(), 0);
    for &(cause, args) in PORTABLE.iter().chain(NULL_CASES) {
        match verdict(bin, args, linux) {
            Ok(true) => {}
            Ok(false) => lost += 1,
            Err(why) => red.push(format!("{cause}: {why}")),
        }
    }
    (red, lost)
}

fn case_count() -> usize {
    PORTABLE.len() + NULL_CASES.len()
}

#[test]
fn the_trap_prints_one_fixed_line_and_exits_70_on_every_cause() {
    assert_eq!(LINE.len(), 31, "the fixed line is 31 bytes");
    let tmp = tempfile::tempdir().expect("tempdir");
    let rt = runtime_copy(tmp.path(), "rt", "mind_intrinsics.c", &|s| s.to_string());
    let bin = build(tmp.path(), &rt, "good");
    assert!(
        case_count() >= 10,
        "ran={}: the sweep is too small",
        case_count()
    );
    let (red, lost) = sweep(&bin, cfg!(target_os = "linux"));
    assert_eq!(red, Vec::<String>::new(), "ran={}", case_count() - lost);
    assert!(lost <= 1, "only the case above the cap can be lost: {lost}");
    // The bounds trap: status 77, only the marker on stdout; an index has its line
    // on stderr, a record that cannot be real has none.
    for case in BOUNDS {
        let bounds = Seen {
            code: Some(77),
            out: MARKER.to_vec(),
            err: match *case {
                "vg_end" => b"error[E6001]: index out of bounds\n".to_vec(),
                _ => vec![],
            },
        };
        assert_eq!(once(&bin, &[case]), bounds, "{case}");
    }
}

#[test]
fn the_direct_contract_of_alloc_stays_silent() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let rt = runtime_copy(tmp.path(), "rt", "mind_intrinsics.c", &|s| s.to_string());
    let bin = build(tmp.path(), &rt, "good");
    let quiet = Seen {
        code: Some(0),
        out: vec![],
        err: vec![],
    };
    assert_eq!(once(&bin, &["quiet"]), quiet, "no trap, no byte");
    // 0 from the allocator at the direct call: no trap line, status 0.
    assert_eq!(
        once(&bin, &["direct"]),
        quiet,
        "direct __mind_alloc contract"
    );
}

#[test]
fn each_mutant_of_the_trap_turns_every_case_red() {
    const WRITE: &str = "MIND_WRITE(2, mind_alloc_trap_line, sizeof mind_alloc_trap_line - 1)";
    let mutants: [(&str, &str, &str); 4] = [
        ("drop the write", WRITE, "0"),
        (
            "one byte of the line",
            r#"allocation trap\n""#,
            r#"allocation trop\n""#,
        ),
        ("line to stdout", "MIND_WRITE(2,", "MIND_WRITE(1,"),
        ("exit code", "_Exit(MIND_ALLOC_EXIT_CODE)", "_Exit(71)"),
    ];
    let tmp = tempfile::tempdir().expect("tempdir");
    std::thread::scope(|s| {
        let handles: Vec<_> = mutants
            .iter()
            .enumerate()
            .map(|(i, &(what, from, to))| {
                let dir = tmp.path();
                s.spawn(move || {
                    let edit = |src: &str| {
                        // the first hit must be code, not the header comment
                        first_hit_is_code(src, from).unwrap_or_else(|e| panic!("`{what}`: {e}"));
                        let edited = src.replacen(from, to, 1);
                        assert_ne!(edited, src, "mutant `{what}` changed nothing");
                        edited
                    };
                    let rt = runtime_copy(dir, &format!("m{i}"), "mind_alloc_guard.h", &edit);
                    let bin = build(dir, &rt, &format!("m{i}b"));
                    let (red, lost) = sweep(&bin, cfg!(target_os = "linux"));
                    (what, red.len(), lost)
                })
            })
            .collect();
        for h in handles {
            let (what, red, lost) = h.join().expect("mutant thread");
            assert!(
                lost <= 1,
                "mutant `{what}`: only the case above the cap can be lost"
            );
            assert_eq!(
                red + lost,
                case_count(),
                "mutant `{what}`: every case must go red"
            );
        }
    });
}

#[test]
fn status_no_cap_counts_only_from_the_row_above_the_cap_with_its_proof() {
    let run = |out: &[u8], err: &[u8]| Seen {
        code: Some(NO_CAP),
        out: out.to_vec(),
        err: err.to_vec(),
    };
    let three = |out: &[u8], err: &[u8]| [run(out, err), run(out, err), run(out, err)];
    let proof = three(NO_CAP_OUT, b"");
    // One point off each: no proof (a runtime `_Exit(5)`), a stderr line, a run that differs.
    let differs = [run(NO_CAP_OUT, b""), run(NO_CAP_OUT, b""), run(MARKER, b"")];
    let off = [three(MARKER, b""), three(NO_CAP_OUT, LINE), differs];
    let rows: [&[&str]; 2] = [&["ps_grow_top"], &["vec_zeroed", "0x1000000000000001"]];
    let cases = rows.map(|a| (&proof, a)).into_iter();
    let cases = cases.chain(off.iter().map(|r| (r, ABOVE_CAP)));
    for linux in [false, true] {
        // Control: the row above the cap with the proof is lost off Linux, red on Linux.
        let lost = no_cap(&proof, ABOVE_CAP, linux).is_ok();
        assert_eq!(lost, !linux, "control, linux={linux}");
        for (runs, args) in cases.clone() {
            let red = no_cap(runs, args, linux).is_err();
            assert!(red, "linux={linux} {args:?}: status {NO_CAP} accepted");
        }
    }
}

#[test]
fn the_mutant_helper_refuses_a_first_hit_in_a_comment() {
    // Control: at the round-1 commit this pattern hit the header comment first
    // and its mutant changed no code (0 of 15 cases red).
    let header = read_runtime("mind_alloc_guard.h");
    let err = first_hit_is_code(&header, "error: runtime allocation trap").unwrap_err();
    assert!(err.contains("is a comment"), "{err}");
    for bad in [
        "// x\nx",
        "  /* x */",
        "/* a\n * x\n */",
        "y = 1; // x",
        "code\n  * x",
    ] {
        assert!(
            first_hit_is_code(bad, "x").is_err(),
            "accepted a comment: {bad:?}"
        );
    }
    assert_eq!(first_hit_is_code("// y\n  x = 1;", "x"), Ok(2));
    assert!(
        first_hit_is_code("// y", "x").is_err(),
        "an absent pattern is an error"
    );
}
