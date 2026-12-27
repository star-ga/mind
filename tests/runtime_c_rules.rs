// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Rules of the C runtime that a host program or a longer run can see. One C
//! harness includes the runtime source, runs one case and gives its status:
//!
//! - a region frame follows `__mind_free` and `__mind_realloc` of its blocks;
//! - each thread has its own regions, and all threads share one handle table,
//!   which is whole and free in a child process;
//! - the worker pool runs in the process that asks, also after a raw fork;
//! - a new handle takes a free slot without a walk over the live ones, and a
//!   slot with no generation left is not used again.

#![cfg(all(
    target_os = "linux",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const HARNESS: &str = r#"
#include "mind_intrinsics.c"
#include <signal.h>
#include <sys/wait.h>
#define IS(n) (!strcmp(m, n))
static void *churn(void *arg) {
    for (int it = 0; it < 20000; it++) {
        __mind_region_enter();
        for (int k = 0; k < 9; k++) __mind_region_track(__mind_alloc(16 + k));
        int64_t h = __mind_gen_alloc(24);
        if (__mind_gen_deref(h) == 0) _Exit(11);
        __mind_gen_free(h);
        if (__mind_gen_deref(h) != 0) _Exit(12);
        __mind_region_exit();
    }
    return arg;
}
static void *band(void *p) { *(long *)p += 1; return 0; }
static int four_bands(void) {
    long a[4] = {0, 0, 0, 0};
    __mind_blas_mt_dispatch(band, (char *)a, sizeof(long), 4);
    return a[0] == 1 && a[1] == 1 && a[2] == 1 && a[3] == 1;
}
static int ends(pid_t pid) {
    for (int i = 0; i < 100; i++) {
        int st = 0;
        if (waitpid(pid, &st, WNOHANG) == pid) return WIFEXITED(st) && WEXITSTATUS(st) == 0 ? 7 : 22;
        usleep(100000);
    }
    kill(pid, SIGKILL);
    waitpid(pid, 0, 0);
    return 23;
}
static int child_ends(int raw, int runs) {
    if (!four_bands()) return 21;
    pid_t pid = raw ? (pid_t)__mind_sys_fork() : fork();
    if (pid == 0) {
        if (runs && !(four_bands() && four_bands())) _exit(3);
        exit(0);
    }
    return ends(pid);
}
static int held;
static void *holder(void *arg) {
    MIND_GENREF_LOCK();
    __atomic_store_n(&held, 1, __ATOMIC_RELEASE);
    usleep(300000);
    MIND_GENREF_UNLOCK();
    return arg;
}
static int child_has_the_table(int raw) {
    pthread_t t;
    int64_t h = __mind_gen_alloc(8);
    if (pthread_create(&t, 0, holder, 0) != 0) return 4;
    while (!__atomic_load_n(&held, __ATOMIC_ACQUIRE)) { }
    pid_t pid = raw ? (pid_t)__mind_sys_fork() : fork();
    int right = __mind_gen_deref(h) != 0 && __mind_gen_deref(__mind_gen_alloc(8)) != 0;
    if (pid == 0) _exit(right ? 0 : 3);
    pthread_join(t, 0);
    return right ? ends(pid) : 24;
}
static double each(int n) {
    struct timespec s, e;
    int64_t *h = malloc(sizeof(int64_t) * (size_t)n);
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &s);
    for (int k = 0; k < n; k++) h[k] = __mind_gen_alloc(8);
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &e);
    for (int k = 0; k < n; k++) __mind_gen_free(h[k]);
    free(h);
    return ((double)(e.tv_sec - s.tv_sec) * 1e9 + (double)(e.tv_nsec - s.tv_nsec)) / n;
}
int main(int argc, char **argv) {
    const char *m = argc > 1 ? argv[1] : "";
    int n = argc > 2 ? atoi(argv[2]) : 0;
    if (IS("threads")) {
        pthread_t t[8];
        for (int k = 0; k < n; k++) if (pthread_create(&t[k], 0, churn, 0) != 0) return 4;
        for (int k = 0; k < n; k++) pthread_join(t[k], 0);
        return 7;
    }
    if (IS("depth")) {
        for (int k = 0; k < n; k++) __mind_region_enter();
        return 7;
    }
    if (IS("fork")) return child_ends(n & 1, n & 2);
    if (IS("table")) return child_has_the_table(n);
    if (IS("cost")) {
        double few = 1e18, many = 1e18;
        for (int r = 0; r < 3; r++) {
            double a = each(2000), b = each(64000);
            few = a < few ? a : few;
            many = b < many ? b : many;
        }
        return many < 8 * few ? 7 : 8;
    }
    if (IS("spent")) {
        int64_t seen[6];
        __mind_gen_free(__mind_gen_alloc(8));
        genref_table[0].generation = 0xFFFFFFFDu;
        for (int k = 0; k < 6; k++) {
            seen[k] = __mind_gen_alloc(8);
            if (__mind_gen_deref(seen[k]) == 0) return 10;
            for (int j = 0; j < k; j++) if (seen[j] == seen[k] || __mind_gen_deref(seen[j])) return 11;
            __mind_gen_free(seen[k]);
        }
        return 7;
    }
    __mind_region_enter();
    int64_t p = __mind_region_track(__mind_alloc(64));
    int64_t q = __mind_region_track(__mind_alloc(64));
    if (IS("free")) __mind_free(p);
    if (IS("drop")) __mind_realloc(p, 0);
    if (IS("move")) {
        p = __mind_realloc(p, 1 << 20);
        __mind_store_i64(p, 5);
    }
    char *live = malloc(64);
    memset(live, 90, 64);
    if (!IS("move")) __mind_region_track(__mind_alloc(64));
    __mind_store_i64(q, 5);
    __mind_region_exit();
    for (int k = 0; k < 64; k++) if (live[k] != 90) return 9;
    free(live);
    return 7;
}
"#;

fn runtime_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime-support")
}

fn compile(name: &str, text: &str, extra: &[&str]) -> PathBuf {
    let dir = common::scratch_dir("runtime_c_rules");
    let (src, bin) = (dir.join(format!("{name}.c")), dir.join(name));
    std::fs::write(&src, text).expect("write the C source");
    let out = Command::new(which::which("clang").expect("clang is required"))
        .args(["-O1", "-w", "-DMIND_RAW_SYSCALLS=1", "-I"])
        .arg(runtime_dir())
        .args(extra)
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .args(["-lpthread", "-ldl"])
        .output()
        .expect("run clang");
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "clang refused {name}:\n{text}");
    bin
}

fn run(bin: &Path, args: &[&str]) -> Output {
    Command::new(bin).args(args).output().expect("run")
}

/// Each case must end with status 7; all the others are named together.
fn all_end_with_7(bin: &Path, cases: &[&[&str]]) {
    let wrong: Vec<String> = cases
        .iter()
        .map(|args| (args, run(bin, args)))
        .filter(|(_, out)| out.status.code() != Some(7))
        .map(|(args, out)| format!("{args:?}: {out:?}"))
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_region_follows_the_free_and_the_move_of_its_blocks() {
    let bin = compile("region_blocks", HARNESS, &[]);
    all_end_with_7(&bin, &[&["keep"], &["free"], &["drop"], &["move"]]);
}

#[test]
fn threads_have_their_own_regions_and_one_handle_table() {
    let bin = compile("region_threads", HARNESS, &[]);
    all_end_with_7(
        &bin,
        &[&["threads", "1"], &["threads", "4"], &["threads", "8"]],
    );
}

#[test]
fn a_region_level_too_many_says_so_and_aborts() {
    let bin = compile("region_depth", HARNESS, &[]);
    all_end_with_7(&bin, &[&["depth", "64"]]);
    let out = run(&bin, &["depth", "65"]);
    assert_eq!(out.status.signal(), Some(6), "{out:?}");
    assert_eq!(out.stderr, b"error: region nesting trap\n");
}

/// Bit 0 selects the raw system call, bit 1 a child that runs kernels.
#[test]
fn a_forked_child_runs_its_bands_and_ends() {
    let bin = compile("pool_fork", HARNESS, &[]);
    all_end_with_7(
        &bin,
        &[
            &["fork", "0"],
            &["fork", "1"],
            &["fork", "2"],
            &["fork", "3"],
        ],
    );
}

/// One thread holds the lock of the table while another one makes the process.
#[test]
fn a_forked_child_reads_and_makes_handles() {
    let bin = compile("table_fork", HARNESS, &[]);
    all_end_with_7(&bin, &[&["table", "0"], &["table", "1"]]);
}

#[test]
fn a_new_handle_costs_the_same_beside_many_and_never_equals_an_old_one() {
    let bin = compile("handles", HARNESS, &["-O2"]);
    all_end_with_7(&bin, &[&["cost"], &["spent"]]);
}
