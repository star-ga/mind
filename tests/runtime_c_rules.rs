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
//!   slot with no generation left is not used again;
//! - the kernel path, the byte count of a Windows call and the names that the
//!   runtime calls stay right for each caller;
//! - a matrix kernel with no memory for its scratch stops with status 70, also
//!   in an object that is linked with the C library alone.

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
#ifdef NO_AVX2_CPU
#define __builtin_cpu_supports(x) 0
#endif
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
static pthread_barrier_t gate;
static void *stop(void *p) { pthread_barrier_wait(&gate); __mind_alloc_trap(); return p; }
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
    if (IS("stop")) {
        pthread_t t[8];
        pthread_barrier_init(&gate, 0, 8);
        for (int i = 0; i < 8; i++) pthread_create(&t[i], 0, stop, 0);
        for (int i = 0; i < 8; i++) pthread_join(t[i], 0);
        return 8;
    }
    if (IS("scalar")) {
        __mind_blas_set_use_avx2(1);
        return __mind_blas_get_use_avx2() ? 8 : 7;
    }
#ifdef IO_COUNT
    if (IS("count"))
        return mind_io_count((size_t)1 << 32) == 0x7fffffffu && mind_io_count(10) == 10 && mind_io_count(0) == 0 ? 7 : 8;
#endif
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

/// A program whose own `vec_push` keeps nothing, linked with the runtime.
const OWN_NAME: &str = r#"
#include <stdint.h>
int64_t vec_push(int64_t v, int64_t x) { (void)x; return v; }
int64_t vec_len(int64_t v), string_new(void), string_push_byte(int64_t s, int64_t b);
int64_t string_split(int64_t s, int64_t sep), string_to_utf8_bytes(int64_t s);
static int64_t str(const char *c) { int64_t s = string_new(); while (*c) s = string_push_byte(s, *c++); return s; }
int main(void) {
    if (vec_len(string_split(str("1,2,3"), str(","))) != 3) return 1;
    return vec_len(string_to_utf8_bytes(str("abcde"))) == 5 ? 7 : 2;
}
"#;

/// Two matrix products by the kernels of a library; `malloc` of this program
/// gives no block of 64 KiB or more while `argv[2]` is 1.
const SCRATCH_HOST: &str = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
extern void *__libc_malloc(size_t);
static volatile int none = 0;
void *malloc(size_t n) { return none && n >= 65536 ? 0 : __libc_malloc(n); }
typedef int64_t (*mm)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
int main(int argc, char **argv) {
    void *lib = dlopen(argv[1], RTLD_NOW);
    mm f = lib ? (mm)dlsym(lib, argv[3]) : 0;
    if (!f) return 2;
    int64_t a = (int64_t)calloc(65536, 4), b = (int64_t)calloc(65536, 4), c = (int64_t)calloc(65536, 4);
    none = argv[2][0] == '1';
    int64_t rc = f(a, b, c, 256, 256, 256);
    none = 0;
    return rc == 0 ? 7 : 8;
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

/// The bands of a kernel can all find no memory at the same moment.
#[test]
fn threads_that_stop_together_write_one_line() {
    let bin = compile("stop", HARNESS, &[]);
    for turn in 0..200 {
        let out = run(&bin, &["stop"]);
        assert_eq!(out.status.code(), Some(70), "{turn}: {out:?}");
        let line = String::from_utf8_lossy(&out.stderr);
        assert_eq!(line, "error: runtime allocation trap\n", "turn {turn}");
    }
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

#[test]
fn the_vector_path_needs_the_cpu_feature() {
    let bin = compile("path", HARNESS, &["-DNO_AVX2_CPU"]);
    all_end_with_7(&bin, &[&["scalar"]]);
}

#[test]
fn the_byte_count_of_a_windows_call_does_not_wrap() {
    let bin = compile("count", HARNESS, &["-DIO_COUNT"]);
    all_end_with_7(&bin, &[&["count"]]);
    let text = std::fs::read_to_string(runtime_dir().join("mind_intrinsics.c")).unwrap();
    let uses = text
        .lines()
        .filter(|l| l.contains("mind_io_count(") && !l.starts_with("//"));
    assert_eq!(uses.count(), 5, "one rule, four calls");
}

#[test]
fn a_function_of_the_program_changes_no_function_of_the_runtime() {
    let runtime = runtime_dir().join("mind_intrinsics.c");
    let bin = compile("own_name", OWN_NAME, &[runtime.to_str().unwrap()]);
    all_end_with_7(&bin, &[&[]]);
    // The map is MIND: it calls no function of a list, so a program changes none of its results.
    for part in ["mind_map", "mind_map_text", "mind_map_table"] {
        let text = std::fs::read_to_string(runtime_dir().join(format!("{part}.mind"))).unwrap();
        assert!(!text.contains("vec_push("), "{part} calls vec_push");
    }
}

#[test]
fn a_matrix_kernel_with_no_scratch_memory_stops_with_70() {
    let dir = common::scratch_dir("runtime_c_rules");
    let (src, lib) = (dir.join("mm.mind"), dir.join("mm.so"));
    let kernel = |name: &str, call: &str| {
        format!(
            "pub fn {name}(a: i64, b: i64, c: i64, m: i64, k: i64, n: i64) -> i64 {{ \
             {call}(a, b, c, m, k, n) }}\n"
        )
    };
    let text = kernel("q16", "__mind_blas_matmul_mm_q16_v")
        + &kernel("int8", "__mind_blas_matmul_mm_i8_v")
        + &kernel("q16_mt", "__mind_blas_matmul_mm_q16_mt_v")
        + &kernel("int8_mt", "__mind_blas_matmul_mm_i8_mt_v");
    std::fs::write(&src, text).unwrap();
    let built = Command::new(common::require_mindc())
        .arg(&src)
        .arg("--emit-shared")
        .arg(&lib)
        .output()
        .expect("run mindc");
    assert!(built.status.success(), "{built:?}");
    let host = compile("scratch_host", SCRATCH_HOST, &["-rdynamic"]);
    let lib = lib.to_str().unwrap();
    // The threaded Q16.16 kernel takes no scratch panel.
    for (name, code, line) in [
        ("q16", 70, "error: runtime allocation trap\n"),
        ("int8", 70, "error: runtime allocation trap\n"),
        ("int8_mt", 70, "error: runtime allocation trap\n"),
        ("q16_mt", 7, ""),
    ] {
        let right = run(&host, &[lib, "0", name]);
        assert_eq!(right.status.code(), Some(7), "{name}: {right:?}");
        let none = run(&host, &[lib, "1", name]);
        assert_eq!(none.status.code(), Some(code), "{name}: {none:?}");
        assert_eq!(none.stderr, line.as_bytes(), "{name}");
    }
}

/// `-z defs` refuses a name that neither the object nor the C library has.
#[test]
fn a_kernel_object_needs_the_c_library_alone() {
    let dir = common::scratch_dir("runtime_c_rules");
    let (src, obj, lib) = (dir.join("ob.mind"), dir.join("ob.o"), dir.join("ob.so"));
    let kernel = |name: &str, of: &str| {
        format!(
            "pub fn {name}(a: i64, b: i64, c: i64, m: i64, k: i64, n: i64) -> i64 {{ \
             __mind_blas_matmul_mm_{of}_v(a, b, c, m, k, n) }}\n"
        )
    };
    std::fs::write(&src, kernel("q16", "q16") + &kernel("int8", "i8")).unwrap();
    let built = Command::new(common::require_mindc())
        .arg(&src)
        .arg("--emit-obj")
        .arg(&obj)
        .output()
        .expect("run mindc");
    assert!(built.status.success(), "{built:?}");
    let linked = Command::new(which::which("clang").expect("clang is required"))
        .args(["-shared", "-Wl,-z,defs"])
        .arg(&obj)
        .arg("-o")
        .arg(&lib)
        .output()
        .expect("run clang");
    assert!(linked.status.success(), "{linked:?}");
    let host = compile("object_host", SCRATCH_HOST, &["-rdynamic"]);
    for name in ["q16", "int8"] {
        for (none, code) in [("0", 7), ("1", 70)] {
            let out = run(&host, &[lib.to_str().unwrap(), none, name]);
            assert_eq!(out.status.code(), Some(code), "{name} {none}: {out:?}");
        }
    }
}
