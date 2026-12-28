// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The end of the worker pool, as a host library sees it. A C harness includes
//! the runtime source, runs one case and gives its status:
//!
//! - an end that comes while a round runs loses no band of it, also when a
//!   worker gets the lock late;
//! - an end between two rounds joins the threads, and a later round is whole;
//! - a band that ends the process does not wait for its own round.

#![cfg(all(
    target_os = "linux",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::Path;
use std::process::Command;

const HARNESS: &str = r#"
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static int plant_wait(pthread_cond_t *c, pthread_mutex_t *m);
static int plant_wake(pthread_cond_t *c);
#define pthread_cond_wait plant_wait
#define pthread_cond_broadcast plant_wake
#include "mind_intrinsics.c"
#undef pthread_cond_wait
#undef pthread_cond_broadcast
#define SET(x) __atomic_store_n(&x, 1, __ATOMIC_SEQ_CST)
#define GET(x) __atomic_load_n(&x, __ATOMIC_SEQ_CST)
static int parked, armed, published, ended;
/* While armed, a worker that was told of a round gets the lock only after the end came. */
static int plant_wait(pthread_cond_t *c, pthread_mutex_t *m) {
    if (c != &mind_mt.wake) return pthread_cond_wait(c, m);
    __atomic_add_fetch(&parked, 1, __ATOMIC_SEQ_CST);
    int rc = pthread_cond_wait(c, m);
    __atomic_sub_fetch(&parked, 1, __ATOMIC_SEQ_CST);
    if (GET(armed)) {
        pthread_mutex_unlock(m);
        while (!GET(ended) && !GET(mind_mt.stop)) usleep(1000);
        pthread_mutex_lock(m);
    }
    return rc;
}
static int plant_wake(pthread_cond_t *c) {
    int rc = pthread_cond_broadcast(c);
    if (GET(armed)) SET(published);
    return rc;
}
static void *end(void *arg) {
    while (!GET(published)) sched_yield();
    mind_mt_pool_shutdown();
    SET(ended);
    return arg;
}
static void *band(void *p) { *(long *)p += 1; return 0; }
static void *leaves(void *p) { if (*(long *)p == 1) exit(7); return 0; }
static int whole(void) {
    long a[4] = {0, 0, 0, 0};
    __mind_blas_mt_dispatch(band, (char *)a, sizeof(long), 4);
    return a[0] == 1 && a[1] == 1 && a[2] == 1 && a[3] == 1;
}
int main(int argc, char **argv) {
    const char *m = argc > 1 ? argv[1] : "";
    alarm(20);
    if (!strcmp(m, "leaves")) {
        static long a[300];
        a[atoi(argv[2])] = 1;
        __mind_blas_mt_dispatch(leaves, (char *)a, sizeof(long), 300);
        return 8;
    }
    if (!whole()) return 9;
    while (GET(parked) != 4) sched_yield();
    if (!strcmp(m, "running")) {
        pthread_t t;
        SET(armed);
        if (pthread_create(&t, 0, end, 0) != 0) return 4;
        int right = whole();
        pthread_join(t, 0);
        __atomic_store_n(&armed, 0, __ATOMIC_SEQ_CST);
        return right && whole() ? 7 : 10;
    }
    mind_mt_pool_shutdown();
    if (mind_mt.pool_n != 0 || !mind_mt.stop) return 11;
    if (!whole() || mind_mt.pool_n != 0) return 12;
    mind_mt_pool_shutdown();
    return whole() ? 7 : 13;
}
"#;

fn end_with_7(cases: &[&[&str]]) {
    let dir = common::scratch_dir("runtime_pool_end");
    let name = cases[0][0];
    let (src, bin) = (dir.join(format!("{name}.c")), dir.join(name));
    std::fs::write(&src, HARNESS).expect("write the C source");
    let built = Command::new(which::which("clang").expect("clang is required"))
        .args(["-O1", "-w", "-DMIND_RAW_SYSCALLS=1", "-I"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime-support"))
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .arg("-lpthread")
        .output()
        .expect("run clang");
    assert!(built.status.success(), "{built:?}");
    for case in cases {
        let out = Command::new(&bin).args(*case).output().expect("run");
        assert_eq!(out.status.code(), Some(7), "{case:?}: {out:?}");
    }
}

/// The end stands between the word to the workers and their first look at it.
#[test]
fn an_end_beside_a_running_round_loses_no_band() {
    end_with_7(&[&["running"]]);
}

#[test]
fn an_end_between_two_rounds_joins_the_threads() {
    end_with_7(&[&["between"]]);
}

/// Band 0 runs on a thread of the pool, and band 299 on the thread of the caller or the pool.
#[test]
fn a_band_that_ends_the_process_does_not_wait_for_its_round() {
    end_with_7(&[&["leaves", "0"], &["leaves", "256"], &["leaves", "299"]]);
}
