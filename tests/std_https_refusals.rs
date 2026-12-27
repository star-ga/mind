// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each refusal of `std.https` (std/https_url.mind) has a test. Here: the three
//! that no other harness reaches (entropy, chain, header block), each beside a
//! request that succeeds.
//!
//! | code | refusal | where it is tested |
//! |---|---|---|
//! | -1 url | std_https_openssl, std_https_loopback |
//! | -2 CA bundle | std_https_loopback (103, 104) |
//! | -3 connect | std_https_network_safe |
//! | -4 entropy | here |
//! | -5 tls | std_https_network_safe |
//! | -6 host name, -7 validity, -8 anchor | std_https_loopback, std_https_openssl |
//! | -9 chain | here |
//! | -10 CertificateVerify | std_https_loopback (80) |
//! | -11 leaf key, -12 truncated, -13 body | std_https_openssl, std_https_loopback |
//! | -14 response, -15 socket, -19 request headers | std_https_openssl |
//! | -16 deadline | std_https_deadline |
//! | -17 request | std_https_loopback (105) |
//! | -18 header block | here |

#![cfg(all(
    target_os = "linux",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

#[path = "support/https_openssl_harness.rs"]
#[allow(dead_code)]
mod harness;

#[path = "support/https_s_server.rs"]
mod s_server;

use harness::env;
use s_server::{Get, SERVER_EXT, pki};
use std::process::Command;

#[test]
fn a_leaf_that_is_not_for_servers_is_a_chain_refusal() {
    let Some(env) = env() else { return };
    let good = pki(env, "chain_good", SERVER_EXT);
    let reply = Get::new(&good, &[]).run(env);
    assert_eq!((reply.error, reply.status), (0, 200), "the good leaf");
    assert_eq!(reply.body, b"ok");
    let bad = pki(
        env,
        "chain_client_leaf",
        "subjectAltName=DNS:localhost\nextendedKeyUsage=clientAuth\nbasicConstraints=CA:FALSE\n",
    );
    let reply = Get::new(&bad, &[]).run(env);
    assert_eq!((reply.error, reply.class, reply.status), (-9, 1, 0));
}

#[test]
fn a_response_header_block_over_the_limit_is_refused() {
    let Some(env) = env() else { return };
    let dir = pki(env, "big_header", SERVER_EXT);
    let response = |n: usize| {
        format!(
            "HTTP/1.1 200 OK\r\nX-Big: {}\r\nContent-Length: 2\r\n\r\nok",
            "a".repeat(n)
        )
        .into_bytes()
    };
    let under = response(20000);
    let mut get = Get::new(&dir, &[]);
    get.response = &under;
    let reply = get.run(env);
    assert_eq!((reply.error, reply.status), (0, 200), "20000 header bytes");
    let over = response(40000);
    get.response = &over;
    let reply = get.run(env);
    assert_eq!((reply.error, reply.class, reply.status), (-18, 2, 0));
}

#[test]
fn a_failed_entropy_source_is_refused() {
    let Some(env) = env() else { return };
    let src = env.dir.join("no_entropy.mind");
    std::fs::write(
        &src,
        "pub fn getrandom(buf: i64, len: i64, flags: i64) -> i64 {\n    0 - 1\n}\n",
    )
    .expect("write the shim source");
    let so = env.dir.join("no_entropy.so");
    let out = Command::new(common::mindc_bin())
        .arg(&src)
        .arg("--emit-shared")
        .arg(&so)
        .output()
        .expect("spawn mindc --emit-shared");
    assert!(out.status.success(), "the entropy shim: {out:?}");
    let dir = pki(env, "no_entropy", SERVER_EXT);
    let mut get = Get::new(&dir, &[]);
    let reply = get.run(env);
    assert_eq!((reply.error, reply.status), (0, 200), "without the shim");
    get.preload = Some(&so);
    let reply = get.run(env);
    assert_eq!((reply.error, reply.class, reply.status), (-4, 1, 0));
}
