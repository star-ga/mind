// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The key exchange of `std.https`: X25519MLKEM768, X25519 and secp256r1
//! against `openssl s_server` on 127.0.0.1 and the refusals by name; the
//! ServerHello messages that no correct server sends are cases of
//! tests/https_kex, a program in MIND.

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

#[path = "support/https_old_relay.rs"]
mod relay;

#[path = "support/mind_program.rs"]
mod program;

use harness::env;
use relay::{against, old_hello_relay};
use s_server::{Get, SERVER_EXT, has_group, pki};

const GROUPS: [&str; 3] = ["X25519MLKEM768", "X25519", "P-256"];
const E_TLS: i64 = -5;
const E_HOSTNAME: i64 = -6;
const E_UNKNOWN_ANCHOR: i64 = -8;
const E_NO_TLS13: i64 = -20;

#[test]
fn the_key_exchange_rules_hold() {
    let source = concat!(
        include_str!("https_kex/tls_peer.mind"),
        include_str!("https_kex/tls_cases.mind"),
        include_str!("https_kex/tls_signs.mind")
    );
    program::rules("tls_rules", source, 127);
}

/// A server that takes one group only: the answer comes over that group, and
/// another root and another host name are refused over it too. A server with
/// secp256r1 only answers the first hello with a HelloRetryRequest.
#[test]
fn each_group_works_and_keeps_the_certificate_checks() {
    let Some(env) = env() else { return };
    let good = pki(env, "kex_good", SERVER_EXT);
    let other = pki(env, "kex_other_root", SERVER_EXT);
    let wrong = pki(
        env,
        "kex_wrong_host",
        "subjectAltName=DNS:other.example\nextendedKeyUsage=serverAuth\nbasicConstraints=CA:FALSE\n",
    );
    for group in GROUPS {
        if !has_group(env, &good, group) {
            continue;
        }
        let extra = ["-tls1_3", "-groups", group];
        let reply = Get::new(&good, &extra).run(env);
        assert_eq!((reply.error, reply.status), (0, 200), "{group}");
        assert_eq!(reply.body, b"ok", "{group}");
        let mut get = Get::new(&good, &extra);
        get.ca = other.join("ca.pem");
        let reply = get.run(env);
        assert_eq!((reply.error, reply.class), (E_UNKNOWN_ANCHOR, 1), "{group}");
        let reply = Get::new(&wrong, &extra).run(env);
        assert_eq!((reply.error, reply.class), (E_HOSTNAME, 1), "{group}");
    }
    // A group the client does not have: the server ends the handshake.
    let reply = Get::new(&good, &["-tls1_3", "-groups", "P-384"]).run(env);
    assert_eq!((reply.error, reply.class), (E_TLS, 1), "P-384 only");
}

/// TLS 1.2 is refused by name, from the alert that openssl sends and from the
/// TLS 1.2 ServerHello that an older server sends.
#[test]
fn a_tls_1_2_server_is_refused_by_name() {
    let Some(env) = env() else { return };
    let dir = pki(env, "kex_tls12", SERVER_EXT);
    let reply = Get::new(&dir, &["-tls1_2"]).run(env);
    assert_eq!(
        (reply.error, reply.class, reply.status),
        (E_NO_TLS13, 1, 0),
        "protocol_version alert"
    );
    // The same openssl server, behind a relay that shows it a hello of before
    // TLS 1.3: its own TLS 1.2 ServerHello reaches the client. A server that
    // also has TLS 1.3 writes the downgrade mark and is not called older.
    for (versions, code) in [(&["-tls1_2"][..], E_NO_TLS13), (&[][..], E_TLS)] {
        let (port, relay) = old_hello_relay(env, &dir, versions);
        let reply = against(env, port, &dir);
        assert_eq!(relay.join().expect("relay"), 2, "a ServerHello came back");
        assert_eq!(
            (reply.error, reply.class, reply.status),
            (code, 1, 0),
            "ServerHello of a server with {versions:?}"
        );
    }
}

/// The server's first messages in records of 512 bytes: a ServerHello with
/// the hybrid share and a retry are put together again.
#[test]
fn a_server_hello_in_several_records_is_read() {
    let Some(env) = env() else { return };
    let dir = pki(env, "kex_split", SERVER_EXT);
    for group in GROUPS {
        if !has_group(env, &dir, group) {
            continue;
        }
        let extra = ["-tls1_3", "-groups", group, "-max_send_frag", "512"];
        let reply = Get::new(&dir, &extra).run(env);
        assert_eq!((reply.error, reply.status), (0, 200), "{group}");
    }
}
