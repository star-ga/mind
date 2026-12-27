// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A relay in front of `openssl s_server` that makes the client's hello look
//! older than TLS 1.3, and the request that goes through it.

use crate::harness::{Env, Reply, put_field, run_client, server_port};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread::{self, JoinHandle};

/// One request of the client to `127.0.0.1:port`, anchors from `dir`.
pub fn against(env: &Env, port: u16, dir: &Path) -> Reply {
    let mut ca = dir.join("ca.pem").into_os_string().into_encoded_bytes();
    ca.push(0);
    let url = format!("https://localhost:{port}/file");
    let mut spec = Vec::new();
    for field in [&b"G"[..], url.as_bytes(), b"", b"", b"", &ca] {
        put_field(&mut spec, field);
    }
    run_client(&env.client, spec)
}

fn u16_at(b: &[u8], i: usize) -> usize {
    usize::from(b[i]) << 8 | usize::from(b[i + 1])
}

/// The next handshake record of the client; change_cipher_spec is skipped.
fn read_record(s: &mut TcpStream) -> Option<Vec<u8>> {
    loop {
        let mut head = [0u8; 5];
        s.read_exact(&mut head).ok()?;
        let mut body = vec![0u8; u16_at(&head, 3)];
        s.read_exact(&mut body).ok()?;
        if head[0] == 22 {
            return Some(body);
        }
    }
}

/// (type, body) of each extension, and the offset of the extension block.
fn extensions(msg: &[u8]) -> (usize, Vec<(usize, &[u8])>) {
    let sid = usize::from(msg[38]);
    let suites = u16_at(msg, 39 + sid);
    let compression = 41 + sid + suites;
    let mut at = compression + 1 + usize::from(msg[compression]);
    let block = at;
    let end = at + 2 + u16_at(msg, at);
    at += 2;
    let mut out = Vec::new();
    while at < end {
        let len = u16_at(msg, at + 2);
        out.push((u16_at(msg, at), &msg[at + 4..at + 4 + len]));
        at += 4 + len;
    }
    (block, out)
}

/// The first record of the client without supported_versions and with two
/// TLS 1.2 cipher suites.
fn old_hello(msg: &[u8]) -> Vec<u8> {
    let sid = usize::from(msg[38]);
    let suites = u16_at(msg, 39 + sid);
    let mut body = msg[4..39 + sid].to_vec();
    body.extend_from_slice(&((suites + 4) as u16).to_be_bytes());
    body.extend_from_slice(&msg[41 + sid..41 + sid + suites]);
    body.extend_from_slice(&[0xC0, 0x2F, 0xC0, 0x30]);
    let (block, list) = extensions(msg);
    body.extend_from_slice(&msg[41 + sid + suites..block]);
    let mut ext = Vec::new();
    for (kind, data) in list {
        if kind != 43 {
            ext.extend_from_slice(&(kind as u16).to_be_bytes());
            ext.extend_from_slice(&(data.len() as u16).to_be_bytes());
            ext.extend_from_slice(data);
        }
    }
    body.extend_from_slice(&(ext.len() as u16).to_be_bytes());
    body.extend_from_slice(&ext);
    let mut record = vec![22, 3, 1];
    record.extend_from_slice(&((body.len() + 4) as u16).to_be_bytes());
    record.extend_from_slice(&[1, 0]);
    record.extend_from_slice(&(body.len() as u16).to_be_bytes());
    record.extend_from_slice(&body);
    record
}

/// A relay in front of `openssl s_server` with the `version` arguments that rewrites the hello with
/// [`old_hello`]. Gives the type of the first handshake message of the server.
pub fn old_hello_relay(env: &Env, dir: &Path, version: &[&str]) -> (u16, JoinHandle<u8>) {
    let upstream = server_port();
    let mut server = Command::new(&env.openssl)
        .current_dir(dir)
        .arg("s_server")
        .args(["-accept", &format!("127.0.0.1:{upstream}")])
        .args(["-cert", "leaf.pem", "-key", "leaf.key", "-naccept", "1"])
        .args(version)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn openssl s_server");
    let mut out = BufReader::new(server.stdout.take().expect("s_server stdout"));
    let mut line = String::new();
    while !line.starts_with("ACCEPT") {
        line.clear();
        assert!(out.read_line(&mut line).expect("read s_server") > 0);
    }
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind the relay");
    let port = listener.local_addr().expect("address").port();
    let handle = thread::spawn(move || {
        let drain = thread::spawn(move || std::io::copy(&mut out, &mut std::io::sink()));
        let (mut client, _) = listener.accept().expect("accept");
        let msg = read_record(&mut client).expect("a ClientHello");
        let mut to = TcpStream::connect(("127.0.0.1", upstream)).expect("connect");
        to.write_all(&old_hello(&msg)).expect("send the old hello");
        let mut first = [0u8; 6];
        to.read_exact(&mut first).expect("an answer");
        client.write_all(&first).expect("relay the answer");
        let mut rest = vec![0u8; u16_at(&first, 3) - 1];
        to.read_exact(&mut rest).expect("the whole record");
        let _ = client.write_all(&rest);
        let _ = client.shutdown(std::net::Shutdown::Write);
        let _ = std::io::copy(&mut client, &mut std::io::sink());
        let _ = server.kill();
        let _ = server.wait();
        let _ = drain.join();
        assert_eq!(first[0], 22, "a handshake record");
        first[5]
    });
    (port, handle)
}
