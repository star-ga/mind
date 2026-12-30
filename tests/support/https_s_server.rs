// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `openssl s_server -HTTP` on 127.0.0.1 with certificates made for the run, and
//! one request of `tests/https_loopback/request.mind` against it.

use crate::harness::{Env, Reply, parse_reply, put_field, server_port};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// The server, killed when dropped.
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// `openssl s_server -HTTP` for one connection on 127.0.0.1:`port` with the
/// leaf of `dir`, or `None` when it ends before it listens.
fn listen(env: &Env, dir: &Path, port: u16, extra: &[&str]) -> Option<Server> {
    let mut server = Server(
        Command::new(&env.openssl)
            .current_dir(dir)
            .arg("s_server")
            .args(["-accept", &format!("127.0.0.1:{port}")])
            .args([
                "-cert", "leaf.pem", "-key", "leaf.key", "-HTTP", "-naccept", "1",
            ])
            .args(extra)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn openssl s_server"),
    );
    let mut out = BufReader::new(server.0.stdout.take().expect("s_server stdout"));
    let mut line = String::new();
    while !line.starts_with("ACCEPT") {
        line.clear();
        if out.read_line(&mut line).expect("read s_server") == 0 {
            return None;
        }
    }
    std::thread::spawn(move || std::io::copy(&mut out, &mut std::io::sink()));
    Some(server)
}

/// Whether this openssl has the TLS group. When it has not, the case is NOT
/// RUN under its name: the marker of tests/common/gate.rs, never a pass.
// Several test programs share this file, and not each one calls it.
#[allow(dead_code)]
pub fn has_group(env: &Env, dir: &Path, group: &str) -> bool {
    if listen(env, dir, server_port(), &["-groups", group]).is_some() {
        return true;
    }
    assert!(
        listen(env, dir, server_port(), &[]).is_some(),
        "control: s_server does not listen without -groups either"
    );
    let gate = crate::common::gate::enforce_real_backend();
    crate::common::gate::skipped_because(
        &format!("std_https_kex group {group}"),
        "this openssl does not have the group",
        crate::common::gate::Absent::OptionalInput,
        gate,
    );
    false
}

/// Run `openssl` in `dir`; the test fails with its stderr.
pub fn openssl(env: &Env, dir: &Path, args: &[&str]) -> Vec<u8> {
    let out = Command::new(&env.openssl)
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .output()
        .expect("spawn openssl");
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "openssl {args:?}: {text}");
    out.stdout
}

/// A test CA and one leaf for `localhost` with the extensions of `ext`, made in
/// a new directory. The keys exist for the run only.
pub fn pki(env: &Env, tag: &str, ext: &str) -> PathBuf {
    let dir = env.dir.join(tag);
    std::fs::create_dir_all(&dir).expect("create the PKI directory");
    // Each CA has its own name: another run's anchor is an unknown issuer, not
    // the same issuer with another key.
    let subject = format!("/CN=test ca {tag}");
    openssl(
        env,
        &dir,
        &[
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            "ca.key",
            "-out",
            "ca.pem",
            "-days",
            "2",
            "-subj",
            &subject,
            "-addext",
            "basicConstraints=critical,CA:TRUE",
            "-addext",
            "keyUsage=critical,keyCertSign",
        ],
    );
    openssl(
        env,
        &dir,
        &[
            "req",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            "leaf.key",
            "-out",
            "leaf.csr",
            "-subj",
            "/CN=localhost",
        ],
    );
    std::fs::write(dir.join("ext.cnf"), ext).expect("write the extensions");
    openssl(
        env,
        &dir,
        &[
            "x509",
            "-req",
            "-in",
            "leaf.csr",
            "-CA",
            "ca.pem",
            "-CAkey",
            "ca.key",
            "-days",
            "2",
            "-sha256",
            "-set_serial",
            "7",
            "-extfile",
            "ext.cnf",
            "-out",
            "leaf.pem",
        ],
    );
    dir
}

/// The extensions of a good server leaf for `localhost`.
pub const SERVER_EXT: &str =
    "subjectAltName=DNS:localhost\nextendedKeyUsage=serverAuth\nbasicConstraints=CA:FALSE\n";

/// One `GET https://<host>:<port>/<file>` with the anchors `ca` against an
/// s_server that runs in `dir` (its leaf.pem and leaf.key) with `extra`
/// arguments and serves `response` as the file. `preload` is a shared object
/// for the client.
pub struct Get<'a> {
    pub dir: &'a Path,
    pub ca: PathBuf,
    pub host: &'a str,
    pub extra: &'a [&'a str],
    pub response: &'a [u8],
    pub preload: Option<&'a Path>,
}

impl<'a> Get<'a> {
    pub fn new(dir: &'a Path, extra: &'a [&'a str]) -> Self {
        Get {
            dir,
            ca: dir.join("ca.pem"),
            host: "localhost",
            extra,
            response: b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok",
            preload: None,
        }
    }

    pub fn run(&self, env: &Env) -> Reply {
        std::fs::write(self.dir.join("file"), self.response).expect("write the response");
        let port = server_port();
        let _server = listen(env, self.dir, port, self.extra)
            .unwrap_or_else(|| panic!("s_server ended before it listened: {:?}", self.extra));
        let mut ca = self.ca.clone().into_os_string().into_encoded_bytes();
        ca.push(0);
        let url = format!("https://{}:{port}/file", self.host);
        let mut spec = Vec::new();
        for field in [&b"G"[..], url.as_bytes(), b"", b"", b"", &ca] {
            put_field(&mut spec, field);
        }
        let mut cmd = Command::new(&env.client);
        if let Some(so) = self.preload {
            cmd.env("LD_PRELOAD", so);
        }
        let mut client = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn the client");
        let mut stdin = client.stdin.take().expect("client stdin");
        stdin.write_all(&spec).expect("write the request");
        drop(stdin);
        let mut got = Vec::new();
        let mut stdout = client.stdout.take().expect("client stdout");
        stdout.read_to_end(&mut got).expect("read the result");
        let status = client.wait().expect("wait on the client");
        parse_reply(status.code().unwrap_or(-1), &got)
    }
}
