// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std/http.mind` surface tests — HTTP/1.1 client over `std.net` + `std.string`.
//!
//! Section A (gate: `std-surface`):
//!   Verifies `std/http.mind` parses cleanly and lowers to IR with all
//!   required `pub fn`s present.
//!
//! Section B (gate: `std-surface cross-module-imports`):
//!   Verifies `std.http` auto-exports its public symbols and that a program
//!   with `std.http`, `std.json` and `std.net` resolves the symbols of each.
//!
//! Section C (gate: `mlir-build cross-module-imports`, unix only):
//!   Real functional round-trips compiled via `mindc --emit-shared` and
//!   exercised through Python ctypes. A tiny MIND-based test server (`std.net`
//!   `tcp_listen`/`tcp_accept`/`tcp_write`) hands back a canned HTTP/1.1
//!   response with a known JSON body; the new `std.http` client
//!   (`http_get`/`http_post`) fetches it and the parsed status code + body are
//!   asserted byte-for-byte against the canned response:
//!     1. http_get_round_trip   — GET returns status 200 + exact JSON body
//!     2. http_post_round_trip  — POST sends Content-Length + body, parses 201
//!
//! Run with:
//!   cargo test --features "std-surface mlir-build cross-module-imports" \
//!     --test std_surface_http

#![cfg(feature = "std-surface")]

mod common;
// mindc_bin is only used by Section C (the mlir-build round-trip); keep the
// import scoped to the same cfg so a std-surface-only build stays warning-clean.
#[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
use common::mindc_bin;

use libmind::eval::lower::lower_to_ir;
use libmind::ir::Instr;
use libmind::parser;

const HTTP_MIND_SRC: &str = include_str!("../std/http.mind");

/// The public functions of std.http.
const PUBLIC: &str = "http_get http_post http_status http_body_addr http_body_len http_header_get \
                      http_header_count http_header_name http_header_value";

// ─── Helpers ─────────────────────────────────────────────────────────────────

fn has_fn(ir: &libmind::ir::IRModule, name: &str) -> bool {
    ir.instrs
        .iter()
        .any(|i| matches!(i, Instr::FnDef { name: n, .. } if n == name))
}

// ─── Section A: parse + lower ─────────────────────────────────────────────────

#[test]
fn http_mind_parses_and_lowers() {
    let module = parser::parse(HTTP_MIND_SRC).expect("std/http.mind must parse");
    let ir = lower_to_ir(&module).expect("lowering");
    for want in PUBLIC.split_whitespace() {
        assert!(has_fn(&ir, want), "std/http.mind: missing FnDef `{want}`");
    }
}

// ─── Section B: cross-module exports ─────────────────────────────────────────

#[cfg(feature = "cross-module-imports")]
mod cross_module {
    use super::*;
    use libmind::project::module_table::{build_module_table, collect_module_exports};

    const JSON_MIND_SRC: &str = include_str!("../std/json.mind");
    const NET_MIND_SRC: &str = include_str!("../std/net.mind");
    const STRING_MIND_SRC: &str = include_str!("../std/string.mind");

    #[test]
    fn http_mind_auto_exports_public_symbols() {
        let module = parser::parse(HTTP_MIND_SRC).expect("std/http.mind must parse");
        let ex = collect_module_exports("std.http", &module);
        for want in PUBLIC.split_whitespace() {
            assert!(
                ex.exported.iter().any(|s| s == want),
                "std.http must auto-export `{want}`; got {:?}",
                ex.exported
            );
        }
    }

    #[test]
    fn program_using_std_http_and_std_json_resolves() {
        // http.mind wraps std.net + std.string; its response bodies are handed
        // straight to std.json's jv_parse. A downstream program therefore pulls
        // in all four — assert the cross-module table resolves the public
        // surface each `use` line depends on.
        let http = parser::parse(HTTP_MIND_SRC).expect("std/http.mind must parse");
        let json = parser::parse(JSON_MIND_SRC).expect("std/json.mind must parse");
        let net = parser::parse(NET_MIND_SRC).expect("std/net.mind must parse");
        let string = parser::parse(STRING_MIND_SRC).expect("std/string.mind must parse");

        let refs: Vec<(String, &libmind::ast::Module)> = vec![
            ("std.http".into(), &http),
            ("std.json".into(), &json),
            ("std.net".into(), &net),
            ("std.string".into(), &string),
        ];
        let table = build_module_table(&refs);

        assert!(
            table.resolves(&["std".into(), "http".into()], "http_get"),
            "table must expose std.http::http_get"
        );
        assert!(
            table.resolves(&["std".into(), "http".into()], "http_post"),
            "table must expose std.http::http_post"
        );
        assert!(
            table.resolves(&["std".into(), "http".into()], "http_status"),
            "table must expose std.http::http_status"
        );
        assert!(
            table.resolves(&["std".into(), "json".into()], "jv_parse"),
            "table must expose std.json::jv_parse (http bodies feed jv_parse)"
        );
        assert!(
            table.resolves(&["std".into(), "net".into()], "tcp_connect"),
            "table must expose std.net::tcp_connect (http wraps it)"
        );
    }
}

// ─── Section C: MLIR functional round-trip (unix only) ───────────────────────

#[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
mod mlir_functional {
    use super::mindc_bin;
    use std::path::PathBuf;
    use std::process::Command;

    fn out_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("std_surface_http")
    }

    /// Compile source text to a shared library at `<tag>.so`.
    /// Returns `None` (soft-skip) if mindc is not available.
    fn compile_to_so(src: &str, tag: &str) -> Option<PathBuf> {
        let mindc = mindc_bin();
        if !mindc.exists() {
            crate::common::gate::skipped(
                "std_surface_http",
                &format!("{tag}: mindc not found at {mindc:?}; skipping"),
            );
            return None;
        }
        let dir = out_dir();
        std::fs::create_dir_all(&dir).expect("create output dir");
        let src_path = dir.join(format!("{tag}.mind"));
        let so_path = dir.join(format!("{tag}.so"));
        std::fs::write(&src_path, src).expect("write .mind source");
        // The HTTP surface calls `getsockname()`, which the determinism check
        // rejects by default; the artifact is attested `nondeterministic`.
        let status = Command::new(&mindc)
            .args([
                src_path.to_str().unwrap(),
                "--allow-nondeterministic",
                "--emit-shared",
                so_path.to_str().unwrap(),
            ])
            .status()
            .expect("spawn mindc");
        assert!(
            status.success(),
            "{tag}: mindc --emit-shared failed; check build output"
        );
        Some(so_path)
    }

    /// Run a Python ctypes script; returns stdout trimmed.
    fn py(script: &str) -> String {
        let out = Command::new("python3")
            .args(["-c", script])
            .output()
            .expect("python3 not found on PATH");
        assert!(
            out.status.success(),
            "python3 script failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    /// Compile the `std.net` server-primitive library and the `std.http`
    /// client library. Returns `None` if mindc is unavailable (soft-skip).
    fn compile_pair(tag: &str) -> Option<(String, String)> {
        let net_src = concat!(include_str!("../std/net.mind"), "\n");
        let http_src = concat!(include_str!("../std/http.mind"), "\n");
        let net_so = compile_to_so(net_src, &format!("{tag}_net"))?;
        let http_so = compile_to_so(http_src, &format!("{tag}_http"))?;
        Some((
            net_so.to_string_lossy().into_owned(),
            http_so.to_string_lossy().into_owned(),
        ))
    }

    /// Load both libraries. net.so gives the server its tcp_* calls; it is loaded RTLD_GLOBAL so
    /// that the tcp_* references of http.so resolve to it.
    const SERVER: &str = r#"
import ctypes, threading
from ctypes import c_int64, addressof, c_uint8
net  = ctypes.CDLL(NET_SO,  mode=ctypes.RTLD_GLOBAL)
http = ctypes.CDLL(HTTP_SO, mode=ctypes.RTLD_GLOBAL)
for lib, name, answer, count in [(net, "tcp_listen", c_int64, 2), (net, "tcp_listen_port", c_int64, 1),
        (net, "tcp_accept", c_int64, 1), (net, "tcp_read", c_int64, 3), (net, "tcp_write", c_int64, 3),
        (net, "tcp_close", None, 1), (net, "tcp_listener_close", None, 1), (http, "http_get", c_int64, 7),
        (http, "http_post", c_int64, 11), (http, "http_status", c_int64, 1), (http, "http_body_addr", c_int64, 1),
        (http, "http_body_len", c_int64, 1)]:
    fn = getattr(lib, name); fn.restype = answer; fn.argtypes = [c_int64] * count
host = b"127.0.0.1\x00"
hbuf = (c_uint8 * len(host))(*host)
listener = net.tcp_listen(addressof(hbuf), 0)
assert listener != 0, "tcp_listen failed"
port = net.tcp_listen_port(listener)
assert port > 0, f"tcp_listen_port={port}"
"#;

    #[test]
    fn http_get_round_trip() {
        let Some((net_so, http_so)) = compile_pair("http_get_round_trip") else {
            return;
        };
        // The client must parse the 3-digit code and expose the exact body bytes.
        let script = format!(
            r#"
NET_SO, HTTP_SO = {net_so:?}, {http_so:?}
{SERVER}
body = b'{{"ok":true,"n":42}}'
response = (b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: %d\r\n\r\n" % len(body)) + body
rbuf = (c_uint8 * len(response))(*response)

def server():
    stream = net.tcp_accept(listener)
    req = (c_uint8 * 4096)()
    net.tcp_read(stream, addressof(req), 4096)   # drain the request line+headers
    total = len(response); w = 0
    while w < total:
        n = net.tcp_write(stream, addressof(rbuf) + w, total - w)
        if n <= 0:
            break
        w += n
    net.tcp_close(stream)

t = threading.Thread(target=server, daemon=True)
t.start()

path = b"/api/games"
pbuf = (c_uint8 * (len(path) + 1))(*path, 0)
h = http.http_get(addressof(hbuf), 9, port, addressof(pbuf), len(path), 0, 0)
assert h != 0, "http_get returned null handle"
st = http.http_status(h)
bl = http.http_body_len(h)
ba = http.http_body_addr(h)
got = bytes((c_uint8 * bl).from_address(ba))

t.join(timeout=5)
assert st == 200, f"status mismatch: {{st}}"
assert bl == len(body), f"body len mismatch: {{bl}} vs {{len(body)}}"
assert got == body, f"body mismatch: {{got!r}}"
net.tcp_listener_close(listener)
print("ok")
"#
        );
        let result = py(&script);
        assert_eq!(result, "ok", "http_get_round_trip: {result}");
    }

    #[test]
    fn http_post_round_trip() {
        let Some((net_so, http_so)) = compile_pair("http_post_round_trip") else {
            return;
        };
        // The client must emit an auto-computed Content-Length and append the
        // raw body; the server captures the request to assert both, then hands
        // back a canned 201 with its own JSON body.
        let script = format!(
            r#"
NET_SO, HTTP_SO = {net_so:?}, {http_so:?}
{SERVER}
resp_body = b'{{"echo":"pong"}}'
response = (b"HTTP/1.1 201 Created\r\n"
            b"Content-Length: %d\r\n\r\n" % len(resp_body)) + resp_body
rbuf = (c_uint8 * len(response))(*response)

captured = [b""]
def server():
    stream = net.tcp_accept(listener)
    req = (c_uint8 * 8192)()
    n = net.tcp_read(stream, addressof(req), 8192)
    captured[0] = bytes(req[:n])
    total = len(response); w = 0
    while w < total:
        k = net.tcp_write(stream, addressof(rbuf) + w, total - w)
        if k <= 0:
            break
        w += k
    net.tcp_close(stream)

t = threading.Thread(target=server, daemon=True)
t.start()

path = b"/api/cmd/RESET"
pbuf = (c_uint8 * (len(path) + 1))(*path, 0)
ct   = b"application/json"
ctbuf = (c_uint8 * len(ct))(*ct)
req_body = b'{{"game":"x"}}'
bbuf = (c_uint8 * len(req_body))(*req_body)

h = http.http_post(addressof(hbuf), 9, port,
                   addressof(pbuf), len(path),
                   0, 0,
                   addressof(ctbuf), len(ct),
                   addressof(bbuf), len(req_body))
assert h != 0, "http_post returned null handle"
st = http.http_status(h)
bl = http.http_body_len(h)
ba = http.http_body_addr(h)
got = bytes((c_uint8 * bl).from_address(ba))

t.join(timeout=5)
assert st == 201, f"status mismatch: {{st}}"
assert got == resp_body, f"resp body mismatch: {{got!r}}"
# The client must have emitted a correct Content-Length and appended the body.
sent = captured[0]
assert b"Content-Length: %d" % len(req_body) in sent, f"missing/incorrect Content-Length: {{sent!r}}"
assert sent.endswith(req_body), f"request body not appended: {{sent!r}}"
assert b"Content-Type: application/json" in sent, f"missing Content-Type: {{sent!r}}"
net.tcp_listener_close(listener)
print("ok")
"#
        );
        let result = py(&script);
        assert_eq!(result, "ok", "http_post_round_trip: {result}");
    }

    /// Load both libraries, and give `call(path, reply)`: the answer of the client for a server that
    /// sends `reply`, and the request that the server read (`None`: no connection came). No step has
    /// a time limit of its own: a second connection ends a server that nobody called.
    const BOUND_HARNESS: &str = r#"
import ctypes, socket, threading
from ctypes import c_int64, addressof, create_string_buffer
net  = ctypes.CDLL(NET_SO,  mode=ctypes.RTLD_GLOBAL)
http = ctypes.CDLL(HTTP_SO, mode=ctypes.RTLD_GLOBAL)
http.http_get.restype = c_int64; http.http_get.argtypes = [c_int64]*7
http.http_post.restype = c_int64; http.http_post.argtypes = [c_int64]*11
http.http_body_len.restype = c_int64; http.http_body_len.argtypes = [c_int64]
OK = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nhi"
def call(path, reply=OK, ctype=None, host=b"127.0.0.1", extra=b""):
    srv = socket.create_server(("127.0.0.1", 0)); at = srv.getsockname(); seen = [None]
    def serve():
        conn, _ = srv.accept(); seen[0] = conn.recv(65536) or None
        try: conn.sendall(reply)
        except OSError: pass
        conn.close()
    t = threading.Thread(target=serve); t.start()
    p, h, c, x = [create_string_buffer(b) for b in (path, host, ctype or b"", extra)]
    fixed = [addressof(h), len(host), at[1], addressof(p), len(path), addressof(x), len(extra)]
    if ctype is None: r = http.http_get(*fixed)
    else: r = http.http_post(*fixed, addressof(c), len(ctype), addressof(p), 0)
    socket.create_connection(at).close(); t.join(); srv.close()
    return r, seen[0]
def reply(head, body=b"hi"): return b"HTTP/1.1 200 OK\r\n" + head + b"\r\n" + body
"#;

    fn run_bounds(tag: &str, cases: &str) {
        let Some((net_so, http_so)) = compile_pair(tag) else {
            return;
        };
        let script =
            format!("NET_SO = {net_so:?}\nHTTP_SO = {http_so:?}\n{BOUND_HARNESS}\n{cases}");
        assert_eq!(py(&script), "ok", "{tag}");
    }

    /// The path, the host and the content type stay inside their line: another byte is refused
    /// before a connection is opened.
    #[test]
    fn a_request_part_with_a_byte_outside_its_line_opens_no_connection() {
        run_bounds(
            "http_request_parts",
            r#"
r, seen = call(b"/a?b=%20~!")
assert r != 0 and seen.startswith(b"GET /a?b=%20~! HTTP/1.1\r\nHost: "), (r, seen)
r, seen = call(b"/a", ctype=b"text/plain; charset=utf-8")
assert r != 0 and b"\r\nContent-Type: text/plain; charset=utf-8\r\n" in seen, (r, seen)
for path in [b"", b"a", b"/a b", b"/a\r\nX: y", b"/a\n", b"/\x00", b"/\x7f", b"/\xc3\xa9"]:
    assert call(path) == (0, None), path
for ctype in [b"text/plain\r\nX: y", b"a\x00", b"a\tb"]:
    assert call(b"/a", ctype=ctype) == (0, None), ctype
assert call(b"/a", host=b"127.0.0.1\x00\r\nX: y") == (0, None)
print("ok")
"#,
        );
    }

    /// The framing of a response is read one way or not at all: a length is digits only, a transfer
    /// coding is refused, a field line has a name, a colon and no line end inside, and the first
    /// line is the version, three digits and a text without a control byte.
    #[test]
    fn a_response_with_two_readings_of_its_length_is_refused() {
        run_bounds(
            "http_response_framing",
            r#"
two = b"Content-Length: 2\r\n"
right = [b"Content-Length: 2 \t\r\n", b"Content-Length:2\r\n", b"Content-Length:\t2\r\n", b"X: a:b\r\nY:\r\nZ: \xe9\r\n" + two]
right += [b"content-LENGTH: 2\r\n", b"X: Content-Length: 5\r\n" + two, b"X-Transfer-Encoding: gzip\r\n" + two]
for head in right:
    r, _ = call(b"/", reply(head, b"hello"))
    assert r != 0 and http.http_body_len(r) == 2, head
wrong = [b"Content-Length: " + value + b"\r\n" for value in [b"2, 5", b"2x", b"2 5", b"2,2", b"+2", b"-2", b"0x2", b"", b" "]]
wrong += [coding + two for coding in [b"Transfer-Encoding: gzip\r\n", b"Transfer-Encoding:chunked\r\n", b"transfer-encoding: identity\r\n"]]
wrong += [line + two for line in [b"Content-Length:5\r\n", b"Content-Length : 5\r\n", b"X: a\r\n Content-Length: 5\r\n",
          b"no colon\r\n", b"NoColon\r\n", b"X\xe9: 1\r\n", b": 5\r\n", b"X: a\nContent-Length: 5\r\n", b"X: a\rContent-Length: 5\r\n", b"X: \x00\r\n"]]
for head in wrong:
    assert call(b"/", reply(head, b"hello"))[0] == 0, head
def first(line): return line + b"\r\n" + two + b"\r\nhello"
for line in [b"HTTP/1.1 200", b"HTTP/1.0 200 OK", b"HTTP/1.1 200 ", b"HTTP/1.1 404 Not\tFound \xe9"]:
    r, _ = call(b"/", first(line))
    assert r != 0 and http.http_body_len(r) == 2, line
hidden = [b"HTTP/1.1 200 OK" + end + field for end in [b"\n", b"\r"] for field in [b"Content-Length: 5", b"Transfer-Encoding: chunked"]]
hidden += [b"HTTP/1.1 200 \x00", b"HTTP/1.1 200 \x7f", b"HTTP/1.1\n200 OK", b"HTTP/1.1 200\nX: a"]
hidden += [b"junk 200", b"XTTP/1.1 200 OK", b"HTTP/1.1 2000", b"HTTP/1.1 20", b"HTTP/1.1 2x0 OK", b"HTTP/1.1 099 OK", b"HTTP/1.2 200 OK", b"HTTP/2 200 OK", b"HTTP/1.1  200 OK", b" HTTP/1.1 200 OK"]
for line in hidden:
    assert call(b"/", first(line))[0] == 0, line
print("ok")
"#,
        );
    }

    /// The header block of the caller is whole `Name: value` lines that keep the framing of the
    /// client: another block is refused before a connection is opened.
    #[test]
    fn a_header_block_that_changes_the_request_opens_no_connection() {
        run_bounds(
            "http_header_block",
            r#"
fields = b"X-API-Key: k\r\nAccept: */*\r\nUser-Agent: a b\r\nCookie: a=b; c=\xe9\r\nX-Empty:\r\nX-Tab:\ta\r\n"
for ctype, block in [(None, fields + b"Content-Type: text/plain\r\n"), (b"text/plain", fields), (b"text/plain", b"")]:
    r, seen = call(b"/a", ctype=ctype, extra=block)
    assert r != 0 and b"\r\n" + block in seen and seen.endswith(b"\r\nConnection: close\r\n\r\n"), (r, seen)
wrong = [b"X-A: 1", b"X-A: 1\r", b"X-A: 1\n", b"X-A: 1\r\n\r\nX-B: 2\r\n", b"\r\n", b"X-A: 1\nX-B: 2\r\n", b"X-A: 1\rX-B: 2\r\n"]
wrong += [b"X-A\r\n", b": 1\r\n", b"X A: 1\r\n", b"X-A : 1\r\n", b" X-A: 1\r\n", b"X-A: 1\r\n folded\r\n", b"X-A: \x00\r\n", b"X-A: \x7f\r\n"]
wrong += [b"X-A: 1\r\n" + name + b": 1\r\n" for name in b"Host Connection content-length Transfer-Encoding TE Trailer Upgrade Expect".split()]
for block in wrong:
    assert call(b"/a", extra=block) == (0, None), block
    assert call(b"/a", ctype=b"text/plain", extra=block) == (0, None), block
assert call(b"/a", ctype=b"text/plain", extra=b"Content-Type: text/plain\r\n") == (0, None)
host, path = create_string_buffer(b"127.0.0.1"), create_string_buffer(b"/a")
assert http.http_get(addressof(host), 9, 1, addressof(path), 2, 0, 5) == 0  # a length without a block
print("ok")
"#,
        );
    }

    /// A response past a bound is an error: the header block, the body, the digits and the count of
    /// the lengths, and the time of one read.
    #[test]
    fn a_response_past_a_bound_is_refused() {
        run_bounds(
            "http_response_bounds",
            r#"
length = b"Content-Length: 2\r\n"
r, _ = call(b"/", reply(b"X: " + b"a" * 30000 + b"\r\n" + length))
assert r != 0 and http.http_body_len(r) == 2, r
r, _ = call(b"/", reply(b"Content-Length: 000000000000000002\r\n"))
assert r != 0 and http.http_body_len(r) == 2, r
for head in [b"X: " + b"a" * 40000 + b"\r\n" + length, length + length,
             b"Content-Length: 18446744073709551618\r\n", b"Content-Length: 0000000000000000002\r\n"]:
    assert call(b"/", reply(head))[0] == 0, head[:40]
import resource, sys
def named(length):
    """The answer for a response that names `length`, and True when the client takes 8 MiB of its body."""
    srv = socket.create_server(("127.0.0.1", 0)); at = srv.getsockname(); took = [None]
    def serve():
        conn, _ = srv.accept(); conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536); conn.recv(65536)
        try: conn.sendall(reply(b"Content-Length: %d\r\n" % length, bytes(8 << 20))); took[0] = True
        except OSError: took[0] = False
        conn.close()
    t = threading.Thread(target=serve); t.start()
    h, p = create_string_buffer(b"127.0.0.1"), create_string_buffer(b"/")
    r = http.http_get(addressof(h), 9, at[1], addressof(p), 1, 0, 0)
    t.join(); srv.close()
    return r, took[0]
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
bound = 256 * 1024 * 1024
before = peak()
assert named(bound + 1) == (0, False), "the client ends the connection itself"
assert named(bound) == (0, True), "the control: the bound itself is no refusal"
assert peak() - before < 64 * 1024 * 1024, "the named length takes no memory"
http.http_body_addr.restype = c_int64; http.http_body_addr.argtypes = [c_int64]
body = bytes(range(256)) * (9 * 4096)
r, _ = call(b"/", reply(b"Content-Length: %d\r\n" % len(body), body))
assert r != 0 and ctypes.string_at(http.http_body_addr(r), http.http_body_len(r)) == body, r
for f in [net.tcp_connect, net.tcp_limit_wait, net.tcp_read]: f.restype = c_int64
net.tcp_connect.argtypes = net.tcp_limit_wait.argtypes = [c_int64]*2; net.tcp_read.argtypes = [c_int64]*3
srv = socket.create_server(("127.0.0.1", 0)); h = create_string_buffer(b"127.0.0.1")
s = net.tcp_connect(addressof(h), srv.getsockname()[1])
assert s != 0 and net.tcp_limit_wait(s, 0) == 0 and net.tcp_limit_wait(s, 1) == 1
b = create_string_buffer(8)
assert net.tcp_read(s, addressof(b), 8) == -1
print("ok")
"#,
        );
        let source = super::HTTP_MIND_SRC;
        let limit = source.find("tcp_limit_wait(conn").expect("a wait limit");
        assert!(limit < source.find("tcp_write(conn").expect("the first write"));
    }
}
