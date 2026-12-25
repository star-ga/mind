// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std.net` in executables built by `mindc build`.
//!
//! Each case builds a real project that imports the module, runs the
//! executable, and reads its exit code (42 = every check inside passed; any
//! other value names the check that failed, see the program text).
//!
//! Network: loopback only. Every socket binds or connects 127.0.0.1, or
//! takes a host string that `std.net` must refuse before any socket call.

#![cfg(all(
    target_os = "linux",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
mod std_entropy_dns_support;

use std::time::Duration;
use std_entropy_dns_support::{build_exe, run};

/// A NUL-terminated copy of a String literal (the std.net host argument).
const CSTR_FN: &str = r#"fn cs(s: String) -> i64 {
    let n: i64 = s.len;
    let p: i64 = __mind_alloc(n + 1);
    let mut i: i64 = 0;
    while i < n {
        __mind_store_i8(p + i, __mind_load_i8(s.addr + i));
        i = i + 1;
    }
    __mind_store_i8(p + n, 0);
    p
}
"#;

/// A host that is not a dotted-quad IPv4 address, or a port outside
/// 0..=65535, must make every call fail. Codes 10..13 = a dotted-quad
/// control failed; 100 + mask = the calls that went ahead anyway
/// (1 tcp_listen, 2 tcp_connect, 4 udp_bind, 8 udp_send_to, 16 port 65536).
const HOST_MAIN: &str = r#"import std.net;

fn main() -> i64 {
    let lo: i64 = cs("127.0.0.1");
    let name: i64 = cs("localhost");
    let l: i64 = tcp_listen(lo, 0);
    if l == 0 {
        return 10;
    }
    let port: i64 = tcp_listen_port(l);
    if port <= 0 {
        return 11;
    }
    let u: i64 = udp_bind(lo, 0);
    if u == 0 {
        return 12;
    }
    let up: i64 = udp_socket_port(u);
    let b: i64 = __mind_alloc(1);
    __mind_store_i8(b, 7);
    if udp_send_to(u, lo, up, b, 1) != 1 {
        return 13;
    }
    let mut mask: i64 = 0;
    if tcp_listen(name, 0) != 0 {
        mask = mask + 1;
    }
    if tcp_connect(cs("no-such-host.invalid"), port) != 0 {
        mask = mask + 2;
    }
    if udp_bind(name, 0) != 0 {
        mask = mask + 4;
    }
    if udp_send_to(u, name, up, b, 1) >= 0 {
        mask = mask + 8;
    }
    if tcp_listen(lo, 65536) != 0 {
        mask = mask + 16;
    }
    if mask != 0 {
        return 100 + mask;
    }
    return 42;
}
"#;

/// A port outside 0..=65535 must make each call fail, also when its two low bytes
/// are those of a port that the call takes (65536 above it and below it). 10..12 =
/// a control failed; 100 + mask above the range, 120 + mask below it = the calls
/// that went ahead (1 tcp_listen, 2 tcp_connect, 4 udp_bind, 8 udp_send_to);
/// 140 = port -1 was taken.
const PORT_MAIN: &str = r#"import std.net;

fn went_ahead(lo: i64, port: i64, u: i64, up: i64, off: i64) -> i64 {
    let b: i64 = __mind_alloc(1);
    let mut mask: i64 = 0;
    if tcp_listen(lo, off) != 0 {
        mask = mask + 1;
    }
    if tcp_connect(lo, port + off) != 0 {
        mask = mask + 2;
    }
    if udp_bind(lo, off) != 0 {
        mask = mask + 4;
    }
    if udp_send_to(u, lo, up + off, b, 1) >= 0 {
        mask = mask + 8;
    }
    mask
}

fn main() -> i64 {
    let lo: i64 = cs("127.0.0.1");
    let l: i64 = tcp_listen(lo, 0);
    let u: i64 = udp_bind(lo, 0);
    if l == 0 || u == 0 {
        return 10;
    }
    let port: i64 = tcp_listen_port(l);
    let up: i64 = udp_socket_port(u);
    if went_ahead(lo, port, u, up, 0) != 15 {
        return 11;
    }
    let b: i64 = __mind_alloc(1);
    if udp_send_to(u, lo, 65535, b, 1) != 1 {
        return 12;
    }
    let above: i64 = went_ahead(lo, port, u, up, 65536);
    if above != 0 {
        return 100 + above;
    }
    let below: i64 = went_ahead(lo, port, u, up, 0 - 65536);
    if below != 0 {
        return 120 + below;
    }
    if udp_send_to(u, lo, 0 - 1, b, 1) >= 0 {
        return 140;
    }
    return 42;
}
"#;

/// A null host pointer must fail, not reach inet_pton. 20/21/22/23 = the
/// call went ahead.
const NULL_MAIN: &str = r#"import std.net;

fn main() -> i64 {
    if tcp_listen(0, 0) != 0 {
        return 20;
    }
    if tcp_connect(0, 9) != 0 {
        return 21;
    }
    if udp_bind(0, 0) != 0 {
        return 22;
    }
    let u: i64 = udp_bind(cs("127.0.0.1"), 0);
    if u == 0 {
        return 12;
    }
    let b: i64 = __mind_alloc(1);
    if udp_send_to(u, 0, 9, b, 1) >= 0 {
        return 23;
    }
    return 42;
}
"#;

/// Peak resident size in KiB, and the growth a phase may show. A call that
/// keeps even one 16-byte block grows the peak by megabytes over a phase.
const PEAK_FNS: &str = r#"extern "C" {
    unsafe fn getrusage(who: i32, usage: *mut u8) -> i32;
}

fn peak_kb() -> i64 {
    let ru: i64 = __mind_alloc(144);
    let _ = getrusage(0 as i32, ru as *mut u8);
    let kb: i64 = __mind_load_i64(ru + 32);
    let _ = __mind_free(ru);
    kb
}

fn grew(start: i64) -> i64 {
    if peak_kb() - start > 2048 {
        return 1;
    }
    return 0;
}
"#;

/// The calls on a handle whose fd is -1 (each fails in the kernel at once),
/// 200,000 times each. 100 + mask = the phases that grew (1 tcp_listen_port,
/// 2 tcp_accept, 4 udp_recv_from, 8 udp_send_to); 30 + phase = a call did not
/// give its expected result.
const LEAK_FD_MAIN: &str = r#"import std.net;

fn main() -> i64 {
    let lo: i64 = cs("127.0.0.1");
    let bad: i64 = __mind_alloc(8);
    __mind_store_i64(bad, 0 - 1);
    let b: i64 = __mind_alloc(1);
    let n: i64 = 200000;
    let mut mask: i64 = 0;

    let mut start: i64 = peak_kb();
    let mut i: i64 = 0;
    while i < n {
        if tcp_listen_port(bad) != 0 {
            return 31;
        }
        i = i + 1;
    }
    mask = mask + grew(start);

    start = peak_kb();
    i = 0;
    while i < n {
        if tcp_accept(bad) != 0 {
            return 32;
        }
        i = i + 1;
    }
    mask = mask + 2 * grew(start);

    start = peak_kb();
    i = 0;
    while i < n {
        if udp_recv_from(bad, b, 1) >= 0 {
            return 33;
        }
        i = i + 1;
    }
    mask = mask + 4 * grew(start);

    start = peak_kb();
    i = 0;
    while i < n {
        if udp_send_to(bad, lo, 9, b, 1) >= 0 {
            return 34;
        }
        i = i + 1;
    }
    mask = mask + 8 * grew(start);
    if mask != 0 {
        return 100 + mask;
    }
    return 42;
}
"#;

/// A closed handle: a second close and each call on it give an error and touch no
/// descriptor, also when another socket has its number. 10..14 = a control failed (13:
/// the new socket got another number, so the program shows nothing); 20 + kind = the
/// first close gave an error, 30 + kind = the second one gave none (0 udp, 1 listener,
/// 2 stream); 100 + mask = the calls on a closed handle that gave no error (1 the three
/// numbers, 2 the two ports, 4 tcp_read, 8 tcp_write, 16 udp_send_to, 32 udp_recv_from,
/// 64 tcp_accept); 40 = the new socket does not work any more; 50 = a block that the
/// program frees after the close is one that another block has.
const CLOSED_MAIN: &str = r#"import std.net;

fn on_closed(u: i64, l: i64, s: i64, lo: i64, up: i64) -> i64 {
    let b: i64 = __mind_alloc(1);
    __mind_store_i8(b, 7);
    let mut mask: i64 = 0;
    if udp_socket_fd(u) >= 0 || tcp_listener_fd(l) >= 0 || tcp_stream_fd(s) >= 0 {
        mask = mask + 1;
    }
    if tcp_listen_port(l) != 0 || udp_socket_port(u) != 0 {
        mask = mask + 2;
    }
    if tcp_read(s, b, 1) >= 0 {
        mask = mask + 4;
    }
    if tcp_write(s, b, 1) >= 0 {
        mask = mask + 8;
    }
    if udp_send_to(u, lo, up, b, 1) >= 0 {
        mask = mask + 16;
    }
    if udp_recv_from(u, b, 1) >= 0 {
        mask = mask + 32;
    }
    if tcp_accept(l) != 0 {
        mask = mask + 64;
    }
    mask
}

fn main() -> i64 {
    let lo: i64 = cs("127.0.0.1");
    let u: i64 = udp_bind(lo, 0);
    let l: i64 = tcp_listen(lo, 0);
    if u == 0 || l == 0 {
        return 10;
    }
    let s: i64 = tcp_connect(lo, tcp_listen_port(l));
    if s == 0 {
        return 11;
    }
    let number: i64 = udp_socket_fd(u);
    if udp_close(u) != 0 {
        return 20;
    }
    let v: i64 = udp_bind(lo, 0);
    if v == 0 {
        return 12;
    }
    if udp_socket_fd(v) != number {
        return 13;
    }
    if udp_close(u) >= 0 {
        return 30;
    }
    if tcp_listener_close(l) != 0 {
        return 21;
    }
    if tcp_listener_close(l) >= 0 {
        return 31;
    }
    if tcp_close(s) != 0 {
        return 22;
    }
    if tcp_close(s) >= 0 {
        return 32;
    }
    let mask: i64 = on_closed(u, l, s, lo, udp_socket_port(v));
    if mask != 0 {
        return 100 + mask;
    }
    let b: i64 = __mind_alloc(1);
    __mind_store_i8(b, 7);
    if udp_send_to(v, lo, udp_socket_port(v), b, 1) != 1 {
        return 40;
    }
    if udp_recv_from(v, b, 1) != 1 {
        return 40;
    }
    // The handle stays allocated, so no other block has its place and the program may free it.
    let first: i64 = __mind_alloc(8);
    __mind_store_i64(first, 5);
    let _ = __mind_free(u);
    let second: i64 = __mind_alloc(8);
    __mind_store_i64(second, 6);
    if __mind_load_i64(first) != 5 {
        return 50;
    }
    return 42;
}
"#;

/// Open and close loops on 127.0.0.1, 100,000 times each. A close keeps the block of
/// the handle, so the program frees it: nothing else may stay. 100 + mask = the
/// phases that grew (1 udp_bind + udp_close, 2 tcp_listen +
/// tcp_listener_close, 4 udp_bind + tcp_close, 8 tcp_connect refused);
/// 30 + phase = a call did not give its expected result.
const LEAK_SOCK_MAIN: &str = r#"import std.net;

fn main() -> i64 {
    let lo: i64 = cs("127.0.0.1");
    let n: i64 = 100000;
    let mut mask: i64 = 0;

    let mut start: i64 = peak_kb();
    let mut i: i64 = 0;
    while i < n {
        let u: i64 = udp_bind(lo, 0);
        if u == 0 {
            return 35;
        }
        let _ = udp_close(u);
        let _ = __mind_free(u);
        i = i + 1;
    }
    mask = mask + grew(start);

    start = peak_kb();
    i = 0;
    while i < n {
        let l: i64 = tcp_listen(lo, 0);
        if l == 0 {
            return 36;
        }
        let _ = tcp_listener_close(l);
        let _ = __mind_free(l);
        i = i + 1;
    }
    mask = mask + 2 * grew(start);

    // tcp_close takes any std.net handle; a UDP socket keeps the loop free
    // of TIME_WAIT connections.
    start = peak_kb();
    i = 0;
    while i < n {
        let u: i64 = udp_bind(lo, 0);
        if u == 0 {
            return 37;
        }
        let _ = tcp_close(u);
        let _ = __mind_free(u);
        i = i + 1;
    }
    mask = mask + 4 * grew(start);

    let probe: i64 = tcp_listen(lo, 0);
    if probe == 0 {
        return 38;
    }
    let closed: i64 = tcp_listen_port(probe);
    let _ = tcp_listener_close(probe);
    start = peak_kb();
    i = 0;
    while i < n {
        let c: i64 = tcp_connect(lo, closed);
        if c != 0 {
            let _ = tcp_close(c);
            return 39;
        }
        i = i + 1;
    }
    mask = mask + 8 * grew(start);
    if mask != 0 {
        return 100 + mask;
    }
    return 42;
}
"#;

fn program(main: &str) -> String {
    format!("{main}\n{CSTR_FN}")
}

fn leak_program(main: &str) -> String {
    format!("{main}\n{CSTR_FN}\n{PEAK_FNS}")
}

#[test]
fn net_refuses_a_host_that_is_not_a_dotted_quad() {
    let target = "std_net_host_run";
    let Some(exe) = build_exe(target, &program(HOST_MAIN)) else {
        return;
    };
    let limit = Duration::from_secs(30);
    assert_eq!(
        run(&exe, None, limit).0,
        42,
        "a name host or an out-of-range port reached a socket call"
    );
}

#[test]
fn net_refuses_a_port_out_of_range() {
    let target = "std_net_port_run";
    let Some(exe) = build_exe(target, &program(PORT_MAIN)) else {
        return;
    };
    let limit = Duration::from_secs(30);
    assert_eq!(run(&exe, None, limit).0, 42, "a bad port reached a call");
}

#[test]
fn net_refuses_a_null_host() {
    let target = "std_net_null_run";
    let Some(exe) = build_exe(target, &program(NULL_MAIN)) else {
        return;
    };
    let limit = Duration::from_secs(30);
    assert_eq!(run(&exe, None, limit).0, 42, "a null host reached a call");
}

#[test]
fn net_closed_handle_gives_an_error_and_touches_no_socket() {
    let target = "std_net_closed_run";
    let Some(exe) = build_exe(target, &program(CLOSED_MAIN)) else {
        return;
    };
    let limit = Duration::from_secs(30);
    assert_eq!(run(&exe, None, limit).0, 42, "a closed handle did work");
}

#[test]
fn net_failed_calls_release_their_blocks() {
    let target = "std_net_leak_fd_run";
    let Some(exe) = build_exe(target, &leak_program(LEAK_FD_MAIN)) else {
        return;
    };
    let limit = Duration::from_secs(240);
    assert_eq!(run(&exe, None, limit).0, 42, "a std.net call kept memory");
}

#[test]
fn net_open_close_loops_release_their_blocks() {
    let target = "std_net_leak_sock_run";
    let Some(exe) = build_exe(target, &leak_program(LEAK_SOCK_MAIN)) else {
        return;
    };
    let limit = Duration::from_secs(240);
    assert_eq!(run(&exe, None, limit).0, 42, "a std.net call kept memory");
}
