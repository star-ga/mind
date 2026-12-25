// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std/process.mind` child-handle and pipe-descriptor contract, run natively.
//!
//! 1. `proc_kill` sends a signal only to a real child: not for the record of a
//!    failed `spawn` (pid -1), not for pid 0, and not after a wait collected the
//!    child or found that the pid is no child. Refusals are probed with signal 0.
//! 2. `wait_flags` takes the options 0 to 3 and `proc_kill` the signal numbers 0 to
//!    64. Another number gives the error 22 or 0 with no call, and the child stays a
//!    child. A wait that a signal of this process interrupts goes on.
//! 3. The three `spawn_capture` pipe ends the parent keeps are close-on-exec,
//!    so a later child does not inherit them: a `cat` gets end of file when the
//!    parent closes its stdin, even while a second captured child runs.
//! 4. A parent with fd 0 closed still gives the child a working stdin: the
//!    capture read end lands on fd 0, where `dup2` does nothing, so the
//!    close-on-exec flag must be cleared there or exec closes the child's stdin.
//!
//! Each case runs in its own python3 process (ctypes on one `--emit-shared`
//! build of `std/process.mind`), so a lowered fd limit stays in that process.
//!
//! Gate: cargo test --no-default-features
//!         --features "mlir-build std-surface cross-module-imports"
//!         --test std_process_spawn_guard

#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

/// The `std/process.mind` shared object, built once per test process.
fn process_so() -> &'static PathBuf {
    static SO: OnceLock<PathBuf> = OnceLock::new();
    SO.get_or_init(|| {
        let mindc = common::require_mindc();
        let dir = common::scratch_dir("std_process_spawn_guard");
        let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("std/process.mind");
        let so = dir.join("std_process_spawn_guard.so");
        let out = Command::new(&mindc)
            .args([
                src.to_str().expect("utf-8 path"),
                "--emit-shared",
                so.to_str().expect("utf-8 path"),
                "--allow-nondeterministic",
            ])
            .output()
            .expect("run mindc");
        assert!(
            out.status.success(),
            "mindc --emit-shared std/process.mind failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        so
    })
}

/// ctypes bindings shared by every case. `SO` is substituted by `run_case`.
const PRELUDE: &str = r#"
import ctypes, fcntl, os, resource, time
lib = ctypes.CDLL(SO)
I = ctypes.c_int64
def bind(name, n):
    f = getattr(lib, name)
    f.restype = I
    f.argtypes = [I] * n
    return f
spawn = bind('spawn', 3)
spawn_capture = bind('spawn_capture', 3)
wait = bind('wait', 1)
proc_kill = bind('proc_kill', 2)
child_pid = bind('child_pid', 1)
child_spawn_errno = bind('child_spawn_errno', 1)
child_stdin = bind('child_stdin', 1)
child_stdout = bind('child_stdout', 1)
child_stderr = bind('child_stderr', 1)
exit_code = bind('exit_code', 1)
keep = []
def cstr(text):
    buf = ctypes.create_string_buffer(text.encode())
    keep.append(buf)
    return ctypes.addressof(buf)
def run(fn, prog, args=()):
    if not args:
        return fn(cstr(prog), 0, 0)
    arr = (I * len(args))(*[cstr(a) for a in args])
    keep.append(arr)
    return fn(cstr(prog), ctypes.addressof(arr), len(args))
def drain(fd):
    data = b''
    while True:
        chunk = os.read(fd, 4096)
        if not chunk:
            return data
        data += chunk
"#;

/// Run one case body after the prelude; it must print a line starting `ok`.
fn run_case(name: &str, body: &str) {
    let so = process_so();
    let script = format!("SO = {:?}\n{PRELUDE}\n{body}", so.to_string_lossy());
    let out = Command::new("python3")
        .args(["-c", &script])
        .output()
        .expect("python3");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.starts_with("ok"),
        "{name}: status {:?}\nstdout: {stdout}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn proc_kill_refuses_the_failed_spawn_sentinel() {
    run_case(
        "proc_kill_refuses_the_failed_spawn_sentinel",
        r#"
# A record with pid -1 or 0 must never reach kill(2). Signal 0 only.
direct = {}
for pid in (-1, 0):
    rec = (I * 7)(pid, -1, -1, -1, 0, 0, 0)
    keep.append(rec)
    direct[pid] = proc_kill(ctypes.addressof(rec), 0)
# The real path: spawn fails with EMFILE and leaves pid -1.
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(64, hard), hard))
held = []
try:
    while True:
        held.append(os.open('/dev/null', os.O_RDONLY))
except OSError:
    pass
failed = run(spawn, 'true')
for fd in held:
    os.close(fd)
resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
fpid, ferr = child_pid(failed), child_spawn_errno(failed)
fkill = proc_kill(failed, 0)
# Positive control: a live child is still signalled.
live = run(spawn, 'sleep', ['5'])
lpid = child_pid(live)
lkill = proc_kill(live, 9)
wait(live)
assert fpid == -1 and ferr == 24, f'spawn did not fail as set up: pid={fpid} errno={ferr}'
assert direct == {-1: 0, 0: 0}, f'proc_kill reached kill(2) for a non-child pid: {direct}'
assert fkill == 0, f'proc_kill after a failed spawn returned {fkill}'
assert lpid > 0 and lkill == 1, f'live child not signalled: pid={lpid} kill={lkill}'
print('ok', direct, fpid, ferr, fkill, lkill)
"#,
    );
}

#[test]
fn a_collected_child_gets_no_signal_and_no_second_wait() {
    run_case(
        "a_collected_child_gets_no_signal_and_no_second_wait",
        r#"
import signal
wait_flags = bind('wait_flags', 2)
exit_error, exit_signal, exit_stopped = (bind(n, 1) for n in ('exit_error', 'exit_signal', 'exit_stopped'))
WNOHANG, WUNTRACED, ECHILD = 1, 2, 10
# The pid of a collected child is free. The pid of a live child stands in for
# a process that got the number again.
live = run(spawn, 'sleep', ['5'])
used = run(spawn, 'true')
assert child_pid(live) > 0 and child_pid(used) > 0, 'spawn failed'
first = exit_error(wait(used))
I.from_address(used).value = child_pid(live)
again = (proc_kill(used, 0), exit_error(wait_flags(used, WNOHANG)))
# This process is not its own child: the wait finds that, then no signal goes.
rec = (I * 7)(os.getpid(), -1, -1, -1, 0, 0, 0)
keep.append(rec)
foreign = (exit_error(wait(ctypes.addressof(rec))), proc_kill(ctypes.addressof(rec), 0))
# Controls: a running child and a stopped child are still children.
running = (exit_error(wait_flags(live, WNOHANG)), proc_kill(live, signal.SIGSTOP))
stopped = (exit_stopped(wait_flags(live, WUNTRACED)), proc_kill(live, signal.SIGKILL))
ended = (exit_signal(wait(live)), exit_error(wait(live)))
assert first == 0, f'the first wait failed: {first}'
assert again == (0, ECHILD), f'a collected child was used again: {again}'
assert foreign == (ECHILD, 0), f'a pid that is no child was signalled: {foreign}'
assert running == (-1, 1) and stopped == (1, 1), f'a child was lost: {running} {stopped}'
assert ended == (signal.SIGKILL, ECHILD), f'the last waits: {ended}'
print('ok', again, foreign, running, stopped, ended)
"#,
    );
}

#[test]
fn a_number_outside_of_the_range_is_refused_and_the_child_is_kept() {
    run_case(
        "a_number_outside_of_the_range_is_refused_and_the_child_is_kept",
        r#"
import signal
wait_flags = bind('wait_flags', 2)
exit_error, exit_signal, exit_stopped = (bind(n, 1) for n in ('exit_error', 'exit_signal', 'exit_stopped'))
live = run(spawn, 'sleep', ['5'])
assert child_pid(live) > 0, 'spawn failed'
# 4 = WEXITED, 8 = WCONTINUED, 2**29 to 2**31 choose other children; the low 32 bits of 2**32 and 2**32 + 1 are 0 and 1.
options = {n: exit_error(wait_flags(live, n)) for n in (-1, 4, 8, 9, 2**29, 2**30, 2**31, 2**32, 2**32 + 1)}
# The low 32 bits of the last two are 0 and SIGKILL.
signals = {n: proc_kill(live, n) for n in (-1, 65, 2**32, 2**32 + 9)}
# Controls: the child runs and is a child, and each option from 0 to 3 is taken.
running = [exit_error(wait_flags(live, n)) for n in (1, 3)] + [proc_kill(live, 0)]
proc_kill(live, signal.SIGSTOP)
stopped = exit_stopped(wait_flags(live, 2))
proc_kill(live, signal.SIGCONT)
again = wait_flags(live, 8)
continued = (exit_error(again), exit_signal(again))
last = (proc_kill(live, 64), exit_signal(wait_flags(live, 0)))
# A signal of this process during a wait: the wait goes on to the end of the child.
fired = []
slow = run(spawn, 'sleep', ['1'])
signal.signal(signal.SIGALRM, lambda *_: fired.append(1))
signal.setitimer(signal.ITIMER_REAL, 0.2)
ended = wait(slow)
waited = (exit_error(ended), exit_code(ended), len(fired))
assert set(options.values()) == {22}, f'options outside of 0 to 3: {options}'
assert set(signals.values()) == {0}, f'signals outside of 0 to 64: {signals}'
assert running == [-1, -1, 1] and stopped == 1, f'a child was lost: {running} {stopped}'
assert continued == (22, 0), f'a continued child: {continued}'
assert last == (1, 64), f'the last signal number: {last}'
assert waited == (0, 0, 1), f'an interrupted wait: {waited}'
print('ok', options, signals, running, stopped, continued, last, waited)
"#,
    );
}

#[test]
fn capture_pipe_ends_do_not_reach_a_later_child() {
    run_case(
        "capture_pipe_ends_do_not_reach_a_later_child",
        r#"
a = run(spawn_capture, 'cat')
ends = [child_stdin(a), child_stdout(a), child_stderr(a)]
cloexec = [fcntl.fcntl(fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC for fd in ends]
b = run(spawn_capture, 'sleep', ['3'])
os.write(ends[0], b'mind')
os.close(ends[0])
t0 = time.monotonic()
out = drain(ends[1])
st = wait(a)
dt = time.monotonic() - t0
proc_kill(b, 9)
wait(b)
assert child_pid(a) > 0 and child_pid(b) > 0, 'spawn_capture failed'
assert all(cloexec), f'parent capture ends lack FD_CLOEXEC: {cloexec}'
assert out == b'mind' and exit_code(st) == 0, f'cat output {out!r} exit {exit_code(st)}'
assert dt < 2.0, f'cat saw end of file only after {dt:.2f} s (stdin held by a later child)'
print('ok', cloexec, round(dt, 3))
"#,
    );
}

#[test]
fn capture_child_keeps_stdin_when_parent_fd0_is_closed() {
    run_case(
        "capture_child_keeps_stdin_when_parent_fd0_is_closed",
        r#"
os.close(0)
# The capture read end of the child stdin now lands on fd 0 of the parent.
a = run(spawn_capture, 'cat')
pin, pout = child_stdin(a), child_stdout(a)
os.write(pin, b'mind')
os.close(pin)
out = drain(pout)
st = wait(a)
assert child_pid(a) > 0, 'spawn_capture failed'
assert out == b'mind' and exit_code(st) == 0, f'cat output {out!r} exit {exit_code(st)}'
print('ok', out)
"#,
    );
}
