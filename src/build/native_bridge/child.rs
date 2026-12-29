// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Supervision of the frozen native compiler child.
//!
//! The bridge streams the composed source image into the child's stdin and
//! reads the artifact from its stdout. A failure on any of those pipes is a
//! SYMPTOM: a child that died in its loader (execve `ENOMEM` under an
//! address-space cap ends in SIGSEGV), faulted, or exited early shows up on
//! this side only as a broken pipe. So on a stream failure the supervisor
//! closes the pipe, reaps the child -- bounded wait, then SIGKILL and reap if
//! it is still running -- and returns the process's actual outcome together
//! with a bounded capture of its stderr: the head AND the tail, because what a
//! dying process wrote last is what explains its death.
//!
//! Both output pipes are drained on their own threads WHILE the image is
//! written. Writing first and reading afterwards deadlocks as soon as the child
//! fills a pipe buffer before it has consumed its input.
//!
//! The successful path of a compile is unbounded: a long compile is not a hang.
//! A caller that gives a time limit (a tool) gets its child back at the limit.

use std::collections::VecDeque;
use std::fmt;
use std::io::{self, Read, Write};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

mod status;
pub(super) use status::{describe_reaped, exit_code_for};

/// Stable code of every compiler-PROCESS failure (docs/errors.md): the child
/// could not be started, a pipe to it failed, or it ended by a signal or could
/// not be reaped. A compiler that read the whole image and exited nonzero has
/// refused the PROGRAM; that verdict is not a process failure and is uncoded.
pub(super) const CHILD_FAILURE_CODE: &str = "E6011";

/// Most stderr bytes kept from the START of the child's stderr.
pub(super) const STDERR_HEAD_LIMIT: usize = 16 * 1024;

/// Most stderr bytes kept from the END of the child's stderr. The tail is
/// what a dying process wrote last, so it gets the larger share.
pub(super) const STDERR_TAIL_LIMIT: usize = 48 * 1024;

/// Most stderr bytes kept in total. The child keeps being drained past this
/// point (so it never blocks); the elided middle is counted and reported.
#[cfg(test)]
pub(super) const STDERR_CAPTURE_LIMIT: usize = STDERR_HEAD_LIMIT + STDERR_TAIL_LIMIT;

/// How long a child may keep running after a stream failure before it is
/// killed. A child that stopped consuming its input is not compiling it.
pub(super) const REAP_GRACE: Duration = Duration::from_secs(5);

/// After the child is reaped, how long to wait for its pipes to reach EOF. A
/// descendant that inherited them can hold them open indefinitely; the
/// outcome is reported without the capture rather than waiting on it.
const DRAIN_AFTER_REAP: Duration = Duration::from_secs(2);

/// Short: with a time limit each run ends in this poll.
const POLL_INTERVAL: Duration = Duration::from_millis(1);

/// Stack for a drain thread. Each holds at most one 8 KiB buffer, so the
/// 2 MiB default would only spend address space -- the resource that is
/// capped when this path matters most.
const DRAIN_STACK: usize = 64 * 1024;

/// The head and the tail of a stream, plus how many bytes between them were
/// discarded. `head` then `tail` is the stream itself when `dropped == 0`.
#[derive(Debug, Default)]
pub(super) struct BoundedCapture {
    pub(super) head: Vec<u8>,
    pub(super) tail: Vec<u8>,
    pub(super) dropped: u64,
}

impl BoundedCapture {
    pub(super) fn is_empty(&self) -> bool {
        self.head.is_empty() && self.tail.is_empty() && self.dropped == 0
    }

    /// The last byte the child wrote, if any was kept.
    pub(super) fn last_byte(&self) -> Option<u8> {
        self.tail.last().or_else(|| self.head.last()).copied()
    }
}

/// Which pipe failed, and how. The first failure observed wins.
#[derive(Debug)]
pub(super) enum StreamFailure {
    /// Writing the source image to the child's stdin failed.
    Write(io::Error),
    /// Reading the child's stdout (the artifact) failed.
    ReadStdout(io::Error),
    /// Reading the child's stderr failed.
    ReadStderr(io::Error),
    /// A pipe the bridge requested was not provided by the spawn.
    MissingPipe(&'static str),
    /// The thread that drains this output pipe could not be started; the
    /// pipe was closed instead.
    DrainThread(&'static str, io::Error),
}

impl fmt::Display for StreamFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StreamFailure::Write(e) => {
                write!(f, "failed to stream source image to compiler: {e}")
            }
            StreamFailure::ReadStdout(e) => write!(f, "failed to read compiler output: {e}"),
            StreamFailure::ReadStderr(e) => write!(f, "failed to read compiler stderr: {e}"),
            StreamFailure::MissingPipe(which) => {
                write!(f, "compiler {which} pipe was not captured at spawn")
            }
            StreamFailure::DrainThread(which, e) => {
                write!(f, "could not start the compiler {which} reader: {e}")
            }
        }
    }
}

/// What became of the child process.
#[derive(Debug)]
pub(super) enum Reaped {
    /// It terminated on its own and was reaped.
    Exited(ExitStatus),
    /// It was still running when the post-failure grace or the time limit
    /// expired; it was sent SIGKILL and reaped with this status.
    KilledAfterGrace { grace: Duration, status: ExitStatus },
    /// The OS refused to report or deliver the outcome.
    WaitFailed(io::Error),
}

/// Everything known about one compiler run.
#[derive(Debug)]
pub(super) struct ChildRun {
    /// `None` iff the image was fully written and both outputs reached EOF.
    pub(super) failure: Option<StreamFailure>,
    pub(super) reaped: Reaped,
    /// The complete stdout, or `None` if it could not be collected.
    pub(super) stdout: Option<Vec<u8>>,
    /// The bounded stderr, or `None` if it could not be collected.
    pub(super) stderr: Option<BoundedCapture>,
}

enum Drained {
    Stdin(io::Result<()>),
    Stdout(io::Result<Vec<u8>>),
    Stderr(io::Result<BoundedCapture>),
}

/// Stream `image` into `child`, collect its output, and reap it.
///
/// Never returns with the child unreaped: every path ends in `wait`, and a
/// post-failure wait is bounded by `grace` before a SIGKILL, and with a `limit` so is every
/// other wait. At most `max` bytes of stdout are kept.
pub(super) fn supervise(
    mut child: Child,
    image: &[u8],
    grace: Duration,
    max: u64,
    limit: Option<Duration>,
) -> ChildRun {
    let deadline = limit.map(|limit| Instant::now() + limit);
    let left = |deadline: Instant| deadline.saturating_duration_since(Instant::now());
    let (tx, rx) = mpsc::channel::<Drained>();
    let mut pending = 0usize;
    let mut failure: Option<StreamFailure> = None;

    match child.stdout.take() {
        Some(out) => {
            let tx = tx.clone();
            match spawn_drain("stdout", move || {
                let mut buf = Vec::new();
                let res = out.take(max).read_to_end(&mut buf).map(|_| buf);
                let _ = tx.send(Drained::Stdout(res));
            }) {
                Ok(()) => pending += 1,
                Err(e) => failure = Some(StreamFailure::DrainThread("stdout", e)),
            }
        }
        None => failure = Some(StreamFailure::MissingPipe("stdout")),
    }
    match child.stderr.take() {
        Some(err) => {
            let tx = tx.clone();
            match spawn_drain("stderr", move || {
                let _ = tx.send(Drained::Stderr(drain_bounded(
                    err,
                    STDERR_HEAD_LIMIT,
                    STDERR_TAIL_LIMIT,
                )));
            }) {
                Ok(()) => pending += 1,
                Err(e) => {
                    failure.get_or_insert(StreamFailure::DrainThread("stderr", e));
                }
            }
        }
        None => {
            failure.get_or_insert(StreamFailure::MissingPipe("stderr"));
        }
    }

    // Dropping the handle closes the write end: EOF on success, and on failure
    // the child sees a closed input instead of a pipe the bridge still holds.
    // If an output cannot be drained, nothing is written: the child could
    // block on that output while the bridge blocks on its input.
    match child.stdin.take() {
        Some(mut stdin) if failure.is_none() => {
            if limit.is_none() {
                failure = stdin.write_all(image).err().map(StreamFailure::Write);
            } else {
                // A child that is stopped never reads, so this write has its own thread.
                let (tx, image) = (tx.clone(), image.to_vec());
                match spawn_drain("stdin", move || {
                    let _ = tx.send(Drained::Stdin(stdin.write_all(&image)));
                }) {
                    Ok(()) => pending += 1,
                    Err(e) => failure = Some(StreamFailure::DrainThread("stdin", e)),
                }
            }
        }
        Some(_) => {}
        None => {
            failure.get_or_insert(StreamFailure::MissingPipe("stdin"));
        }
    }
    drop(tx);

    let mut stdout = None;
    let mut stderr = None;
    let mut absorb = |msg: Drained, failure: &mut Option<StreamFailure>| match msg {
        Drained::Stdin(Ok(())) => {}
        Drained::Stdin(Err(e)) => {
            failure.get_or_insert(StreamFailure::Write(e));
        }
        Drained::Stdout(Ok(b)) => stdout = Some(b),
        Drained::Stdout(Err(e)) => {
            failure.get_or_insert(StreamFailure::ReadStdout(e));
        }
        Drained::Stderr(Ok(c)) => stderr = Some(c),
        Drained::Stderr(Err(e)) => {
            failure.get_or_insert(StreamFailure::ReadStderr(e));
        }
    };

    // Healthy so far: wait for the pipes to close, unbounded without a limit.
    // Any failure, and the limit, switch to the bounded reap below.
    while failure.is_none() && pending > 0 {
        let msg = match deadline {
            None => rx.recv().ok(),
            Some(deadline) => rx.recv_timeout(left(deadline)).ok(),
        };
        let Some(msg) = msg else { break };
        pending -= 1;
        absorb(msg, &mut failure);
    }

    let reaped = match deadline {
        _ if failure.is_some() => reap_bounded(&mut child, grace),
        Some(deadline) => reap_bounded(&mut child, left(deadline)),
        None => match child.wait() {
            Ok(status) => Reaped::Exited(status),
            Err(e) => Reaped::WaitFailed(e),
        },
    };

    // Collect whatever the drain threads still owe, bounded: the child is
    // gone, so only a descendant holding the pipes can keep them open.
    let deadline = Instant::now() + DRAIN_AFTER_REAP;
    while pending > 0 {
        match rx.recv_timeout(left(deadline)) {
            Ok(msg) => {
                pending -= 1;
                absorb(msg, &mut failure);
            }
            Err(_) => break,
        }
    }

    ChildRun {
        failure,
        reaped,
        stdout,
        stderr,
    }
}

/// Start `cmd` with a pipe at its stdin, stdout and stderr.
pub(super) fn spawn_piped(mut cmd: Command) -> io::Result<Child> {
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
}

/// The kernel ends the program of `cmd` when the thread that starts it ends.
#[cfg(target_os = "linux")]
pub(super) fn ends_with_mindc(cmd: &mut Command) {
    use std::os::unix::process::CommandExt as _;
    let parent = std::process::id();
    // SAFETY: `prctl`, `getppid` and the error values are async-signal-safe.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(io::Error::last_os_error());
            }
            // `mindc` can have ended before the line above.
            if libc::getppid() as u32 != parent {
                return Err(io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
}

/// Start a small-stack thread that serves one pipe. On failure the closure --
/// and with it this end of the pipe -- is dropped, closing the pipe.
fn spawn_drain(which: &'static str, f: impl FnOnce() + Send + 'static) -> io::Result<()> {
    thread::Builder::new()
        .name(format!("native-compiler-{which}"))
        .stack_size(DRAIN_STACK)
        .spawn(f)
        .map(|_| ())
}

/// Wait at most `grace` for the child to exit, then SIGKILL and reap it.
fn reap_bounded(child: &mut Child, grace: Duration) -> Reaped {
    let deadline = Instant::now() + grace;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Reaped::Exited(status),
            Ok(None) if Instant::now() >= deadline => break,
            Ok(None) => thread::sleep(POLL_INTERVAL),
            Err(e) => return Reaped::WaitFailed(e),
        }
    }
    // `kill` on a child that exited in the meantime is harmless: it is still
    // unreaped, so its pid cannot have been reused.
    if let Err(e) = child.kill() {
        return Reaped::WaitFailed(e);
    }
    match child.wait() {
        Ok(status) => Reaped::KilledAfterGrace { grace, status },
        Err(e) => Reaped::WaitFailed(e),
    }
}

/// Read `r` to EOF, keeping the first `head_limit` bytes and the last
/// `tail_limit` bytes, and counting the bytes elided between them. Memory
/// stays bounded by the two limits however much the child writes.
fn drain_bounded(
    mut r: impl Read,
    head_limit: usize,
    tail_limit: usize,
) -> io::Result<BoundedCapture> {
    let mut head = Vec::new();
    let mut tail: VecDeque<u8> = VecDeque::new();
    let mut dropped = 0u64;
    let mut buf = [0u8; 8192];
    loop {
        let n = match r.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let to_head = n.min(head_limit - head.len());
        head.extend_from_slice(&buf[..to_head]);
        tail.extend(&buf[to_head..n]);
        if tail.len() > tail_limit {
            let excess = tail.len() - tail_limit;
            tail.drain(..excess);
            dropped += excess as u64;
        }
    }
    Ok(BoundedCapture {
        head,
        tail: tail.into(),
        dropped,
    })
}

#[cfg(all(test, unix))]
#[path = "child_tests.rs"]
mod tests;
