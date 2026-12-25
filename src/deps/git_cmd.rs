// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The one way `deps` runs `git`: only the transports that `address::transports` names (no
//! `git-remote-<name>` helper chosen by a URL), no terminal prompt, and a wall-clock cap.
//! MIND replacement: the RFC 0008 pure-MIND dependency orchestrator.

use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};

/// Longest one git command may run before it is killed.
const GIT_TIMEOUT: Duration = Duration::from_secs(600);
const POLL: Duration = Duration::from_millis(20);

/// Run `git <args>` for the dependency at `url` (in `cwd` when given) under the transport rule
/// and the time cap.
pub(super) fn run_git(url: &str, args: &[&str], cwd: Option<&Path>) -> Result<Output> {
    let mut cmd = crate::project::child_env::command("git");
    cmd.args(args)
        .env("GIT_ALLOW_PROTOCOL", super::address::transports(url))
        .env("GIT_TERMINAL_PROMPT", "0");
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let label = format!("git {}", args.first().copied().unwrap_or(""));
    run_capped(cmd, GIT_TIMEOUT).with_context(|| label)
}

/// Spawn `cmd` with piped output; kill it once `timeout` has passed.
fn run_capped(mut cmd: Command, timeout: Duration) -> Result<Output> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let (out, err) = (drain(child.stdout.take()), drain(child.stderr.take()));
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if start.elapsed() > timeout {
            kill(&mut child);
            // A grandchild may still hold the pipes: the drain threads are left to end alone.
            return Err(anyhow!("timed out after {} s", timeout.as_secs()));
        }
        std::thread::sleep(POLL);
    };
    let join = |h: JoinHandle<Vec<u8>>| h.join().unwrap_or_default();
    Ok(Output {
        status,
        stdout: join(out),
        stderr: join(err),
    })
}

fn drain<R: Read + Send + 'static>(pipe: Option<R>) -> JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut pipe) = pipe {
            let _ = pipe.read_to_end(&mut buf); // keep the bytes read before an error
        }
        buf
    })
}

fn kill(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_command_past_its_cap_is_killed_and_reported() {
        let mut cmd = crate::project::child_env::command("sleep");
        cmd.arg("30");
        let t0 = Instant::now();
        let err = run_capped(cmd, Duration::from_millis(200)).unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err:#}");
        assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
        let mut ok = crate::project::child_env::command("sh");
        ok.args(["-c", "echo out; echo err >&2"]);
        let out = run_capped(ok, Duration::from_secs(30)).unwrap();
        assert!(out.status.success() && out.stdout == b"out\n" && out.stderr == b"err\n");
    }

    #[test]
    fn git_gets_the_transport_rule_and_no_prompt() {
        for url in ["poc::anything", "http::anything", "ftp://localhost/r"] {
            let out = run_git(url, &["ls-remote", url], None).unwrap();
            let text = String::from_utf8_lossy(&out.stderr);
            let refused = !out.status.success() && text.contains("not allowed");
            assert!(refused, "{url}: {text}");
        }
    }
}
