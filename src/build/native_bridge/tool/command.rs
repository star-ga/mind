// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A tool that is a whole command of `mindc` (docs/mind-tools.md, "A tool that is a command").

use super::{COMMAND_SECONDS, COMMAND_SPACE, Captured, Tool};
use crate::build::native_bridge::child;
use std::ffi::OsString;
use std::process::Stdio;

/// A run of a command with no answer. With `is_stopped` the user ended it, so nothing else may
/// do its work.
#[derive(Debug, PartialEq)]
pub struct NoAnswer {
    pub why: String,
    pub is_stopped: bool,
}

/// Why the runtime of an image ended it with status 70: its line is the last one on stderr.
fn reason(run: &std::process::Output) -> String {
    let said = String::from_utf8_lossy(&run.stderr);
    let line = said.lines().last().and_then(|l| l.strip_prefix("error: "));
    let line = line.filter(|_| run.status.code() == Some(70));
    line.map_or(String::new(), |line| format!(" ({line})"))
}

/// Did a signal end the tool that a user sends to stop a command?
fn is_stop(status: std::process::ExitStatus) -> bool {
    #[cfg(unix)]
    if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(&status) {
        return [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGQUIT].contains(&signal);
    }
    let _ = status;
    false
}

impl Tool<'_> {
    /// Run the tool as the command: it has the current folder of `mindc`, an empty environment,
    /// and `input` as its stdin. The result is its exit status, 0, 1 or 2, and then its output is
    /// on the streams of `mindc`. So is that of a run that the user stopped. Each other run prints
    /// nothing: the formatter in Rust can do the whole run again, and its output is one piece.
    ///
    /// Its limit of time is the processor time that it uses, because it does the work of `mindc`.
    pub fn command(&self, args: &[OsString], input: &[u8]) -> Result<i32, NoAnswer> {
        // A caller that ignores this signal would take the exit status of the tool away.
        #[cfg(unix)]
        // SAFETY: the default action of this signal is to do nothing, and no other code sets it.
        unsafe {
            libc::signal(libc::SIGCHLD, libc::SIG_DFL);
        }
        let started = self.starting(|path| {
            let mut cmd = crate::project::child_env::command(path);
            cmd.args(args).env_clear();
            #[cfg(target_os = "linux")]
            hold(&mut cmd);
            cmd.stdin(Stdio::piped());
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
        });
        let (mut child, image) = started.map_err(|why| NoAnswer {
            why: self.not_started(&why),
            is_stopped: false,
        })?;
        // A process that runs does not need the name of its file. So a kill of `mindc` from here
        // on leaves nothing in the temporary folder.
        drop(image);
        if let Some(mut pipe) = child.stdin.take() {
            // A tool that ends before it read all has its own status and text.
            let _ = std::io::Write::write_all(&mut pipe, input);
        }
        // A tool that is not reaped can still run and write, so nothing else may.
        let run = child.wait_with_output().map_err(|e| NoAnswer {
            why: format!("the MIND tool `{}` could not be reaped: {e}", self.file),
            is_stopped: true,
        })?;
        if let Some(code @ 0..=2) = run.status.code() {
            return Ok(hand_on(&run, code));
        }
        let is_stopped = is_stop(run.status);
        if is_stopped {
            hand_on(&run, 1);
        }
        let how = child::describe_reaped(&child::Reaped::Exited(run.status));
        // A tool that cannot get its memory ends with status 70 and says so. SIGXCPU is the end of its
        // processor time.
        Err(NoAnswer {
            why: format!(
                "the MIND tool `{}` did not come to its end: it {how}{}. Its memory can have ended: \
                 it needs about 1.2 GiB of address space (`ulimit -v`) and gets at most {} GiB. It \
                 gets {COMMAND_SECONDS} s of processor time",
                self.file,
                reason(&run),
                COMMAND_SPACE >> 30
            ),
            is_stopped,
        })
    }

    /// Run the command once under the limits, with `input` as its stdin: its exit status 0 or 1,
    /// its stdout and its stderr.
    pub fn filter(
        &self,
        args: &[OsString],
        input: &[u8],
    ) -> Result<(i32, Vec<u8>, Vec<u8>), String> {
        let run = self
            .captured(args, input)
            .map_err(|why| self.not_started(&why))?;
        match run {
            Captured {
                code: Some(code @ 0..=1),
                stdout,
                stderr,
                ..
            } => Ok((code, stdout, stderr)),
            run => Err(self.not_started(&self.fault(&run))),
        }
    }

    fn not_started(&self, why: &str) -> String {
        format!("the MIND tool `{}` did no work: {why}", self.file)
    }
}

/// Print the output of a run that came to its end. An output that nobody gets is an error.
fn hand_on(run: &std::process::Output, code: i32) -> i32 {
    use std::io::Write as _;
    let mut out = std::io::stdout();
    let printed = out.write_all(&run.stdout).and_then(|()| out.flush());
    // There is no place left to report a stderr that is closed.
    let _ = std::io::stderr().write_all(&run.stderr);
    if let Err(e) = printed {
        eprintln!("error[fmt]: failed to write stdout: {e}");
        return 1;
    }
    code
}

/// The kernel ends the tool above its limits, and when `mindc` ends: without the second rule a
/// killed `mindc fmt` would go on to write files.
#[cfg(target_os = "linux")]
fn hold(cmd: &mut std::process::Command) {
    use std::os::unix::process::CommandExt as _;
    // SAFETY: `at_most` is async-signal-safe.
    unsafe {
        cmd.pre_exec(|| {
            super::at_most(libc::RLIMIT_AS as i32, COMMAND_SPACE)?;
            super::at_most(libc::RLIMIT_CPU as i32, COMMAND_SECONDS)?;
            Ok(())
        });
    }
    child::ends_with_mindc(cmd);
}
