// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A tool that is a whole command of `mindc` (docs/mind-tools.md, "A tool that is a command").

use super::{Captured, Tool};
use crate::build::native_bridge::child;
use std::ffi::OsString;

impl Tool<'_> {
    /// Run the tool as the command: it has the streams and the current folder of `mindc`, and an
    /// empty environment. With `input` its stdin is a pipe with those bytes. The result is its exit status, 0, 1 or 2. Each other end is an error.
    ///
    /// It has no time limit: it can wait for a person at stdin, and it does the work of `mindc`.
    pub fn command(&self, args: &[OsString], input: Option<&[u8]>) -> Result<i32, String> {
        // A caller that ignores this signal would take the exit status of the tool away.
        #[cfg(unix)]
        // SAFETY: the default action of this signal is to do nothing, and no other code sets it.
        unsafe {
            libc::signal(libc::SIGCHLD, libc::SIG_DFL);
        }
        let started = self.starting(|path| {
            let mut cmd = std::process::Command::new(path);
            cmd.args(args).env_clear();
            #[cfg(target_os = "linux")]
            end_with_this_process(&mut cmd);
            if input.is_some() {
                cmd.stdin(std::process::Stdio::piped());
            }
            cmd.spawn()
        });
        let (mut child, image) = started.map_err(|why| self.not_started(&why))?;
        // A process that runs does not need the name of its file. So a kill of `mindc` from here
        // on leaves nothing in the temporary folder.
        drop(image);
        if let (Some(input), Some(mut pipe)) = (input, child.stdin.take()) {
            // A tool that ends before it read all has its own status and text.
            let _ = std::io::Write::write_all(&mut pipe, input);
        }
        let status = child.wait();
        if let Some(code @ 0..=2) = status.as_ref().ok().and_then(|s| s.code()) {
            return Ok(code);
        }
        let how = status.map_or_else(
            |e| format!("could not be reaped: {e}"),
            |status| child::describe_reaped(&child::Reaped::Exited(status)),
        );
        // A tool that cannot get its memory ends by a signal, or with status 70.
        Err(format!(
            "the MIND tool `{}` did not come to its end: it {how}. Its memory can have ended: it \
             needs about 1.2 GiB of address space (`ulimit -v`). Files that it did not reach are \
             not done. A file holds its old text or its new text in full, or its complete new text is \
             in the file `.NAME.fmt-keep` beside it",
            self.file
        ))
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

/// The kernel ends the tool when `mindc` ends. Without this a killed `mindc fmt` would go on to
/// write files.
#[cfg(target_os = "linux")]
fn end_with_this_process(cmd: &mut std::process::Command) {
    use std::os::unix::process::CommandExt as _;
    let parent = std::process::id();
    // SAFETY: `prctl`, `getppid` and the error value are async-signal-safe.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // `mindc` can have ended before the line above.
            if libc::getppid() as u32 != parent {
                return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
}
