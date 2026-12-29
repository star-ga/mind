// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The seam by which `mindc` runs a tool that is written in MIND (docs/mind-tools.md).
//!
//! The native image of a tool is embedded, as the compiler seeds are. A file of it in a folder
//! starts only when its size and SHA-256 equal its row in `tools/mind/MANIFEST.txt`. The request goes to
//! stdin and the answer comes from stdout, under the supervisor of the compiler child.
//! Each failure is an error text, with no partial answer. Only `mindc fmt` then goes on, with the
//! formatter in Rust.

use super::{child, outcome, seed};
use crate::project::toolchain_pin::native_host_gate;
use std::env::consts::{ARCH, OS};
use std::ffi::OsString;
use std::time::Duration;

mod command;
pub use command::NoAnswer;
pub(super) mod image;
use image::Image;

/// The most address space of a run with a request, and of a run as the command: `RLIMIT_AS`. An
/// image has 768 MiB in its arena and maps more memory on demand, so only the kernel ends its growth.
const REQUEST_SPACE: u64 = 1280 << 20;
const COMMAND_SPACE: u64 = 4 << 30;

/// The most processor time of a run as the command. A wait for a person at stdin costs none.
const COMMAND_SECONDS: u64 = 600;

/// The native image of one tool, the manifest that pins it in the row `file`, and what one
/// run under limits may use besides `REQUEST_SPACE`.
pub struct Tool<'a> {
    pub file: &'a str,
    pub image: &'a [u8],
    pub manifest: &'a str,
    pub seconds: u32,
    pub answer_bytes: u64,
}

/// `lint::trailing_whitespace` (tools/mind/trailing_whitespace.mind).
pub const TRAILING_WHITESPACE: Tool<'static> = Tool {
    file: "trailing_whitespace.elf",
    image: include_bytes!("../../../tools/mind/trailing_whitespace.elf"),
    manifest: include_str!("../../../tools/mind/MANIFEST.txt"),
    seconds: 120,
    answer_bytes: 256 << 20,
};

/// `mindc fmt` (tools/fmt). It is a whole command: it reads and writes the files itself.
pub const FMT: Tool<'static> = Tool {
    file: "fmt.elf",
    image: include_bytes!("../../../tools/mind/fmt.elf"),
    manifest: include_str!("../../../tools/mind/MANIFEST.txt"),
    seconds: 120,
    answer_bytes: 256 << 20,
};

/// A complete answer: the verdict of the tool, and its records (see [`push`]).
#[derive(Debug)]
pub struct Answer {
    pub status: i64,
    pub body: Vec<u8>,
}

/// Append one record: its length as a little-endian u64, then its bytes.
pub fn push(out: &mut Vec<u8>, record: &[u8]) {
    out.extend_from_slice(&(record.len() as u64).to_le_bytes());
    out.extend_from_slice(record);
}

/// Is `body` a list of whole records, with no byte after the last one?
fn whole_records(mut body: &[u8]) -> bool {
    while let Some((len, rest)) = body.split_first_chunk::<8>() {
        let len = usize::try_from(u64::from_le_bytes(*len));
        let Some(tail) = len.ok().and_then(|len| rest.get(len..)) else {
            return false;
        };
        body = tail;
    }
    body.is_empty()
}

/// `"MINDANS1"`, the size of the records, the status word, the records, and no more.
fn parse(answer: &[u8]) -> Option<Answer> {
    let (size, rest) = answer.strip_prefix(b"MINDANS1")?.split_first_chunk::<8>()?;
    let (status, body) = rest.split_first_chunk::<8>()?;
    let whole = u64::from_le_bytes(*size) == body.len() as u64 && whole_records(body);
    whole.then(|| Answer {
        status: i64::from_le_bytes(*status),
        body: body.to_vec(),
    })
}

/// Lower the limit `what` of this process to `most`; a lower one stays. The kernel ends the process
/// one step above. Each call is async-signal-safe.
#[cfg(unix)]
fn at_most(what: i32, most: u64) -> std::io::Result<()> {
    // SAFETY: `now` lives over both calls, and each reads or writes one `rlimit`.
    unsafe {
        let mut now: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(what as _, &mut now) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        now.rlim_cur = now.rlim_cur.min(most as _);
        now.rlim_max = now.rlim_max.min((most + 1) as _);
        match libc::setrlimit(what as _, &now) {
            0 => Ok(()),
            _ => Err(std::io::Error::last_os_error()),
        }
    }
}

impl Tool<'_> {
    /// Run the tool once on `args` and on the `(path, source)` pairs of `files`.
    pub fn run(&self, args: &[&[u8]], files: &[(&[u8], &[u8])]) -> Result<Answer, String> {
        let mut body = Vec::new();
        args.iter().for_each(|arg| push(&mut body, arg));
        for (path, source) in files {
            push(&mut body, path);
            push(&mut body, source);
        }
        let mut request = b"MINDREQ1".to_vec();
        request.extend_from_slice(&(body.len() as u64).to_le_bytes());
        request.extend_from_slice(&(args.len() as u64).to_le_bytes());
        request.append(&mut body);
        self.start(&request)
            .map_err(|why| format!("the MIND tool `{}` gave no answer: {why}", self.file))
    }

    fn start(&self, request: &[u8]) -> Result<Answer, String> {
        let run = self.captured(&[], request)?;
        if run.code != Some(0) || !run.stderr.is_empty() {
            return Err(self.fault(&run));
        }
        parse(&run.stdout).ok_or_else(|| "the answer is broken".to_string())
    }

    /// The image, when this host can run it.
    fn hosted(&self) -> Result<&[u8], String> {
        match native_host_gate(ARCH, OS, false) {
            Some(refusal) => Err(refusal),
            None => Ok(self.image),
        }
    }

    /// Is the file at `path`, which is about to start, the image that the manifest pins? Only a
    /// file in a folder is checked. The bytes of a sealed memory file come from `mindc` itself
    /// and nothing can change them, so a hash there would only cost time.
    fn pins(&self, path: &std::path::Path) -> Result<(), String> {
        let found = std::fs::read(path)
            .map_err(|e| format!("cannot read back '{}': {e}", path.display()))?;
        let sha = seed::sha256_hex(&found);
        let row = format!("{}\t{}\t{sha}", self.file, found.len());
        if !self.manifest.lines().any(|line| line == row) {
            return Err(format!("the manifest does not pin this image ({row})"));
        }
        Ok(())
    }

    /// Start the image with `run`. A start from memory that the system refuses is tried once
    /// more from the temporary folder.
    fn starting<T>(
        &self,
        mut run: impl FnMut(&std::path::Path) -> std::io::Result<T>,
    ) -> Result<(T, Image), String> {
        let bytes = self.hosted()?;
        let image = Image::open(bytes)?;
        let image = if image.is_memory() {
            let refused = match run(image.path()) {
                Ok(done) => return Ok((done, image)),
                Err(e) => e,
            };
            Image::in_folder(bytes).map_err(|e| format!("{e} (not from memory: {refused})"))?
        } else {
            image
        };
        self.pins(image.path())?;
        let done = run(image.path()).map_err(|e| format!("cannot start it: {e}"))?;
        Ok((done, image))
    }

    /// The command of one run under the limits.
    fn limited(&self, path: &std::path::Path, args: &[OsString]) -> std::process::Command {
        let mut cmd = crate::project::child_env::command(path);
        cmd.args(args).env_clear();
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            let seconds = self.seconds;
            // SAFETY: the calls are async-signal-safe and the set is initialized before its use.
            // The timer survives `execve`, so the kernel ends a tool that sleeps, loops or never
            // reads its request. An ignored or blocked signal would survive too.
            unsafe {
                cmd.pre_exec(move || {
                    libc::signal(libc::SIGALRM, libc::SIG_DFL);
                    let mut alarm: libc::sigset_t = std::mem::zeroed();
                    libc::sigemptyset(&mut alarm);
                    libc::sigaddset(&mut alarm, libc::SIGALRM);
                    libc::sigprocmask(libc::SIG_UNBLOCK, &alarm, std::ptr::null_mut());
                    libc::alarm(seconds);
                    at_most(libc::RLIMIT_AS as i32, REQUEST_SPACE)
                });
            }
        }
        cmd
    }

    /// One run under the limits, with `input` as its stdin.
    fn captured(&self, args: &[OsString], input: &[u8]) -> Result<Captured, String> {
        // One second after the kernel: this ends a tool that is stopped, which no timer reaches.
        let limit = Duration::from_secs(u64::from(self.seconds) + 1);
        let (run, _image) = self.starting(|path| {
            let cmd = self.limited(path, args);
            outcome::run_piped(cmd, input, self.answer_bytes + 1, Some(limit))
        })?;
        let stdout = run.stdout.unwrap_or_default();
        if stdout.len() as u64 > self.answer_bytes {
            return Err(format!("more than {} bytes", self.answer_bytes));
        }
        let text = run.stderr.map(|c| [c.head, c.tail].concat());
        let broken = run.failure.is_some();
        Ok(Captured {
            code: match &run.reaped {
                child::Reaped::Exited(status) if !broken => status.code(),
                _ => None,
            },
            stdout,
            stderr: text.unwrap_or_else(|| b"(stderr is not available)".to_vec()),
            broken,
            reaped: run.reaped,
        })
    }

    /// The text for a run that gave no answer.
    fn fault(&self, run: &Captured) -> String {
        let pipe = if run.broken { "broke a pipe and " } else { "" };
        let how = match &run.reaped {
            child::Reaped::KilledAfterGrace { .. } => "did not end, so mindc ended it".into(),
            reaped => child::describe_reaped(reaped),
        };
        format!(
            "it {pipe}{how} (limit {} s) {}",
            self.seconds,
            String::from_utf8_lossy(&run.stderr).trim_end()
        )
    }
}

/// What a run under the limits gave. `code` is its exit status, or `None` when a signal ended it
/// or a pipe to it broke.
struct Captured {
    code: Option<i32>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    broken: bool,
    reaped: child::Reaped,
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::{FMT, Image};

    #[test]
    fn a_wrong_byte_in_the_file_of_the_folder_is_refused() {
        let image = Image::in_folder(FMT.image).expect("a folder");
        FMT.pins(image.path()).expect("the stored image");
        let mut bytes = std::fs::read(image.path()).expect("read");
        bytes[FMT.image.len() / 2] ^= 1;
        std::fs::write(image.path(), &bytes).expect("write");
        let why = FMT.pins(image.path()).expect_err("one byte differs");
        assert!(why.contains("does not pin this image"), "{why}");
    }
}
