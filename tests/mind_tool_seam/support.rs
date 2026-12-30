// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the seam tests share: a build, a pin row, a script in the place of an image.

// A shell script stands in as an image here.
#![cfg(unix)]

use libmind::build::native_bridge::tool::{Answer, Tool};
use sha2::Digest as _;
use std::path::Path;
use std::process::Command;
use std::sync::{Mutex, MutexGuard};

pub const MINDC: &str = env!("CARGO_BIN_EXE_mindc");
pub const ROOT: &str = env!("CARGO_MANIFEST_DIR");

/// One test at a time: a `fork` in another thread while an image is open for writing makes
/// its `execve` fail with ETXTBSY.
pub fn alone() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn row(file: &str, image: &[u8]) -> String {
    let sha: String = sha2::Sha256::digest(image)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("{file}\t{}\t{sha}\n", image.len())
}

/// Build `source` natively in a new folder.
pub fn build(source: &str) -> Vec<u8> {
    build_with(source, "")
}

/// The same with the memory layout and the level of a stored image, as docs/mind-tools.md says: the
/// `Mind.toml` of this repository asks for `optimize = "release"`.
#[cfg(feature = "cross-module-imports")]
pub fn build_stored(source: &str) -> Vec<u8> {
    build_with(source, " --native-profile bounded --release")
}

fn build_with(source: &str, profile: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("tool.mind"), source).expect("write the source");
    let args = format!("build tool.mind --backend native{profile} --out tool.elf");
    let out = Command::new(MINDC)
        .args(args.split(' '))
        .current_dir(dir.path())
        .output()
        .expect("start mindc");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::read(dir.path().join("tool.elf")).expect("the image")
}

pub fn tool_source(name: &str) -> String {
    std::fs::read_to_string(Path::new(ROOT).join("tools/mind").join(name)).expect("a tool source")
}

/// Run a shell script as the image of a tool, pinned by its own row.
pub fn script(text: &str, seconds: u32, answer_bytes: u64) -> Result<Answer, String> {
    let image = format!("#!/bin/sh\n{text}\n");
    let manifest = row("script", image.as_bytes());
    let tool = Tool {
        file: "script",
        image: image.as_bytes(),
        manifest: &manifest,
        seconds,
        answer_bytes,
    };
    tool.run(&[b"arg"], &[(b"p", &[b'x'; 1 << 20])])
}

/// The records of `body`. A cut body panics.
pub fn records(mut body: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    while let Some((len, rest)) = body.split_first_chunk::<8>() {
        let (record, tail) = rest.split_at(u64::from_le_bytes(*len) as usize);
        out.push(record);
        body = tail;
    }
    out
}

/// The process that `cmd` starts, and each one after it, cannot make a memory file: the kernel
/// answers `EPERM`. So its images start from the temporary folder.
pub fn refuse_memory(cmd: &mut Command) {
    use std::os::unix::process::CommandExt as _;
    let step = |code: u32, jt: u8, k: u32| libc::sock_filter {
        code: code as u16,
        jt,
        jf: 0,
        k,
    };
    let mut filter = [
        // The number of the call; `memfd_create`? then the error, else allowed.
        step(libc::BPF_LD | libc::BPF_W | libc::BPF_ABS, 0, 0),
        step(
            libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K,
            1,
            libc::SYS_memfd_create as u32,
        ),
        step(libc::BPF_RET | libc::BPF_K, 0, libc::SECCOMP_RET_ALLOW),
        step(
            libc::BPF_RET | libc::BPF_K,
            0,
            libc::SECCOMP_RET_ERRNO | libc::EPERM as u32,
        ),
    ];
    // SAFETY: `prctl` is async-signal-safe, and the filter lives in the closure.
    unsafe {
        cmd.pre_exec(move || {
            let program = libc::sock_fprog {
                len: filter.len() as u16,
                filter: filter.as_mut_ptr(),
            };
            let mode = libc::SECCOMP_MODE_FILTER;
            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0
                || libc::prctl(libc::PR_SET_SECCOMP, mode, &program) != 0
            {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

/// The header that says how the stack is mapped. An image has it one time, for read and write.
pub const PT_GNU_STACK: u32 = 0x6474_e551;

/// The type and the flags of each program header, with the place of the header.
pub fn segments(image: &[u8]) -> impl Iterator<Item = (usize, u32, u32)> + '_ {
    let word = move |at: usize| u32::from_le_bytes(image[at..at + 4].try_into().expect("4 bytes"));
    let headers = usize::from(u16::from_le_bytes([image[56], image[57]]));
    let places = (0..headers).map(|i| 64 + 56 * i);
    places.map(move |at| (at, word(at), word(at + 4)))
}
