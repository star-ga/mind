// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The place that the image of a tool starts from (docs/mind-tools.md, "Where an image starts").
//!
//! On Linux an ELF image goes into a sealed file in memory, so no folder is necessary. When the
//! system refuses that, or has no `/proc`, the image goes into the temporary folder under the
//! rules of the compiler seeds. The memory file is sealed before it starts, so no write can change it;
//! its bytes are not read back. A file in the folder is read back and compared with its pin.

use crate::build::native_bridge::seed;
use std::path::{Path, PathBuf};

/// The image as a file that can start. It is removed when this value is dropped.
pub(super) enum Image {
    /// The descriptor holds the memory file open; `path` names it through `/proc`.
    #[cfg(target_os = "linux")]
    Memory {
        _file: std::fs::File,
        path: PathBuf,
    },
    Folder(seed::CompilerElf),
}

impl Image {
    pub(super) fn path(&self) -> &Path {
        match self {
            #[cfg(target_os = "linux")]
            Self::Memory { path, .. } => path,
            Self::Folder(elf) => &elf.path,
        }
    }

    pub(super) fn is_memory(&self) -> bool {
        !matches!(self, Self::Folder(_))
    }

    /// The image in memory, or else in the temporary folder. The error names both reasons.
    pub(super) fn open(bytes: &[u8]) -> Result<Self, String> {
        let memory = in_memory(bytes);
        match memory {
            Ok(image) => Ok(image),
            Err(why) => Self::in_folder(bytes).map_err(|e| format!("{e} (not from memory: {why})")),
        }
    }

    pub(super) fn in_folder(bytes: &[u8]) -> Result<Self, String> {
        seed::unpacked(bytes).map(Self::Folder)
    }
}

/// `MFD_EXEC`: a kernel from 6.3 on can be set to make memory files with no execute permission
/// without it. An older kernel answers `EINVAL` to a flag that it does not know.
#[cfg(target_os = "linux")]
const EXEC: libc::c_uint = 0x10;

#[cfg(target_os = "linux")]
fn memory_file(flags: libc::c_uint) -> std::io::Result<std::fs::File> {
    use std::os::fd::FromRawFd as _;
    let flags = flags | libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING;
    // SAFETY: the name is a C string, and a result of 0 or more is a new descriptor of ours. The
    // system call, not the libc function, so that an older C library can link `mindc`.
    unsafe {
        let fd = libc::syscall(libc::SYS_memfd_create, c"mind-tool".as_ptr(), flags);
        match libc::c_int::try_from(fd) {
            Ok(fd) if fd >= 0 => Ok(std::fs::File::from_raw_fd(fd)),
            _ => Err(std::io::Error::last_os_error()),
        }
    }
}

/// Only an ELF image starts from a file that is closed at the start of a program.
#[cfg(target_os = "linux")]
fn in_memory(bytes: &[u8]) -> Result<Image, String> {
    use std::io::Write as _;
    use std::os::fd::AsRawFd as _;
    if !bytes.starts_with(b"\x7fELF") {
        return Err("it is not an ELF image".to_string());
    }
    let say = |e: std::io::Error| e.to_string();
    let mut file = match memory_file(EXEC) {
        Err(e) if e.raw_os_error() == Some(libc::EINVAL) => memory_file(0),
        file => file,
    }
    .map_err(say)?;
    file.write_all(bytes).map_err(say)?;
    let seals = libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;
    // SAFETY: the descriptor is open, and this call takes one integer.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } != 0 {
        return Err(say(std::io::Error::last_os_error()));
    }
    let path = PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()));
    std::fs::metadata(&path).map_err(|e| format!("no `/proc`: {e}"))?;
    Ok(Image::Memory { _file: file, path })
}

#[cfg(not(target_os = "linux"))]
fn in_memory(_: &[u8]) -> Result<Image, String> {
    Err("this system has no memory files".to_string())
}
