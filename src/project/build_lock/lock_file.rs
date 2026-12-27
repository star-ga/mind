// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The build lock file: mode 0600, never opened through a link, and waited on with a notice, so
//! that no holder stalls a build unseen.

use std::fs::{self, File, OpenOptions};
use std::io;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// A build that waits this long on the build lock prints one stderr line.
pub(crate) const NOTICE_AFTER: Duration = Duration::from_secs(5);
/// A lock that only waits out a short holder gives up after this time.
pub(crate) const BRIEF_WAIT: Duration = Duration::from_secs(2);

/// Hold the build lock file at `path`. A file that other accounts can open (an older mindc made
/// it 0644) is replaced first, so a descriptor opened before then holds only the old inode.
pub(super) fn lock_project(path: &Path) -> io::Result<File> {
    loop {
        let (file, wide) = open_private(path)?;
        let held = if wide {
            replace(file, path)?
        } else {
            lock_waiting(&file, NOTICE_AFTER, notice_line(path))?;
            Some(file)
        };
        // A replacer can move a new file to `path` while this build waits.
        match held {
            Some(file) if same_file(&file, path)? => return Ok(file),
            _ => continue,
        }
    }
}

/// Move a new 0600 file over `old` at `path` and hold it, or `None` when another build replaced
/// `old` first. Replacers take turns on one side file, so two builds never hold two lock files.
fn replace(old: File, path: &Path) -> io::Result<Option<File>> {
    // Wait out a short holder of the old file (an older mindc), and no more.
    try_lock_for(&old, BRIEF_WAIT)?;
    let side_path = path.with_extension("lock.new");
    let (side, wide) = open_private(&side_path)?;
    if wide {
        let note = format!("refusing {}: others can open it", side_path.display());
        return Err(io::Error::other(note));
    }
    lock_waiting(&side, NOTICE_AFTER, notice_line(&side_path))?;
    if !same_file(&side, &side_path)? {
        return Ok(None); // the side file that this build waited on is at `path` now
    }
    if !same_file(&old, path)? {
        fs::remove_file(&side_path)?;
        return Ok(None);
    }
    fs::rename(&side_path, path)?;
    Ok(Some(side))
}

/// Open or make the file at `path` with mode 0600, never through a link, and tell whether a group
/// or other mode bit lets another account open it (and so hold a lock on it). The mode is a rule of
/// a Unix host; on Windows the file has the access list of its folder, and the answer is `false`.
fn open_private(path: &Path) -> io::Result<(File, bool)> {
    crate::build::atomic_publish::clear_link(path)?;
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    let file = options.open(path)?;
    #[cfg(unix)]
    let wide = file.metadata()?.mode() & 0o077 != 0;
    #[cfg(not(unix))]
    let wide = false;
    Ok((file, wide))
}

/// True when `path`, not followed if it is a link, names the file that `file` has open.
fn same_file(file: &File, path: &Path) -> io::Result<bool> {
    let (held, named) = match fs::symlink_metadata(path) {
        Ok(named) => (file.metadata()?, named),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    // shortcut: no inode compare off unix (no lock file is replaced there); add one when it is
    #[cfg(not(unix))]
    return Ok(held.is_file() && named.is_file());
    #[cfg(unix)]
    Ok(held.dev() == named.dev() && held.ino() == named.ino())
}

/// Take an exclusive `flock` on `file` for as long as it takes. The wait blocks in the kernel, so
/// `/proc/locks` lists the waiter, and `on_notice` runs once on a helper thread if `notice` passes.
pub(crate) fn lock_waiting(
    file: &File,
    notice: Duration,
    on_notice: impl FnOnce() + Send + 'static,
) -> io::Result<()> {
    if try_lock_for(file, Duration::ZERO)? {
        return Ok(());
    }
    let (done, wait) = mpsc::channel::<()>();
    thread::Builder::new().spawn(move || {
        if let Err(mpsc::RecvTimeoutError::Timeout) = wait.recv_timeout(notice) {
            on_notice();
        }
    })?;
    // Qualified trait call preserves the declared Rust 1.85 MSRV.
    let locked = fs2::FileExt::lock_exclusive(file);
    drop(done);
    locked
}

/// Try an exclusive `flock` on `file` until `limit` has passed; `Ok(false)` (not locked) then.
pub(crate) fn try_lock_for(file: &File, limit: Duration) -> io::Result<bool> {
    let start = Instant::now();
    loop {
        match fs2::FileExt::try_lock_exclusive(file) {
            Ok(()) => return Ok(true),
            Err(e) if e.raw_os_error() == fs2::lock_contended_error().raw_os_error() => {}
            Err(e) => return Err(e),
        }
        if start.elapsed() >= limit {
            return Ok(false);
        }
        thread::sleep(Duration::from_millis(50));
    }
}

/// The stderr line of a build that waits on `path`.
fn notice_line(path: &Path) -> impl FnOnce() + Send + 'static {
    let shown = path.display().to_string();
    move || eprintln!("mindc: waiting for the lock on {shown} (another process holds it)")
}
