// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The compiler beside the checks of the host.
//!
//! The text for the compiler stands when the sources are resolved and the forms are written out:
//! before the type check, the lane fence and the closure check. With two processors the compiler
//! starts there. Its image stays in memory, and nothing of the run is printed or used before the
//! host is through with its checks. [`Early::take`] then stands where the compiler started before:
//! it gives the run back only for the same bytes and a normal end. In each other case the early run
//! is ended and the compiler runs in the order of one processor, so the messages, their order and
//! the status are the same.
//!
//! No early run outlives `mindc`: each `process::exit` ends it and waits for it, and the kernel
//! ends it when `mindc` is killed. An embedded seed starts from memory, so no file can stay.

use super::child;
use super::seed::{self, override_notice};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// `off` gives the order of one processor.
const SWITCH: &str = "MINDC_NATIVE_BESIDE";

/// How long an exit waits for the end of a run that was sent SIGKILL.
const END_WAIT: Duration = Duration::from_secs(5);

/// The early run of this process, as its thread and an exit see it.
struct Lane {
    /// The exit came first: nothing starts any more.
    stop: bool,
    /// The run is over, or there is none.
    over: bool,
    /// Names the process also after its end, so a signal can never reach another one.
    process: Option<std::os::fd::OwnedFd>,
}

static LANE: Mutex<Lane> = Mutex::new(Lane {
    stop: false,
    over: true,
    process: None,
});
static OVER: Condvar = Condvar::new();

fn lane() -> MutexGuard<'static, Lane> {
    LANE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// End the early run, if one is there, and wait until it is reaped.
extern "C" fn end() {
    let mut lane = lane();
    lane.stop = true;
    if let Some(process) = &lane.process {
        kill(process);
    }
    let waiting = OVER.wait_timeout_while(lane, END_WAIT, |lane| !lane.over);
    drop(waiting.unwrap_or_else(PoisonError::into_inner));
}

/// The run and the ELF path text, with the notice of an override that was not printed yet.
struct Ran {
    run: child::ChildRun,
    elf: String,
    notice: Option<String>,
}

/// A compiler that works beside the host.
pub(super) struct Early {
    image: Arc<Vec<u8>>,
    thread: std::thread::JoinHandle<Option<Ran>>,
}

/// Start the compiler on `image` when a second processor may be used. `None` is the order of one.
pub(super) fn start(image: impl FnOnce() -> Vec<u8>, bounded: bool) -> Option<Early> {
    let processors = std::thread::available_parallelism().map_or(1, |n| n.get());
    if processors < 2 || std::env::var_os(SWITCH).is_some_and(|v| v == "off") {
        return None;
    }
    static HOOK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // SAFETY: `end` takes nothing, returns nothing and does not unwind.
    if !HOOK.get_or_init(|| unsafe { libc::atexit(end) } == 0) {
        return None;
    }
    let image = Arc::new(image());
    let sent = Arc::clone(&image);
    lane().over = false;
    let thread = std::thread::Builder::new()
        .name("native-compiler".to_string())
        .spawn(move || {
            let _over = Over;
            run(&sent, bounded)
        });
    match thread {
        Ok(thread) => Some(Early { image, thread }),
        Err(_) => {
            drop(Over);
            None
        }
    }
}

/// Dropped at the end of the thread, also by a panic: an exit that waits goes on.
struct Over;

impl Drop for Over {
    fn drop(&mut self) {
        let mut lane = lane();
        lane.over = true;
        lane.process = None;
        OVER.notify_all();
    }
}

/// One run with no word on stderr. `None`: the compiler did not start or did not end by itself.
fn run(image: &[u8], bounded: bool) -> Option<Ran> {
    let substituted = std::env::var_os(seed::OVERRIDE).is_some();
    let gate = crate::project::toolchain_pin::native_host_gate;
    if gate(std::env::consts::ARCH, std::env::consts::OS, substituted).is_some() {
        return None;
    }
    let (found, notice) = seed::for_early_run(bounded)?;
    let mut command = crate::project::child_env::command(found.path());
    child::ends_with_mindc(&mut command);
    let process = {
        let mut lane = lane();
        if lane.stop {
            return None;
        }
        let mut process = child::spawn_piped(command).ok()?;
        match open_process(process.id()) {
            Some(handle) => lane.process = Some(handle),
            None => {
                let _ = process.kill();
                let _ = process.wait();
                return None;
            }
        }
        process
    };
    let run = child::supervise(process, image, child::REAP_GRACE, u64::MAX, None);
    let by_itself = matches!(&run.reaped, child::Reaped::Exited(s) if s.code().is_some());
    let elf = found.path().display().to_string();
    (by_itself && run.failure.is_none()).then_some(Ran { run, elf, notice })
}

impl Early {
    /// The run, when it had exactly the bytes of `image`; else it is ended.
    pub(super) fn take(self, image: &[u8]) -> Option<(child::ChildRun, String)> {
        if self.image[..] != *image {
            end();
            lane().stop = false;
            return None;
        }
        let ran = self.thread.join().ok().flatten()?;
        if let Some(line) = ran.notice {
            override_notice::tell(seed::OVERRIDE, line);
        }
        Some((ran.run, ran.elf))
    }
}

/// A handle of the child `id`, which is not reaped yet.
fn open_process(id: u32) -> Option<std::os::fd::OwnedFd> {
    use std::os::fd::FromRawFd as _;
    // SAFETY: a result of 0 or more is a new descriptor of ours (Linux 5.3 and later).
    unsafe {
        let fd = libc::syscall(libc::SYS_pidfd_open, id as libc::pid_t, 0);
        let fd = libc::c_int::try_from(fd).ok().filter(|fd| *fd >= 0)?;
        Some(std::os::fd::OwnedFd::from_raw_fd(fd))
    }
}

fn kill(process: &std::os::fd::OwnedFd) {
    use std::os::fd::AsRawFd as _;
    let none = std::ptr::null::<libc::siginfo_t>();
    // SAFETY: the descriptor is open. A process that has ended answers ESRCH.
    unsafe {
        libc::syscall(
            libc::SYS_pidfd_send_signal,
            process.as_raw_fd(),
            libc::SIGKILL,
            none,
            0,
        );
    }
}
