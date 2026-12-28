// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A time limit for one image. A machine that is too hot or too full can pause a test and its image
//! together. A clock counts that pause as time of the image, so a right program fails. This limit
//! counts only time in which the test runs too.
#![allow(dead_code)]

use std::io::Read;
use std::process::{Command, Output, Stdio};
use std::thread::{sleep, spawn};
use std::time::{Duration, Instant};

/// The pause between two looks at the image.
const LOOK: Duration = Duration::from_millis(5);
/// The most that one look takes from the limit: more between two looks is a pause of the test.
const MOST: Duration = Duration::from_millis(100);

/// The part of a limit that is left.
pub struct Awake(Duration);

impl Awake {
    pub fn new(limit: Duration) -> Self {
        Self(limit)
    }

    /// The limit after a look that came `since` the one before it, or `None` when nothing is left.
    pub fn after(self, since: Duration) -> Option<Self> {
        let left = self.0.checked_sub(since.min(MOST))?;
        (!left.is_zero()).then_some(Self(left))
    }
}

fn reader(from: impl Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
    let mut from = from;
    spawn(move || {
        let mut said = Vec::new();
        from.read_to_end(&mut said).expect("read the image");
        said
    })
}

/// What `command` gives when it ends inside of `limit`. `Err` holds what it wrote before it was
/// stopped at the limit.
pub fn output_within(command: &mut Command, limit: Duration) -> Result<Output, Output> {
    let command = command.stdin(Stdio::null());
    let command = command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().expect("start the image");
    let stdout = reader(child.stdout.take().expect("piped"));
    let stderr = reader(child.stderr.take().expect("piped"));
    let mut left = Some(Awake::new(limit));
    let mut last = Instant::now();
    let ended = loop {
        if let Some(status) = child.try_wait().expect("look at the image") {
            break Some(status);
        }
        let Some(awake) = left.take() else { break None };
        sleep(LOOK);
        left = awake.after(last.elapsed());
        last = Instant::now();
    };
    if ended.is_none() {
        child.kill().expect("stop the image");
    }
    let output = Output {
        status: child.wait().expect("the end of the image"),
        stdout: stdout.join().expect("stdout"),
        stderr: stderr.join().expect("stderr"),
    };
    match ended {
        Some(_) => Ok(output),
        None => Err(output),
    }
}
