// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! One request line of bounded size for the MAP server.

use std::io::{BufRead, Read};

/// Read one line. At most `cap + 1` bytes are kept: the rest of a longer line is
/// read and dropped, so a line with no end cannot fill memory. `None` at the end
/// of input, on a read error, and on a line within the cap that is not UTF-8
/// (as `BufRead::lines` ends there). The line end (`\n` or `\r\n`) is removed.
pub(crate) fn read_capped_line(r: &mut impl BufRead, cap: usize) -> Option<String> {
    let mut buf = Vec::new();
    if r.by_ref()
        .take(cap as u64 + 1)
        .read_until(b'\n', &mut buf)
        .ok()?
        == 0
    {
        return None;
    }
    if buf.len() > cap && buf.last() != Some(&b'\n') {
        let mut rest = Vec::new();
        loop {
            rest.clear();
            let read = r.by_ref().take(1 << 16).read_until(b'\n', &mut rest).ok()?;
            if read == 0 || rest.last() == Some(&b'\n') {
                break;
            }
        }
        return Some(String::from_utf8_lossy(&buf).into_owned());
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
    }
    String::from_utf8(buf).ok()
}
