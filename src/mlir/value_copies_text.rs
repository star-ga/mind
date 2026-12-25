// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! What [`super`] reads out of a line of MLIR text.

use std::collections::{HashMap, HashSet};

/// Each `^label` of a branch, with the text behind it.
pub(super) fn targets(branch: &str) -> impl Iterator<Item = (&str, &str)> {
    branch.split('^').skip(1).map(|t| {
        let end = t.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
        t.split_at(end.unwrap_or(t.len()))
    })
}

/// Every name the buffer of one of `from` can get to.
pub(super) fn reach<'a>(
    moves: &HashMap<&str, Vec<&'a str>>,
    from: Vec<&'a str>,
) -> HashSet<&'a str> {
    let (mut seen, mut todo) = (HashSet::new(), from);
    while let Some(v) = todo.pop() {
        if seen.insert(v) {
            todo.extend(moves.get(v).into_iter().flatten());
        }
    }
    seen
}

/// Every `%name` of `text` with its byte offset.
pub(super) fn names(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.match_indices('%').map(|(at, _)| {
        let rest = &text[at + 1..];
        let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || "_$.-".contains(c)));
        (at, &text[at..at + 1 + end.unwrap_or(rest.len())])
    })
}

/// `text` without a trailing `loc(...)`.
pub(super) fn without_loc(text: &str) -> &str {
    match text.rfind(" loc(") {
        Some(at) if text.ends_with(')') => &text[..at],
        _ => text,
    }
}
