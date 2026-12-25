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

//! The copies that keep an array a value when `one-shot-bufferize` gives it a
//! buffer.
//!
//! WHY. The pass stores in place unless it finds a reader of the old value.
//! When that old value is a BLOCK ARGUMENT (a parameter, the array after an
//! `if`, the array a loop carries) it takes every store in ANOTHER block for
//! one that ran before the value existed, and reports no conflict:
//!
//! ```text
//! let mut w: [i64; 2] = a; if c > 0 { w[0] = 5; } return a[0] * 10 + w[0];
//! ```
//!
//! stored into `a`. The text it gets is right, so the copies are written into
//! that text, between the two stages of [`crate::mlir::staged_opt`].
//!
//! THE RULE. A store destroys the buffer of its operand, and a move (a branch
//! operand, `arith.select`, a call that may return its argument) lets two names
//! share one. So a value is copied
//!
//! 1. before a store into it, when it is read afterwards;
//! 2. before a move, when it is read afterwards and a store in place reaches
//!    one of the two names;
//! 3. before a `return`, when it may be the buffer of a constant and some
//!    function of the module stores into the result of a call: nothing may
//!    write a constant. Without such a store nothing changes and nothing is
//!    allocated.
//!
//! The caller owns a parameter, so a parameter counts as read afterwards
//! everywhere: no function stores into the array of its caller, and its header
//! says so (`bufferization.access`), so that the pass copies nothing at a call.
//! A loop that only updates its own array matches neither line: no copy.
//!
//! WHICH COPY. The buffer of a parameter has a run-time stride, and
//! `memref.copy` from such a buffer becomes a call of a runtime routine that no
//! MIND program links. Its copy is a `linalg.copy`, which the pipeline lowers to
//! a loop. Every other value gets the `alloc_tensor copy` the pass itself writes.

use std::collections::{HashMap, HashSet};

#[path = "value_copies_text.rs"]
mod text;
use text::{names, reach, targets, without_loc};

/// Where a value loses its buffer or shares it.
#[derive(PartialEq, Clone, Copy)]
enum Kind {
    /// `tensor.insert .. into %v`.
    Store,
    /// An operand of a branch to the block with this number.
    Edge(usize),
    /// An operand of `arith.select` or of a call: the result may be its buffer.
    Alias,
    /// An operand of `return`: the caller gets the buffer.
    Return,
    /// The result of a call. It is never copied where it is made.
    Made,
}

struct Site<'a> {
    line: usize,
    /// Byte offset of the operand in its line.
    at: usize,
    value: &'a str,
    ty: &'a str,
    /// The name that holds the buffer afterwards.
    to: &'a str,
    kind: Kind,
}

/// The lines `first..end` of a function body, without the label.
struct Block<'a> {
    label: &'a str,
    args: Vec<&'a str>,
    first: usize,
    end: usize,
}

/// `mlir` with every copy the rule asks for; `mlir` itself when nothing stores.
pub fn insert_value_copies(mlir: &str) -> String {
    if !mlir.contains(" = tensor.insert ") {
        return mlir.to_string();
    }
    match copy_module(mlir, false) {
        (_, true) => copy_module(mlir, true).0,
        (out, false) => out,
    }
}

/// The module with its copies, and whether a store goes into what a call made.
fn copy_module(mlir: &str, returns: bool) -> (String, bool) {
    let lines: Vec<&str> = mlir.split_inclusive('\n').collect();
    let mut out = String::with_capacity(mlir.len());
    let (mut n, mut next, mut writes) = (0, 0, false);
    while n < lines.len() {
        let header = lines[n];
        n += 1;
        if !header.trim().starts_with("func.func ") || !header.trim().ends_with('{') {
            out.push_str(header);
            continue;
        }
        // The closing brace and the labels stand in the column of the header.
        let margin = &header[..header.len() - header.trim_start().len()];
        let close = format!("{margin}}}");
        let len = lines[n..].iter().position(|l| l.starts_with(&close));
        let body = &lines[n..n + len.unwrap_or(0)];
        out.push_str(&read_only_params(header));
        writes |= function_copies(header, margin, body, returns, &mut next, &mut out);
        n += body.len();
    }
    (out, writes)
}

/// `header` with the attribute "read, never written" on each tensor parameter.
fn read_only_params(header: &str) -> String {
    let (mut out, mut rest) = (String::new(), header);
    while let Some(at) = rest.find(": tensor<") {
        let end = rest[at..].find('>').map_or(rest.len(), |n| at + n + 1);
        out.push_str(&rest[..end]);
        out.push_str(" {bufferization.access = \"read\"}");
        rest = &rest[end..];
    }
    out + rest
}

/// Append `body` to `out`, each copy on a line of its own before its user.
fn function_copies<'a>(
    header: &'a str,
    margin: &str,
    body: &[&'a str],
    returns: bool,
    next: &mut usize,
    out: &mut String,
) -> bool {
    let blocks = blocks(margin, body);
    let mut sites = Vec::new();
    for (line, text) in body.iter().enumerate() {
        line_sites(line, text, &blocks, &mut sites);
    }
    let params: Vec<&str> = names(header).map(|(_, v)| v).collect();
    let constants: HashSet<&str> = body
        .iter()
        .filter_map(|l| l.split_once(" = arith.constant dense<"))
        .map(|(result, _)| result.trim())
        .collect();
    let owned = |v: &str| !params.contains(&v) && !constants.contains(v);
    let late = read_later(&blocks, body, &sites, owned);

    // A store that gets a copy leaves its operand alone: it hands no buffer on.
    let mut moves: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut in_place: Vec<&str> = Vec::new();
    for (s, late) in sites.iter().zip(&late) {
        if s.kind == Kind::Store {
            if *late {
                continue;
            }
            in_place.push(s.value);
        }
        moves.entry(s.value).or_default().push(s.to);
    }
    // The names that may be a constant. A store never hands its result one.
    let mut shares: HashMap<&str, Vec<&str>> = HashMap::new();
    for s in sites.iter().filter(|s| s.kind != Kind::Store) {
        shares.entry(s.value).or_default().push(s.to);
    }
    let fixed = reach(&shares, constants.iter().copied().collect());
    let made = sites
        .iter()
        .filter(|s| s.kind == Kind::Made)
        .map(|s| s.value);
    let made = reach(&moves, made.collect());
    let writes = in_place.iter().any(|v| made.contains(v));
    let stored = |s: &Site<'_>| {
        let shared = reach(&moves, vec![s.value, s.to]);
        in_place.iter().any(|v| shared.contains(v))
    };
    // Buffers that may come from a caller, or through a call from a parameter.
    let calls = sites.iter().filter(|s| s.kind == Kind::Alias).map(|s| s.to);
    let strided = reach(&moves, params.iter().copied().chain(calls).collect());

    let mut n = 0;
    for (line, text) in body.iter().enumerate() {
        let (mut done, mut user) = (0, String::new());
        while n < sites.len() && sites[n].line == line {
            let (s, late) = (&sites[n], late[n]);
            n += 1;
            // The pass knows that a constant is read-only and copies it itself; the
            // result of a call has a run-time stride, so there it can not.
            let by_pass = constants.contains(s.value) && s.kind != Kind::Alias;
            let skip = !late || by_pass || (s.kind != Kind::Store && !stored(s));
            if match s.kind {
                Kind::Return => !(returns && fixed.contains(s.value)),
                Kind::Made => true,
                _ => skip,
            } {
                continue;
            }
            let (new, v, ty) = (format!("%vcopy{next}"), s.value, s.ty);
            *next += 1;
            out.push_str(&if strided.contains(v) {
                format!(
                    "    {new}_to = bufferization.alloc_tensor() : {ty}\n    \
                     {new} = linalg.copy ins({v} : {ty}) outs({new}_to : {ty}) -> {ty}\n"
                )
            } else {
                format!("    {new} = bufferization.alloc_tensor() copy({v}) : {ty}\n")
            });
            user.push_str(&text[done..s.at]);
            user.push_str(&new);
            done = s.at + v.len();
        }
        out.push_str(&user);
        out.push_str(&text[done..]);
    }
    writes
}

/// For each site: is its value read after it? A value the function does not own
/// always is.
fn read_later<'a>(
    blocks: &[Block<'a>],
    body: &[&'a str],
    sites: &[Site<'a>],
    owned: impl Fn(&str) -> bool,
) -> Vec<bool> {
    let tracked: HashSet<&str> = sites.iter().map(|s| s.value).collect();
    // The last line that names a value, for each block.
    let mut last: Vec<HashMap<&str, usize>> = Vec::new();
    // The values a block or a later one reads and that an earlier one defines.
    let mut live: Vec<HashSet<&str>> = Vec::new();
    let mut defs: Vec<HashSet<&str>> = Vec::new();
    for b in blocks {
        let (mut used, mut def) = (HashMap::new(), HashSet::new());
        def.extend(&b.args);
        for (n, line) in body.iter().enumerate().take(b.end).skip(b.first) {
            let op = line.split_once(" = ");
            let op = op.filter(|(result, _)| result.trim_start().starts_with('%'));
            let (result, op) = op.unwrap_or(("", line));
            def.insert(result.trim());
            let read = names(op).map(|(_, v)| v);
            used.extend(read.filter(|v| tracked.contains(v)).map(|v| (v, n)));
        }
        live.push(used.keys().filter(|v| !def.contains(*v)).copied().collect());
        last.push(used);
        defs.push(def);
    }
    let next: Vec<Vec<usize>> = blocks.iter().map(|b| successors(b, body, blocks)).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..blocks.len()).rev() {
            for &t in &next[b] {
                let more: Vec<&str> = live[t].difference(&defs[b]).copied().collect();
                for v in more {
                    changed |= live[b].insert(v);
                }
            }
        }
    }
    let one = |(n, s): (usize, &Site<'_>)| {
        // The same value two times on one edge: the block gets two names for it.
        let twin = |o: &&Site<'_>| o.line == s.line && o.kind == s.kind;
        let mut twins = sites[n + 1..].iter().take_while(twin);
        !owned(s.value)
            || twins.any(|o| o.value == s.value)
            || if let Kind::Edge(to) = s.kind {
                live[to].contains(s.value)
            } else {
                let b = blocks.partition_point(|b| b.end <= s.line);
                last[b].get(s.value).is_some_and(|n| *n > s.line)
                    || next[b].iter().any(|t| live[*t].contains(s.value))
            }
    };
    sites.iter().enumerate().map(one).collect()
}

/// The blocks of a function body in text order.
fn blocks<'a>(margin: &str, body: &[&'a str]) -> Vec<Block<'a>> {
    let label = format!("{margin}^");
    let starts = (0..body.len()).filter(|n| body[*n].starts_with(&label));
    let mut out = vec![Block {
        label: "",
        args: Vec::new(),
        first: 0,
        end: body.len(),
    }];
    for n in starts {
        out.last_mut().expect("the entry block").end = n;
        let head = body[n].trim_start();
        out.push(Block {
            label: &head[1..head.find(['(', ':']).unwrap_or(head.len())],
            args: names(head).map(|(_, v)| v).collect(),
            first: n + 1,
            end: body.len(),
        });
    }
    out
}

/// The sites of one line.
fn line_sites<'a>(line: usize, text: &'a str, blocks: &[Block<'a>], out: &mut Vec<Site<'a>>) {
    let base = text.as_ptr() as usize;
    let mut push = |part: &'a str, (at, value): (usize, &'a str), ty, to, kind| {
        let at = part.as_ptr() as usize - base + at;
        out.push(Site {
            line,
            at,
            value,
            ty,
            to,
            kind,
        });
    };
    let bare = without_loc(text.trim_end());
    if bare.trim_start().starts_with("cf.") {
        for (label, rest) in targets(bare) {
            let to = blocks.iter().position(|b| b.label == label);
            let list = rest.strip_prefix('(').and_then(|r| r.split_once(')'));
            let (Some(to), Some((list, _))) = (to, list) else {
                continue;
            };
            let (values, types) = list.split_once(" : ").unwrap_or((list, ""));
            let typed = names(values).zip(types.split(", ")).zip(&blocks[to].args);
            for ((name, ty), arg) in typed.filter(|((_, ty), _)| ty.starts_with("tensor<")) {
                push(values, name, ty, *arg, Kind::Edge(to));
            }
        }
        return;
    }
    if let Some(op) = bare.trim_start().strip_prefix("return ") {
        let (values, types) = op.split_once(" : ").unwrap_or((op, ""));
        let typed = names(values).zip(types.split(", "));
        for (name, ty) in typed.filter(|(_, ty)| ty.starts_with("tensor<")) {
            push(values, name, ty, name.1, Kind::Return);
        }
        return;
    }
    let Some((result, op)) = bare.split_once(" = ") else {
        return;
    };
    let Some((operands, ty)) = op.rsplit_once(" : ") else {
        return;
    };
    let result = result.trim();
    if let Some(insert) = operands.strip_prefix("tensor.insert ") {
        let dest = insert.split_once(" into ").map_or("", |(_, dest)| dest);
        for name in names(dest).take(1) {
            push(dest, name, ty, result, Kind::Store);
        }
    } else if operands.starts_with("arith.select ") && ty.starts_with("tensor<") {
        for name in names(operands).skip(1) {
            push(operands, name, ty, result, Kind::Alias);
        }
    } else if operands.starts_with("call") && ty.contains(") -> tensor<") {
        if operands.starts_with("call @") {
            let types = ty[1..].split(") -> ").next().unwrap_or("").split(", ");
            for (name, ty) in names(operands).zip(types) {
                if ty.starts_with("tensor<") {
                    push(operands, name, ty, result, Kind::Alias);
                }
            }
        }
        for name in names(bare).take(1) {
            push(bare, name, ty, result, Kind::Made);
        }
    }
}

/// The blocks that the branch at the end of `block` names.
fn successors(block: &Block<'_>, body: &[&str], blocks: &[Block<'_>]) -> Vec<usize> {
    let last = body[block.first..block.end].last().unwrap_or(&"");
    targets(last)
        .filter_map(|(label, _)| blocks.iter().position(|b| b.label == label))
        .collect()
}

#[cfg(test)]
#[path = "value_copies_tests.rs"]
mod tests;
