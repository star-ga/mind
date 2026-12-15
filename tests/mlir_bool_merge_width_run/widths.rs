// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The SSA-width checker of `mlir_bool_merge_width_run`: every operand
//! annotation in the emitted MLIR text must equal the type of its definition.

use std::collections::HashMap;

/// The type a defining line gives its result, for the ops this check models.
fn result_type(rhs: &str) -> Option<String> {
    let op = rhs.split_whitespace().next()?;
    if op.starts_with("arith.cmp") {
        return Some("i1".to_string());
    }
    if !(op.starts_with("arith.") || op == "func.call") {
        return None;
    }
    let tail = &rhs[rhs.rfind(" : ")? + 3..];
    if let Some(i) = tail.rfind(" to ") {
        return Some(tail[i + 4..].trim().to_string());
    }
    if let Some(i) = tail.rfind("-> ") {
        return Some(tail[i + 3..].trim().to_string());
    }
    Some(tail.trim().to_string())
}

/// `%a, %b : T1, T2` (block arguments, call operands) as (value, type) pairs.
fn pairs(args: &str, types: &str) -> Vec<(String, String)> {
    let vals = args.split(',').map(|s| s.trim().to_string());
    let tys = types.split(',').map(|s| s.trim().to_string());
    vals.zip(tys).filter(|(v, _)| v.starts_with('%')).collect()
}

/// Every operand annotation must equal the type of its definition. Returns the
/// number of uses checked and the list of faults.
pub fn check_ssa_widths(text: &str) -> (usize, Vec<String>) {
    // SSA names are per function (`%2` is a parameter in one and a result in the next).
    let mut chunks: Vec<String> = Vec::new();
    for l in text.lines() {
        if l.trim().starts_with("func.func") || chunks.is_empty() {
            chunks.push(String::new());
        }
        let last = chunks.len() - 1;
        chunks[last].push_str(l);
        chunks[last].push('\n');
    }
    let (mut checked, mut faults) = (0, Vec::new());
    for c in &chunks {
        let (n, f) = check_function(c);
        checked += n;
        faults.extend(f);
    }
    (checked, faults)
}

fn check_function(text: &str) -> (usize, Vec<String>) {
    let mut def: HashMap<String, String> = HashMap::new();
    for raw in text.lines() {
        let l = raw.trim();
        if l.starts_with("func.func") || l.starts_with('^') {
            let (Some(o), Some(c)) = (l.find('('), l.find(')')) else {
                continue;
            };
            for p in l[o + 1..c].split(',') {
                if let Some((n, t)) = p.split_once(':') {
                    def.insert(n.trim().to_string(), t.trim().to_string());
                }
            }
        } else if let Some((lhs, rhs)) = l.split_once(" = ") {
            if lhs.starts_with('%') && !lhs.contains(',') {
                if let Some(t) = result_type(rhs) {
                    def.insert(lhs.to_string(), t);
                }
            }
        }
    }
    let mut uses: Vec<(String, String, String)> = Vec::new(); // (line, value, annotated type)
    for raw in text.lines() {
        let l = raw.trim();
        let rhs = l.split_once(" = ").map(|(_, r)| r).unwrap_or(l);
        let op = rhs.split_whitespace().next().unwrap_or("");
        if op == "cf.br" {
            if let (Some(o), Some(c)) = (rhs.find('('), rhs.rfind(')')) {
                if let Some((a, t)) = rhs[o + 1..c].split_once(" : ") {
                    for (v, ty) in pairs(a, t) {
                        uses.push((l.to_string(), v, ty));
                    }
                }
            }
        } else if op == "return" {
            if let Some((v, t)) = rhs["return".len()..].split_once(" : ") {
                if v.trim().starts_with('%') {
                    uses.push((l.to_string(), v.trim().to_string(), t.trim().to_string()));
                }
            }
        } else if op == "func.call" {
            if let (Some(o), Some(c)) = (rhs.find('('), rhs.find(") :")) {
                let sig = &rhs[c + 3..];
                if let (Some(so), Some(sc)) = (sig.find('('), sig.find(')')) {
                    for (v, ty) in pairs(&rhs[o + 1..c], &sig[so + 1..sc]) {
                        uses.push((l.to_string(), v, ty));
                    }
                }
            }
        } else if op.starts_with("arith.") && op != "arith.constant" {
            let Some(i) = rhs.rfind(" : ") else { continue };
            let (operands, tail) = (&rhs[op.len()..i], &rhs[i + 3..]);
            let ops: Vec<String> = operands
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| s.starts_with('%'))
                .collect();
            let ty = match tail.find(" to ") {
                Some(j) => tail[..j].trim(),
                None => tail.trim(),
            };
            for v in ops {
                uses.push((l.to_string(), v, ty.to_string()));
            }
        }
    }
    let mut faults = Vec::new();
    let mut checked = 0;
    for (line, v, ty) in uses {
        if let Some(d) = def.get(&v) {
            checked += 1;
            if *d != ty {
                faults.push(format!("{v} is {d} but `{line}` reads it as {ty}"));
            }
        }
    }
    (checked, faults)
}
