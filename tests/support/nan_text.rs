// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Reads emitted MLIR text for float bits that leave without the NaN step.
//! A register counts by the operations that make it, never by its name.

#![allow(dead_code)] // Each test file uses a part of it.

use std::collections::BTreeMap;

type Made<'a> = BTreeMap<&'a str, &'a str>;

/// The raw bits that the step of `reg` reads: `reg` is a selection of the
/// canonical NaN for `(bits & !sign) > infinity`, on integers, with the
/// constants of its width. `None` when `reg` is anything else.
fn raw_of<'a>(reg: &str, made: &Made<'a>) -> Option<&'a str> {
    let (operands, types) = made
        .get(reg)?
        .strip_prefix("arith.select ")?
        .split_once(" : ")?;
    let int = types.rsplit(", ").next()?;
    let mut operands = operands.split(", ");
    let (test, nan, bits) = (operands.next()?, operands.next()?, operands.next()?);
    let [sign_off, infinity, canonical] = match int.contains("i64") {
        true => [i64::MAX as u64, 0x7FF0 << 48, 0x7FF8 << 48],
        false => [i32::MAX as u64, 0x7F80 << 16, 0x7FC0 << 16],
    };
    let constant = |reg: &str, value: u64| {
        let value = match int.starts_with("vector") {
            true => format!("dense<{value}>"),
            false => value.to_string(),
        };
        made.get(reg) == Some(&format!("arith.constant {value} : {int}").as_str())
    };
    let (low, inf) = made
        .get(test)?
        .strip_prefix("arith.cmpi ugt, ")?
        .strip_suffix(&format!(" : {int}"))?
        .split_once(", ")?;
    let mask = made
        .get(low)?
        .strip_prefix(&format!("arith.andi {bits}, "))?
        .strip_suffix(&format!(" : {int}"))?;
    let good = constant(mask, sign_off) && constant(inf, infinity) && constant(nan, canonical);
    good.then_some(bits)
}

/// A float register whose bits are canonical.
fn canonical(reg: &str, made: &Made) -> bool {
    let Some(by) = made.get(reg) else {
        return false;
    };
    if let Some(value) = by.strip_prefix("arith.constant ") {
        return !value.starts_with("0x")
            || value == "0x7FF8000000000000 : f64"
            || value == "0x7FC00000 : f32";
    }
    if by.starts_with("arith.sitofp") || by.starts_with("arith.uitofp") {
        return true;
    }
    let Some((source, types)) = by
        .strip_prefix("arith.bitcast ")
        .and_then(|b| b.split_once(" : "))
    else {
        return false;
    };
    match types {
        // A cast to the same type: its own operand is looked at in its line.
        "f64 to f64" | "f32 to f32" => true,
        _ => raw_of(source, made).is_some(),
    }
}

/// `reg` is the array `value` with each element canonical, and `value` is only read:
/// a new array when an element changes (`arith.cmpi ne` of its raw bits and of the
/// bits behind the step, over all elements), else `value` itself.
/// The `tensor.yield` of the new array is looked at in its own line.
fn array_result(reg: &str, lines: &[&str], made: &Made) -> bool {
    let Some(at) = lines
        .iter()
        .position(|l| l.starts_with(&format!("{reg} = scf.if ")))
    else {
        return false;
    };
    let mut given = lines[at..]
        .iter()
        .filter_map(|l| l.strip_prefix("scf.yield ")?.split_once(" : "));
    let (Some((new, _)), Some((value, ty))) = (given.next(), given.next()) else {
        return false;
    };
    let copies = made.get(new).is_some_and(|by| {
        by.starts_with("tensor.generate") && lines.contains(&format!("}} : {ty}").as_str())
    });
    // From the condition through each loop to the accumulated comparison.
    let mut test = made[reg]["scf.if ".len()..].split(' ').next().unwrap();
    let mut from = 0;
    while let Some(open) = lines[from..]
        .iter()
        .position(|l| l.starts_with(&format!("{test} = scf.for ")))
    {
        from += open + 1;
        let depth = |l: &&&str| l.starts_with("scf.yield ");
        let loops = lines[from..]
            .iter()
            .take_while(|l| !l.starts_with("scf.yield "))
            .filter(|l| l.contains(" = scf.for "))
            .count();
        let Some(end) = lines[from..].iter().filter(depth).nth(loops) else {
            return false;
        };
        test = end["scf.yield ".len()..].split(' ').next().unwrap();
    }
    let compared = || {
        let (_, changed) = made
            .get(test)?
            .strip_prefix("arith.ori ")?
            .split_once(", ")?;
        let pair = made
            .get(changed.strip_suffix(" : i1")?)?
            .strip_prefix("arith.cmpi ne, ")?;
        let (raw, fixed) = pair.split_once(" : ")?.0.split_once(", ")?;
        let item = made.get(raw)?.strip_prefix("arith.bitcast ")?;
        let read = made.get(item.split(' ').next()?)?;
        let whole = read.starts_with(&format!("tensor.extract {value}["));
        (whole && raw_of(fixed, made) == Some(raw)).then_some(())
    };
    from > 0 && copies && compared().is_some()
}

fn is_float(ty: &str) -> bool {
    let elem = ty.trim_end_matches('>').rsplit(['x', '<', ' ']).next();
    matches!(elem, Some("f32" | "f64"))
}

/// Every operation that shows, stores or passes on float bits without the step,
/// one line for each. Counts what it looked at.
pub fn check(mlir: &str, seen: &mut BTreeMap<&'static str, usize>) -> Vec<String> {
    let mut faults = Vec::new();
    let mut function = Vec::new();
    for line in mlir.lines().map(str::trim) {
        if line.contains("func.func") || line.starts_with("llvm.func") {
            check_function(&function, seen, &mut faults);
            function.clear();
        }
        function.push(line);
    }
    check_function(&function, seen, &mut faults);
    faults
}

/// A part of an f32 sum of `src/mlir/f32_sum.rs`. It is internal, its floats stay in
/// registers and on its own stack, and the call in the kernel takes the step.
fn part_of_a_sum(head: &str) -> bool {
    let name = head.strip_prefix("llvm.func internal @__mind_f32_");
    let part = name.and_then(|n| n.split('(').next()?.split_once('_'));
    matches!(part, Some(("dot" | "l1", "block" | "join" | "sum")))
}

fn check_function(
    lines: &[&str],
    seen: &mut BTreeMap<&'static str, usize>,
    faults: &mut Vec<String>,
) {
    if lines.first().is_some_and(|head| part_of_a_sum(head)) {
        return;
    }
    let text = lines.join("\n") + "\n";
    let uses = |reg: &str| {
        let named = |rest: &str| !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_');
        text.split(reg).skip(1).filter(|rest| named(rest)).count()
    };
    let made: Made = lines.iter().filter_map(|l| l.split_once(" = ")).collect();
    // Raw bits that go into a step and nowhere else: the definition, the mask, the
    // selection, and the comparison with the bits behind the step.
    let stepped: Vec<&str> = made
        .keys()
        .filter_map(|reg| Some((*reg, raw_of(reg, &made)?)))
        .filter(|(reg, bits)| {
            let compared = format!("arith.cmpi ne, {bits}, {reg} : ");
            let compared = made.values().filter(|by| by.starts_with(&compared)).count();
            uses(bits) == 3 + compared
        })
        .map(|(_, bits)| bits)
        .collect();
    let mut look = |what: &'static str, line: &str, ok: bool| {
        *seen.entry(what).or_default() += 1;
        if !ok {
            faults.push(format!("{what}: {line}"));
        }
    };
    for line in lines {
        let (name, op) = line.split_once(" = ").unwrap_or(("", line));
        let operand = op.split_whitespace().nth(1).unwrap_or("");
        let operand = operand.trim_end_matches(',');
        if let Some((_, types)) = op
            .strip_prefix("arith.bitcast ")
            .and_then(|b| b.split_once(" : "))
        {
            let (from, to) = types.split_once(" to ").expect("bitcast");
            match (is_float(from), is_float(to)) {
                // `%vm_d`: the absolute value inside a kernel, a register of its loop.
                (true, false) => look(
                    "float to bits",
                    line,
                    stepped.contains(&name)
                        || canonical(operand, &made)
                        || name.starts_with("%vm_d"),
                ),
                (false, true) => look(
                    "bits to float",
                    line,
                    raw_of(operand, &made).is_some() || name.starts_with("%vm_ab"),
                ),
                (true, true) => look("same type", line, canonical(operand, &made)),
                _ => {}
            }
        } else if op.starts_with("arith.truncf") || op.starts_with("arith.extf") {
            let register = ["%nanr_", "%extcut_", "%ca", "%nret"];
            look("width", line, register.iter().any(|r| name.starts_with(r)));
        } else if op.starts_with("llvm.store") {
            let ty = op.strip_suffix(", !llvm.ptr").expect("store");
            look("store", line, !is_float(ty.rsplit(" : ").next().unwrap()));
        } else if op.starts_with("tensor.insert") {
            if is_float(op) {
                look("array store", line, canonical(operand, &made));
            }
        } else if (op.starts_with("linalg.yield") || op.starts_with("tensor.yield")) && is_float(op)
        {
            look("tensor element", line, canonical(operand, &made));
        } else if let Some((_, fill)) = op.split_once("linalg.fill ins(") {
            let (value, ty) = fill.split_once(" : ").expect("fill");
            if is_float(ty.split(')').next().unwrap()) {
                look("tensor fill", line, canonical(value, &made));
            }
        } else if let Some((values, types)) =
            op.strip_prefix("return ").and_then(|r| r.split_once(" : "))
        {
            for (value, ty) in values.split(", ").zip(types.split(", ")) {
                if is_float(ty) && ty.starts_with("tensor") {
                    let by = array_result(value, lines, &made);
                    look("array result", line, by);
                } else if is_float(ty) {
                    look("result", line, canonical(value, &made));
                }
            }
        } else if let Some((_, call)) = op.split_once("llvm.call ") {
            let args = call
                .split_once('(')
                .and_then(|(_, r)| r.split_once(") : ("))
                .expect("call");
            let types = args.1.split(") ->").next().unwrap();
            for (arg, ty) in args.0.split(", ").zip(types.split(", ")) {
                if is_float(ty) {
                    look("external argument", line, canonical(arg, &made));
                }
            }
            if op.ends_with("-> f64") || op.ends_with("-> f32") {
                // The result has one use: the bits that go into its step.
                let ok = made.iter().any(|(bits, by)| {
                    by.contains(&format!("cast {name} : f")) && stepped.contains(bits)
                });
                look("external result", line, ok && uses(name) == 2);
            }
        }
    }
}
