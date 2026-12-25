// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A mic@3 artifact that names more symbolic dimensions than the global string
//! interner holds is refused; its dimensions never decode silently as `?`.
//! Its own test binary: the interner is process-global and this test fills it.

#![cfg(feature = "std-surface")]

use libmind::ir::compact::parse_mic3;

fn uleb(mut n: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (n & 0x7f) as u8;
        n >>= 7;
        if n == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

#[test]
fn symbolic_dims_past_the_interner_cap_are_a_parse_error() {
    let names: u64 = 100_050;
    let mut b = b"MIC3".to_vec();
    b.push(2);
    uleb(names, &mut b);
    for i in 0..names {
        let s = format!("sym{i:06}");
        uleb(s.len() as u64, &mut b);
        b.extend_from_slice(s.as_bytes());
    }
    b.extend_from_slice(&[1, 0, 1]); // next_id 1, no exports, 1 instruction
    b.extend_from_slice(&[0x03, 0x00, 0x02]); // ConstTensor %0, f32
    uleb(names, &mut b);
    for i in 0..names {
        b.push(1); // symbolic dim
        uleb(i, &mut b);
    }
    b.push(0); // no fill
    b.extend_from_slice(&[0, 0, 0]);
    let parsed = parse_mic3(&b);
    assert!(
        parsed.is_err(),
        "{names} distinct symbolic dims decoded without an error"
    );
}
