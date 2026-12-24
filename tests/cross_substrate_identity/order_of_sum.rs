// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Strict f32 dot canaries for the blocks and the join of "Order of a sum": one
//! full block, one element more, two blocks, a length that is no multiple of 8,
//! and three blocks and one element. The reference is the recursion of the text.
//!
//! A failure names the computed hash of each canary, so one run on a machine
//! gives every line that `reference_hashes.toml` needs for it.

use super::*;

#[allow(dead_code)]
#[path = "../order_of_sum/reference.rs"]
mod reference;

const CANARIES: [(&str, usize); 5] = [
    ("dot-f32-v-4096", 4096),
    ("dot-f32-v-4097", 4097),
    ("dot-f32-v-8192", 8192),
    ("dot-f32-v-10007", 10007),
    ("dot-f32-v-12289", 12289),
];

#[test]
fn dot_f32_v_above_one_block_reproducibility_gate() {
    let Some(so) = build_dot_so() else {
        return; // toolchain shadowed — self-skip
    };
    let lib = unsafe { Library::new(so).expect("dlopen workload .so") };
    let dot: Symbol<DotFn> = unsafe { lib.get(b"dotf32").expect("dotf32 symbol") };
    let (substrate, mut lines, mut wrong) = (host_substrate(), Vec::new(), 0);
    for (id, len) in CANARIES {
        let (a, b) = make_pair_f32(len, 0xDEADBEEF);
        let run = || unsafe { dot(a.as_ptr() as i64, b.as_ptr() as i64, len as i64) };
        let products: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
        let bits = f32_from_packed(run()).to_bits();
        assert_eq!(
            bits,
            reference::sum(&products).to_bits(),
            "{id}: not the order"
        );
        assert_eq!(
            bits,
            f32_from_packed(run()).to_bits(),
            "{id}: two runs differ"
        );

        let computed = canonical_hash(bits as i64);
        if common::gate::bless_mode() {
            emit_bless(id, substrate, &computed);
            continue;
        }
        let expected = reference_hash(id, substrate);
        if expected.as_ref() == Some(&computed) {
            common::xsi_gate::record_measured(id);
        } else {
            wrong += 1;
        }
        lines.push(format!(
            "{id} {substrate} = \"{computed}\" (bits {bits:#010x}, committed: {})",
            expected.as_deref().unwrap_or("no line")
        ));
    }
    assert_eq!(
        wrong,
        0,
        "{wrong} strict-f32 canaries differ from the committed hash or have none. A hash is \
         committed only from a run on real hardware of its substrate. The computed hashes:\n{}",
        lines.join("\n")
    );
}
