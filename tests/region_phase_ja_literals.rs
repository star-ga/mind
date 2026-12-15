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

//! STRLIT-RODATA (C7) region tests: a String literal inside `region { }` is not tracked. Split out of
//! `region_phase_ja.rs` (a test file above 400 lines does not grow).

#![cfg(feature = "std-surface")]

use libmind::eval::lower_to_ir;
use libmind::ir::Instr;
use libmind::parser::parse;

// ---------------------------------------------------------------------------
// STRLIT-RODATA (C7) — a String literal inside `region { }` is NOT tracked.
// The region collector (`collect_alloc_ids`) keys on `Call __mind_alloc`; a
// ConstStr is not a Call, so its (read-only) handle never reaches the region
// free list. The second program is the positive control: a real allocation in
// the same region IS tracked, so an empty set from a dead collector cannot pass.
// ---------------------------------------------------------------------------

fn region_of(instrs: &[Instr]) -> Option<(&Vec<Instr>, &Vec<libmind::ir::ValueId>)> {
    for instr in instrs {
        match instr {
            Instr::Region {
                body, alloc_ids, ..
            } => return Some((body, alloc_ids)),
            Instr::FnDef { body, .. } => {
                if let Some(found) = region_of(body) {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

#[test]
fn lit_in_region_not_tracked() {
    let lit_only = parse(
        r#"
fn f() -> i64 {
    region {
        let s = "lit"
        1
    }
}
"#,
    )
    .expect("parse");
    let ir = lower_to_ir(&lit_only).expect("lowering");
    let (body, alloc_ids) = region_of(&ir.instrs).expect("a region");
    assert!(
        body.iter().any(|i| matches!(i, Instr::ConstStr { .. })),
        "the literal must lower to a ConstStr inside the region body"
    );
    assert!(
        alloc_ids.is_empty(),
        "a literal must not be tracked: {alloc_ids:?}"
    );

    let both = parse(
        r#"
fn g() -> i64 {
    region {
        let s = "lit"
        let p = __mind_alloc(16)
        1
    }
}
"#,
    )
    .expect("parse");
    let ir = lower_to_ir(&both).expect("lowering");
    let (body, alloc_ids) = region_of(&ir.instrs).expect("a region");
    assert!(
        !alloc_ids.is_empty(),
        "control: the real allocation must be tracked"
    );
    for id in alloc_ids {
        assert!(
            !body
                .iter()
                .any(|i| matches!(i, Instr::ConstStr { dst, .. } if dst == id)),
            "a ConstStr handle {id:?} reached the region free list"
        );
    }
}
