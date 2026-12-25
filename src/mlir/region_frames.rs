// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The frames of the `region` blocks that are open around the code, on each way out of a region.
//!
//! The runtime keeps a stack of at most 64 frames. A `return`, a `break` or a `continue` in a
//! region jumps over the end of the region, so one exit call stands before the jump for each
//! frame that the jump leaves. Each call ends the innermost frame.

use super::loop_names::wide;
use super::{LoweringContext, MlirLowerError, ValueId, current, fmt_block_args};

impl LoweringContext {
    /// Ends every open frame above the first `keep`.
    pub(super) fn end_frames(&mut self, keep: usize) {
        for _ in keep..self.open_regions {
            self.emit_line("    func.call @__mind_region_exit() : () -> i64");
        }
    }

    /// `break` (`to` = "after") or `continue` (`to` = "header"): ends the frames of the regions
    /// inside the loop, then branches to the innermost loop. Each loop-carried variable goes on
    /// with its value of now, by name from `live`; without one, the loop init, which
    /// `substitute_ids` maps to the block argument of this iteration.
    pub(super) fn jump_in_a_loop(
        &mut self,
        instr_index: usize,
        to: &str,
        live: &[(String, ValueId)],
    ) -> Result<(), MlirLowerError> {
        let frame = self.loop_stack.last().cloned().ok_or_else(|| {
            let op = "break/continue outside a loop".to_string();
            MlirLowerError::UnsupportedOp { instr_index, op }
        })?;
        let args: Vec<String> = frame
            .carried
            .iter()
            .map(|slot| {
                let value = live.iter().find(|(name, _)| *name == slot.name);
                let id = value.map_or(ValueId(slot.init), |(_, id)| *id);
                current(&self.loop_stack, Some(&slot.name), id)
            })
            .collect();
        let args: Vec<String> = args.into_iter().map(|v| wide(self, v)).collect();
        let arg_pass = fmt_block_args(&args);
        self.end_frames(frame.regions);
        // A jump ends its MLIR block: the body lowering emits nothing behind it.
        self.emit_line(&format!("    cf.br ^while_{to}_{}{arg_pass}", frame.lbl));
        Ok(())
    }
}
