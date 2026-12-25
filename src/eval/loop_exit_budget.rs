// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Compile budget for the `break` / `continue` live snapshots.
//!
//! Each loop exit records every binding in scope, so the recorded total is
//! (bindings x loop exits): quadratic in the source size. One lowering
//! invocation may record at most [`LOOP_EXIT_LIVE_LIMIT`] bindings in total.
//! A larger program gets a coded refusal before the snapshot is allocated.
//! The examples and standard-library files that lower on their own record at
//! most 18 (measured when the limit was set), far below the limit.

use std::collections::HashMap;

use super::MaterializationRefusal;
use crate::eval::lower::LoweringContext;
use crate::ir::ValueId;

/// Most loop-exit snapshot bindings one lowering invocation records (about
/// 50 MB of names and value ids at the limit).
pub(crate) const LOOP_EXIT_LIVE_LIMIT: u64 = 1_000_000;

impl LoweringContext {
    /// The name-sorted snapshot of `env` for one loop exit, charged to the
    /// budget. Empty once the invocation is refused: its IR is then discarded.
    /// Generic over the hasher, so lowering's Fx-hashed env passes as it is.
    pub(crate) fn loop_exit_snapshot<S>(
        &mut self,
        env: &HashMap<String, ValueId, S>,
    ) -> Vec<(String, ValueId)> {
        if !self.charge_loop_exit_live(env.len()) {
            return Vec::new();
        }
        let mut live: Vec<(String, ValueId)> = env.iter().map(|(k, v)| (k.clone(), *v)).collect();
        live.sort_by(|a, b| a.0.cmp(&b.0));
        live
    }

    /// Charge `bindings` names. `false` means the invocation is refused.
    fn charge_loop_exit_live(&mut self, bindings: usize) -> bool {
        if self.refusal.is_some() {
            return false;
        }
        let attempted = u64::try_from(bindings)
            .ok()
            .and_then(|n| self.budget.loop_exit_live.checked_add(n));
        match attempted {
            Some(total) if total <= LOOP_EXIT_LIVE_LIMIT => {
                self.budget.loop_exit_live = total;
                true
            }
            Some(total) => {
                self.refusal = Some(MaterializationRefusal::LoopExitLiveLimit {
                    attempted: total,
                    limit: LOOP_EXIT_LIVE_LIMIT,
                });
                false
            }
            None => {
                self.refusal = Some(MaterializationRefusal::CounterOverflow);
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_limit_is_inclusive_and_the_first_charge_over_it_refuses() {
        let mut context = LoweringContext::new(Default::default());
        assert!(context.charge_loop_exit_live(LOOP_EXIT_LIVE_LIMIT as usize));
        assert!(!context.charge_loop_exit_live(1));
        assert!(matches!(
            context.refusal,
            Some(MaterializationRefusal::LoopExitLiveLimit { attempted, .. })
                if attempted == LOOP_EXIT_LIVE_LIMIT + 1
        ));
        let env = HashMap::from([("a".to_string(), ValueId(0))]);
        assert!(
            context.loop_exit_snapshot(&env).is_empty(),
            "refused stays refused"
        );
    }

    #[test]
    fn the_snapshot_is_sorted_by_name() {
        let mut context = LoweringContext::new(Default::default());
        let env = HashMap::from([("b".to_string(), ValueId(2)), ("a".to_string(), ValueId(1))]);
        let live = context.loop_exit_snapshot(&env);
        assert_eq!(
            live,
            vec![("a".to_string(), ValueId(1)), ("b".to_string(), ValueId(2))]
        );
    }
}
