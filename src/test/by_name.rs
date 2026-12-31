// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type check of `mindc test`. The evaluator reads a field by its name, so a record of another
//! layout gives the right value there: the check warns where a build refuses.

use std::cell::Cell;

thread_local! {
    static BY_NAME: Cell<bool> = const { Cell::new(false) };
}

/// Is the check of this thread one for the evaluator?
pub(crate) fn is_set() -> bool {
    BY_NAME.get()
}

/// Makes the checks of this thread those for the evaluator, while it lives.
pub(super) struct ByName(bool);

impl ByName {
    pub(super) fn set() -> Self {
        Self(BY_NAME.replace(true))
    }
}

impl Drop for ByName {
    fn drop(&mut self) {
        BY_NAME.set(self.0);
    }
}
