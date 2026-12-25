// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type parameters of the function that is called or runs. `T` of `fn pick<T>(a: T)` is the
//! type of the call, also where the file of the call has an alias `T`.

use std::cell::RefCell;

thread_local! {
    static OPEN: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Restores the type parameters of the caller on every way out.
pub(super) struct Guard(Vec<String>);

impl Drop for Guard {
    fn drop(&mut self) {
        OPEN.with(|open| *open.borrow_mut() = std::mem::take(&mut self.0));
    }
}

/// `params` are the type parameters from here on.
pub(super) fn enter(params: &[String]) -> Guard {
    Guard(OPEN.with(|open| std::mem::replace(&mut *open.borrow_mut(), params.to_vec())))
}

/// Is a function with type parameters called or running?
#[cfg(feature = "cross-module-imports")]
pub(super) fn any() -> bool {
    OPEN.with(|open| !open.borrow().is_empty())
}

#[cfg(feature = "cross-module-imports")]
pub(super) fn is_open(name: &str) -> bool {
    OPEN.with(|open| open.borrow().iter().any(|param| param == name))
}
