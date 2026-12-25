// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The lexical scopes of one function body, and what each local name is bound to.

use super::FxMap;

/// What a local name is bound to. The innermost binding of a name decides.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Binding {
    /// A parameter, a loop variable, a name of a pattern, or a `let` of a value.
    Value,
    /// A `let` of a closure: the name can only be called (see `closure_names`).
    Closure,
    /// A `let` whose value is the refused name of a closure. That report is the
    /// first fault, so nothing more is reported about this name.
    Refused,
    /// A function inside a function: it can only be called.
    Function,
}

/// A stack of lexical scope frames. Frame 0 holds the fn parameters; nested
/// blocks push a fresh frame on entry and pop it on exit.
pub(super) struct Scopes {
    frames: Vec<FxMap<Binding>>,
}

impl Scopes {
    pub(super) fn new() -> Self {
        Scopes {
            frames: vec![FxMap::default()],
        }
    }

    pub(super) fn push(&mut self) {
        self.frames.push(FxMap::default());
    }

    pub(super) fn pop(&mut self) {
        self.frames.pop();
    }

    pub(super) fn bind(&mut self, name: &str) {
        self.bind_as(name, Binding::Value);
    }

    pub(super) fn bind_as(&mut self, name: &str, binding: Binding) {
        if let Some(top) = self.frames.last_mut() {
            top.insert(name.to_string(), binding);
        }
    }

    /// The innermost binding of `name`.
    pub(super) fn binding(&self, name: &str) -> Option<Binding> {
        self.frames.iter().rev().find_map(|f| f.get(name)).copied()
    }

    pub(super) fn contains(&self, name: &str) -> bool {
        self.frames.iter().any(|f| f.contains_key(name))
    }

    /// Every bound name, for the "did you mean" text.
    pub(super) fn names(&self) -> impl Iterator<Item = &str> {
        self.frames
            .iter()
            .flat_map(|f| f.keys())
            .map(String::as_str)
    }
}
