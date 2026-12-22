// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The shared element run of a dynamic array value.

use std::cell::RefCell;
use std::rc::Rc;

use super::Value;

/// The shared element run of a dynamic `array<T>` value: binding, assigning,
/// passing or returning the value shares the run and never clones it, so an
/// element store made through one reference is visible through every alias.
/// That is the tree evaluator's model of the std.vec handle the compiled
/// build copies by value while its heap backing stays shared. A struct
/// literal whose field is DECLARED `array<T>` (`record_store::wrap_struct_field`)
/// and a slot declared `array<T>` that takes a `vec_zeroed` buffer
/// (`zeroed_array`) are the producers; the interpreter keeps carrying every
/// other array shape as a plain [`Value::Tuple`].
#[derive(Clone)]
pub struct ArrayBuf(Rc<RefCell<Vec<Value>>>);

impl ArrayBuf {
    pub fn new(items: Vec<Value>) -> Self {
        ArrayBuf(Rc::new(RefCell::new(items)))
    }

    /// The current element at `idx`, if the run has it.
    pub fn get(&self, idx: usize) -> Option<Value> {
        self.0.borrow().get(idx).cloned()
    }

    /// Store `value` into `idx`; `false` (storing nothing) when `idx` is out
    /// of bounds.
    pub fn set(&self, idx: usize, value: Value) -> bool {
        let mut items = self.0.borrow_mut();
        match items.get_mut(idx) {
            Some(slot) => {
                *slot = value;
                true
            }
            None => false,
        }
    }

    /// Append `value` to the run in place (a std.vec `vec_push`).
    pub fn push(&self, value: Value) {
        self.0.borrow_mut().push(value);
    }

    /// The run's current length.
    pub fn len(&self) -> usize {
        self.0.borrow().len()
    }

    /// An empty run is a legal `array<T>` value (a never-pushed vec).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A value-snapshot of the whole run, as the plain `Value::Tuple` the
    /// interpreter uses for array copies.
    pub fn items(&self) -> Vec<Value> {
        self.0.borrow().clone()
    }
}

impl PartialEq for ArrayBuf {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0) || *self.0.borrow() == *other.0.borrow()
    }
}
