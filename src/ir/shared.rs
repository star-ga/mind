// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The tables that a module gives to each of its functions and branches.
//!
//! A body lowers into an `IRModule` of its own that reads the records, the enums, the constants
//! and the signatures of the module around it. Such a table is shared and not copied: with a
//! copy for each body the work grows with the square of the functions.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use super::IRModule;

/// A table with several readers. A clone shares it; the first change of a table that is shared
/// copies it, so a change in a body never reaches the module around it. An empty one costs
/// nothing: most modules have no record and no enum.
#[derive(Clone)]
pub struct Shared<T>(Option<Arc<T>>);

/// A shared table with the name of a declaration as its key.
pub type Table<T> = Shared<BTreeMap<String, T>>;

/// A table that can be empty without an allocation.
pub trait Blank: Clone + 'static {
    const BLANK: &'static Self;
}

impl<K: Clone + 'static, V: Clone + 'static> Blank for BTreeMap<K, V> {
    const BLANK: &'static Self = &BTreeMap::new();
}

impl<T: Clone + 'static> Blank for BTreeSet<T> {
    const BLANK: &'static Self = &BTreeSet::new();
}

impl<T> Default for Shared<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T: Blank> Deref for Shared<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.0.as_deref().unwrap_or(T::BLANK)
    }
}

impl<T: Blank> DerefMut for Shared<T> {
    fn deref_mut(&mut self) -> &mut T {
        let table = self.0.get_or_insert_with(|| Arc::new(T::BLANK.clone()));
        #[cfg(test)]
        if Arc::strong_count(table) > 1 {
            tests::COPIED.with(|copied| copied.set(copied.get() + 1));
        }
        Arc::make_mut(table)
    }
}

impl<T: Blank + fmt::Debug> fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

impl<T: Blank + PartialEq> PartialEq for Shared<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T> From<T> for Shared<T> {
    fn from(table: T) -> Self {
        Self(Some(Arc::new(table)))
    }
}

impl<'a, T: Blank> IntoIterator for &'a Shared<T>
where
    &'a T: IntoIterator,
{
    type Item = <&'a T as IntoIterator>::Item;
    type IntoIter = <&'a T as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        (**self).into_iter()
    }
}

impl IRModule {
    /// An empty module for a branch or a loop body of `parent`. It has the tables of `parent`
    /// without its signatures, and its ids start where those of `parent` end: the two stand in
    /// one block of the output.
    pub(crate) fn branch_of(parent: &IRModule) -> IRModule {
        let mut own = IRModule::new();
        own.next_id = parent.next_id;
        own.share_tables(parent);
        own
    }

    /// An empty module for the body of a function of `parent`: the tables of `parent` and the
    /// signatures, which a call in the body is read with.
    pub(crate) fn body_of(parent: &IRModule) -> IRModule {
        let mut own = IRModule::new();
        own.share_tables(parent);
        own.fn_signatures = parent.fn_signatures.clone();
        own.reads_callees = parent.reads_callees;
        own
    }

    /// The records, the constants and the enums of `parent`: a body makes a constant array again
    /// by its name, takes the offset of a field from the types of the record, and needs the
    /// slots, the types and the field names of a variant to build one.
    fn share_tables(&mut self, parent: &IRModule) {
        self.struct_defs = parent.struct_defs.clone();
        self.const_array_defs = parent.const_array_defs.clone();
        self.const_dense_defs = parent.const_dense_defs.clone();
        self.enum_variant_tags = parent.enum_variant_tags.clone();
        self.boxed_enums = parent.boxed_enums.clone();
        self.enum_payload_slots = parent.enum_payload_slots.clone();
        self.enum_payload_types = parent.enum_payload_types.clone();
        self.enum_struct_field_names = parent.enum_struct_field_names.clone();
        self.struct_field_types = parent.struct_field_types.clone();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;

    use super::{BTreeMap, Shared};

    thread_local! {
        /// How many tables a change copied, because another module shared them.
        pub(crate) static COPIED: Cell<usize> = const { Cell::new(0) };
    }

    #[test]
    fn a_change_of_a_shared_table_stays_with_the_one_that_makes_it() {
        let mut outer: Shared<BTreeMap<&str, i64>> = BTreeMap::from([("a", 1)]).into();
        let before = COPIED.get();
        let mut inner = outer.clone();
        assert!(std::ptr::eq(&*outer, &*inner), "a clone shares the table");
        inner.insert("b", 2);
        assert_eq!((outer.len(), inner.len()), (1, 2));
        assert_eq!(COPIED.get(), before + 1);
        outer.insert("c", 3);
        inner.insert("d", 4);
        assert_eq!(
            COPIED.get(),
            before + 1,
            "a table with one reader is not copied"
        );
        let names: Vec<_> = (&inner).into_iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["a", "b", "d"]);
    }
}
