// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The variants and the aliases that the project declares, for the parser's `unit_variants` pass.

use std::collections::BTreeMap;

use super::ParseScope;

impl ParseScope {
    /// Has a module of the project an alias `name`?
    #[cfg(feature = "std-surface")]
    pub(crate) fn is_alias(&self, name: &str) -> bool {
        #[cfg(feature = "cross-module-imports")]
        return self.registry.alias_names.contains(name);
        #[cfg(not(feature = "cross-module-imports"))]
        {
            let _ = name;
            false
        }
    }

    /// Add the variants that the project declares, for the parser's `unit_variants` pass: the
    /// number of values and the field names. A variant of this file stays as it is.
    pub(crate) fn add_variants(&self, shapes: &mut BTreeMap<String, (usize, Vec<String>)>) {
        #[cfg(feature = "cross-module-imports")]
        for key in self.registry.variant_tags.keys() {
            let values = self.registry.payload_types.get(key).map_or(0, Vec::len);
            let names = self.registry.struct_field_names.get(key);
            shapes
                .entry(key.clone())
                .or_insert_with(|| (values, names.cloned().unwrap_or_default()));
        }
        #[cfg(not(feature = "cross-module-imports"))]
        let _ = shapes;
    }

    /// The number that a pattern can write for a variant of the project, by `Enum::Variant`: its place.
    /// None for a variant with values, and for one with another written number.
    pub(crate) fn places(&self) -> BTreeMap<String, i64> {
        #[cfg(feature = "cross-module-imports")]
        {
            let of = &self.registry;
            let plain = |(key, place): &(&String, &i64)| {
                of.payload_types.get(*key).is_none_or(Vec::is_empty)
                    && of.numbers.get(*key).is_none_or(|(_, n)| n == *place)
            };
            let all = of.variant_tags.iter().filter(plain);
            all.map(|(key, place)| (key.clone(), *place)).collect()
        }
        #[cfg(not(feature = "cross-module-imports"))]
        BTreeMap::new()
    }
}
