// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The length of a fixed `bytes[N]` buffer, for the bounds check of its index.
//!
//! The IR reads and writes such a buffer through a bare address, `base + index`,
//! and no instruction names N. Lowering puts one row for each access here and the
//! MLIR step emits the check from it. The table is no part of the IR bytes, like
//! `fn_signatures`: a decoded module has none, and is never lowered to MLIR.

use std::collections::BTreeMap;

use super::ValueId;

/// The accesses of one function: the address `base + index` gives the index and N.
pub type ByteIndexRows = BTreeMap<ValueId, (ValueId, i64)>;

/// The rows by function symbol; the statements of the module stand under `""`.
pub type ByteIndexTable = BTreeMap<String, ByteIndexRows>;
