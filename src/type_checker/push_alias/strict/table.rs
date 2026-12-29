// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The one table of the std functions that change the record of their first argument, and of those
//! that only read a record or give a new one. A function that is in no row counts as one that
//! keeps what it is given.

use crate::ir::native_lane_profile::is_open_std;
use crate::string_reads::reads_string;

/// Change the record of the first argument and give that record back.
const CHANGES: [&str; 30] = [
    "args_push",
    "map_insert",
    "map_insert_str",
    "string_push_byte",
    "string_push_i64",
    "string_push_str",
    "tui_box_render",
    "tui_clear_above",
    "tui_clear_below",
    "tui_clear_line",
    "tui_clear_line_left",
    "tui_clear_line_right",
    "tui_clear_screen",
    "tui_cursor_back",
    "tui_cursor_col",
    "tui_cursor_down",
    "tui_cursor_forward",
    "tui_cursor_hide",
    "tui_cursor_home",
    "tui_cursor_restore",
    "tui_cursor_save",
    "tui_cursor_show",
    "tui_cursor_to",
    "tui_cursor_up",
    "tui_enter_alt_screen",
    "tui_leave_alt_screen",
    "tui_scroll_down",
    "tui_scroll_up",
    "tui_text_render",
    "vec_push",
];

/// Give a record that no name has yet.
const NEW: [&str; 4] = ["args_new", "map_new", "string_new", "vec_new"];

/// Read the record of the first argument, or change an element of it in place, and keep nothing.
const READS: [&str; 13] = [
    "map_cap",
    "map_contains_key",
    "map_contains_key_str",
    "map_get",
    "map_get_str",
    "map_key_at",
    "map_len",
    "map_value_at",
    "vec_addr",
    "vec_cap",
    "vec_get",
    "vec_len",
    "vec_set",
];

/// Does std `name` change the record of its first argument and give that record back?
pub(in crate::type_checker::push_alias) fn changes_first(name: &str) -> bool {
    CHANGES.contains(&name)
}

/// Does std `name` give a record that no name has yet?
pub(super) fn gives_new(name: &str) -> bool {
    NEW.contains(&name) || is_open_std(name)
}

/// Does std `name` keep nothing of its argument `at`?
pub(super) fn only_reads(name: &str, at: usize) -> bool {
    READS.contains(&name) && at == 0 || reads_string(name, at) || is_open_std(name)
}

#[cfg(test)]
#[path = "table_tests.rs"]
mod tests;
