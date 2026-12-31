// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Allow-lists of the bare (no `std-surface`) formatter idempotence run:
//! the example files that the bare parser refuses, by cause. Included by
//! `tests/fmt_idempotence.rs`, whose `idempotence_examples` test reads them in the
//! bare build; under `std-surface` the test below formats the 12 rows of `STD_SURFACE_FORMATS`.

// Measured at 68d8e172. An entry ends by itself: a file that the bare parser reads
// now, an entry without a file, a new skip and a changed cause each fail by name.
const BARE_E1042_REFUSALS: &[&str] = &[
    "examples/dottie_collapse.mind",
    "examples/emit_ir/main.mind",
    "examples/lexer/main.mind",
    // load_byte and the other `& 255` emitter helpers live in this part, so the
    // bare bitwise refusal lands here and in main.mind, whose first refused form is a mask too.
    "examples/mindc_mind/nb_emit_core.mind",
    // Moved from main.mind: SHA-256 word ops and big-number shifts use bitwise operators.
    "examples/mindc_mind/nb_float_lit.mind",
    "examples/mindc_mind/nb_float_lit2.mind",
    // Group-sum and opt-level parts: `&` / `>>` masks and shifts reach the bare refusal.
    "examples/mindc_mind/nb_group_sum_acc.mind",
    "examples/mindc_mind/nb_group_sum_bank.mind",
    "examples/mindc_mind/nb_group_sum_enc.mind",
    "examples/mindc_mind/nb_opt_level.mind",
    // Its directive masks (`& 4294967295`) reach the bare bitwise refusal before its `while` loops.
    "examples/mindc_mind/nb_alloc_select.mind",
    "examples/mindc_mind/nb_attr_mark.mind",
    "examples/mindc_mind/nb_opt_licm_scan.mind",
    // Primitive descriptor table part: `&` / `<<` reach the bare refusal.
    "examples/mindc_mind/nb_prim_desc.mind",
    // Token scans of the std trim: the name key masks its words before the first loop.
    "examples/mindc_mind/nb_std_trim_scan.mind",
    // Its wanted values use `<<` and `>>`.
    "examples/mindc_mind/testdata/native_libc_rows/c_result_width.mind",
    "examples/mindc_mind/nb_synth_sha.mind",
    "examples/mindc_mind/nb_synth_sha2.mind",
    // The codec mirror uses bitwise masking/shifts; the bare parser must
    // classify those operators as the feature-specific E1042 refusal.
    "examples/mind_mirror_v04/mic3_v04_prefix_mirror.mind",
    "examples/parser/main.mind",
    "examples/remizov_feynman.mind",
    "examples/typecheck/main.mind",
    "examples/mindc_mind/testdata/native_record_array/computed_i64_bitwise.mind",
    // Measured after formatting, with
    // `cargo test --no-default-features --locked --test fmt_idempotence`.
    // Each path is a bare-parser refusal (E1042 or legacy-parse). The
    // std-surface formatter accepts the file; the bare grammar does not.
    // A formatter-only skip is not listed here.
    "examples/mindc_mind/testdata/mindfuzz_regress/rv3_prog0093_minimal.mind",
    "examples/mindc_mind/testdata/mindfuzz_regress/rv3_prog0178_minimal.mind",
    "examples/mindc_mind/testdata/mindfuzz_regress/rv3_rt_nested_carry_init_s4242_p0231.mind",
    "examples/mindc_mind/testdata/mindfuzz_regress/shadow_assign_before_prog0040.mind",
    "examples/mindc_mind/testdata/native_misc/a8_str_const.mind",
    // R-01b scalar twin: its `&` masks reach the bare refusal before its `while`.
    "examples/mindc_mind/testdata/native_avx2/bank_forms_scalar.mind",
    // R-02e finish-row fixture: the `>>` / `&` of its scalar `lsr` reach the bare refusal first.
    "examples/mindc_mind/testdata/native_avx2/bank_epi_quad.mind",
    // Native libc row fixtures: the `&` masks that read the file type and permission bits of
    // `creat` and the address family (low 16 bits of an `i32` load) of `getsockname` and
    // `recvfrom` reach the bare refusal.
    "examples/mindc_mind/testdata/native_libc_rows/creat_probe.mind",
    "examples/mindc_mind/testdata/native_libc_rows/tcp_rows.mind",
    "examples/mindc_mind/testdata/native_libc_rows/udp_rows.mind",
    // Lane string parts: bitwise masks reach the bare refusal.
    "examples/mindc_mind/nb_lane_scan.mind",
    "examples/mindc_mind/nb_lane_str.mind",
    // Extern key part: the depth and owed fields of the scan state are `&` / `>>` masks.
    "examples/mindc_mind/nbt_extern_keys.mind",
    // Image word walks part: the `>>` / `&` byte source and the `& 65535` pair test reach the bare refusal.
    "examples/mindc_mind/nb_image_scan.mind",
    // Numeric policy attributes: their `|` flags reach the bare refusal.
    "examples/mindc_mind/nb_parse_policy.mind",
    // Recursive parser core, `match`: a `<<` reaches the bare refusal.
    // Parts in modules of their own: a mask, a flag union or a shift is their first refused form.
    "examples/mindc_mind/nb_exit.mind",
    "examples/mindc_mind/nb_number.mind",
    "examples/mindc_mind/nb_parse_for_names.mind",
    "examples/mindc_mind/nb_value_type.mind",
    "examples/mindc_mind/nb_walk_ask.mind",
    "examples/mindc_mind/nb_walk_writes.mind",
    // Group family fixtures (kinds 87-89): `&` / `>>` / `<<` reach the bare refusal.
    "examples/mindc_mind/testdata/native_avx2/f_check.mind",
    "examples/mindc_mind/testdata/native_avx2/f_e_shape.mind",
    "examples/mindc_mind/testdata/native_avx2/f_fr4.mind",
    "examples/mindc_mind/testdata/native_avx2/f_kfuse.mind",
    "examples/mindc_mind/testdata/native_avx2/f_kfuse32.mind",
    "examples/mindc_mind/testdata/native_avx2/f_kt32.mind",
    "examples/mindc_mind/testdata/native_avx2/f_kt32_fuse.mind",
    "examples/mindc_mind/testdata/native_avx2/f_rand.mind",
    "examples/mindc_mind/testdata/native_avx2/f_rows.mind",
    "examples/mindc_mind/testdata/native_avx2/f_scalar.mind",
    "examples/mindc_mind/testdata/native_avx2/n32_bank.mind",
    "examples/mindc_mind/testdata/native_avx2/t16_check.mind",
    "examples/mindc_mind/testdata/native_avx2/t16_rand.mind",
    "examples/mindc_mind/testdata/native_avx2/t16_rows.mind",
    "examples/mindc_mind/testdata/native_avx2/t2_check.mind",
    "examples/mindc_mind/testdata/native_avx2/t2_rand.mind",
    "examples/mindc_mind/testdata/native_avx2/t3_trap_sweep.mind",
    // The packed-name equality of `tc_shoc_eq` is one `^` and `|` test, which reaches the bare refusal.
    "examples/mindc_mind/tc_std_surface_table.mind",
    // The low-level parser reads the statements of a block before it refuses the block, so a
    // bitwise operator in the body of a `while` is the first report now.
    "examples/fft_q16.mind",
    "examples/grammar_mask/main.mind",
    "examples/halbach_q16/main.mind",
    "examples/halbach_q16.mind",
    "examples/lorenz_q16.mind",
    "examples/mindc_mind/nb_branch_walk.mind",
    "examples/mindc_mind/nb_code_window.mind",
    "examples/mindc_mind/nb_exit_carry.mind",
    "examples/mindc_mind/nb_lane_str2.mind",
    "examples/mindc_mind/testdata/guard_run_rows/guard_run_bind_d1.mind",
    "examples/mindc_mind/testdata/guard_run_rows/guard_run_bind_d2.mind",
    "examples/mindc_mind/testdata/guard_run_rows/guard_run_order_d1.mind",
    "examples/mindc_mind/testdata/guard_run_rows/guard_run_order_d2.mind",
    "examples/mindc_mind/testdata/guard_run_rows/guard_run_order_d3.mind",
    "examples/mindc_mind/testdata/mindfuzz_regress/rv3_rt_dtk_letcopy_gen1234_p144.mind",
    "examples/mindc_mind/testdata/mindfuzz_regress/rv3_rt_shadow_nested_carry_s1234_p0105.mind",
    "examples/mindc_mind/testdata/native_avx2/bank_epi_forms.mind",
    "examples/mindc_mind/testdata/native_avx2/bank_epi_scalar.mind",
    "examples/mindc_mind/testdata/native_avx2/bank_forms.mind",
    "examples/mindc_mind/testdata/native_avx2/bank_perf.mind",
    "examples/mindc_mind/testdata/native_avx2/bank_perf_layer_a.mind",
    "examples/mindc_mind/testdata/native_lane_values/licm_basic.mind",
    "examples/mindc_mind/testdata/native_lane_values/licm_chain.mind",
    "examples/mindc_mind/testdata/native_lane_values/licm_narrow.mind",
    "examples/mindc_mind/testdata/native_lane_values/licm_shl_u16.mind",
    "examples/mindc_mind/testdata/native_lane_values/licm_shl_u8.mind",
    "examples/mindc_mind/testdata/native_lane_values/licm_shr_i8.mind",
    "examples/mindc_mind/testdata/native_trap/sha256_fips.mind",
    // Parts for constants, lists and signature records: a mask or a shift is their first refused form.
    "examples/mindc_mind/check_rules.mind",
    "examples/mindc_mind/nb_arr_fold.mind",
    "examples/mindc_mind/nb_const_fold.mind",
    "examples/mindc_mind/nb_list_pass.mind",
    "examples/mindc_mind/nb_list_tok.mind",
    "examples/mindc_mind/nb_sig_record.mind",
    // Parts of the row rule and their test program: a mask or a shift is their first refused form.
    "examples/mindc_mind/nb_opt_rows_code.mind",
    "examples/mindc_mind/nb_opt_rows_emit.mind",
    "examples/mindc_mind/nb_opt_rows_env.mind",
    "examples/mindc_mind/nb_opt_rows_line.mind",
    "examples/mindc_mind/nb_opt_rows_ops.mind",
    "examples/mindc_mind/nb_opt_rows_read.mind",
    "examples/mindc_mind/nb_opt_rows_run.mind",
    "examples/mindc_mind/nb_opt_rows_walk.mind",
    "examples/mindc_mind/testdata/native_rows/decisions_driver.mind",
];

/// The paths of a list file. A line that is empty or starts with `#` is no path.
fn rows(text: &'static str) -> impl Iterator<Item = &'static str> {
    text.lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
}

/// The bare bitwise refusals: the rows above and `fmt_idempotence_bare_e1042_refusals.tsv`.
fn bare_e1042_refusals() -> impl Iterator<Item = &'static str> {
    let more = include_str!("fmt_idempotence_bare_e1042_refusals.tsv");
    BARE_E1042_REFUSALS.iter().copied().chain(rows(more))
}

pub fn bare_e1042_refusal(label: &str) -> bool {
    bare_e1042_refusals().any(|path| path == label)
}

/// The bare legacy-parse skips: one path per line of
/// `fmt_idempotence_bare_legacy_parse_skips.tsv` and of its parser group,
/// `..._skips_parser.tsv`.
fn bare_legacy_parse_skips() -> impl Iterator<Item = &'static str> {
    [
        include_str!("fmt_idempotence_bare_legacy_parse_skips.tsv"),
        include_str!("fmt_idempotence_bare_legacy_parse_skips_parser.tsv"),
    ]
    .into_iter()
    .flat_map(rows)
}

pub fn bare_legacy_parse_skip(label: &str) -> bool {
    bare_legacy_parse_skips().any(|path| path == label)
}

/// Every entry of both lists, one time for each line that names it.
#[cfg(not(feature = "std-surface"))]
pub fn bare_entries() -> impl Iterator<Item = &'static str> {
    bare_e1042_refusals().chain(bare_legacy_parse_skips())
}

/// Files that the bare grammar refuses by design (a `while` loop or a bitwise operator,
/// each a row above) and that the std-surface formatter must format and keep idempotent.
#[cfg(feature = "std-surface")]
const STD_SURFACE_FORMATS: [&str; 12] = [
    "examples/mindc_mind/main.mind",
    "examples/mindc_mind/nb_strlit.mind",
    "examples/mindc_mind/nb_strlit_cover.mind",
    "examples/mindc_mind/nb_strlit_gate.mind",
    "examples/mindc_mind/nb_strlit_pre.mind",
    "examples/mindc_mind/tc_std_surface_table.mind",
    "examples/mindc_mind/tc_tok_steps.mind",
    "examples/mindc_mind/testdata/guard_run_rows/guard_run_bind_d1.mind",
    "examples/mindc_mind/testdata/guard_run_rows/guard_run_bind_d2.mind",
    "examples/mindc_mind/testdata/guard_run_rows/guard_run_order_d1.mind",
    "examples/mindc_mind/testdata/guard_run_rows/guard_run_order_d2.mind",
    "examples/mindc_mind/testdata/guard_run_rows/guard_run_order_d3.mind",
];

/// Each of the 12 paths is a row of the bare lists, and the std-surface formatter
/// formats it with pass 2 equal to pass 1. No test asserts that for the other rows of the lists.
#[cfg(feature = "std-surface")]
#[test]
fn std_surface_formats_twelve_rows_of_the_bare_lists() {
    let cfg = super::default_cfg();
    for path in STD_SURFACE_FORMATS {
        assert!(
            bare_e1042_refusal(path) || bare_legacy_parse_skip(path),
            "{path} is no row of the bare lists"
        );
        let file = super::manifest_dir().join(path);
        let src = std::fs::read_to_string(&file)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
        assert!(
            super::check_idempotence(path, &src, &cfg),
            "the std-surface formatter refuses {path}"
        );
        eprintln!("std-surface formats {path}");
    }
}
