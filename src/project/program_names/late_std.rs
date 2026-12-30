// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that std gives since release 0.10.9.
//!
//! A file that imports such a module and calls such a name called a function of its own program in
//! 0.10.8, for std had none. The call means std now, with a warning. This list goes with the
//! warning.

/// The std module that 0.10.8 has, with the functions that it gives since then: its own ones, and
/// those that it gives on from a module that 0.10.8 has not.
const NAMES: [(&str, &str); 13] = [
    ("std.bignum", "bigp_words"),
    (
        "std.detmath",
        "acos asin atan atan2 ceil detmath_part_circle_far detmath_part_exp_exact \
         detmath_part_exp_kernel detmath_part_exponent detmath_part_get \
         detmath_part_log_exact detmath_part_mantissa detmath_part_next \
         detmath_part_pow_exact detmath_part_put detmath_part_row_divide \
         detmath_part_row_down detmath_part_row_head detmath_part_row_mix \
         detmath_part_row_round detmath_part_row_scaled detmath_part_row_set \
         detmath_part_row_times detmath_part_signed detmath_part_tangent_exact \
         detmath_part_unit floor fmod hypot inverse_exact round tan trig_exact trunc",
    ),
    (
        "std.fs",
        "make_dirs mind_fs_closedir mind_fs_open mind_fs_opendir mind_fs_readdir mind_fs_stat \
         mind_fs_walk_identity mind_fs_walk_list mind_fs_walk_open mind_fs_walk_remove \
         write_text",
    ),
    ("std.https_record", "tls13rl_first_answer"),
    (
        "std.json",
        "jv_err_depth jv_err_text jv_n_exp jv_parse_error",
    ),
    ("std.net", "tcp_limit_wait"),
    (
        "std.string",
        "string_from_f64 string_from_f64_bits string_from_f64_places",
    ),
    (
        "std.tls13_record",
        "tls13_rec_inner tls13_rec_length_ok tls13_rec_sendable",
    ),
    (
        "std.toml",
        "toml_dump_doc toml_err_code toml_err_col toml_err_line toml_err_pos toml_err_reason \
         toml_read toml_read_manifest toml_read_within toml_root tv_arr_of_tables tv_date_day \
         tv_date_month tv_date_year tv_float_class tv_float_frac tv_float_frac_d \
         tv_float_has_parts tv_float_int tv_float_neg tv_float_value tv_kind_datetime \
         tv_kind_float tv_kind_local_date tv_kind_local_datetime tv_kind_local_time \
         tv_offset_minutes tv_place tv_tbl_get tv_text_addr tv_text_len tv_time_hour \
         tv_time_minute tv_time_nanos tv_time_second",
    ),
    ("std.x509_bignum", "modexp_cost rsa_max_exponent"),
    ("std.x509_ext", "x509_leaf_key_usage"),
    ("std.x509_name", "x509_rdn_ok"),
    ("std.x509_sig", "x509_sig_cost"),
];

/// The std module of 0.10.8 that gives the function `name` since then.
pub(crate) fn giver(name: &str) -> Option<&'static str> {
    let has = |(_, names): &&(&str, &str)| names.split(' ').any(|late| late == name);
    NAMES.iter().find(has).map(|(module, _)| *module)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::stdlib::{bundled_module_ast, given_on::with_given};

    #[test]
    fn each_name_is_a_function_that_its_module_gives() {
        for (module, names) in NAMES {
            let given = with_given([module.to_string()]);
            let all = given.iter().filter_map(|m| bundled_module_ast(m));
            let exports =
                all.map(|ast| crate::project::module_table::collect_module_exports("m", ast));
            let exports: Vec<_> = exports.collect();
            for name in names.split(' ') {
                let has = exports.iter().any(|m| m.exported.iter().any(|n| n == name));
                assert!(has, "{module} gives no {name}");
            }
        }
    }
}
