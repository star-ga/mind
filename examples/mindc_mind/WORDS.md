# Numbers and words that more than one part could take

Two changes that take the same number merge as clean text and give wrong code. So each number and each word has
one row here, with the part that owns it, and `intrinsic_id_table_lint.py` compares the rows with the sources: a
number with two rows, a use without a row and a row without a use are red. A new number gets its row first.

- `kind`: the kind of a call that a part gives (`nb*_id`, `nb*_kind`). The next free one is 233.
- `cell`: a word of the cell of a function (`nbwm_cell`), by its offset. The owner writes it. The next free one is +200.
- `home`: a word of the context of the HOME lowering (`hm_new_ctx`), which stands in word +96 of the cell.
- `plan`: a word of the record of the register homes (`nbh_new`), which stands in word +88 of the HOME context. The next free one is +320.
- `walk`: a word of the record of the walk that proves a plan (`nbhc_verify`). The next free one is +168.
- `flag`: a bit of the flags word of a compile (`uses_argv`). None is free.
- `pass`: a bit of `nbo_pass_mask`. This mask is no flags word: bit 3 there is the level, 8 here is the loop fill rule.
- `byte`: the first byte of the names that a rule makes. No name of a source begins with one of them. The next free one is 6.
- `literal`: child word 0 of an array literal.
- `name`: a word of the name leaf of a function. The parser leaves words 3 to 6 empty.
- `if`: a word of an `if` node that is no child. Word 7 is the type of the value, as in each node, and holds no mark.
- `loop`: word 6 of a While. The parser leaves it 0. The next free one is 6.
- `callee`: the second byte of a callee that no source can spell: byte 5, this one, `3`, `0`.
- `term`: the code of a term of the proof (`nbhq_pair`). Two calculations with one code are one term, and the proof takes one for the other. The
  owner is a function; two functions in one row make the same calculation. The next free one is 111.

The last column names the functions: `nbh_plan 0/1` loads the word in no place and stores it in one. For the words, the
pass bits and the first bytes the lint counts them, so a second store in the file of the owner is red too; the functions of
the other rows are written by hand. Before a merge: `intrinsic_id_table_lint.py --against REF [BASE]` is red for each number
that is new on both sides with other functions. Git joins such a pair without a word.

| space | number | owner | meaning | functions |
|---|---|---|---|---|
| kind | 60-66 | nb_x86_vex.mind | `__mind_ymm_*` rows of a loop body | nbv_intrinsic_id |
| kind | 67 | nb_cpu_features.mind | the features of the processor | nbc_intrinsic_id |
| kind | 68-69 | nb_measure.mind | rdtsc and its pair | nbm_intrinsic_id |
| kind | 70-83 | nb_x86_ymm_bank.mind | the register bank of ymm values | nbb_intrinsic_id, nbb_kind_mov |
| kind | 84-86 | nb_shm.mind | fences and atomic words | nbs_intrinsic_id |
| kind | 87 | nb_group_sum_acc.mind, nb_group_sum_bank.mind | the group sum over the bank | nbg_bank_id, nbg_intrinsic_id |
| kind | 88 | nb_group_sum_acc.mind | the group sum of one accumulator | nbg_acc_id, nbg_intrinsic_id |
| kind | 89 | nb_group_walk.mind | the walk over a group | nbw_intrinsic_id |
| kind | 90-92 | nb_shm.mind | mmap, munmap, ftruncate | nbs_sys_intrinsic_id |
| kind | 93 | nb_measure.mind | perf_event_open | nbm_sys_intrinsic_id |
| kind | 94-99 | nb_x86_ymm_epi.mind | the epilogue rows of the bank | nbbe_intrinsic_id |
| kind | 120 | nb_measure.mind | `__mind_time_now_ns`, the clock of std.time | nbm_intrinsic_id |
| kind | 121 | nb_assert.mind | the trap of an `assert` | nbat_kind |
| kind | 201-208 | nb_opt_rows_emit.mind | `%fit1` to `%fit8`: does a row lie in the open part of the heap | nbrw_kind |
| kind | 211-218 | nb_opt_rows_emit.mind | `%fil1` to `%fil8`: the row in words of 8 bytes | nbrw_kind |
| kind | 223 | nb_opt_surf_code.mind | `%box3`: a box of records of 3 bytes | nbsu_kind |
| kind | 224 | nb_opt_surf_code.mind | `%arlo`: the first place of the arena | nbsu_kind |
| kind | 225 | nb_opt_surf_code.mind | `%arhi`: the last place of the arena where a record of 3 bytes fits | nbsu_kind |
| kind | 219 | nb_opt_clear_code.mind | `%new`: a block whose first bytes keep what stood there | nbcw_kind |
| kind | 231 | nb_opt_cols_kernel.mind | `%cols`: a group of 16 columns | nbck_kind |
| kind | 232 | nb_opt_cols_kernel.mind | `%cola`: one column alone | nbck_kind_alone |
| cell | 0 | main.mind | names bound so far | nbwm_cell |
| cell | 8 | main.mind | type tag of each slot | hm_assign 1/0, hm_copy_slot 1/0, hm_if 1/0, hm_let 1/0, nb_array_elems 2/0, nb_const_list 2/0, nb_dtype_join 1/0, nb_emit_merge_stores_s 1/0, nb_emit_while 2/0, nb_expr 14/0, nb_fc_stage 2/0, nb_if_stmt_merged 1/0, nb_if_value_merged 1/0, nb_index_due 1/0, nb_lower_fn_ctx 3/1, nb_lower_fn_home_run 4/1, nb_origin_ann_ok 1/0, nb_origin_args_rows 2/0, nb_origin_assignment 1/0, nb_origin_cast_operand_is_ptr 1/0, nb_origin_join 1/0, nb_origin_require_scalar 1/0, nb_rebind_merges 1/0, nb_record_index_assign_stmt 1/0, nb_record_index_expr 1/0, nb_shape_due 1/0, nb_stmt 7/0, nb_stream_arg_ok 1/0, nb_value_dtype 1/0, nb_while_copyin 1/0, nbb_fn_epilogue 1/0, nbr_admit 1/0, nbx_call 2/0, selftest_native_elf_fp_binop 0/1, selftest_native_elf_fp_expr 0/1, selftest_native_elf_fp_field 0/1, selftest_native_elf_fp_let 0/1, selftest_native_elf_fp_param 0/1 |
| cell | 16 | main.mind | return types | hm_let 1/0, nb_count_stmt 1/0, nb_div_named_ret_code 1/0, nb_div_unsigned_fenced 1/0, nb_expr 3/0, nb_expr_proven_i64 1/0, nb_expr_proven_u8_input 1/0, nb_expr_struct_owner 1/0, nb_field_recv_desc_r 1/0, nb_lower_fn_ctx 0/2, nb_lower_fn_home_run 0/1, nb_ptrc_src_w64 1/0, nb_result_check 1/0, nb_return_check 1/0, nb_return_record_owner_ok 1/0, nb_stmt 3/0, nb_stream_arg_ok 1/0, nb_stream_expr_signed 1/0, nb_struct_fields 1/0, nrw_field_name_code 1/0, selftest_native_elf_fp_field 0/1 |
| cell | 24 | main.mind | records | nb_call_record_owner_args_ok 1/0, nb_count_expr 1/0, nb_count_struct_fields 1/0, nb_expr 4/0, nb_expr_proven_i64 1/0, nb_expr_proven_u8_input 1/0, nb_expr_struct_owner 1/0, nb_field_array_len_r 2/0, nb_field_array_rep_r 1/0, nb_field_array_status_r 2/0, nb_field_dtype 1/0, nb_field_offset 2/0, nb_field_recv_desc_r 1/0, nb_field_type_desc 2/0, nb_lower_fn_ctx 0/2, nb_lower_fn_home_run 0/1, nb_ptrc_src_w64 2/0, nb_return_record_owner_ok 1/0, nb_stream_arg_ok 1/0, nb_struct_fields 1/0, nrw_field_name_code 1/0, selftest_native_elf_fp_field 0/1 |
| cell | 32 | main.mind | 1 in `main` | nb_expr 2/0, nb_lower_fn_ctx 0/1, nb_lower_fn_home_run 0/1, selftest_native_elf_fp_field 0/1 |
| cell | 40 | main.mind | open jumps | nb_expr 2/0, nb_lower_fn_ctx 0/1, nb_lower_fn_home_run 0/1, selftest_native_elf_fp_field 0/1 |
| cell | 48 | nbt_jump_table.mind | their count | nb_expr 2/0, nbjt_bind 0/1 |
| cell | 56 | main.mind | open loops | nb_expr 1/0, nb_lower_fn_ctx 0/1, nb_lower_fn_home_run 0/1, selftest_native_elf_fp_field 0/1 |
| cell | 64 | main.mind, nb_walk_writes.mind | their cell | nb_expr 1/0, nb_lower_fn_ctx 0/1, nb_lower_fn_home_run 0/1, selftest_native_elf_fp_field 0/1 |
| cell | 72 | main.mind | width of the result | hm_return 1/0, nb_finish_body 1/0, nb_lower_fn_ctx 0/1, nb_lower_fn_home_run 0/1, nb_stmt 3/0, selftest_native_elf_fp_binop 0/1, selftest_native_elf_fp_expr 0/1, selftest_native_elf_fp_field 0/1, selftest_native_elf_fp_let 0/1, selftest_native_elf_fp_param 0/1 |
| cell | 80 | any part | not 0: the function is refused | hm_poison 0/1, nb_array_elems 0/2, nb_base_again 0/1, nb_cond_check 0/1, nb_const_list 0/2, nb_count_expr 0/1, nb_count_stmt 0/1, nb_expr 0/36, nb_fc_stage 0/2, nb_index_due 1/0, nb_index_refuse 0/1, nb_lets_bind 0/1, nb_loop_exit_ok 0/1, nb_lower_fn_ctx 1/6, nb_lower_fn_home_run 1/1, nb_mem_args 0/2, nb_mismatch 1/1, nb_origin_ann_ok 0/1, nb_origin_assignment 0/2, nb_origin_require_scalar 0/1, nb_place_read 0/1, nb_record_field_assign_stmt 0/2, nb_record_index_assign_stmt 0/5, nb_record_index_expr 0/7, nb_return_check 1/1, nb_slit_validate 0/1, nb_slit_validate_fields 0/2, nb_stmt 0/6, nb_store_stmt 0/1, nb_struct_fields 0/6, nb_u8_field_index_read 0/3, nb_val_arith_rax 0/1, nb_val_arith_shift_rax 0/1, nbb_call 1/2, nbb_fn_epilogue 1/2, nbcu_refuse 1/1, nbfb_sum 0/2, nbp_print 0/1, nbr_admit 0/1, nbx_call 0/2, selftest_native_elf_fp_binop 1/0, selftest_native_elf_fp_expr 1/0, selftest_native_elf_fp_field 1/1 |
| cell | 88 | main.mind | names that are assigned | hm_assign 1/0, nb_call_record_owner_args_ok 1/0, nb_expr 1/0, nb_fc_call_i32 1/0, nb_fc_i32_actual 1/0, nb_fc_local_ok 1/0, nb_fc_shadowed 1/0, nb_lower_fn_ctx 0/3, nb_lower_fn_home_run 0/1, nb_origin_args_ok 1/0, nb_result_check 1/0, nb_return_check 1/0, nb_return_record_owner_ok 1/0, nb_stmt 1/0, nb_stream_ident_signed 1/0, nbbc_cur_fn 1/0, selftest_dtk_plan 0/1, selftest_native_elf_fp_binop 0/1, selftest_native_elf_fp_expr 0/1, selftest_native_elf_fp_field 0/1, selftest_native_elf_fp_let 0/1, selftest_native_elf_fp_param 0/1 |
| cell | 96 | main.mind | the plan or the HOME context | hm_copy_slot 1/0, hm_ctx 1/0, hm_return 3/0, nb_bank_call 1/0, nb_const_list 3/0, nb_emit_merge_stores_s 2/0, nb_emit_while 2/0, nb_exit_flush_rest 2/0, nb_expr 44/0, nb_fc_stage 2/0, nb_if_merged_else_edge 2/0, nb_if_merged_then_edge 2/0, nb_if_stmt_merged 2/0, nb_if_stmt_simple 4/0, nb_if_value_simple 2/0, nb_leave_if_false 1/0, nb_lower_fn_ctx 0/3, nb_lower_fn_home_run 0/1, nb_mem_args 1/0, nb_nan_intrinsic 6/0, nb_place_read 1/0, nb_record_field_assign_stmt 2/0, nb_record_index_assign_stmt 5/0, nb_record_index_expr 3/0, nb_stmt 9/0, nb_store_stmt 1/0, nb_struct_fields 1/0, nb_table_block 1/0, nb_u8_field_index_read 3/0, nb_while_copyin 2/0, nb_wrap_bound_w 1/0, nbp_print 1/0, nbx_call 1/0, selftest_native_elf_fp_binop 0/1, selftest_native_elf_fp_expr 0/1, selftest_native_elf_fp_field 0/1, selftest_native_elf_fp_let 0/1, selftest_native_elf_fp_param 0/1 |
| cell | 104 | main.mind | literal bytes | nb_const_list 1/0, nb_const_list_texts 1/0, nb_expr 1/0, nb_lower_fn_ctx 0/2, nb_lower_fn_home_run 0/1, nbx_table_of 1/0, nbzm_begin 1/0, nbzm_made 1/0 |
| cell | 112 | main.mind | room for names | nb_lets_bind 1/0, nb_lower_fn_ctx 0/2, nb_lower_fn_home_run 0/1, selftest_dtk_plan 0/1, selftest_native_elf_fp_binop 0/1, selftest_native_elf_fp_expr 0/1, selftest_native_elf_fp_field 0/1, selftest_native_elf_fp_let 0/1, selftest_native_elf_fp_param 0/1 |
| cell | 120 | main.mind | emission context | nb_const_list 1/0, nb_const_list_texts 1/0, nb_expr 7/0, nb_fc_call_i32 1/0, nb_lower_fn_ctx 0/2, nb_lower_fn_home_run 0/1, nb_nan_intrinsic 1/0, nb_own_text 1/0, nb_stream_site_ok 1/0, nbx_table_of 1/0 |
| cell | 128 | nb_branch_memo.mind, main.mind | memo of the branches; the count gives its own to the emitter | nb_lower_fn_ctx 1/1, nbwm_of 1/1 |
| cell | 136 | main.mind | allocator class (nb_alloc_select.mind) | nb_expr 3/0, nb_lower_fn_ctx 0/2, nb_lower_fn_home_run 0/1, nb_own_text 1/0, nbas_site_am 1/0 |
| cell | 144 | main.mind | 1 at a user site of an allocation | nb_lower_fn_ctx 0/2, nb_lower_fn_home_run 0/1, nbas_site_am 1/0 |
| cell | 152 | nb_cond_jump.mind | the condition that a jump asks for | nbcj_answer 0/1, nbcj_ask 0/1, nbcj_take 1/1 |
| cell | 160 | nb_cond_jump.mind | its answer | nbcj_answer 1/1, nbcj_answer_flags 0/1, nbcj_answer_int 0/1, nbcj_answer_val 0/2, nbcj_ask 0/1, nbcj_turn 1/1 |
| cell | 168 | nb_frame_array.mind | the body whose array literals have no mark yet | nbfa_begin 0/1, nbfa_framed 1/1 |
| cell | 176 | nb_frame_array_block.mind | words of the frame blocks so far | nbfb_sum 1/1 |
| cell | 184 | nb_assert.mind | record of the places of the asserts | nbat_cell_put 0/1, nbat_made 1/0 |
| cell | 192 | nb_frame_array_block.mind | chain of the frame blocks (nbfb_note) | nb_lower_fn_ctx 1/0, nb_lower_fn_home_run 2/0, nbfb_note 1/1 |
| home | 0 | main.mind | 0: this is no plan of registers | hm_new_ctx |
| home | 8 | main.mind | mark 1 | hm_new_ctx 0/1 |
| home | 16 | main.mind | mark 2 | hm_new_ctx 0/1 |
| home | 24 | main.mind | names per block | hm_break 1/0, hm_continue 1/0, hm_new_ctx 0/1, hm_patch_breaks 1/0, hm_while 1/0 |
| home | 32 | main.mind | their count | hm_break 1/1, hm_continue 1/0, hm_new_ctx 0/1, hm_while 3/1 |
| home | 40 | main.mind | their room | hm_break 1/0, hm_new_ctx 0/1 |
| home | 48 | main.mind | loop depth | hm_break 1/0, hm_new_ctx 0/1, hm_stmt 2/0, hm_while 1/2 |
| home | 64 | main.mind, nb_walk_writes.mind | values | hm_new_ctx 0/1, nw_keep 1/1 |
| home | 72 | main.mind | room for jumps | hm_je 1/0, hm_jmp 1/0, hm_new_ctx 0/1 |
| home | 80 | main.mind | room for lets | hm_bind 1/0, hm_new_ctx 0/1 |
| home | 88 | nb_opt_home_start.mind | the register homes | hm_new_ctx 0/1, nbh_attach 0/1 |
| home | 96 | main.mind | 1: the value is asked for as a `let` | hm_new_ctx 0/1, nb_use_base 1/2, nb_use_index 1/0 |
| plan | 0 | nb_opt_home.mind | the run: 1 record, 2 final | nbh_new |
| plan | 8 | nb_opt_home.mind | parameters | nbh_new 0/1, nbh_share_copy 2/0, nbh_whole 1/0, nbha_open 1/0, nbhl_find 1/0, nbtq_again 1/0 |
| plan | 16 | nb_opt_home_start.mind | values | nbcm_step 1/0, nbcv_ok 1/0, nbh3_reads 1/0, nbh_bind 1/0, nbh_enter 1/0, nbh_give 1/0, nbh_ids 1/0, nbh_index_takes 1/0, nbh_leave 1/0, nbh_plan 0/1, nbh_proof 1/0, nbh_read 1/0, nbh_read_raw 1/0, nbh_reg 1/0, nbh_root 1/0, nbh_share 1/0, nbha_step 1/0, nbha_tables 1/0, nbhc_verify 1/0, nbhl_new 2/0, nbhm_move_ok 1/0, nbhm_verify 1/0, nbhp_frame_ok 1/0, nbhp_moves 1/0, nbhp_new 1/0, nbhv_live 1/0, nbhv_more 1/0, nbhv_ok 1/0 |
| plan | 24 | nb_opt_home.mind | the log | nbh3_reads 1/0, nbh_at 1/0, nbh_log 1/0, nbh_new 0/1, nbh_want 1/0, nbhc_round 1/0, nbhc_word 1/0, nbhp_log 1/0, nbhp_new 1/0, nbhv_word 1/0, nbsg_log 1/0, nbsu_marked 1/0 |
| plan | 32 | nb_opt_home.mind | its count | nbcm_one 1/0, nbcm_step 1/0, nbh3_reads 1/0, nbh_index_takes 1/0, nbh_log 1/1, nbh_plan 1/0, nbh_read 1/0, nbh_share 1/0, nbh_want 1/0, nbha_open 1/0, nbha_step 1/0, nbha_tables 1/0, nbhc_round 1/0, nbhl_in_block 1/0, nbhl_new 1/0, nbhl_walk 1/0, nbhm_verify 1/0, nbhp_new 1/0, nbhv_live 1/0, nbhw_votes 1/0 |
| plan | 40 | nb_opt_home.mind | its room | nbh_close 1/0, nbh_dense 1/0, nbh_log 1/0, nbh_new 0/1, nbtq_again 1/0 |
| plan | 48 | nb_opt_home.mind | final operations | nbh_close 1/0, nbh_new 0/1, nbhm_take 1/0 |
| plan | 56 | nb_opt_home.mind | their count | nbh_close 1/1, nbhm_take 1/0, nbhm_verify 1/0 |
| plan | 64 | nb_opt_home.mind | why there is no plan | nbh_plan 2/0, nbh_proof 1/0, nbh_read 2/0, nbh_why 1/1 |
| plan | 72 | nb_opt_home.mind | loops | nbct_plain 1/0, nbh_loop 1/0, nbh_loop_in 1/0, nbh_loop_out 1/0, nbh_new 0/1, nbh_read 2/0, nbhc_loop_at 1/0 |
| plan | 80 | nb_opt_home.mind | their count | nbh_close_from 1/0, nbh_cut 1/0, nbh_loop_in 1/1, nbh_read 1/0, nbh_whole 1/0, nbhc_loop_at 1/0 |
| plan | 88 | nb_opt_home.mind | the innermost open loop | nbct_top 1/0, nbh_loop_in 1/2, nbh_loop_open 1/0, nbh_loop_out 1/1, nbh_new 0/1, nbh_plan 1/0 |
| plan | 96 | nb_opt_home.mind | loops met by the final run | nbh_loop_in 1/1 |
| plan | 104 | nb_opt_home_share.mind | root of each value | nbh_join 1/0, nbh_root 1/0, nbh_share 0/1, nbhc_root 1/0 |
| plan | 112 | nb_opt_home_start.mind | register of each root now | nbh_plan 0/1, nbh_reg 1/0, nbh_set_reg 1/0 |
| plan | 120 | nb_opt_home_plan.mind | units | nbh_give 0/1, nbh_unit 1/0 |
| plan | 128 | nb_opt_home_plan.mind | their count | nbh_drain_units 1/0, nbh_fill_units 1/0, nbh_give 0/1, nbh_plan 2/0, nbh_try 1/1, nbhc_leave 1/0, nbhc_units 1/0, nbhl_taken 1/0, nbhm_home 1/0, nbhm_is_unit 1/0, nbhm_units 1/0, nbhp_moves 1/0 |
| plan | 136 | nb_opt_home_start.mind | type tags of the record run | nbh_attach 0/1, nbh_is_f64 1/0 |
| plan | 144 | nb_opt_home_start.mind | code of the record run | nbcm_one 1/0, nbcv_one 1/0, nbh_plan 0/1, nbh_read 1/0, nbha_open 1/0, nbha_step 1/0, nbhc_op_mask 1/0, nbhc_raw 1/0, nbhl_new 1/0, nbhm_same 1/0, nbhp_op 1/0, nbhp_out 1/0, nbhp_raw 1/0, nbhv_added 1/0, nbhv_more 1/0, nbhv_one 1/0, nbhv_run 1/0, nbhv_store 1/0, nbsg_op 1/0 |
| plan | 152 | nb_opt_home_start.mind | its length | nbh_plan 0/1, nbh_read 1/0, nbhc_op_mask 1/0, nbhc_verify 1/0, nbhc_way 1/0, nbhl_new 1/0, nbhm_verify 1/0, nbhp_new 1/0 |
| plan | 160 | nb_opt_home_facts.mind | 1 for a value bound to its slot | nbcm_one 1/0, nbcv_ok 1/0, nbh3_dead 1/0, nbh_bind 1/0, nbh_bound 1/0, nbh_read 0/1, nbha_open 1/0, nbha_quiet 1/0, nbhv_still 1/0, nbhv_value 1/0 |
| plan | 168 | nb_opt_home_plan.mind | kept registers in use | nbh_give 0/1, nbh_kept 1/0, nbh_try 2/1, nbhm_next 2/0, nbhp_frame_ok 1/0, nbhp_kept_ok 1/0, nbhp_moves 1/0, nbhp_raw 1/0 |
| plan | 176 | nb_opt_home_fill.mind | position behind the parameters | nbh_enter 0/1, nbh_read_raw 1/0, nbh_whole 1/0, nbhm_same 1/0, nbhp_frame_ok 1/0 |
| plan | 184 | nb_opt_home_facts.mind | register events | nbh_event 1/0, nbh_event_at 1/0, nbh_events_in 1/0, nbh_read 0/1 |
| plan | 192 | nb_opt_home_facts.mind | their count | nbh_event 1/1, nbh_event_at 1/1, nbh_events_in 1/0, nbh_read 0/1 |
| plan | 200 | nb_opt_home.mind | begin of the open operation | nbh_begin 1/1, nbh_close 1/1, nbh_mark 1/0, nbh_mem_end 1/0, nbh_new 0/1 |
| plan | 208 | nb_opt_home_facts.mind | jumps times values | nbh_read_raw 2/1 |
| plan | 216 | nb_opt_home_facts.mind | jumps outside of the operations | nbh_jump 1/0, nbh_leaves 1/0, nbh_read 0/1, nbhl_new 1/0 |
| plan | 224 | nb_opt_home_facts.mind | their count | nbh_jump 1/1, nbh_leaves 1/0, nbh_read 0/1, nbhl_new 1/0 |
| plan | 232 | nb_opt_home.mind | where the frame is made | nbh_frame_is 0/1, nbh_framed 1/0 |
| plan | 240 | nb_opt_home.mind | the frame of the last run | nbh_frame_is 0/1, nbh_framed 1/0 |
| plan | 248 | nb_opt_home.mind | how often each value is read | nbh3_dead 1/0, nbh3_reads 0/1 |
| plan | 256 | nb_opt_home_start.mind | the registers that each operation touches, and the numbers of its addresses | nbh_plan 0/1, nbhc_op_mask 1/0, nbhm_op 1/0, nbhm_op_mask 1/0 |
| plan | 264 | nb_opt_home.mind | where the jump back of each loop comes to | nbct_plain 1/0, nbct_top 1/0, nbh_loop_in 1/0, nbh_new 0/1, nbhc_loop_at 1/0 |
| plan | 272 | nb_opt_home.mind | the blocks of the frame of the last run | nbh_frame_is 0/1, nbh_framed 1/0 |
| plan | 280 | nb_opt_addr.mind | the address of each value that is one, in parts | nbh_index_takes 1/0, nbha_one 1/0, nbha_record 1/0, nbha_step 0/1, nbhv_more 1/0, nbhv_ok 1/0 |
| plan | 288 | nb_opt_cast.mind | the conversion whose remainder is one operation with it | nbcm_one 1/0, nbcm_record 1/0, nbcm_step 0/1, nbcv_ok 1/0 |
| plan | 296 | nb_opt_home_plan.mind | the operations that can take rdx for an index | nbh_index_takes 0/1, nbhc_op_mask 1/0, nbhp_only 1/0 |
| plan | 304 | nb_opt_turn_cells.mind | what the check of the turned loops notes in the record run | nbtg_notes 1/0, nbtq_cell 1/1, nbtq_loop 1/0, nbtq_ok 1/0 |
| plan | 312 | nb_opt_turn_check.mind | the loops that stay as written after a refusal | nbtq_may 1/0, nbtq_refuse 1/1 |
| walk | 0 | nb_opt_home_walk.mind | the places of each value now | nbhc_verify |
| walk | 8 | nb_opt_home_walk.mind, nb_opt_home_ways.mind | 1: this place is reached | nbhc_arrive 1/1, nbhc_back 1/0, nbhc_fill 1/0, nbhc_join 1/1, nbhc_leap 1/0, nbhc_meet 1/0, nbhc_raw 0/2, nbhc_read 1/0, nbhc_round 0/1 |
| walk | 16 | nb_opt_home_walk.mind | the jumps forward that come in at each place | nbhc_round 1/0, nbhc_verify 0/1, nbhc_way 1/0 |
| walk | 24 | nb_opt_home_walk.mind | sets behind the start of each loop | nbhc_top 1/0, nbhc_verify 0/1, nbhc_way 1/0 |
| walk | 32 | nb_opt_home_walk.mind, nb_opt_home_ways.mind | something changed | nbhc_arrive 1/1, nbhc_meet 0/2, nbhc_verify 1/2 |
| walk | 40 | nb_opt_home_check.mind, nb_opt_home_walk.mind | the plan is wrong | nbhc_bad 0/1, nbhc_round 1/0, nbhc_verify 2/1 |
| walk | 48 | nb_opt_home_walk.mind | register of each root now | nbhc_leave 1/0, nbhc_place 1/0, nbhc_raw_slot 1/0, nbhc_round 1/0, nbhc_units 1/0, nbhc_verify 0/1, nbhc_write 1/0 |
| walk | 56 | nb_opt_home_walk.mind | values | nbhc_arrive 1/0, nbhc_meet 1/0, nbhc_raw_slot 1/0, nbhc_verify 0/1 |
| walk | 64 | nb_opt_home_walk.mind | cell of the instruction reader | nbhc_op 1/0, nbhc_raw 1/0, nbhc_verify 0/1 |
| walk | 72 | nb_opt_home_check.mind, nb_opt_home_walk.mind | one bit for each register with a list | nbhc_holds 1/1, nbhc_lose 1/1, nbhc_round 0/1 |
| walk | 80 | nb_opt_home_walk.mind | the list of each register | nbhc_holds 1/0, nbhc_lose 1/0, nbhc_round 1/0, nbhc_verify 0/1 |
| walk | 88 | nb_opt_home_check.mind, nb_opt_home_walk.mind | the log of the changes | nbhc_join 1/0, nbhc_more 1/1, nbhc_put 1/0, nbhc_verify 0/1 |
| walk | 96 | nb_opt_home_check.mind, nb_opt_home_walk.mind | its room | nbhc_more 0/1, nbhc_put 1/0, nbhc_verify 0/1 |
| walk | 104 | nb_opt_home_check.mind, nb_opt_home_walk.mind | the number of changes | nbhc_join 1/0, nbhc_leap 1/0, nbhc_put 1/1, nbhc_round 1/1, nbhc_verify 0/1 |
| walk | 112 | nb_opt_home_walk.mind | that number at the start of the round | nbhc_join 1/0, nbhc_put 1/0, nbhc_round 0/1 |
| walk | 120 | nb_opt_home_check.mind | the first value of each root | nbhc_back 1/0, nbhc_families 0/1, nbhc_fill 1/0, nbhc_lose_slot 1/0 |
| walk | 128 | nb_opt_home_check.mind | the next value of the same root | nbhc_back 1/0, nbhc_families 0/1, nbhc_fill 1/0, nbhc_lose_slot 1/0 |
| walk | 136 | nb_opt_home_walk.mind | rows of the joins | nbhc_joined 1/0, nbhc_keep 1/0, nbhc_undo 1/0, nbhc_verify 0/1 |
| walk | 144 | nb_opt_home_walk.mind | the values of those rows | nbhc_joined 1/0, nbhc_keep 1/0, nbhc_undo 1/0, nbhc_verify 0/1 |
| walk | 152 | nb_opt_home_walk.mind, nb_opt_home_ways.mind | the last mark | nbhc_join 1/1, nbhc_verify 0/1 |
| walk | 160 | nb_opt_home_walk.mind | the tops of loops that the walk met | nbhc_top 1/0, nbhc_verify 0/1, nbhc_way 1/0 |
| flag | 0 | main.mind | argv is read | nb_entry_prefix |
| flag | 1-2 | nb_part_dispatch.mind | start guards: ymm, rdtscp | nb_entry_prefix |
| flag | 3 | nb_opt_level.mind | the level full | nbo_flag_full |
| flag | 4 | nb_alloc_select.mind | allocator class RECLAIM | nbas_flag_reclaim |
| flag | 5 | nb_alloc_select.mind | a user allocation gives 0 | nbas_flag_ret0 |
| flag | 6-63 | nb_assert.mind | address of the record of `nbat_places`; its word 0 is the first user byte (`nbo_user_lo`) | nbat_places, nbo_user_lo |
| pass | 1 | nb_opt_licm.mind | values out of a loop | nbl_fn_body 1/0 |
| pass | 2 | nb_opt_home.mind | register homes | hm_wants_homes 1/0, nb_lower_fn_home_ctx 1/0, nb_opt_plan 1/0 |
| pass | 4 | nb_opt_inline_rw.mind | calls in place | nbi_closed 1/0, nbu_begin 1/0 |
| pass | 8 | nb_loop_fill.mind | the loop fill rule | nbfl_fn_node 1/0 |
| pass | 16 | nb_loop_test_gate.mind | the row test | nbrt_fn_node 1/0 |
| pass | 32 | nb_loop_keep.mind | the counter table rule | nbkp_fn_node 1/0 |
| pass | 64 | nb_opt_cols.mind | neighbour columns | nbcg_fn_node 1/0 |
| pass | 256 | nb_masked_copy_site.mind | the column rule | nbss_fn_node 1/0 |
| pass | 512 | nb_opt_text.mind | a constant text is read in place in a loop | nbtx_fn 1/0 |
| byte | 1 | nb_loop_fill_node.mind | the names of the loop fill rule and of the counter table rule | nbfn_text 0/1 |
| byte | 2 | nb_opt_cols_node.mind | the names of the column rule; its second reading holds the tree against the same names | nbcn_text 0/1, nbcv_text 0/1 |
| byte | 3 | nb_opt_base.mind | the names of the shared address rule, 3 bytes; the second reading of the columns has names of 2 bytes for itself, in no tree that is compiled | nbcv_atom_leaf 0/1, nbob_name 0/1 |
| byte | 4 | nb_loop_test_tree.mind | the names K0 to K7 of the row test | nbrt_text 0/1 |
| byte | 5 | nb_table_code.mind | the callees of the blocks of constant code (`callee`) | nbtc_word 0/1 |
| byte | 37 | nb_opt_rows_make.mind | the kernels of a row, `%` | nbrw_hidden 0/1 |
| literal | 0 | nb_parse_node.mind | an array | ast_new_array_lit |
| literal | 1 | nb_parse_node.mind | a tuple | ast_new_tuple_lit |
| literal | 2-3 | nb_frame_array.mind | the answer about the frame | nbfa_mark, nbfa_unmark |
| literal | 4- | nb_const_list.mind | address of the record of a constant list (`ast_list_record`) | ncl_mark, ast_list_record |
| name | 3 | nb_opt_call.mind | the size of the function as a callee | nbj_size |
| name | 4 | nb_opt_inline_rw.mind | its body with the calls put in place | nbi_inlined, nbi_opens |
| name | 5 | nb_narrow_rebind.mind, nb_opt_call_index.mind, nb_opt_unused.mind | the mark 7178 of a refused twin has it first; else, for the first function, the index of all functions, and for another one 1 = it is not written | nrb_refuse_if, nbix_build, nbu_end, nbu_gone |
| name | 6 | nb_opt_inline_rw.mind | its body behind the hoist | nbi_fn_body, nbi_opens |
| if | 6 | main.mind | 1 when something reads the value (`nb_if_mark_obs`) | nb_if_mark_obs |
| loop | 1 | nb_loop_test.mind | the loop that the row test makes from a range | nbrt_new_loop |
| loop | 2 | nb_loop_test.mind | the loop as written behind that one; no table for it | nbrt_old_loop |
| loop | 3 | nb_loop_ahead_tree.mind | the loop that fills a table in front of a loop | nbau_fill |
| loop | 4 | nb_loop_ahead_tree.mind | the loop that reads this table | nbau_loop |
| loop | 5 | nb_opt_cols_make.mind | the rows that the columns keep as written (`nbfn_rows_kept`); no table for them, and the row test keeps the mark | nbfn_rows_kept |
| callee | 67 | nb_masked_copy.mind | `C`: the block of a column | nbsr_column 0/1, nbtc_kind 1/0 |
| callee | 70 | nb_table_code.mind | `F`: the block that fills a table | nbfn_text 0/1, nbtc_kind 1/0 |
| callee | 82 | nb_table_code.mind | `R`: the block of the rows that read it | nbfn_text 0/1, nbtc_kind 1/0 |
| term | 0 | nbhq_mul | a product |
| term | 1 | nbhx_alu | or |
| term | 4 | nbhx_alu, nbhx_to_rem | and |
| term | 6 | nbhx_alu | xor |
| term | 14 | nbhx_two | a byte in a register |
| term | 15 | nbhx_two | the 0 or 1 of a condition |
| term | 20-22 | nbhx_one_nan | the one NaN: rax, r10 and the flags |
| term | 23 | nbhx_to_int, nbhx_to_rem, nbhh_term | f64 to i64 |
| term | 25 | nbhx_alu, nbhx_index | a comparison of 64 bits |
| term | 26 | nbhx_alu | a comparison of 32 bits |
| term | 27 | nbhx_two | a comparison of two f64 |
| term | 28 | nbhx_one_wide, nbhx_to_rem | a shift to the right by a number, zeros come in |
| term | 29 | nbhx_one_wide | the same, the sign comes in |
| term | 34 | nbhx_one_wide, nbhx_group, nbhx_to_rem | the sign for a division |
| term | 35-36 | nbhx_group | the two answers of a division |
| term | 40-43 | nbhx_one_wide | a shift by cl |
| term | 50-51 | nbhx_f64 | the sum and the product of two f64 |
| term | 54 | nbhx_f64 | their difference |
| term | 56 | nbhx_f64 | their quotient |
| term | 57 | nbhx_f64 | the square root |
| term | 58 | nbhx_f64 | i64 to f64 |
| term | 90-97 | nbhx_block | the blocks of nb_table_bytes.mind |
| term | 98-103 | nbhx_column | the block of nb_masked_copy_bytes.mind |
| term | 104 | nbhx_rem | the remainder of two f64 |
| term | 105-106 | nbhx_print | the print of a text, of a number |
| term | 110 | nbhx_index | the test of an index |

A code of a term that is calculated. Each number that it can reach has to be a code of its function. The last word is the text that
keeps the other values away, with the function where it stands; without this text the row is red.

| code | function | values | kept by |
|---|---|---|---|
| `sel` | nbhx_alu | sel 1 4 6 | nbhx_alu `if sel == 7 {` `if sel == 0 {` `if sel == 5 {` `if (sel == 2) as i64 + (sel == 3) as i64 == 1 {` |
| `26 - width / 64` | nbhx_alu | width 32 64 | nbhx_one `if w == 16 {` |
| `28 + sel / 7` | nbhx_one_wide | sel 5 7 | nbhx_one_wide `if sel != 5 {` `if sel != 7 {` |
| `36 + sel` | nbhx_one_wide | sel 4 5 6 7 | nbhx_one_wide `if sel >= 4 {` `* is1;` |
| `90 + rows` | nbhx_block | rows 0 1 | nbhx_blocks `nbhx_block(m, (nbtc_rows_first() == w) as i64)` |
| `code` | nbhx_print | code 105 106 | nbhx_blocks `return nbhx_print(m, 105);` `return nbhx_print(m, 106);` |
| `op - 38` | nbhx_f64 | op 88 89 92 94 | nbhx_f64 `(op == 88) as i64 + (op == 89) as i64 + (op == 92) as i64 + (op == 94) as i64;` `== 1 {` |
