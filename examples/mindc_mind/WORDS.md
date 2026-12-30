# Numbers and words that more than one part could take

Two changes that take the same number merge as clean text and give wrong code. So each number and each word has
one row here, with the part that owns it, and `intrinsic_id_table_lint.py` compares the rows with the sources: a
number with two rows, a use without a row and a row without a use are red. A new number gets its row first.

- `kind`: the kind of a call that a part gives (`nb*_id`, `nb*_kind`). The next free one is 122.
- `cell`: a word of the cell of a function (`nbwm_cell`), by its offset. The owner writes it. The next free one is +200.
- `home`: a word of the context of the HOME lowering (`hm_new_ctx`), which stands in word +96 of the cell.
- `plan`: a word of the record of the register homes (`nbh_new`), which stands in word +88 of the HOME context. The next free one is +320.
- `flag`: a bit of the flags word of a compile (`uses_argv`). None is free.
- `pass`: a bit of `nbo_pass_mask`. This mask is no flags word: bit 3 there is the level, 8 here is the loop fill rule.
- `literal`: child word 0 of an array literal.
- `name`: a word of the name leaf of a function. The parser leaves words 3 to 6 empty.
- `if`: a word of an `if` node that is no child. Word 7 is the type of the value, as in each node, and holds no mark.
- `loop`: word 6 of a While. The parser leaves it 0. The next free one is 6.
- `callee`: the second byte of a callee that no source can spell: byte 5, this one, `3`, `0`.

| space | number | owner | meaning |
|---|---|---|---|
| kind | 60-66 | nb_x86_vex.mind | `__mind_ymm_*` rows of a loop body |
| kind | 67 | nb_cpu_features.mind | the features of the processor |
| kind | 68-69 | nb_measure.mind | rdtsc and its pair |
| kind | 70-83 | nb_x86_ymm_bank.mind | the register bank of ymm values |
| kind | 84-86 | nb_shm.mind | fences and atomic words |
| kind | 87 | nb_group_sum_acc.mind, nb_group_sum_bank.mind | the group sum over the bank |
| kind | 88 | nb_group_sum_acc.mind | the group sum of one accumulator |
| kind | 89 | nb_group_walk.mind | the walk over a group |
| kind | 90-92 | nb_shm.mind | mmap, munmap, ftruncate |
| kind | 93 | nb_measure.mind | perf_event_open |
| kind | 94-99 | nb_x86_ymm_epi.mind | the epilogue rows of the bank |
| kind | 120 | nb_measure.mind | `__mind_time_now_ns`, the clock of std.time |
| kind | 121 | nb_assert.mind | the trap of an `assert` |
| kind | 201-208 | nb_opt_rows_emit.mind | `%fit1` to `%fit8`: does a row lie in the arena |
| kind | 211-218 | nb_opt_rows_emit.mind | `%fil1` to `%fil8`: the row in words of 8 bytes |
| kind | 231 | nb_opt_cols_kernel.mind | `%cols`: the columns that wait, 16 side by side |
| kind | 232 | nb_opt_cols_kernel.mind | `%cola`: the same columns one after the other |
| cell | 0 | main.mind | names bound so far |
| cell | 8 | main.mind | type tag of each slot |
| cell | 16 | main.mind | return types |
| cell | 24 | main.mind | records |
| cell | 32 | main.mind | 1 in `main` |
| cell | 40 | main.mind | open jumps |
| cell | 48 | nbt_jump_table.mind | their count |
| cell | 56 | main.mind | open loops |
| cell | 64 | main.mind, nb_walk_writes.mind | their cell |
| cell | 72 | main.mind | width of the result |
| cell | 80 | any part | not 0: the function is refused |
| cell | 88 | main.mind | names that are assigned |
| cell | 96 | main.mind | the plan or the HOME context |
| cell | 104 | main.mind | literal bytes |
| cell | 112 | main.mind | room for names |
| cell | 120 | main.mind | emission context |
| cell | 128 | nb_branch_memo.mind, main.mind | memo of the branches; the count gives its own to the emitter |
| cell | 136 | main.mind | allocator class (nb_alloc_select.mind) |
| cell | 144 | main.mind | 1 at a user site of an allocation |
| cell | 152 | nb_cond_jump.mind | the condition that a jump asks for |
| cell | 160 | nb_cond_jump.mind | its answer |
| cell | 168 | nb_frame_array.mind | the body whose array literals have no mark yet |
| cell | 176 | nb_frame_array_block.mind | words of the frame blocks so far |
| cell | 184 | nb_assert.mind | record of the places of the asserts |
| cell | 192 | nb_frame_array_block.mind | chain of the frame blocks (nbfb_note) |
| home | 0 | main.mind | 0: this is no plan of registers |
| home | 8 | main.mind | mark 1 |
| home | 16 | main.mind | mark 2 |
| home | 24 | main.mind | names per block |
| home | 32 | main.mind | their count |
| home | 40 | main.mind | their room |
| home | 48 | main.mind | loop depth |
| home | 64 | main.mind, nb_walk_writes.mind | values |
| home | 72 | main.mind | room for jumps |
| home | 80 | main.mind | room for lets |
| home | 88 | nb_opt_home_image2.mind | the register homes |
| home | 96 | main.mind | 1: the value is asked for as a `let` |
| plan | 0 | nb_opt_home.mind | the run: 1 record, 2 final |
| plan | 8 | nb_opt_home.mind | parameters |
| plan | 16 | nb_opt_home_image2.mind | values |
| plan | 24 | nb_opt_home.mind | the log |
| plan | 32 | nb_opt_home.mind | its count |
| plan | 40 | nb_opt_home.mind | its room |
| plan | 48 | nb_opt_home.mind | final operations |
| plan | 56 | nb_opt_home.mind | their count |
| plan | 64 | nb_opt_home.mind | why there is no plan |
| plan | 72 | nb_opt_home.mind | loops |
| plan | 80 | nb_opt_home.mind | their count |
| plan | 88 | nb_opt_home.mind | the innermost open loop |
| plan | 96 | nb_opt_home.mind | loops met by the final run |
| plan | 104 | nb_opt_home_share.mind | root of each value |
| plan | 112 | nb_opt_home_image2.mind | register of each root now |
| plan | 120 | nb_opt_home_plan.mind | units |
| plan | 128 | nb_opt_home_plan.mind | their count |
| plan | 136 | nb_opt_home_image2.mind | type tags of the record run |
| plan | 144 | nb_opt_home_image2.mind | code of the record run |
| plan | 152 | nb_opt_home_image2.mind | its length |
| plan | 160 | nb_opt_home_facts.mind | 1 for a value bound to its slot |
| plan | 168 | nb_opt_home_plan.mind | kept registers in use |
| plan | 176 | nb_opt_home_ops2.mind | position behind the parameters |
| plan | 184 | nb_opt_home_facts.mind | register events |
| plan | 192 | nb_opt_home_facts.mind | their count |
| plan | 200 | nb_opt_home.mind | begin of the open operation |
| plan | 208 | nb_opt_home_facts.mind | jumps times values |
| plan | 216 | nb_opt_home_facts.mind | jumps outside of the operations |
| plan | 224 | nb_opt_home_facts.mind | their count |
| plan | 232 | nb_opt_home.mind | where the frame is made |
| plan | 240 | nb_opt_home.mind | the frame of the last run |
| plan | 248 | nb_opt_home.mind | how often each value is read |
| plan | 256 | nb_opt_home_image2.mind | the registers that each operation touches, and the numbers of its addresses |
| plan | 264 | nb_opt_home.mind | where the jump back of each loop comes to |
| plan | 272 | nb_opt_home.mind | the blocks of the frame of the last run |
| plan | 280 | nb_opt_addr.mind | the address of each value that is one, in parts |
| plan | 288 | nb_opt_cast.mind | the conversion whose remainder is one operation with it |
| plan | 296 | nb_opt_home_plan.mind | the operations that can take rdx for an index |
| plan | 304 | nb_opt_turn_check.mind | what the check of the turned loops notes in the record run |
| plan | 312 | nb_opt_turn_check.mind | the loops that stay as written after a refusal |
| flag | 0 | main.mind | argv is read |
| flag | 1-2 | nb_part_dispatch.mind | start guards: ymm, rdtscp |
| flag | 3 | nb_opt_level.mind | the level full |
| flag | 4 | nb_alloc_select.mind | allocator class RECLAIM |
| flag | 5 | nb_alloc_select.mind | a user allocation gives 0 |
| flag | 6-63 | nb_assert.mind | address of the record of `nbat_places`; its word 0 is the first user byte (`nbo_user_lo`) |
| pass | 1 | nb_opt_licm.mind | values out of a loop |
| pass | 2 | nb_opt_home.mind | register homes |
| pass | 4 | nb_opt_inline_rw.mind | calls in place |
| pass | 8 | nb_loop_fill.mind | the loop fill rule |
| pass | 16 | nb_loop_test_gate.mind | the row test |
| pass | 32 | nb_loop_keep.mind | the counter table rule |
| pass | 64 | nb_opt_cols.mind | neighbour columns |
| pass | 256 | nb_masked_copy_site.mind | the column rule |
| literal | 0 | nb_parse_node.mind | an array |
| literal | 1 | nb_parse_node.mind | a tuple |
| literal | 2-3 | nb_frame_array.mind | the answer about the frame |
| literal | 4- | nb_const_list.mind | address of the record of a constant list (`ast_list_record`) |
| name | 3 | nb_opt_call.mind | the size of the function as a callee |
| name | 4 | nb_opt_inline_rw.mind | its body with the calls put in place |
| name | 5 | nb_narrow_rebind.mind, nb_opt_call_index.mind | the mark 7178 of a refused twin; else, for the first function, the index of all functions |
| name | 6 | nb_opt_inline_rw.mind | its body behind the hoist |
| if | 6 | main.mind | 1 when something reads the value (`nb_if_mark_obs`) |
| loop | 1 | nb_loop_test.mind | the loop that the row test makes from a range |
| loop | 2 | nb_loop_test.mind | the loop as written behind that one; no table for it |
| loop | 3 | nb_loop_ahead_tree.mind | the loop that fills a table in front of a loop |
| loop | 4 | nb_loop_ahead_tree.mind | the loop that reads this table |
| loop | 5 | nb_opt_cols_make.mind | the rows that the columns keep as written (`nbfn_rows_kept`); no table for them, and the row test keeps the mark |
| callee | 70 | nb_table_code.mind | `F`: the block that fills a table |
| callee | 82 | nb_table_code.mind | `R`: the block of the rows that read it |
