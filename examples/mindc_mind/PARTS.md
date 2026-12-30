# Compiler part files

`main.mind` is the crate root of the self-host compiler. The compiler also has
part files (`nb_*.mind`, `nbx_*.mind`, `tc_std_surface_table.mind`). One list,
`COMPILER_COMPONENTS` in `_selfhost_sources.py`, names them in their fixed
order, and every composer reads it (native stream, `.so` build, mic3 flip
oracle, fixed-point and native-ELF smokes).

## The part rule

A part calls `std.*` and other parts only. It never calls a `main.mind` fn: in
the `Mind.toml` build each part is a separate module, and `main.mind` (the
crate root) is not importable, so such a call fails with E2003.

## Shared emitter helpers

The emitter helpers that `main.mind` and the parts share live in
`nb_emit_core*.mind` (today: `nb_emit_core.mind`). A lane part imports them:

```
import nb_emit_core;
```

They are: `load_byte`, `nb_push`, `nb_le`, `nb_slot_disp`, `nb_store_rax`,
`nb_load_rax`, `nb_i32le_signed`, `nb_emit_store_i64`, `nb_emit_load_i64`,
`nb_emit_free_xor`, the value-home group `nb_val_load_rax`, `nb_val_store_rax`
(both emit through `nbr_def` / `nbr_use` of `nb_opt_lsra.mind`), `nb_poison_def`,
`nb_vex2`, `nb_vex3`, `tc_shoc_word_byte`, `tc_shoc_span_word_len`,
`tc_shoc_span_word_eq`, `tc_shoc_span_eq`, `nbx_put`, and the system-call group
`nb_emit_syscall`, `nb_emit_sysargs`, `nb_load_sysarg`, `nb_load_argreg`,
`nb_argreg_field`, `nb_argreg_ext`.

Never move or copy a shared helper inside a lane, and never write a private
twin of one (`nbm_le`, `nbm_store_rax` and the like). Two definitions of one
name break the composed unit; a private twin is a second encoder that can
drift from the first.

## Adding a shared helper

1. Find the helper and every `main.mind` fn it calls (its call closure), with
   `mg <symbol>`, `mg <symbol> --callers`, `mg <symbol> --impact --expand` and
   grep.
2. Check that no Rust test reads the fn out of `main.mind` by name (grep
   `tests/` and `src/` for the name). If one does, the helper stays in
   `main.mind` until that test reads the composed compiler library.
3. Move (never copy) the helper and its closure, each with its comment, into
   `nb_emit_core.mind`. If the file would pass 400 lines, start
   `nb_emit_core2.mind` and add it to `COMPILER_COMPONENTS` right after
   `nb_emit_core.mind`, and add `import nb_emit_core2;` to `main.mind`.
4. Python checks that cut encoders out of `main.mind` by name read
   `main.mind` plus `nb_emit_core.mind`; update any new one the same way.
5. Lower `MAIN_MIND_LINE_PIN` in `stdlib_manifest_lint.py` to the new
   `main.mind` line count in the same commit. Pins only go down. The lint
   accepts only the exact count: a longer `main.mind` and a shorter one with
   the old pin both fail.
6. Gate: stage2 == stage3 (`native_lane_value_shapes_smoke.py --mint-stage2
   OUT --assert-fixed-point`), program ELFs byte-identical over the native
   corpus against the previous stage2, keystone, `mic3_flip_smoke.py`,
   `stdlib_manifest_lint.py`.

## The system-call group

`nb_emit_syscall` and its closure moved into `nb_emit_core.mind` in one
commit, with the test change it needed: `tests/native_lane_extern_fixed.rs`
reads `nb_argreg_field` and `nb_argreg_ext` out of the composed compiler
(`main.mind` plus the `COMPILER_COMPONENTS` parts), and
`tests/native_lane_extern_support` mints stage1 from the same composition.
That commit lowered `MAIN_MIND_LINE_PIN` once. A part that emits a system call
(`nb_shm.mind`) imports `nb_emit_core` and calls the shared group.

## The extraction parts (0.10.3)

Three families moved out of `main.mind` verbatim, each into two parts that keep
the one-way call order (the second part imports the first):

- `nb_intern_names.mind`, `nb_intern_names2.mind`: the `intern_*` probes and the
  `load_i64_name_*`, `vec_new_name_*`, `vec_push_name_*`, `conv_name_*` helpers.
- `nb_synth_sha.mind`, `nb_synth_sha2.mind`: `nb_synth_entry` and the SHA-256
  word primitives, then the compression and block loops of the trace-hash section.
- `nb_float_lit.mind`, `nb_float_lit2.mind`: the integer-literal span decode
  (`is_digit`, `char_escape_value`, `parse_char_span`, `parse_int_span`), the
  radix-2^16 big-number helpers, then the decimal to binary64 conversion. The two
  `selftest_float_lit_*` exports stay in `main.mind`.

A Python check that cuts `char_escape_value` out of the source reads
`nb_float_lit.mind` as well as `main.mind` and `nb_emit_core.mind`.
`nbx_row` and its table fns stay in `main.mind`: `tests/native_lane_extern_fixed.rs`
cuts them out of `main.mind` alone.

## The last-definition table (0.10.3)

`nb_lastdef.mind` holds `span_bytes_equal` (moved from `main.mind`) and the
name -> last-definition table that `nb_last_def_idx` reads. Every fn array that
reaches `nb_last_def_idx` carries its table in the spare word after its last
entry (`fns[n_fns]`), written by `nb_last_def_attach` where the array is
filled: the five `all_fns` prune sites and the two `ordered` arrays. A new fn
array that reaches the prune, the dedup or a call check must be attached the
same way. The table header holds a magic word, the array address and its
length. Each fn array producer (`nb_collect_fns`, `nb_order_rest`,
`nb_build_kept`, `nb_build_kept_all`) ends its array with `nbld_end`, which
writes 0 to the spare word. A lookup on an array with no matching header
writes `mindc: internal error: a fn array reached nb_last_def_idx without
nb_last_def_attach` to fd 2 and faults on a load from address 8.

The same part holds the slot layout of the fn return-type registry
(`frt_rows0`, `frt_slot_words`, `frt_count`, `frt_name_lo`,
`frt_name_hi`, moved from `main.mind`) and the name index that `frt_find`
reads (`nbfx_find`). `frt_alloc` reserves the index cell (word
`frt_u64_word() + 4`, 0 until the first lookup). The index is built for one
source buffer at the first lookup. A lookup with another buffer, or after a
refused allocation, scans the registry as before (`nbfx_scan`).

## The string-table index (0.10.3)

`nb_strtab_index.mind` holds `span_bytes_equal2` (moved from `main.mind`) and
the name index that `intern_find` reads (`nbst_find`). The five `offs` arrays
that `main.mind` allocates for a mic@3 string table come from `nbst_offs`,
which puts a 3-word header before `offs[0]` (an address-tied magic word and
the index). Any other `offs` array (a caller's buffer, a per-function name
table) and a table past 262144 entries take the scan, so every
answer is the first equal entry, as before. A new string-table allocation
site in `main.mind` must use `nbst_offs` to get the index.

## The lowering loop and its arena reclaim (0.10.3)

`nb_lower_loop.mind` holds `nb_set_owners` and `nb_poison_merge` (moved from
`main.mind`) and the ownership rule of a checkpoint reclaim. `nb_lower_all_ctx`
marks the arena before each function, copies the function's code into the
spare capacity of the image, and reclaims everything the function allocated
(its SSA, slot, env and code tables). `nblr_ckpt` vetoes the reclaim when the
image grew into a new buffer or a long-lived index cell points at or above the
mark, so nothing live is ever freed. A table that must outlive one function is
built before the first mark (the frt name index is built eagerly for this).
The mic@3 twin's per-item reclaim (`nb_emit_item_reclaimed`) takes the same
veto for its string-table index.

## The stack budget

`nb_stack_budget.mind` holds the constants of the whole-program stack budget
(`nb_stack_tok_bytes`, `nb_stack_len_bytes`, `nb_stack_base`) and the
measurement they come from. `nb_stack_short` and `nb_stack_tok_cap` in
`main.mind` read them. A walk over the token stream, over a statement list or
over the items of a module is a loop: a recursion there costs one native
frame per element (the native backend has no tail calls), and the budget must
then grow with it.

## The import binding part

`nbx_bind.mind` holds the import ids of the dynamic image writer (`nbx_imports`,
`nbx_import_step`, moved out of `main.mind` unchanged) and the pure steps of
the seed-region extern binding (`nbs_*`). Its header has the binding rule. The
steps that call a `main.mind` fn (`nbx_seed_item`, `nbx_seed_walk`,
`nbx_seed_clash`, `nbx_build_image`) stay in `main.mind`. The glibc version
buckets (`nbx_version_*`, `nbx_same_version`, `nbx_row_unversioned`,
`nbx_chain_next`, `nbx_need_next`, `nbx_vers_tags`) and the writer byte helpers
`nbx_round` and `nbx_to` moved out of `main.mind` unchanged into `nb_exit.mind`.

## The print part (0.10.3)

`nb_print.mind` lowers the builtin `print` statement on the native backend: the
bytes of each text, and per integer or bool argument the signed decimal and
`"\n"`, as the MLIR route's runtime writes them. All bytes go out: where a write takes a
part of them (a pipe with a slow reader) or a signal cuts it, the rest is written again.
`main.mind` keeps one hook in `nb_expr`'s call arm. Its mark
`nb_cap_native_print_v1` ("nbprint1") is what `src/build/native_bridge/seed.rs`
reads before the lane admits `print`. The value-home helpers it needs
(`nb_plan_reg`, `nb_val_load_rax`, `nb_val_store_rax`) moved to
`nb_emit_core.mind`, and `ast_str_lit` moved to `nb_ast.mind`, unchanged.
The stdout table is `testdata/native_lane_values/print_*.mind`, run by
`native_lane_value_shapes_smoke.py` on both routes.

`nb_print_bytes.mind` holds the machine code: a block of constant bytes for a text and one for
a number. Each writes rax, rcx, r11 and the flags, and nothing else that a caller can hold. The
emitter writes the block at each place that prints, and the readers of the machine code take it
for one instruction (`nbtc_known`; its registers: `nbhd_block`, `nb_opt_home_blocks.mind`), so a
function that prints keeps its register homes. `nb_print_call.mind` then makes a call of each
block of the finished function, at both levels, and puts each routine that is called behind the
last function, one time. A place that is not right keeps its block (`opt.dropped call NAME PLACE`). The
programs are in `testdata/native_print`, the planted faults in `testdata/LOOPS.tsv`.

The calls of an image are counted and followed, at both levels. `nb_made.mind`: the emitters count the blocks of `print` and the
stops that they make, and a step counts what it sees before it turns the first one: for another number all blocks stay as they are
(`opt.dropped call NAME`). Between the end of
a function and the last step the distance of a call holds a mark: the place of the name of the function, or bytes of the block that
stood there. `nb_call_check.mind` holds each row against its mark and follows each call of a routine of `print` from the mark
(`opt.print.call`). `nb_call_walk.mind` reads the finished image by instructions: each call has a row and comes to the start of the
function that the row names, or it has none and comes to a routine of `print`; as many calls as rows (`opt.refused call NAME`). None
of the three uses a function of the steps that write or move the calls.

`nb_stop_call.mind` does the same for code that runs only when a program stops, at the level full alone: the block of an
`assert` that fails (38 bytes and its line) becomes the address and the length of the rest of its line and a jump. One
routine (`nb_stop_bytes.mind`) writes the words that all lines begin with and the rest, all of their bytes, and ends the
program with 77. It works on the image with all functions, behind the proof of each of them, where the count of the places is
known: `nb_stop_find.mind` finds them, and a kind of place that gains nothing (one `assert` alone) keeps its bytes, so no image
gets longer. Routines and rests stand behind the last function, equal rests one time. Two checks (`nb_stop_check.mind`) compare
with the block of the emitter: a place that is not right keeps its block (`opt.dropped call NAME PLACE`), and a jump, an address or a
length of the finished image that is not right refuses it (`opt.stop.call`). The programs are in `testdata/native_stop`, the
planted faults in `testdata/LOOPS.tsv`.

## Constant array elements (0.10.4)

`nb_arr_fold.mind` holds `arr_elem_is_int`, `arrlit_all_int` and
`arr_elem_int`, moved out of `main.mind`. An array element is a constant when
it is an integer constant expression that folds by spec 3.2 (`+ - * /`,
negation, parentheses). A division by zero or an overflow does not fold. The
part mirrors the Rust fold `opt::fold::const_int` arm by arm, so the mic@3 twin
and the Rust oracle bake the same `OP_CONST_ARRAY` values. The part reads AST
kinds and binop tags as numbers, because a part cannot call a `main.mind` fn.

## The branch-write memo part (0.10.3)

`nb_branch_memo.mind` holds the memo of the native if-merge analysis: the merged
branch writes of each `if` node, made once per node and fn instead of once per
enclosing branch walk. A native let cell grows to 144 bytes (`nbwm_cell`); its word
+128 holds the memo, and `nbwm_cell` itself zeroes word +136 (the allocator class, below). The walks that fill a record (`nbwm_merged`,
`nbwm_ensure_list`, `nbwm_append`) are in `nb_walk_writes.mind`, next to `nb_branch_writes`,
because they call it. The leaf-closed if-merge table helpers (`mt2names`,
`nb_merge_zero_diverged`, `nb_merge_ph_count`, `nb_merge_assign_slots`,
`nb_name_record`) moved here verbatim; `MAIN_MIND_LINE_PIN` went down to 68746.
The same slot table holds one count record per else list (`nbwm_cget`,
`nbwm_cput`): `nb_count_else` in `main.mind` reads the id count an enclosing
count walk made instead of a new walk per enclosing arm.
`nbwm_jcap` sizes the SSA jump table: 512 records, or 400 + 2 per `>` byte when
that is more (a `match` arm desugars to an `if` with two jump records, the router's
jump estimate does not count arms, and each arm has a `>` token in any spelling).

## The exit-carry and value-if parts (0.10.3)

`nb_exit_carry.mind` holds the branch-exit-carry pre-gate of the native router
(`nb_stmts_branch_exit_carry`, called by `hm_fn_pregate`). One bottom-up walk makes
three facts of each statement list (loop exit, assign, exit-carry branch); it
replaces `nb_block_loop_exit` and `nb_block_any_assign`, which re-walked every
later arm at each arm and had no other caller. `MAIN_MIND_LINE_PIN` went down to
67921.
`nb_value_if_memo.mind` holds `nbvi_value_if`, the `is_value_if_expr` test of
`nb_stmt` with each answer kept in the fn's branch memo under the odd key node + 1;
its import and the two-step test take four lines of `main.mind` (67925, pin 67925).
`nb_stack_budget.mind` holds `nb_stack_arm_units`: each `=>` adds 8 nesting units
to the base of its brace level (a match arm is one level of the desugared if
chain, 7968 B of stack measured per arm), so a match too deep for the compiler's
own stack is refused (rc 3). The nesting-unit notes moved there with it (pin 67923).

## The jump table part (0.10.3)

`nbt_jump_table.mind` holds the forward-jump table of a native function: the count
cell with its capacity (`nbjt_cell`), the checked push (`nb_jmps_push`) and
`nb_jmp_set_target`, moved from `main.mind`. A push past the table writes nothing,
marks the cell and poisons the function bound with `nbjt_bind`; the SSA path then
gives that function to the HOME path. Every table site makes its cell with
`nbjt_cell(records)`. `MAIN_MIND_LINE_PIN` went down to 67871.

## Twin-shaped loops and the extern scan part (0.10.3)

The mic@3 twin lays out a `while` body made of `let`, assign, a bare call, and an
`if` whose branches only assign. It refuses a nested `if` inside a loop `if`, a
value `if` in a loop `let`, an `if` that holds a `let` or a call, and a `return`
inside a loop. A loop that falls outside those shapes makes `nb_trace_hash` zero
and `selftest_native_elf_u` return an empty image (`selftest_twin_refusals` names
each refused fn). Write such a scan as one flat loop and put the per-position test
in its own fn (`ent_found_at`, `for_tok_binds`, `policy_attr_at`, `nb_patch_call`).
A loop that must stop early sets its result, sets the index to the bound, then
steps (`r = j; j = len; j = j + 1;`). Never bring back one native frame per element.

`nbt_extern_scan.mind` holds the second half of the extern ABI scan (`nxa_header_cc`
to `nxa_user_refusal`) in that shape; `nb_extern_abi.mind` keeps the byte scans it
calls. `nbt_fvc_names.mind` holds `tc_fvc_eq2` and `tc_fvc_is_bare_builtin`, moved
verbatim; `MAIN_MIND_LINE_PIN` went down to 68062.

## The AST kind tags (0.10.4)

`nb_ast.mind` holds the 34 `pub fn ast_*() -> i64` kind tags that `main.mind`
held (`ast_int_lit` to `ast_field_assign`, and `ast_enum_ctor`), moved out
unchanged with their comments. `ast_str_lit` (34) was already there, so the
part now holds all 35 tags. A part that needs a kind by name imports
`nb_ast`, as 13 parts already do; its place in `COMPILER_COMPONENTS` does not
decide that, because `nb_x86_ymm_bank.mind` (fourth in the list) imports it. `ast_alloc` and most
`ast_new_*` constructors are in `nb_parse_node.mind`: they allocate and fill the
node record, and they are not tags. `MAIN_MIND_LINE_PIN` went down to 67666.
The pin lint now fails when `main.mind` is shorter than the pin too, and
`stdlib_manifest_lint.py --self-test` has one case for each direction.
`lockstep_lint.py` reads the tags from `nb_ast.mind` beside `main.mind`.

## The lane frame (0.10.4)

Three parts hold the refusal frame of the native lane. The string walk is the wired family.
Lane mode (the default) runs it. Self mode and the no-cell (.so) form skip it, so a program
lane mode refuses can still compile in self mode. A refusal keeps exit status 3.

- `nb_lane_keys.mind` is the ONE table of every key the compiler can name
  (`nb_lane_key_name`: ids 16-26 source, type and binop keys, 32-42 string keys (40, 41 and 42 are
  the three renamed refusals), 64-67 extern keys, 80 and 81 name keys, 111 a number that is no literal) and the packing of a refusal reason: `nb_lane_pack(key_id, site) =
  key_id * 4294967296 + site`, with `site` the byte offset of the refused node from the
  start of the composed image. A lane word is at least `nb_lane_floor()`; 1 (capacity) and
  2 (arena) keep their meaning in word 5 of the layout cell. The input magic "MINDKEY"
  (byte 1) makes the compiler print the table, one `<id> <name>` line per key; the
  committed copy is `testdata/lane_keys.txt`, and `self_host_native_diag_smoke.py`
  compares the two.
- `nb_lane_report.mind` holds the text and position helpers of the one-line report that
  `nb_report_lane` (selfhost_driver.mind) writes for a lane word: key, fn, line and column
  counted from the start of the user region (a std-region site says "in the std region"),
  exit 3, no artifact, no other backend named. The token reads stay in the driver.
- `nb_lane_rules.mind` holds `nb_lane_rules_run`, called once by `nb_lower_parts_hb_route`
  (the one hook in `main.mind`, after the item table and the fn lists exist; the ctx
  length and function-capacity guards run before the hook). Parameters are in the part
  header. It returns 0 when the mode is not lane (self mode, and the no-cell form). In
  lane mode it runs the string walk.

Mode (layout cell word 12, written by the stage driver): 1 lane (the default), 2 self (the
stdin image started with the 8-byte magic "MINDSLF" and byte 1, before the v1 or v2
header), and no cell (the shared-library form) is off. The one sender is
`_selfhost_sources.self_mode_image`: the self-compile, mint, advance and reseed paths feed the
compiler source through it, and it adds the magic only for a compiler that carries it.
`stdlib_manifest_lint.py` allows the input magics in a named list of files only. The host's
first word is `user_lo` or the layout magic, so it never sends them. A third magic,
"MINDHOOK", is a test input: its next 8 bytes are the word `nb_lane_rules_run` returns in
lane mode (cell word 13).

Three refusals the compiler already made are now named: a raw line feed in a string literal
(`lane.string.raw_newline`) and an escape the lexer does not know (`lane.string.escape`), both
named in the driver's failure path from the lexer's refusal, and a literal the rodata window
refuses (`lane.string.literal_capacity`), recorded where the window check fails
(`nb_lane_literal_full`, one call in `nb_expr`). A chain of fns that each pass a literal of 65,000 bytes to a String parameter
shows it: 129 fns compile (8,385,000 bytes), the 130th (8,450,000 bytes) crosses the 8,388,608-byte
window, and both committed seeds name it in fn `g129` (the seed committed before this release gave the
generic text). On the direct feed with literals of 1,000,000 bytes, the committed loop seed builds 8 fns
and names the 9th `lane.string.literal_capacity`, and the committed bounded seed gives the generic text
for both chains; one literal of 8,388,609 bytes gets the generic text from the loop seed and the
stack-budget text from the bounded seed. The cause of these generic refusals is not identified.
`MAIN_MIND_LINE_PIN` is 67850.
## The native lane string rule (0.10.4)

`nb_lane_scan.mind` (the byte scans), `nb_lane_str.mind` (the walk record, the
binding rule, the call table) and `nb_lane_str2.mind` (the node handlers and the
entry) hold the string rule of the native lane as ONE rule family, `nb_lane_str_walk(src, items_addr, items_len, user_lo,
fns, n_fns)`. It returns 0 or `nb_lane_pack(key, site)` (`nb_lane_keys.mind`):
`key * 4294967296 + site`, site = byte offset of the refused node in the
composed image. The parts read no `main.mind` fn. The caller passes the source
buffer, the top-level items, `user_lo` and the kept fn array.

A String is a param whose type text is exactly `String`, a String local (string
rung 1: a `let` with no annotation or a `String` one whose init is a String
value) or the result of a call of a kept fn with a String result. A String name
resolves to its newest `let` in an enclosing block (a String local, or a
non-String let that shadows it; the shadow ends with that block), else to a
String param. A String value is a String name, a String-result call or a string
literal; parentheses are transparent. Keys are the fixed ids of the
interface (16 source.string, 17 type.mismatch, 18 binop.non_scalar, 19
source.neg_type, 20 source.cast, 21 source.print_argument, 22 source.struct,
23 source.index, 24 source.method_call, 27 source.module_call, 32 string.argument, 33 string.result,
34 string.binding, 35 string.const, 36 string.assign, 37 string.equality,
38 string.cap, 39 string.use).

- A call argument in a String slot of a kept fn is a String value, else
  `lane.string.argument`. A String-result call outside a String slot, a String
  let init and a returned value of a String result takes the key of a String
  name in that place.
- A fn with a String result: each `return e` and the body tail (its last
  statement, when it is not a `return`) is a String value, else
  `lane.string.result` at the `String` word of the head (also for an empty
  body). A String-valued if-expression is not a String value.
- A method call whose receiver (through field reads) is rooted in a name that
  no `let` and no param of the fn binds is a call through a module name
  (`m.f(..)` after `import m;`): `lane.source.module_call` at the call. A String name in another slot is
  `lane.type.mismatch` (an extern callee: `lane.string.use`; `print`:
  `lane.source.print_argument`). A literal in another slot is
  `lane.source.string`, except a `print` argument.
- `.addr` and `.len` of a resolved String name are plain i64 values. `.cap` is
  `lane.string.cap`. Any other field of a String name is `lane.source.struct`.
  A field read on a receiver that is KNOWN to be a scalar (a number, an
  operator result, a cast, an if-expression, a name bound to a scalar param or
  let, a call with a scalar result or of an extern) is `lane.source.struct`; a receiver of a
  record type is not judged by the walk (the seed reads its fields). A method
  call on a String is `lane.source.method_call`.
- Refused by name: a `let` annotated String whose init is not a String value
  (at the let), a String `const` with another value than one literal, an assignment to a String name
  or to its field, `==` and `!=`, any other operator (two Strings:
  `lane.binop.non_scalar`; one String and an i64: `lane.type.mismatch`),
  unary minus, `!`, a condition (also the operand of `&&` and `||`), a cast, an
  index base, any other use (`return`, an assignment value, a block tail).
- The refusal with the smallest site wins. At the same site the inner node
  wins (`"abc".len` and `"x" == a` are `lane.source.string`).
- The walk covers every user fn (called or not), every kept std fn and every
  const item. Only String things are judged; every child of every kind is
  visited. One explicit work stack (4 words per item: node, context, shadow
  list, depth) replaces recursion, so the walk costs no native frame per node or
  per list element and every loop has the twin shape.
- A call finds its callee in a table of the kept fns that have a String param.
  Another callee is looked up in the kept fns only when an argument is a String
  name, to tell a known fn from an extern.
- Not walked: the arguments of a method call (the node keeps only the count)
  and the names the Rust check owns (`lane.type.named`, `lane.source.binding_type`).
- A literal the lexer refuses (a raw line feed, an escape outside n t r 0 \\ ' ")
  is named by the walk (`nb_lane_scan.mind`, `nbls_lex_scan`: one byte scan of
  the user region that skips `//` comments and char literals as the lexer does)
  with key 40 or 41 at its opening quote. `nb_lane_str_walk` compares that word
  with the walk's first refusal: the smaller site wins, the literal at the same
  site (as inside the family: the refused construct with the smallest source position wins,
  and at one position the inner node wins). An unclosed literal gets no key.
- Order across families: the string family first (the whole image, with the position
  rule above inside it), then the extern family in declaration order. The hook runs before the
  extern check, so a string refusal at a later position wins over an extern
  refusal at an earlier one (one row pins it).
## The extern key parts (0.10.4)

`nb_lane_keys.mind` holds `nb_lane_pack(key_id, site)`, the one packing of a lane
refusal word: `key_id * 4294967296 + site`, the site being the byte offset of the
refused node from the start of the composed image. `nbt_extern_keys.mind` holds
`nb_lane_extern_check`, the one rule family of the extern declarations: it takes
the facts of one declaration (convention, variadic tail, table index of the name,
parameter count, packed signature words, the row record) and returns 0 or the word
of the first failing step, in this order: 67 `lane.extern.callconv`, 64
`lane.extern.unknown_symbol`, 65 `lane.extern.arity`, 66
`lane.extern.signature_mismatch`. `main.mind` `nbx_check_row` passes the facts and
`nbx_refused` keeps the first word in the stage's reason cell (`nb_xcell(5)`).
A declaration of a name is judged against the row of its name whatever other
declarations of the name exist, so a repeated declaration with equal types is
bound once (the table binds the first row of a name) and a repeat with other
types is refused. The registry of the native lane is built tolerant (word 6 of
the registry is 1, `nb_cabi_build_mode`): a repeated name is a row of its own, a
convention with no row is code 4 or more, a `__mind_` name is a declaration (no row
has such a name: 64) and a parameter or result type that is no scalar of the registry
is kept as tag 127 (`nb_lane_type_tag`; it has no code in `nbx_code`, so the
signature word is -1 and the declaration is 66, or 65 when its count differs), so a
defect that stands earlier in the source keeps its word. The strict registry of the
gates (word 6 is 0) still refuses a repeated name, a `__mind_` name, a type outside
the set and an unknown convention.
## The allocator class part (0.10.4)

`nb_alloc_select.mind` chooses the allocator of a default-layout native image from
the composed source: BUMP (the inline bump core) or RECLAIM (the free-list runtime,
capped at the arena). `nbas_alloc_flag` returns 16 or 0, which `main.mind` adds to
the per-compile flags word (bit 4) and stores in `parts + 200`; each production
lowering cell holds it at `lcell + 136` (`nbwm_cell` zeroes the word, so a hand-made
driver cell reads BUMP). `nb_alloc_freelist(am)` is true for an explicit layout or
class RECLAIM, at the alloc, realloc and free decisions and in `nb_rt_prefix`.
`nb_emit_alloc_ctx` stays as a 3-argument wrapper of `nb_emit_alloc_am`;
`nb_emit_intrinsic_ctx` and `nb_materialize_field_array_ctx` take `am` as their last
argument. The walk is one flat worklist: each emitted fn is walked once at depth 0
and, when a call at a loop position names it, once more with its whole body at that
depth, 1 or 2 (`nb_alloc_depth.mind`); every loop has a helper fn per position (twin-shaped loops above).
The directive scan reads the leading `//` block of the user region. The part calls
`nb_alloc_depth.mind`, `nb_ast.mind` and `nb_lastdef.mind` only. `MAIN_MIND_LINE_PIN` went up to 67668. The dev
drivers (`native_emission_context.mind`,
`native_scoped_source_image.mind`) allocate a 208-byte `parts` record, the size the
route writes: an i64 at `finished + 192` on every successful return, and the class
word at `parts + 200` when `ctx == 0`. An emission-context image is always BUMP.

## The return-0 part (0.10.5)

`nb_alloc_ret0.mind` holds the return-0 form of an allocation call in user code
(flags bit 5, `nb_alloc_select.mind`): the realloc zero test, the user-token test of
`nb_alloc_ret0_flag` and the first fn of the return-0 blob. The bump core of such a call is in
`nb_start.mind`. The byte chunks of that blob
(`alloc_rt.s` assembled with `--defsym RET0=1`, `rt/gen_mind.py ... le8`) are the part
`nb_alloc_ret0_rows.mind` (a pure move, 344 lines). It calls `nb_emit_core.mind`,
`nb_alloc_select.mind` and that part only; `main.mind` passes the arena constants and the token fields.
`MAIN_MIND_LINE_PIN` went down to 67848. The user-token scan runs back from the last token and stops at the first one below user_lo.

## The runtime by need

`nb_alloc_cap.mind` picks the allocator runtime of a default-layout image from its code: the form
without the overflow region (`alloc_rt.s` with `CAP=1`), the one without realloc (`NORE=1`) when no
call names that entry, and the return-0 form in `nb_alloc_cap_ret0.mind`. A block that keeps its first bytes
(`KEEP=1`) has the first two forms once more: `nb_alloc_cap_keep_rows.mind` and, without realloc,
`nb_alloc_cap_keep.mind`. It calls `nb_emit_core.mind` and the row parts only (`nb_alloc_cap_rows.mind` has the chunks of the first form);
`main.mind` passes the arena and its state page.

## The start

`nb_start.mind` writes the first code of an image: it reserves the heap, the guard gap and the stack at
their fixed addresses, opens the stack, and opens the heap in steps as the cursor passes the open end. It
has the two lines of a refusal, the step (`grow`) and the allocation of the bump allocator, which calls it.
The free-list runtime (`alloc_rt.s`) has its own step, `open`. `testdata/native_alloc_bounded/rt/start_rt.s`
is the text of the code; `start_rows` of `self_host_arena_growth_smoke.py` judges what it does. The header
that marks the stack names the ranges (`nb_image_head.mind`), and the reader of an own image asks it. It
calls `nb_emit_core.mind` only; `main.mind` passes the layout as a record.

## The attribute names part (0.10.5)

`nb_attr_mark.mind` holds the names that the attribute pass of the parser
compares: the packed name words (`tc_dn_pack8`, `tc_fvc_word`), the inert
attribute names (`attr_span_is_inline`, `attr_name_is_inert`), `attr_span_is_bimap`,
the NERVE policy name sets, and the raw_memory capability mark: the constant
`nb_cap_rawmem_v1` ("nbrawm01"), the names `raw_memory` and `sealed`,
the run-mark step `nbam_mark_step` and the E2502 line. `nb_parse_attr.mind` reads the text of an attribute
as the front door does (`attr_is_read`: one name, one line) and has the token walks (`attr_is_known_inert`,
`attr_raw_memory_kind`, `rawmem_run_mark`, `rawmem_bad_at`, `rawmem_report`) and pass spans to
the part. It imports `nb_emit_core` and `nbt_fvc_names` only.

## The type tag part (0.10.5)

`tc_types.mind` holds the type tags of the pure-MIND type checker (`ty_unknown` to
`ty_i32`, moved out of `main.mind` unchanged) and the rules that read a type where
the checker keeps none: `tc_fn_decl_ret` reads the declared result of a fn from the
source bytes in front of the body brace (`-> String` gives String, any other text
gives the default the caller passes), and `tc_arith_ty` types an arithmetic result
beside an i64 operand as i64 (the checker types no call result). It imports `nb_ast`
and `nb_emit_core` only; `main.mind` passes the types of the two operands and the
default. `MAIN_MIND_LINE_PIN` went down to 67722.

## The image word walks

`nb_image_scan.mind` holds the scan for the `__mind_alloc_checked` name in the
native compile image (`alloc_name_byte`, `alloc_name_matches_at`,
`alloc_name_is_pair`, `find_alloc_name_pair`, `find_alloc_name_walk`) and the
word copy of a source (`nfn_copy_src_walk`), moved out of `main.mind`
unchanged. `find_alloc_name_span` and `nfn_copy_src_bytes`, which halve a long
range before they call the walks, stay in `main.mind`.

## The literal operand

`nb_imm.mind` puts a literal operand of an integer operator into the instruction (`add rax,8`,
`shl rax,3`, `cmp rax,10`). `nbim_side` says which operand of a binop it is; `nb_operand` in
`main.mind` then takes the numbers of the literal and emits nothing, so the count of the slots
stays that of `nb_count_expr`. A literal that needs more than 32 bits, a divisor and the left
side of a minus keep their slot. The planner of the register homes still counts the literal as
a value, as its Rust twin does.

## The comparison in its jump

`nb_cond_jump.mind` sends the comparison of an `if` or a `while` straight into the jump
(`cmp ; jge ELSE`). The statement asks for the comparison node (`nbcj_ask`, words +152 and
+160 of the let cell), the binop arm of `nb_expr` answers with the jump, and
`nb_leave_if_false` in `main.mind` emits it. Every other condition keeps its 0 or 1 in a slot.
With a NaN `<`, `<=`, `>`, `>=` and `==` are false and `!=` is true, as before.

`nb_opt_cond.mind` makes the plan of a whole condition of the HOME lowering at level full:
`&&`, `||`, `!` and a compare of such a value with 0 or 1 are jumps between its tests, in
the order of the source, and no test writes a 0 or 1 that the next instruction compares.
An `if` with an empty first branch, as in each `assert`, tests the opposite.

`nb_opt_turn.mind` turns a `while` of that lowering: its condition stands in front of the body
and again behind it, so a round has one jump. Only a small condition without a call is turned.
The log has an entry for the place of the jump back (`nbh_k_again`), and the two checks of the
register homes read it from word +256 of the cell.

`nb_opt_turn_check.mind` reads each turned loop again in the record run, against the loop as written. It takes a copy of the
bytes of the condition before the step decides, and shares no code with the step. Both copies of the condition, the one in
front of the body and the one behind it, must go the ways of that copy for each result of each compare
(`nb_opt_turn_same.mind`): the same instructions and the same slots, but for the numbers of the slots that hold a value inside
of the condition. A slot is touched as one whole word and in no other way (`nb_opt_turn_slot.mind`). Then the ways: no jump into the loop but to its begin, each `break` to the end of its own loop, each
`continue` to the condition, and the value that the second copy reads is the one behind the body. Then the goals
(`nb_opt_turn_goals.mind`): this part has a copy of the table of all jumps of the function, from the first one on, and reads the
table against it behind the condition, behind the body and behind the loop. Behind the body it asks too that each statement of
the source was lowered, one time and in order. The end of a loop gives a goal to its own exits and to
the way out of its condition, and to no other jump, also to none in front of the loop. When a loop is not equal, or
has a form that the check does not know, the compiler says `opt.dropped turn PLACE` and makes the function again with that
loop as written. The check does not see: a condition that is wrong in the loop as written too, and a slot of the condition
that is read before it is written, and what a statement of the body writes. The final code is compared with the record run by the check of the register homes.
`native_turn_same_driver.mind` (test only, in place of `selfhost_driver.mind`) asks `nb_opt_turn_same.mind` about pairs of machine
codes whose right answer follows from the manual of the processor: status 0 = all right.

`nb_opt_addr.mind` puts the sums of an address into the load or the store: base + index * 1, 2,
4 or 8 + a number. It works on the log and the bytes of the record run. `nb_opt_addr_mem.mind`
writes the instruction, `nb_opt_addr_check.mind` calculates each address again from the bytes.

`nb_opt_cast.mind` makes `(x as i64) % 2^k` of an f64 one operation: one test finds a number below
0, a NaN and a number past the range. `nb_opt_cast_check.mind` reads it again.

## The conversion of an f64 to an i64

`nb_fp_to_int.mind` holds `x as i64`: one `cvttsd2si`, and a repair that runs only for the
one result that the processor gives for a NaN, a value outside the range and -2^63.

## The division by a literal

`nb_imm_div.mind` holds `/` and `%` by a literal: a shift or a mask for 2^k and -2^k, else
the divisor in rcx. The divisors 0 and -1 keep the forms of `nb_div.mind`.

## The assert part

`nb_assert.mind` reads `assert` (`parse_assert`) as `if COND { } else { TRAP }` and emits the trap: one
write of the whole line to fd 2 and `exit_group(77)`, with the text behind the code. The trap is a call
node whose callee is the word `assert` and the byte behind it, which no name of a program is;
`nbat_kind` gives it the kind 121. Bits 6 and up of the flags word are the address of the record of
`nbat_places`: the first user byte and the line `//@assert ` that the bridge writes when a place moved.
Word +184 of the cell of a function (`nbwm_cell`) holds it.

## The read of a name

`nb_name_read.mind` decides when a read of a name on the HOME path may hand out the slot of
the name itself: when no expression between the read and the use assigns the name (`nb_use`
and `nb_use_arg` in `main.mind` ask it). Every other read makes a copy, as in
`x + { x = 2; x }`. A `let` takes the slot of its value as the home of the name when the value
made that slot itself. `nb_use_base` keeps the copies of the indexes of a row that is read again.
`nbrs_names_keep` asks the same for each name of a value: `nb_opt_call_rw.mind` and
`nb_opt_call_val.mind` bind such a value to a hidden name before statements move in front of it.

## The short forms of a finished function

`nb_opt_pack.mind` writes a finished function again with the shortest form of each instruction: an
offset or a constant that fits in 8 bits, a jump to a near place, a `movabs` of a value below 2^32.
No instruction goes, comes or moves. `nb_opt_pack_read.mind` reads the instructions. It knows the
forms that the emitters write; with any other form the function keeps its bytes. So **a new form of
an emitter needs a line there**, or each function that has it stays long. `nb_packed` in `main.mind`
calls it for each function, before the code joins the image; a component build (`ctx`) stays as it
is. The stop of an `assert` and the line behind it (`nbhd_trap`) stand as they are, in pieces
(`nbpk_still`), in both passes. `nb_opt_pack_same.mind` has other instructions with the same work and
fewer bytes, such as `leave` for the exit. The check is `testdata/compiler_parts/pack_check_driver.mind`
(family `parts`).

## The moves that do nothing

At the level full, `nb_opt_moves.mind` runs in front of the shared slots, on the same table. A load of what
its register holds goes, a load of what another register holds is a move between the two, and a store
that no way from there reads goes. It forgets what it knows at each place that a jump goes to and
behind a call. `nb_opt_moves_regs.mind` names the registers that an instruction can write: **a form
that is not in its list writes all of them**, so a new form of an emitter can cost bytes there, never
a wrong value. An instruction that goes is a `nop` with an operand (0F 1F) until `nb_opt_pack.mind`
leaves it out. At the level off each instruction stays.

## The shared stack slots

Each value has a stack slot of its own in the emitters. `nb_opt_slots.mind` lets two slots be one place when
no write of one stands where the other holds a value that is still read, over all ways of the function
(`nb_opt_slots_live.mind`), and gives the lowest places, 16 of which have a short form, to the slots with the
most uses. It runs in `nb_framed`, before the check of a large frame and before the short forms. Only the
offsets and the size of the frame change. `nb_opt_frame_use.mind` names each use of `rbp` and `rsp` that is
known. With another one, such as the address of a slot, the function keeps its slots: **an emitter that uses
the frame in a new way needs no change here, only a line when the function shall share**. A block of the
frame goes below the single slots as one piece (`nb_opt_frame_blocks.mind`); the lowering says which slots
it has (`nbfb_note`), and a block that it does not name keeps all slots. The check is
`testdata/compiler_parts/slots_check_driver.mind` (family `parts`). A function that is too large for the table of the
live ranges shares in two groups, the short values by one pass over the code (`nb_opt_slots_short.mind`).

## The last steps are read again

The shared slots, the moves that go and the short forms stand behind the proof of the final code, which does not see
them. So `nb_opt_again.mind` calls each of these steps and reads its result again, for each function of each build, at
both levels. `nb_opt_again_slots.mind` has the code in front of the shared slots and the code behind them: each read gets the
value of the same store on every way (`nb_opt_again_ways.mind`), nobody reads a store that went, and a register held the
value of each load that went. `nb_opt_again_block.mind` does the blocks of the frame, `nbag_opens` the check of a large frame.
`nb_opt_again_pack.mind` has the long and the short code, instruction by instruction. The short code then takes the place of
the long one (`nbag_short`), and the tables of both steps go back at once (`nb_packed` of `main.mind`). The checks share no code with the
steps: their reader (`nb_opt_again_read.mind`) is a table of the opcodes. **A new form of an emitter needs its digit there
too**, else each function that has it goes back.

On a no the function keeps the code in front of the step, and the compiler says `opt.dropped move NAME` or `opt.dropped
form NAME`. A wrong check of a large frame sends the whole program back: `opt.refused frame NAME`. The rows are in
`testdata/compiler_parts/again_check_driver.mind`: code that is right, each bit of it changed, and code that is wrong.

## The value of an `if` that something reads

`nb_value_gap.mind` finds the place where an `if` gives no value: no `else`, or a branch that ends
in a statement without a value. `nb_if_read` in `main.mind` asks it at each read (a `let`, an
assignment, a `return`, an expression) and refuses with `lane.type.mismatch` at that place.

## A function that comes to its end without a value

`nb_open_end.mind` writes the 0 behind the last statement of each such way, for a result that is a
number (docs/errors.md, `no_value`). It changes the tree, directly behind the table of the result
types, so each later reader sees a function that gives a value everywhere. Another result type gets a
node that is refused. The image of such a program has the hash of its source (`nboe_open`).

A function without a result type gives a value where a line reads it: `nb_open_way.mind` finds which
functions give one on some way and which are read, and the pass closes the read ones with 0 too.

## The length of an array value

`nb_array_shape.mind` keeps the length of each array value beside its slot: from a literal, from `[T; N]` of a
parameter (`nb_array_shape_type.mind`), from an array field. It goes with the value through a name, a row, an element and an `if`.
`nb_index_due` in `main.mind` asks it for each access. A name and a row keep their length: another one is refused
(`lane.source.index`), and so is an access whose length is not known, such as a slice or rows of two lengths.
Programs: `testdata/native_index_nested`.

## The lexer and the parser

Their parts, with `nb_lex_scan.mind`, and the trim of the std text are in
[PARTS_FRONT.md](PARTS_FRONT.md).

## The register-home and leaf-inline parts

These parts run only when the source declares `// mind: native_opt = full`
(`nbo_opt_flags` in `nb_opt_level.mind`, value 8 in the flags word). Without the
line every program builds to the same bytes as before the parts existed.

- `nb_opt_regs.mind`: the plan kinds, the register forms of a value homed in a
  callee-saved register, the saves and restores around a planned function, and the
  DTK top-2 selection (eight `nb_dtk_*` helpers moved here from `main.mind`; the DTK
  scan, `nb_dtk_plan` and `nb_dtk_scan_*`, stays in `main.mind`).
- `nb_opt_lsra_scan.mind`, `nb_opt_lsra_check.mind`, `nb_opt_lsra.mind`: the
  linear-scan record pass (value 32 in the flags word, `nbr_flag_record`; 16 is
  the reclaim flag), the intervals, an independent check of each plan, the verdict
  and the `nbr_def` / `nbr_use` / `nbr_pin` seam. Admission is judged on the tree
  that the record pass lowers, so a leaf inlined before the record pass is part of
  the judged function.
- `nb_opt_inline.mind`, `nb_opt_inline_sub.mind`, `nb_opt_inline_rw.mind`: the leaf
  inliner (which functions are leaves, which arguments may be substituted, the
  rewrite of the tree). `nb_opt_inline_check.mind`: an independent check of each
  inlined call, which derives the parameter-to-argument binding again from the call
  and the callee and refuses the body (`opt.inline.binding`) when the substituted
  tree does not match it.
- `nb_opt_back.mind`: the way back of one function. When a check of the level refuses the
  plan or the body of a function, the function is written in the form of the level Off,
  through the checks of that level, and the build goes on. The compiler writes the key of the
  check and `opt.level.off NAME` on stderr. `mindc build` prints the number and the names,
  and with `--verbose` also the number 0. A row of the tests with such a line is red, so the
  number is 0 for all programs that we hold. The same way is taken when the form of the level is refused for
  another reason and the level Off takes the function.
  The whole program has a way back too, so the level alone refuses no program: when it gives no image, `nb_hb_image` of
  `main.mind` reads the source again and compiles it at the level Off, with the line `opt.level.off the whole program`. What
  the level Off refuses too is refused with its text. The cases: the memory of the compiler (one function of about
  60,000 lines), the window of the literals (400 bytes stand in front of them under the level), the window of the code, and
  the stops of the checks: `opt.home.image` (the final code is not proven; in a test compiler alone, else `opt.dropped home`),
  `opt.inline.source` (a rewrite changed the declared body: the tree is lost, the source is not), `opt.print.call` (a call does not
  come to its routine, `nb_print_call.mind`), `opt.stop.call` (a place that stops does not lead to its routine and its line,
  `nb_stop_call.mind`), `opt.refused call NAME` (a call of the finished image has no row, or not the target of its row,
  `nb_call_walk.mind`), and `opt.unused.call` (the code calls a function that was left out:
  `nb_opt_unused.mind` writes such a function behind the others, so the line never comes).
- `nb_opt_drop.mind`: the line `opt.dropped RULE PLACE` for a rule for loops (`rows`, `fill`, `keep`, `test`, `turn`)
  whose second reading says no: the function keeps the text as written. And for the register homes: `home` when
  the proof refuses the final code, `slot` when it does not know an instruction of it: the function keeps its
  slots. PLACE is a byte offset in the source; behind `home` and `slot`
  stands the name of the function, as in `opt.level.off NAME`. `mindc build --verbose`
  prints the number of places for each rule, the columns count by `opt.side.bad_rewrite`, and behind them
  `home N (NAMES), slot N (NAMES), other N`. `turn N` stands behind `test N`: a turned loop that went back to
  its written form. Behind it `kern N`: a kernel of rows that went back to its loop. Behind `slot`: `move N (NAMES)`, a function
  that keeps the frame of before the shared slots; `form N (NAMES)`, one that keeps its long code; `call N`, a place that prints
  or stops and keeps its block. `kern` and `call` name a place inside of a function: their numbers are the least ones. Behind `kern`: `zero N`, a block that keeps its clear.
  Behind `call`: `text N`, a function whose constant texts are read as written, and `once N`, a text that keeps a record of its own.
- `nb_loop_rows.mind`, `_name`, `_form`, `_near`, `_value`, `_expr`, `_scan`, `_field`, `_chain`, `_stop`, `_range`, `_find`: the
  loop table (docs/native-loop-table.md), facts about the loops of one function.
- `nb_loop_test_gate.mind` (where the rule may look, and the one call from `nb_lower_fn_routed_ctx`),
  `nb_loop_test.mind`, `_find`, `_size`, `_tree`, `_join`: the row test, which makes the checks of a range loop in front of
  it. `nb_loop_test_check.mind`, `_loop`, `_names`, `_sides`, `_start`, `_value`: its second reading, with no function of
  the rule. After a violation the function is lowered as written; a compiler of a test, `nbrv_test_mode` = 1, says
  `opt.rowtest.illegal N` (N = the point of its head comment) and refuses. It runs behind the leaf inliner and in front of
  each other rule for loops and of the hoist. Word 6 of a While is 0 from the parser, 1 for its new loop and 2 for the
  loop as written behind it (all values: WORDS.md).
- `nb_loop_ahead.mind` (the rule and its proof), `nb_loop_ahead_tree.mind` (its trees, and the front of the loop fill rule):
  a second form of the loop fill rule, whose table is filled in front of the loop when the key is a position that moves by
  a fixed step. `nb_loop_ahead_types.mind`: each name of the loop is an i64 or an f64.
  `nb_loop_ahead_check.mind`, `nb_loop_ahead_proof.mind`, `nb_loop_ahead_types_check.mind`: its second reading. `nb_table_find.mind`: the
  loops that become two blocks of constant bytes, `nb_table_check.mind`: the second reading of these. `nb_table_code.mind`:
  the two nodes and the way of their arguments into registers. `nb_table_bytes.mind`: the bytes, and `nbtc_known`, by which
  the reader of the register homes and the short forms (`nb_opt_pack.mind`) let a block stand as it is.
- `nb_opt_cols_fill.mind`: the block of `nb_table_code.mind` fills the colour table of a waiting column when its colours have
  the form of `nb_table_find.mind` and the factor passes a test; else the loop fills it. `nb_opt_cols_check_fill.mind`: the
  second reading of both ways.
- `nb_opt_cols_once.mind`: which tests of a waiting column follow from others, so that they are asked one time in front of
  the pair or not at all: the limits of the counter of the columns, two of the four limits of the ends of the rows, the
  first cell, and the farther one of two limits of a name. `nb_opt_cols_check_once.mind`: the second reading derives each of
  these facts again from the tests that stand in the new tree, with no function of the rule.
- `nb_opt_cols_jump.mind`: the tests of a column and of its table as `if A { B } else { 0 }`, the form of `&&`, so that each one
  is a jump of its own, and their constants as literals. The second reading of both: `nbcp_both`, `nbcp_real`.
- The programs of the rules for loops stand in `testdata/native_row_test`, `native_loop_fill`,
  `native_loop_keep`, `native_loop_ahead`, `native_loop_turn`, `native_print`, `native_stop` and `native_cols_once`.
  `check_loops` of `_native_rows.py` runs them, called by `self_host_native_shadow_scope_smoke.py`: equal output with and
  without the directive, and the image shows if the rule fired (`yes_*`, `no_*`). `testdata/LOOPS.tsv` has two planted
  faults for each folder. A new folder needs its least count in `LOOP_FOLDERS` and its rows in that file.
- `nb_opt_call.mind`, `nb_opt_call_val.mind`, `nb_opt_call_body.mind`,
  `nb_opt_call_rw.mind`, `nb_opt_call_fn.mind`: calls put in place beyond the leaves. A callee with locals,
  stores, `if`, early returns and calls of other small functions comes in front of
  the statement that holds the call, with its arguments bound one time and in order
  (which callee qualifies and its size, the questions about one node and the caps,
  the hidden names and the renamed copy, the rewrite, one function of the program). A
  callee without a result comes in place where its call is a statement; its `return`s
  become arms, and an `assert` in it keeps its record. A loop, a call cycle, a narrow
  or a record parameter keep the call. `nb_opt_call_check.mind` with
  `nb_opt_call_list.mind`: the independent check, which runs the rewritten and the
  declared body, compares each store, division, call, branch and return in order, with the
  loads between two of them, and refuses the body (`opt.inline.order`) at a difference. It
  stands behind the last rewrite, that of the leaves, so it reads the body that is lowered.
  After an `if` it joins only the names that an arm changed, so its work grows with the
  text and not with its square. Its tables hold at most 524,288 rows; beyond them the
  answer is no, for that function. `nb_opt_call_own.mind`: which function a name means, which
  function has no result and which operation cannot stop, written apart from the
  answers that the rewrites use, for the checks of both inliners alone.
  `nb_opt_call_sum.mind`: a sum over the declared parameters and body of each function,
  taken before the first rewrite. The inliner asks for the sum of a callee before it copies
  the body, the check asks for it when it runs the body, a function asks for its own before
  it is lowered, and the module asks for all sums behind the last function. So a rewrite that
  writes into a declared body is never compared with its own damage. A wrong sum sends the whole
  program back (`opt.inline.source`): the level Off of the function would read the same damaged body.
  `nb_opt_call_kids.mind`: the table of the children of each kind of node, for that
  check alone. The check goes into every child of a form that it does not know, so an
  assignment in an index or in an argument of a builtin is seen; a kind with no row,
  and a method call with arguments (its node holds only their count), is refused.
  `nb_opt_call_index.mind`: the index of the functions by name and the answers that
  one module keeps. `nb_opt_unused.mind`: a function that calls reached and that no call
  reaches any more is checked and not written; the entry, exported functions and those
  that never had a call stay. A function with a changed body is lowered from its declared body
  first (`nb_lower_fn_routed_ctx`), so a program that is refused without the
  directive is refused with it, with the same text.
- `nb_opt_text.mind`: a constant text read in place in a loop. A second round of the inliner, behind
  all rules for loops and in front of the hoist (`nbtx_fn` in `nb_opt_inline_rw.mind`), takes the calls
  that the first round leaves because a parameter is a `String`, when the texts of the call are
  constants of the source: the length is a literal, the address the first word of the record, and
  a call that always stops is the stop itself, at each place (`nb_opt_text_stop.mind`). `nb_opt_text_use.mind`: the value that the
  hoist moves in front of the loop, and one record in the image for all copies of a text.
  `nb_opt_text_check.mind` with `nb_opt_text_stop_check.mind`: the check of the inliner runs both trees again with the rules for texts and
  stops read out of the source anew; `opt.dropped text` or `opt.dropped once` on fd 2 says that it refused,
  and the function keeps the tree, or the literal its record. Rows `text_*` of `testdata/native_lsra/ROWS.txt`.

Under the directive the image note is SHA-256 over the base note (the mic@3 digest
of a type 1 note, the source hash of a type 2 note) followed by the 26 directive
bytes (`nbo_note_preimage` in the part `nb_opt_note.mind`, hashed by `nb_sha256` in main.mind), so the Off and the Full image of one
program carry different notes. The note of an Off image does not change. For a
type 1 note the base note of the Full image is the note of the Off image (the twin
does not see the comment line), so a reader rebuilds the Full note from it. Test-only constant functions in `nb_opt_level.mind`
(`nbo_test_mode`, `nbo_pass_mask`) are swapped in a measuring compiler with
`native_lane_value_shapes_smoke.py --mint-stage2 OUT --mint-switch FN=DIGIT`; the
compiler of record keeps 0 and 7. The rows are in `testdata/native_lsra/ROWS.txt`.

## The hoist of the native optimiser

`nb_opt_licm.mind` moves a whole `let` of a loop. After it `nb_opt_hoist_loops.mind`
walks the loops of a function, the inner ones first, and `nb_opt_hoist.mind` moves the
largest total and fixed part of every expression in front of the loop
(`nb_opt_hoist_facts.mind` holds what total means). `nb_opt_hoist_check.mind` and
`nb_opt_hoist_same.mind` share no rule with them: they prove that the names in front of
a loop are fixed in it, and that the new tree, with each hidden name read as its value,
is the tree before the pass. A tree that fails is refused (`opt.hoist.unproven`): the function goes back.

## The row rule parts

A range `for` that stores the same record of 1 to 8 bytes in each round, one behind the
other, writes its row in words of 8 bytes. The rule is a rewrite of the tree under
`// mind: native_opt = full`; its head, `nb_opt_rows.mind`, has the form and the reasons.

- `nb_opt_rows_env.mind`, `_form`, `_walk`: what one round does, through the functions that
  it calls; the address as `fixed part + step * counter`.
- `nb_opt_rows_seek.mind`: a `break` or a `continue` in the loop.
- `nb_opt_rows_test.mind`, `_cond`: the checks of the program as questions before the row.
- `nb_opt_rows.mind`, `_make`: the decision and the new tree.
- `nb_opt_rows_line.mind`, `_run`, `_trial`, `_check`, `_verdict`: the second reading. It shares no
  form with the rule: it runs the loop on numbers, once with the counter as a line, so that one
  round stands for all of them, and then the first rounds one after the other. A comparison that changes
  with the counter counts only when the questions in front of the row say it for each round, and a type of
  fewer bits ends the line. A tree that it cannot show is dropped (`opt.dropped rows`), and the declared
  loop is compiled. Faults of the rule that it must see: `rows_*` in `testdata/native_lsra/MUTANTS.txt`.
- `nb_opt_rows_emit.mind`: the two kernels, what they do, and the registers that they write. The first
  one asks if the whole row lies in the open part of the heap (the word of `nb_start.mind`); no header of a
  block is read, and the base can come from anywhere.
- `nb_opt_rows_code.mind`: the bytes of the kernels. Records of 1, 2, 3, 4, 6 and 8 bytes go in stores of
  16 bytes (SSE2, whole numbers), the last bytes of a row in words.
- `nb_opt_rows_ops.mind`, `_read`: the reader of the kernels. A small x86-64 machine runs the finished bytes,
  with their slots and numbers, for rows at each edge of the open part of the heap, with that edge at three
  places, and of each length up to two passes, and
  compares the answers and the memory. Bytes that it cannot show are taken out (`opt.dropped kern`): `%fit`
  then answers 0, so the loop runs as written, and `%fil` copies the record byte after byte.

`main.mind` asks the rule between the inliner and the hoist (`nbi_rows` in `nb_opt_inline_rw.mind`).

## The box rule parts

Two range `for` loops, one in the other, that store the same record of 3 bytes at each point draw a box. One
test in front of both loops asks that each loop has a round (a count of rounds wraps, so a small one alone says
nothing), that no check of the program fires at any point and that the box lies in the arena, then one block of
code writes all rows. It runs in front of the row rule (`nbsu_fn` calls `nbrw_fn`), and builds on its walks. Its head, `nb_opt_surf.mind`, has the form.

- `nb_opt_surf_form.mind`: how an address grows with one counter, as a tree. `nb_opt_surf_ask.mind`: the checks of
  the program as questions about the first and the last point of the box. `nb_opt_surf.mind`: the decision.
  `nb_opt_surf_make.mind`: the new tree. The loops as written stand behind the box in an `if` with the mark
  `nbrw_row_if`; the row rule and the row test do not go into it.
- `nb_opt_surf_sums.mind`, `_eval`, `_value`, `_loop`, `_read`: the second reading. It takes nothing from the rule. An
  address or a side of a check is a sum of products of names, exact in 64 bits, with one atom for the point and
  one for the row, so it holds for all points at a time and there are no trials. After a no the declared body is
  compiled, with the line `opt.dropped rows PLACE`.
- `nb_opt_surf_bytes.mind`: the block, constant bytes, SSE2. `nb_opt_surf_code.mind`: its two forms. The record run and
  a function without register homes write a box record by record and a row of 3-byte records in words of 8 bytes;
  the final run writes the block for both.
- `nb_opt_surf_run.mind`, `_step`, `_proof`: the proof of the block. A machine with a decoder of its own runs the code of
  the record run and the final code on numbers, for rows and boxes of each kind of size, and compares the memory
  and the registers. It knows no emitter. After a no the function keeps its slots (`opt.dropped home NAME`).

Tests: `testdata/native_rows/BOXES.tsv` (programs with the exit of a model) and `BOX_KERNELS.tsv` (the bytes of an
assembler), family `boxes` of `native_lane_value_shapes_smoke.py`.
Tests: `testdata/native_rows/` and family `rows` of `native_lane_value_shapes_smoke.py`.

## The clear that nobody needs, the parts

A block comes back from the allocator with zeros. A function that asks for a block and then fills all of it with two
full loops, before anything reads it, gets it without the zeros (`// mind: native_opt = full`, the runtime that takes memory
back). The head of `nb_opt_clear.mind` has the closed family of forms and the question in front of the request.

- `nb_opt_clear.mind`: the requests of a function, the new tree, the module (`nbcl_module`, which `main.mind` calls in
  front of every pass over the functions).
- `nb_opt_clear_form.mind`, `_walk` (the statements), `_value` (the expressions), `_fill` (is each byte written): the first
  reading, from forms: each number as a sum of products of the two names of the size and the two counters.
- `nb_opt_clear_run.mind`, `_step`, `_list`, `_seen`, `_ask`: the second reading. It shares no line with the first: it runs the statements on
  numbers with a mark for each byte, for 37 pairs of sizes and at the four corners. The head of `_run` has the proof that
  these decide all sizes. It reads the new tree against the declared one, too. When it says no, the block is cleared as written
  (`opt.dropped zero`).
- `nb_opt_clear_code.mind`: the bytes of the call `%new(N, K)`, and their reader (`opt.dropped kern`: a plain request).
- `nb_alloc_keep_rows.mind`: the runtime of an explicit layout with the entry `rt_alloc_keep` (`alloc_rt.s` with
  `--defsym KEEP=1`, `rt/gen_mind.py ... le8`); the default layout has the two forms of `nb_alloc_cap.mind`. Only an image with such a request has it; every other image keeps its bytes.

Tests: `testdata/native_rows/CLEAR.tsv`, family `clear` of `native_lane_value_shapes_smoke.py`; faults `zero_*` in
`testdata/native_lsra/MUTANTS.txt`, `rt_keep_*` and `keep_shipped` (one byte of the shipped rows) in
`testdata/native_alloc_mutants.tsv`.

## The parts for columns side by side (not imported yet)

`nb_opt_side*.mind` rewrite a pair of range loops that draws a block column after
column, so that the rows of some neighbour rounds run side by side. `main.mind` does
not import them, and `COMPILER_COMPONENTS` does not name them: no image has them.

- Decide: `nb_opt_side_read.mind` (the walk, the reasons), `nb_opt_side_base.mind`
  (the known block), `nb_opt_side_form.mind`, `nb_opt_side_need.mind` (the tests at run
  time), `nb_opt_side.mind` (one pair).
- Make: `nb_opt_side_make.mind` (heads and lanes), `nb_opt_side_group.mind` (`nbsd_fn`,
  the entry).
- Read again: `nb_opt_side_check.mind`, `nb_opt_side_check2.mind` and
  `nb_opt_side_check3.mind` (`nbsv_verdict`) use nothing of the parts above.
- Shared: `nb_opt_side_node.mind`, `nb_opt_side_tree.mind`.

`testdata/side_by_side/run.sh FOLDER` tests them. `SEAM` in `compose.py` beside it is
the change that `main.mind` needs: the call before the route of a function is chosen,
the size of the tables from the new tree, and the start of the program in the flags
word. A function with new loops takes the HOME way: the tables of the other way are
sized by the source text.

## The address of a load or a store

`nb_opt_field.mind`: with register homes a read, a store and a literal of a record are the loads and stores of the
plan, and the place of the field stands in the instruction. `nb_opt_elem.mind`: the element `a[i]` of an array or of a
constant list likewise, `[base + 8 * i]`; its index is asked one time against the length, without a sign, and an index
that is written as a number is asked when the program is compiled. `nb_opt_disp.mind`: with register homes the number of an address `base + number` goes into
the instruction of the final run (`[reg + number]`, `nb_mem_args` in `main.mind`, `nbh_mem` in `nb_opt_home_ops2.mind`), so neighbours need no sum of their own.
It has to fit; the processor adds in 64 bits, as the sum does. The record run writes the sum in its slot (`nbad_before`) and the access of the level Off, so the
proof compares the forms of two writers, and the image check the number that one adds (`nbhv_added`) with the one in the address of the other.

`nb_opt_base.mind` (with `nb_opt_base_sum.mind`): one hidden name for the sum that several accesses of a block
begin with, `p + i`, `p + i + 1`, `p + i + 2`. It runs behind the hoist, in a function of the user part. The group
ends in front of the first statement that writes or binds a name of the sum. `nb_opt_base_check.mind` derives each
group again from the new tree. After a violation the function keeps its tree; a compiler with
`nboc_test_mode` = 1 refuses it (`opt.base.unproven`). Programs: `testdata/native_row_test`.
The same pass gives one hidden name to a value that stands again in a block: a product, `x / c` and `x % c` (c a literal
from 2 up), and a sum with one of them inside, of names and literals. Such a value never stops, so its `let` can stand
in front. The larger value comes first, and its `let` is read again as a statement, so its parts can be shared too.
`x / c` and `x % c` have one quotient H, and the rest is `x - H * c`. A name has to pay: `nbob_pays` in
`nb_opt_base_sum.mind` counts the bytes. A statement `x = VALUE` can end the group: VALUE is read before x is written.
A search goes over up to 128 statements, so a table of the operations of the function stands in front of it (`nbob_once`):
a value that stands at one place at most has no search. The table only saves time, and no answer comes from it.
The check reads each hidden name as its value, and `x - H * c` as `x % c` only when H is the quotient of the same x by
the same c.

`nb_opt_home_divide.mind`: `x / 2^k` and `x % 2^k` have their steps in the register of the result (`nbdv_final`), unless that
is rdx, which the steps take. Only the final run writes them; the record run keeps the steps of `nb_imm_div.mind` on slots, so
the proof of the operation compares two forms from two places. Programs: `home_power_*.mind` in `testdata/native_lsra`.

## The column rule (native_opt = full, pass bit 256)

An inner loop that reads its key from the counter table (`nb_loop_keep.mind`) and draws three bytes a row, or nothing, takes its colours
from a table of 64 entries in the frame. One block of constant code draws the rows and gives back the key of an empty entry; the
statements of the program fill it.

- `nb_masked_copy_bytes.mind`: the block. `nb_table_code.mind` has its node (kind 3).
- `nb_masked_copy_form.mind`, `nb_masked_copy_way.mind`, `nb_masked_copy.mind`: the finder, the fill and the front. `nb_masked_copy_site.mind`: where it stands,
  and the call in the lowering.
- `nb_masked_copy_read.mind`, `nb_masked_copy_check.mind`, `nb_masked_copy_front.mind`, `nb_masked_copy_verdict.mind`: the second reading. It uses no function of
  the finder. After a no the function is lowered as written; `nbsz_test_mode() = 1` makes a no loud (`opt.draw.illegal`).
- Programs: `testdata/native_masked_copy` (yes_* takes the rule, no_* stays as written).

## The proof of the register homes

A function with register homes is written two times (`nb_opt_home.mind`): the record form keeps every value in
its slot, the final form follows the plan. `nb_opt_home_check.mind` proves the plan on the record form.
`nb_opt_home_image.mind` walks both forms side by side, and these parts prove the final form:

- `nb_opt_home_read.mind`: a second reader of the machine code. It shares nothing with the emitters, the plan
  or the reader of the plan. For each instruction it says which registers and flags are read and which are written.
- `nb_opt_home_term.mind`, `nb_opt_home_step.mind`, `nb_opt_home_exec.mind`, `nb_opt_home_blocks.mind` (blocks of constant
  bytes), `nb_opt_home_exec2.mind` (the test of an index): a machine that runs instructions on
  terms. Equal terms have equal numbers; the width and the order of the operands stand in the term.
- `nb_opt_home_held.mind`: a value that stands in the instruction of its one reader (an address in parts, a
  conversion with its remainder) is held as a formula, made from the record code. `nb_opt_home_cvt.mind`: f64 to i64.
- `nb_opt_home_told.mind`: what the proof does not take from the plan or its reader: control, slots, written and
  saved registers.
- `nb_opt_home_same.mind`: one operation. Each value that it makes is in its place, or nobody reads it. The
  accesses to memory and the divisions are the same, in the same order. It writes nothing else.
- `nb_opt_home_flow.mind`: every move of a loop, of the entry and of a return is there. The code between the
  operations reads no register that differs in the two forms.
- `nb_opt_surf_proof.mind`: the kernel of a row and of a box of 3-byte records. Its two forms are run on numbers.

A form that is not the same is refused, and an instruction that the proof does not know is no pass: the function
keeps its slots, the program is built, and `mindc build --verbose` counts it (`home`, `slot`). With
`nbhp_test_mode` = 1 a refused one ends the compile (`opt.home.image`), the other is named (`opt.home.unknown`). A new form in a
writer needs an arm in `nb_opt_home_read.mind` and in `nb_opt_home_exec.mind`. `native_home_forms_driver.mind`
(in place of `selfhost_driver.mind`) runs every writer over the places of its values, and each form has to be proven.
Programs: `home_*.mind` in `testdata/native_row_test`. A unit at the end of the code: rows 100 on of `pack_check_driver.mind`.

A block of constant bytes is one instruction for the homes. What it does to the registers stands in two lists by hand: the model
of the proof (`nbhx_block`, `nbhx_column`, `nbhx_rem`) and the mask of the plan (`nbhd_at`). `block_lists_driver.mind` in
`testdata/compiler_parts` reads the bytes of each block with a decoder of its own (`block_reader.mind`) and names each register that a
list misses. A new block gets its line there, its rows in `testdata/BLOCK_LISTS.tsv` and `testdata/BLOCK_PAIRS.tsv`, and the codes of
its terms a row in `WORDS.md`.

## The registers of a home

Without a vote (below), `nbh_pick` (`nb_opt_home_plan.mind`) gives an integer one of rsi, rdi, r8 and r9 first, then one that a call keeps
and that is saved already, then one of rcx, rdx, r10 and r11. Some operations use the last four for themselves. The reader of the record code
(`nb_opt_home_code.mind`) sees that in the bytes, and no value lives there over such an operation or is read by it
(`nbh_scratch`). The order is fixed, so one source gives one plan.

A register is taken only where the value is live. `nb_opt_home_spans.mind` cuts the record code into blocks at its
jumps, and `nb_opt_home_live.mind` walks back from each read of a place, so its life is a row of pieces. A call in an
arm that returns, or behind the last read of a value that is made new later, destroys nothing for it, and two places
whose pieces do not meet can have one register. What a loop writes back is read at its end. When a way reads a value
before it is made, the whole stretch is one piece. `nb_opt_home_check.mind` proves each plan on the control flow and
shares no code with these two parts. Programs: `home_live.mind`, `home_texts.mind` and `home_wish.mind` in
`testdata/native_row_test`.

Among the registers that are free, the one with the most votes wins (`nb_opt_home_wish.mind`): each move of the value has
a vote for the register at its other end, so a parameter stays where it comes in, an argument is made where it goes, and
a copy is no move. A vote never takes a register that is lost, and no new one that a call keeps. An argument that stands
in its register already is no instruction in the final form (`nb_lsra_arg`).

## The other parts, one line each

The first sentence of each part that has no section above. `intrinsic_id_table_lint.py` is red for a part that is named in neither file.

- `nb_part_dispatch.mind`: Part dispatch: the fixed chains main.mind's hooks call into the compiler parts.
- `nb_x86_vex.mind`: x86 VEX ymm rows: kinds 60 to 66, the ISA-guard trigger, and a general VEX.256 encoder over
  ymm0..15 (served to the register-bank part).
- `nb_cpu_features.mind`: __mind_cpu_features_v1 (kind 67) and the ISA entry guard: the CPUID / XGETBV readers.
- `nb_measure.mind`: Measurement rows: rdtscp 68, lfence 69, sys perf_event_open 93, RDTSCP guard; the clock of
  std.time 120.
- `nbx_cuda_rows2.mind`: GPU driver extern rows past the frozen nbx_row table (rows 54 to 86).
- `nbx_libc_rows.mind`: libc extern rows past the frozen nbx_row table (rows 89 to 98): path and environment reads,
  the creat call, poll, and the socket-address family.
- `nb_x86_ymm_bank_checks.mind`: The bank operand fences and refusals.
- `nb_x86_ymm_bank_walk.mind`: The vector-leaf walker: which fns are bank fns, and whether each is a leaf.
- `nb_x86_ymm_epi.mind`: Epilogue register rows of the resident ymm bank (kinds 94 to 99): six register-form (d, a, b)
  ops on literal ymm0..14, discard-only, each ONE call into the shared verified encoder (nb_x86_vex.mind nbv_op_rrr):
  no prefix byte is pushed here.
- `nb_group_sum_enc.mind`: Exact i64 group-sum rows (kinds 87, 88): shared encoder helpers.
- `nb_group_bankw.mind`: Kind 87 vector steps: channel loads and row stores through running pointers.
- `nb_group_tail32.mind`: Kind 89 u32 tail (desc[7] bit 8, value 256).
- `nb_group_fuse.mind`: Kind 89 fused tail.
- `nb_group_fuse32.mind`: Row ends of the kind 89 i32 walks (bit 2, W = 64).
- `nb_group_i32w.mind`: i32 modes of kinds 87 and 89.
- `nb_group_terms.mind`: Kind 89 term-loop modes.
- `nb_group_epi.mind`: Kind 89 epilogue tail (nbf_tail).
- `nb_group_sum_bank.mind`: Kind 87: __mind_group_bank_i64(ptrs, bank, plane, pixels, group) -> 0.
- `nb_group_sum_acc.mind`: Kind 88: __mind_group_acc32_i64(out, bank, off, pos, neg, init) -> 0, and the emit entry
  for kinds 87 / 88.
- `nb_opt_licm_facts.mind`: AST access, name facts and the Pure predicate for the LICM pass (nb_opt_licm.mind).
- `nb_prim_desc.mind`: The primitive scalar type table, shared by main.mind and the LICM self-check part.
- `nb_narrow_rebind.mind`: Width rebinds for the mic@3 note twin.
- `nb_opt_licm_scan.mind`: Direct tree searches for the LICM legality self-check (nb_opt_licm_check.mind), written
  apart from the pass's name-fact tables (nb_opt_licm_facts.mind): a search counts the occurrences of one name in one
  role under one node, and a node kind it does not know counts as a huge number, so every query on an unfamiliar tree
  fails.
- `nb_opt_licm_check.mind`: The LICM legality self-check, a second formulation of the rule nb_opt_licm.mind applies.
- `nb_opt_private.mind`: One question about the whole module: does the arena belong to this process alone? The rule
  for rows (nb_opt_rows_make.mind) and the rule for neighbour columns (nb_opt_cols.mind) write memory in another
  order, or in larger pieces, than the loops do.
- `nb_opt_rows_form.mind`: The row rule, part 2: addresses.
- `nb_opt_rows_walk.mind`: The row rule, part 3: what one round of the loop does.
- `nb_opt_rows_cond.mind`: The row rule, part 6: the checks of the program as conditions of the test in front of the
  row.
- `nb_opt_rows_run.mind`: The row rule, the second reading, part 1: a small machine that runs one round of a loop on
  numbers.
- `nb_opt_rows_trial.mind`: The row rule, the second reading, part 2: the trials.
- `nb_opt_rows_check.mind`: The row rule, the second reading, part 3.
- `nb_opt_rows_verdict.mind`: The row rule, the second reading, part 4: the two bodies side by side, and the verdict.
- `nb_opt_rows_make.mind`: The row rule, part 6: the new tree.
- `nb_opt_rows_read.mind`: The row rule, part 9: the reader of its two kernels.
- `nb_opt_surf_eval.mind`: The box rule (nb_opt_surf.mind), the second reading, part 2: what a name and an expression
  are, and what the questions in front of a box say.
- `nb_opt_surf_value.mind`: The box rule (nb_opt_surf.mind), the second reading, part 4: the record that the block
  gets, against the values that the program stores.
- `nb_opt_surf_loop.mind`: The box rule (nb_opt_surf.mind), the second reading, part 3: the declared loops.
- `nb_opt_surf_read.mind`: The box rule (nb_opt_surf.mind), the second reading, part 5: the declared body and the new
  one side by side.
- `nb_opt_surf_step.mind`: The box rule (nb_opt_surf.mind), the reading of the finished code, part 2: one instruction
  of the machine of nb_opt_surf_run.mind, and a run of a whole piece of code.
- `nb_opt_clear_step.mind`: The clear that nobody needs, part 4b: the machine of the second reading
  (nb_opt_clear_run.mind).
- `nb_opt_clear_list.mind`: The clear that nobody needs, part 4c: the statements and expressions of the second reading
  (nb_opt_clear_run.mind), on the machine of nb_opt_clear_step.mind.
- `nb_opt_clear_ask.mind`: The clear that nobody needs, part 4d: the second reading (nb_opt_clear_run.mind) of what is
  new in the tree, and of the two names of N.
- `nb_opt_clear_walk.mind`: The clear that nobody needs, part 2b: the walk of the first reading (nb_opt_clear.mind has
  the rule) over the statements from the request to the last round.
- `nb_opt_clear_value.mind`: The clear that nobody needs, part 2c: the expressions of the first reading; a tree that does
  more than calculate has no value.
- `nb_opt_clear_fill.mind`: The clear that nobody needs, part 2d: the end of the first reading: is each byte of the block
  written?
- `nb_opt_clear_seen.mind`: The clear that nobody needs, part 4e: what the second reading (nb_opt_clear_run.mind) sees in
  the tree and in a record without running anything.
- `nb_nest_units.mind`: The deepest nesting path of a program in the units of nb_stack_budget.mind, which has their
  measurements.
- `nb_group_guard.mind`: Kind 89 entry guard.
- `nb_group_walk.mind`: Kind 89: __mind_group_accrows_i64(desc) -> 0.
- `nb_strlit.mind`: STRLIT-RODATA, the mic@3 twin: a String literal is ONE `const.str` (opcode 0x2D, dst, string-table
  index of the decoded bytes) under wire version 0x05 (src/ir/compact/v3: the 0x03 layout plus 0x2D, so an empty
  value_types table follows every FnDef body and the module registries).
- `nb_strlit_gate.mind`: STRLIT-RODATA, the mic@3 twin, admission gate (the part under nb_strlit.mind).
- `nb_strlit_cover.mind`: STRLIT-RODATA, the mic@3 twin, admission by allow list (the part under nb_strlit_gate.mind).
- `nb_strlit_pre.mind`: STRLIT-RODATA, the mic@3 twin: the token rules of a module with a String-literal token (the
  part under nb_strlit_cover.mind).
- `nb_f64_rem.mind`: `x % y` of two f64: x - y * n, where n is the quotient cut toward zero.
- `nb_own_head.mind`: Where the running image has its own ELF header in memory.
- `nb_image_front.mind`: The static image without filling, under `native_opt = full`: headers, literals, code, note.
- `nb_value_named.mind`: The integer type that the text of a declared type names, as a code of nb_value_width.mind:
  the way through the aliases of the module, then the word of the language.
- `nbx_sys_rows.mind`: The C functions of std that a native image does itself: system calls of Linux x86-64 in the
  place of a C library.
- `nb_opt_lsra_verdict.mind`: Linear-scan register allocation for the native emitter: why a function gets no plan, the
  verdict behind the record pass, and the lines on fd 2 for a plan that the re-check refuses.
- `nb_opt_home_code2.mind`: Register homes of the HOME lowering, part 2: the opcode tables of the code reader
  (nb_opt_home_code.mind) and its entry nbhd_at.
- `nb_opt_home_ops.mind`: Register homes of the HOME lowering, part 4: the operations.
- `nb_opt_home_fill.mind`: Register homes of the HOME lowering, part 20: the points where registers are filled and
  written back: behind the parameters, before a return, before a loop and behind it.
- `nb_opt_home_ops3.mind`: Register homes of the HOME lowering, part 18: the operations on integers.
- `nb_opt_home_ops4.mind`: Register homes of the HOME lowering, part 19: the operations on an integer and a literal,
  and a literal as a value.
- `nb_opt_home_facts.mind`: Register homes of the HOME lowering, part 6: the facts of a record run.
- `nb_opt_home_share.mind`: Register homes of the HOME lowering, part 7: which values share one place.
- `nb_opt_home_heap.mind`: Register homes of the HOME lowering, part 21: the order of the candidates, and a heap that
  gives the first one.
- `nb_opt_home_ways.mind`: Register homes of the HOME lowering, part 10a: where the ways of the check walk meet.
- `nb_opt_home_walk.mind`: Register homes of the HOME lowering, part 10: the steps of the check walk.
- `nb_opt_home_image2.mind`: Register homes of the HOME lowering, part 12: the steps of the image check
  (nb_opt_home_image.mind) for one operation, one instruction and one jump, and the driver: from a record run to a
  plan, and from a final run to its proof.
- `nb_loop_name.mind`: The loop table of one function, part 2: names, their types, and the calls that are known.
- `nb_loop_form.mind`: The loop table of one function, part 3: the form of a whole number, mostly of an address.
- `nb_loop_near.mind`: The loop table of one function, part 4: do two ranges of memory meet?
- `nb_loop_value.mind`: The loop table of one function, part 5: what an expression depends on, and the values that a
  table could keep.
- `nb_loop_expr.mind`: The loop table of one function, part 6: the facts of each kind of expression.
- `nb_loop_scan.mind`: The loop table of one function, part 7: what a tree does, at any depth.
- `nb_loop_field.mind`: The loop table of one function, part 13: the type and the place of `p.x`, when p is a
  parameter with a struct as its written type and no `let` has its name.
- `nb_loop_chain.mind`: The loop table of one function, part 9: chains.
- `nb_loop_stop.mind`: The loop table of one function, part 12: checks.
- `nb_loop_range.mind`: The loop table of one function, part 10: which loop is a range.
- `nb_loop_find.mind`: The loop table of one function, part 11: nlt_fill walks the body once, in its order, and writes
  every row.
- `nb_loop_test_find.mind`: The row test, part 2: which checks of a loop leave it, and what the test in front must
  hold.
- `nb_loop_test_size.mind`: The row test, part 3: the names and the indexes of a check, and how large its sides can
  be.
- `nb_loop_test_tree.mind`: The row test, part 4: the trees.
- `nb_loop_test_join.mind`: The row test, part 5: T, the condition in front of the new loop.
- `nb_loop_test_value.mind`: The second reading of the row test, part 1: numbers.
- `nb_loop_test_names.mind`: The second reading of the row test, part 5: a name of a check that comes from outside of
  the loop.
- `nb_loop_test_sides.mind`: The second reading of the row test, part 2: the sides of a check, read in the loop as
  written, and the parts of the test.
- `nb_loop_test_loop.mind`: The second reading of the row test, part 3: the loop as written, its checks and its
  counter.
- `nb_loop_test_start.mind`: The second reading of the row test, part 4: an index that starts at 0.
- `nb_loop_fill_node.mind`: Nodes, hidden names and callee classes of the loop fill rule (nb_loop_fill.mind).
- `nb_loop_fill_forms.mind`: Names and address forms for the finder of the loop fill rule (nb_loop_fill_find.mind).
- `nb_loop_fill_value.mind`: Values, statements and types for the finder of the loop fill rule
  (nb_loop_fill_find.mind): which value depends on the key and on fixed names only, which statements a loop may hold,
  where its loads and stores stand, and what type a value has.
- `nb_loop_fill_body.mind`: The memory and the types of a loop body for the finder of the loop fill rule
  (nb_loop_fill_find.mind): the walk over all statements with the list of the stores, the list of the loads of S with
  the guard on the key, and the type of a value.
- `nb_loop_fill_find.mind`: The finder of the loop fill rule (nb_loop_fill.mind): it reads one innermost range loop
  and fills the record that the rewrite takes.
- `nb_loop_apart.mind`: The test in front of a loop that the loop fill rule rewrites (nb_loop_fill.mind): no store of
  the loop can meet a byte that a member of S loads.
- `nb_loop_fill_ranges.mind`: The range half of the second reading of the loop fill rule (nb_loop_fill_check.mind).
- `nb_loop_fill_proof.mind`: Each store and each load of a filled loop against the test in front of it: the walk of
  the second reading (nb_loop_fill_check.mind) that asks nb_loop_fill_ranges.mind.
- `nb_loop_fill_pure.mind`: The front and the members of S for the second reading of the loop fill rule
  (nb_loop_fill_check.mind, points 1 and 3): the names that the test may use, and the statements that the table may
  skip.
- `nb_loop_fill_check.mind`: The second reading of the loop fill rule (nb_loop_fill.mind).
- `nb_loop_fill_weight.mind`: When the table of the loop fill rule pays (nb_loop_fill.mind).
- `nb_loop_fill_tree.mind`: The trees that the loop fill rule builds from one record of nb_loop_fill_find.mind: the
  new loop and the tests in front of it.
- `nb_loop_fill_twin.mind`: The second reading of the loop fill rule, the body of a new loop against the body as
  written.
- `nb_loop_fill_reread.mind`: The second reading of the loop fill rule, the way in: it finds each new loop in the
  finished tree and reads the tests in front of it.
- `nb_loop_fill.mind`: The loop fill rule for the native lowering: in an innermost range loop, the pure values that
  depend on one masked key K = `e & m` or `e % (m + 1)` (m = 2^n - 1, at most 63) and on names that the loop leaves
  alone are calculated at the FIRST use of each key and taken from a table after that.
- `nb_loop_keep_find.mind`: The finder of the counter table rule (nb_loop_keep.mind): it reads one pair of range loops
  and fills the record that the rewrite takes.
- `nb_loop_keep_value.mind`: The values of the counter table rule (nb_loop_keep.mind).
- `nb_loop_keep_tree.mind`: The trees that the counter table rule builds from one record of nb_loop_keep_find.mind.
- `nb_loop_keep_scope.mind`: Two questions of the counter table rule (nb_loop_keep.mind) about a whole function: how
  many bytes its blocks of the frame have, and whether it can call itself.
- `nb_loop_keep_types.mind`: The second reading of the counter table rule, the type of a name and of a value.
- `nb_loop_keep_proof.mind`: The second reading of the counter table rule, the facts of one pair of loops
  (nb_loop_keep_check.mind has the points).
- `nb_loop_keep_check.mind`: The second reading of the counter table rule (nb_loop_keep.mind).
- `nb_loop_keep_verdict.mind`: The second reading of the counter table rule, the way in: the tables in front of the
  body and the answer.
- `nb_masked_copy_inside.mind`: A condition on the key alone, for each key of 0 to 63, for the finder of the column rule
  (nb_masked_copy_form.mind): a load counts as made in each round only when every condition in front of it goes the same
  way for all of these keys.
- `nb_masked_copy_field_check.mind`: The second reading of nb_masked_copy_field.mind: the tree with loads in the place of fields
  beside the tree as written.
- `nb_masked_copy_types.mind`: The types of the names for the second reading of the column rule (nb_masked_copy_check.mind),
  found from the text of the function and not from the table that the rule asks.
- `nb_masked_copy_field.mind`: The field of a record as the load that it is, for the column rule (nb_masked_copy.mind).
- `nb_opt_side_node2.mind`: Goes on from nb_opt_side_node.mind, which says what these functions are for.
- `nb_opt_side_form2.mind`: Goes on from nb_opt_side_form.mind, which says what these functions are for.
- `nb_opt_side_read2.mind`: Goes on from nb_opt_side_read.mind, which says what these functions are for.
- `nb_opt_side_read3.mind`: Goes on from nb_opt_side_read.mind, which says what these functions are for.
- `nb_opt_side_base2.mind`: Goes on from nb_opt_side_base.mind, which says what these functions are for.
- `nb_opt_side_base3.mind`: Goes on from nb_opt_side_base.mind, which says what these functions are for.
- `nb_opt_side_need2.mind`: Goes on from nb_opt_side_need.mind, which says what these functions are for.
- `nb_opt_side_need3.mind`: Goes on from nb_opt_side_need.mind, which says what these functions are for.
- `nb_opt_cols_node.mind`: Neighbour columns on their colour tables, part 2: the record of one pair of loops, the
  hidden names and the regions of memory.
- `nb_opt_cols_names.mind`: Neighbour columns on their colour tables, part 7: the names of a pair of loops.
- `nb_opt_cols_kernel.mind`: Neighbour columns on their colour tables, part 1: the machine code of the kernel `%cols`
  (x86-64, SSE2 only), which draws the columns that wait.
- `nb_opt_cols_head.mind`: Neighbour columns on their colour tables, part 3: the head of the outer loop.
- `nb_opt_cols_head2.mind`: Goes on from nb_opt_cols_head.mind, which says what these functions are for.
- `nb_opt_cols_head3.mind`: Goes on from nb_opt_cols_head.mind, which says what these functions are for.
- `nb_opt_cols_rows.mind`: Neighbour columns on their colour tables, part 4: the rows of one column.
- `nb_opt_cols_rows2.mind`: Goes on from nb_opt_cols_rows.mind, which says what these functions are for.
- `nb_opt_cols_rows3.mind`: Goes on from nb_opt_cols_rows.mind, which says what these functions are for.
- `nb_opt_cols_rows4.mind`: Goes on from nb_opt_cols_rows.mind, which says what these functions are for.
- `nb_opt_cols_make.mind`: Neighbour columns on their colour tables, part 5: the new loops.
- `nb_opt_cols_make2.mind`: Goes on from nb_opt_cols_make.mind, which says what these functions are for.
- `nb_opt_cols.mind`: Neighbour columns on their colour tables, part 6: the rule.
- `nb_opt_cols_check_tree.mind`: The second reading of the neighbour columns, part 1: the record of one pair, hidden
  names, and small questions.
- `nb_opt_cols_check_type.mind`: The second reading of the neighbour columns, part 1b: the type of a value.
- `nb_opt_cols_check_key.mind`: The second reading of the neighbour columns, part 2: a test as a list of parts, and
  the position as the rows as written move it.
- `nb_opt_cols_check_table.mind`: The second reading of the neighbour columns, part 3: the table of a column (point
  2), and where the cells of the rows as written lie.
- `nb_opt_cols_check_facts.mind`: The second reading of the neighbour columns, part 6: whole numbers as sums of
  products of names, and what the tests of the new tree prove about them.
- `nb_opt_cols_check_prove.mind`: The second reading of the neighbour columns, part 7: questions to the facts, and the
  bytes of the arena that the pair touches (point 4).
- `nb_opt_cols_check_guard.mind`: The second reading of the neighbour columns, part 10: the guard of the keys (point
  1).
- `nb_opt_cols_check_rows.mind`: The second reading of the neighbour columns, part 8: the rows of a waiting column
  cannot stop (point 5), and which bytes they touch.
- `nb_opt_cols_check_head.mind`: The second reading of the neighbour columns, part 9: the bytes that a head touches,
  over all rounds of the outer loop (point 4).
- `nb_opt_cols_check_field.mind`: The second reading of the neighbour columns, part 12: a field `p.f` in a head.
- `nb_opt_cols_check_module.mind`: The second reading of the neighbour columns, part 11: nobody else can look at the
  output while columns wait.
- `nb_opt_cols_check_state.mind`: The second reading of the neighbour columns, part 4: the new loops as one tree, held
  against the pair as written (points 3 and 7).
- `nb_opt_cols_check_round.mind`: The second reading of the neighbour columns, part 5: one round of the new outer
  loop, and the state of a column that waits.
- `nb_opt_cols_check.mind`: Neighbour columns on their colour tables, the second reading of nb_opt_cols.mind.
- `nb_opt_again_frame.mind`: What one instruction of the long code does with the frame of its function, for
  nb_opt_again_slots.mind.
- `nb_opt_call_ends.mind`: The check of the calls put in place, the ends of a body: does a list of statements return,
  and where? The tables are in nb_opt_call_list.mind.
- `nb_lastdef_kept.mind`: The last-definition table of a fn array (nb_lastdef.mind), asked about one node: does the
  prune keep it?
- `nb_masked_copy_range.mind`: The second reading of the column rule (nb_masked_copy_read.mind), the ranges: what a comparison
  says about a value that lies between two numbers.
- `nb_opt_again_uses.mind`: The check of the shared slots (nb_opt_again_slots.mind), one instruction: is the new one the
  old one with another slot, and which register holds the value of a slot behind it?
- `nb_opt_home_two.mind`: Register homes of the HOME lowering, part 16b: the instructions with an opcode of two bytes
  and those of f64, for nb_opt_home_exec.mind.
- `nb_opt_home_start.mind`: Register homes of the HOME lowering, part 12b: from a record run to a plan.
- `nb_opt_addr_put.mind`: The address of a load or a store in its instruction (nb_opt_addr.mind), the end of the step:
  may the operations go, and the new entries of the log.
- `nb_opt_surf_shows.mind`: The box rule (nb_opt_surf.mind), the second reading, part 3b: does a check hold at each
  point of the box?
- `nb_opt_cols_check_end.mind`: The second reading of the neighbour columns, part 8b: the smallest and the largest value
  of an expression over all rows, as a sum.
- `nb_opt_home_roles.mind`: Register homes of the HOME lowering, part 14b: what an opcode reads and what it writes, for
  the second reader of the machine code (nb_opt_home_read.mind).
- `nb_opt_rows_step.mind`: The row rule, part 9b: one instruction of a kernel on the machine of nb_opt_rows_ops.mind,
  and a run of them, for nb_opt_rows_read.mind.
- `nb_opt_base_walk.mind`: One base for several accesses (nb_opt_base.mind), the walk that puts the name of the base
  into the addresses of a group.
- `nb_opt_turn_cells.mind`: The check of the turned loop (nb_opt_turn_check.mind), the note of the loop as written.
- `nb_opt_cols_check_like.mind`: The second reading of the neighbour columns, part 3b: are the value of a row and the
  value of the table one tree?
- `nb_opt_turn_step.mind`: Is a copy of a loop condition the condition as written (nb_opt_turn_same.mind)? The length of
  one instruction.
- `nb_opt_cols_check_limits.mind`: The second reading of the neighbour columns, part 6b: the limits of a name and the
  size that a sum can reach.
- `nb_merge_ids.mind`: The numbers of the values that an `if` merges, and the end of a list of statements that can run.
