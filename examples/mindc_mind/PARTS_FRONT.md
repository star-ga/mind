# Lexer and parser parts

A companion of [PARTS.md](PARTS.md), which states the part rule. One list,
`COMPILER_COMPONENTS` in `_selfhost_sources.py`, names all parts in their fixed order.

## The lex scan

`nb_lex_scan.mind` holds the lexer byte classes (`is_space`, `is_alpha`,
`is_alnum`) and the sub-scans over one token's bytes (`lx_leaf` to
`scan_nl_span`), moved verbatim from `main.mind`. They read bytes only. The
token kinds are in `nb_lex_kinds.mind`, the scan loop in `nb_lex_main.mind`.

## The lexer and the parser

The lexer and the parser core move out of `main.mind` in 18 steps, callees first, each a
pure move: no fn body changes. Two part files may import each other: the `Mind.toml` build
accepts an import cycle between parts, and the composed unit holds all parts inline. Only
the recursive core of the parser (39 fns that call each other) uses this. The four width
wraps of the mic@3 emitter that stood between the parser fns (`flatten_width_wrap`,
`flatten_narrow_binop_result`, `flatten_named_narrow_return`,
`emit_mic3_named_narrow_return`) emit code and stay in `main.mind`.

- `nb_lex_kinds.mind`: Token kinds and the packed token stream: the kind tags, `push_token`
  and the five accessors that every later phase reads a token through.
- `nb_lex_words.mind`: Keyword and punctuation tables of the lexer: the token kind of an
  identifier spelling and of an operator, and the item keywords that stay identifiers.
- `nb_lex_str.mind`: String literal scans of the lexer: the escape table and the bounded-
  depth scans over the bytes between two quotes.
- `nb_lex_main.mind`: The scan loop of the lexer (bounded two-level recursion) and its
  public entry `lex`. One token for each `scan_one` step.
- `nb_parse_node.mind`: AST node records of the parser: `ast_alloc` and 22 of the 29
  `ast_new_*` constructors. `nb_parse_result.mind` has 6 and `nb_parse_bimap.mind` has 1.
  A record has 8 i64 words (64 bytes): the 7 words that `nb_ast.mind` reads, and one
  annotation word at +56. The constructors of leaf, binop, call, fn, struct literal and
  `if` set that word to 0.
- `nb_parse_result.mind`: What a parser fn returns (`ParseResult`: next position and node),
  the assignment nodes, and the small nodes that a desugar makes.
- `nb_parse_words.mind`: Identifier words that the parser reads by their bytes: statement
  words, type words and the cast width tables.
- `nb_parse_skip.mind`: Token skips of the parser: balanced brackets and braces, generic
  arguments, the start and the end of an item, and items that the parser does not know.
- `nb_parse_type_end.mind`: Where a type ends in the token stream: pointer types, tensor
  types with their dimensions, the type of a parameter and an array annotation.
- `nb_type_alias.mind`: The one-pass table of scalar type aliases: its slots, the collect
  pass over the tokens and the resolve pass.
- `nb_narrow_code.mind`: Width codes of narrow integer results: the declared return of a fn,
  the lattice of a binary operation and the code of an expression.
- `nb_width_env.mind`: The bindings in scope for the pass that gives each value its integer
  type: name, type and struct of each one, the innermost first.
- `nb_value_width.mind`: The integer type of a value (width and sign) as one code on its node.
  The pass writes it once; the emitter asks no name again.
- `nb_value_sign.mind`: What the emitter asks about that code: the wrap of a result, the mask
  of a shift count, the sign of a comparison and of the cast to f64.
- `nb_value_elem.mind`: The integer type of an element of an array or a tuple, from the text of
  the declared type, else from the literal that the binding holds.
- `nbx_result_type.mind`: The integer type of the result of a C function, from its declaration
  (mark `nbcres01`): the arithmetic around the call wraps at that width.
- `nb_parse_ops.mind`: Operator tables of the expression parser: precedence, the operator of
  a token, and the `&&` and `||` desugar.
- `nb_parse_for_step.mind`: The step of the range `for` desugar: the increment, its copy
  before each `continue`, and the check that the body does not assign the loop variable.
- `nb_parse_for_names.mind`: What a name means around a range `for`: declarations before and
  in the loop, and the header that binds the loop variable.
- `nb_parse_enum.mind`: C-like enums: the declaration of an enum in the token stream and the
  value of a variant.
- `nb_parse_payload.mind`: Enums with one payload, and the built-in Option and Result: the
  shape of a variant, its tag and the node of a constructor.
- `nb_parse_pattern.mind`: Match patterns: the kind of a pattern, its binder, the arrow and
  the separator, and the rewrite of the chain that a match becomes.
- `nb_parse_const.mind`: Top-level integer and String constants, read back from the token
  stream where a name is used, and the local names that shadow one.
- `nb_const_fold.mind`: The value of an `i64` constant whose initializer is an expression,
  and the forms that give no value.
- `nb_const_zero.mind`: A constant whose value divides by zero: the declaration is refused,
  also when nothing uses it.
- `nb_parse_primary.mind`: The recursive core, part 1: prefix and primary expressions and
  the literal forms (array, tuple, struct).
- `nb_parse_expr.mind`: The recursive core, part 2: calls, postfix forms and the precedence
  climb.
- `nb_parse_stmt.mind`: The recursive core, part 3: the statement chain, the assignment
  forms and `return`.
- `nb_parse_let.mind`: The recursive core, part 4: `let` and its tuple form.
- `nb_parse_loop.mind`: The recursive core, part 5: `while` and the range `for`.
- `nb_parse_block.mind`: The recursive core, part 6: blocks, the body of a fn and `if`.
- `nb_parse_match.mind`: The recursive core, part 7: `match` and the constructors with a
  payload.
- `nb_enum_ctor.mind`: Enum constructors in statement position: the pass over the parsed
  module that turns each one into its allocation and stores.
- `nb_parse_bimap.mind`: The rows of the `bimap` attribute: its constants, its enums and the
  rule that no value stands twice.
- `nb_parse_policy_body.mind`: What a fn under a numeric policy may hold: its signature, its
  statements and the reduction shape of its loops.
- `nb_parse_policy.mind`: The numeric policy attributes: their names, the items that they
  may stand on and the check of the whole token stream.
- `nb_parse_item.mind`: Item parsers: struct, const, type alias, extern block, fn,
  parameters and `use`.
- `nb_parse_attr.mind`: Attributes in front of an item: the inert names, the raw_memory mark
  and its report, and the skip to the item.
- `nb_parse_top.mind`: The item chain and the public entry `parse`.

## Digest rows

The move added 32 part files. It also changed the stored bytes of files that were parts
before: 60 older parts (54 new rows, 6 changed rows), `main.mind` and one test program have
new digests in `tests/fixtures/strlit_unchanged_rebless.tsv`.

## Parts of the native lowering, of the trace twin and of the shared walk

(`frt_rows0`, `frt_slot_words`, `frt_count`, `frt_name_lo`,
`nbwm_ensure_list`, `nbwm_append`) are in `nb_walk_writes.mind`, next to `nb_branch_writes`,
- `nb_walk.mind`: The table of the node kinds with their children, the place of a node
  (statement or value) and the scopes of the shared walk over a body.
- `nb_walk_ask.mind`: The shared walk and its visitor, and the tables of names that it fills.
- `nb_walk_writes.mind`: The questions of the parser and of the native back end about a body,
  and the merge set of an `if` with its memo.
- `nb_f64_bits.mind`: The bits of an f64 that a program can see: the one NaN, the sign flip
  of a negation and the type tag of f64 cells.
- `nb_const_list.mind`: A constant list of i64, f64 or texts: its elements stand one time in the read-only segment.
- `nb_mixed_sign.mind`: A comparison, a `/` and a `%` with a u64 on one side and an i64 on the other.
- `nb_const_use.mind`: What the name of a constant of a text, a list or an f64 reads.
- `nb_f64_narrow.mind`: The cast of an f64 to an integer of 8, 16 or 32 bits: the nearest number of the type, NaN gives 0.
- `nb_names.mind`: The names of a native function: the let table, the parameters and
  `nb_name_slot`, the one lookup of a name. It gives a slot, the innermost declaration first.
- `nb_twin_param.mind`: The type of a parameter of a called function, asked from the tokens, for the pass of the trace.
- `nb_twin_refuse.mind`: The forms that the reference lowers in another way than the mic@3 twin: the twin refuses
  them, so an image has no false trace hash.
- `nb_twin_types.mind`: The kind of a value in the pass for the trace: does the reference convert it?
- `nb_twin_convert.mind`: The forms that the reference converts by the kind of a value: the elements of a list, a minus,
  two operands, a list for a fixed array. The twin refuses them.
- `nb_inner_fns.mind`: A function inside a function: the poison leaf that the parser gives the statement, and the function
  of the file that the text of a program has for it, with the name of the reference (`NAME$inNUMBER`).
- `nb_note_class.mind`: The proven class: the forms whose trace hash is equal to the one of the reference in rows. Every
  other program gets the hash of its source (note type 2) with the same code.
- `nb_note_words.mind`: The words and marks of a program of that class, read from its tokens.
- `nb_exit_scope.mind`: The names that a `break` or a `continue` hands to its loop in the mic@3 twin: a name that the
  loop carries has the value of the outer variable, also when the body hides it.
- `nb_branch_walk.mind`: A branch of an `if` in the body of a loop in the mic@3 twin: what the walk over it learns, its
  value, the variables that it writes and their merge rows.
- `tc_module_lets.mind`: The `let` declarations of a module for the name rules of the checker (a function does not see
  them), and the header of a function: where its body starts, or that it has none (`extern`).
- `tc_let_own.mind`: The `let`s of a module that a function makes its own: it assigns the name on every path before it
  reads it, and the name is a local there.
- `nb_own_lets.mind`: Puts such a `let` in front of the body of the function in the tree, as the reference parser does.
- `tc_expr_end.mind`: Where an expression ends, also over a line end. One rule for all token walks of the checker, the
  one of the reference parser.
- `tc_match_arms.mind`: The arrow and the body of a `match` arm, and where a statement starts.
- `tc_tok_steps.mind`: The steps that these walks share: over a text, over a group of brackets, to a kind of token.
- `nb_type_tag.mind`: The tags of the slots (integer, f64, an array of f64) and the cast of an integer to f64.
- `nb_value_type.mind`: The type of a native value (i64 class or f64): one tag for each slot,
  written where the value is made and read by `nb_value_dtype`. No reader asks a name or an
  expression for its type a second time.
- `nb_div.mind`: The machine code of a signed `/` and `%`: a zero divisor ends the process,
  the division by -1 is the negation, and a literal divisor needs no test.
## The shared walk over a body
`nw_row` in `nb_walk.mind` is the table of the node kinds: for each kind, the words
that hold a node or a list of nodes. `nw_walk` (`nb_walk_ask.mind`) goes to each child
of the table and gives each node to one visitor, `nw_see`. A question about a body is a
number that the visitor answers: a `continue` of this loop, an assignment to a name, a
`let` of a name, a `while`, the assigned names, the names whose address is taken, the
writes that leave a region, and the writes and exits that leave an expression.
- A new node kind needs a row in `nw_row`. `lockstep_lint.py` compares the table with
  the kinds of `nb_ast.mind` and with the node constructors of the parser, and is red
  without the row. The walk itself answers yes for a kind with no row.
- A new question is a new number, one arm of the visitor and one named function in
  `nb_walk_writes.mind`. Do not write a new recursion over the node kinds.
- Place 1 is statement position, place 2 is value position (below an expression). An
  answer is the sum of the places. `nw_continues` uses it: a `continue` in value position
  has no statement list for the step of a range `for`, so that loop takes the hidden
  counter.
- `nw_acts_outside` is a gate of `hm_fn_pregate`: a fn with an expression that assigns a
  name from outside of it, or that leaves or continues a loop from outside of it, takes
  the home path. The value path takes such a write only from a statement.
- `nbt_extern_decl.mind`: The declarations of an `extern "C"` block, read from its tokens: the
  header clauses, each name, parameter and result type, and the record count of the mic@3 note.
- `nb_sig_alias.mind`: The type aliases whose target is more than one word, for the type
  record of a function.
- `nb_sig_form.mind`: The forms of a type that the writer of the type records writes as the
  host does; a module with another form is refused.
- `nb_sig_record.mind`: The mic@3 type record of a function: the declaration `fn <name>` after
  its FnDef when a parameter or the written result has a type other than `i64`.
- `nb_entry_stub.mind`: The program start of an image whose program calls `main`: the test for
  such a call and the stub that calls `main` once and ends the process with its result.
- `nb_parse_top.mind`: The item chain and the public entries `parse` and `parse_native`.
- `nb_paren.mind`: Parentheses round an expression: which of them the tree of the mic@3
  trace keeps, the mark that the native parse sets, and the value inside a parenthesis.
- `nb_table.mind`: The growing table: a handle that never moves and a block that doubles.
- `nb_parse_form.mind`: The end of an `if` or `match` that starts a statement: an operator on
  the line of its closing brace does not go on with it, and a value nobody takes is refused.
- `nb_parse_arm.mind`: A loop in the place of a value: `while`, `for` and a `loop` that a `break`
  ends give no value and are refused there; and the body of a `match` arm that is no block.
- `nb_number.mind`: The text of a number: decimal, `0x`, `0b` and `0o`, its value and the runs that
  are no number.
- `nb_cut_file.mind`: A file that ends in the middle of an item, and a bracket with no partner:
  refused at the first fault, in front of the parse. One rule for each item: it ends with `;` or `}`.
- `nb_text_fault.mind`: The fault in the text of a refused program for the report: a string literal
  that the lexer does not take, then a file that is cut.
- `nb_line_end.mind`: A line end inside of a statement: what stands behind it goes on with the
  statement when a `;` ends it, and starts a new one when it does not.
- `nb_fn_order.mind`: The order of the functions of an image, `main` first. Moved out of
  `main.mind` unchanged.
- `nb_list_text.mind`: The functions of a growing list `array<T>` as MIND text, in words. The words
  come from the text lines: `_native_rows.py --write-list-text`.
- `nb_list_tok.mind`: A program with a type `array<T>`: the source with that text in front of the
  program, one token for each list type, and the long form of `for x in list`.
- `nb_list_type.mind`, `nb_list_walk.mind`, `nb_list_pass.mind`: The list pass. `parse` calls it once: it
  types each value of the program and makes each form on a list a call of a function of the text.
- `nb_list_rec.mind`: The records of the list pass: the table of the records of the program, the type of
  a field, of a parameter and of an element of `array<R>`, and the name of the record at the call that
  reads an element.
- `nb_sum_text.mind`: The functions of `Option<T>` and `Result<T, E>` as MIND text, in words, behind the
  text of the growing list.
- `nb_sum_type.mind`: The two types: one token for each one, in the std text too, the payload types of the
  list pass, and the mark `nbsums01`.
- `nb_sum_walk.mind`: In the list pass: a constructor in a place that takes such a type, `unwrap_or`, `is_ok`,
  `is_err`, `is_some`, `is_none` and each read of a `match` or a `?` become calls of a function of the text.
- `nb_sum_match.mind`: The parse of a `match` on such a value and of a `?` behind one.
- `nb_parse_place.mind`: `PLACE OP= VALUE ;` for an element or a field, when a second read of the place
  runs no code.
- `nb_rec_type.mind`: The records of a program: the mark `nbrecs01`, for which the host admits them. The
  host judges which record stands where (`src/ir/native_lane_profile/records.rs`), not the compiler.
- `nb_lane_text.mind`: The String values that the string rule takes: a literal, a name, a call, an `if` whose
  two branches end with one, and the record of a text in a body of std.
- `nb_text_own.mind`: Which string literals a change can reach. Each evaluation of such a one makes a new
  record; each other literal keeps the one read-only record.
- `nb_push_same.mind`: `vec_push` changes the record that it gets and gives it back, as the runtime of the
  MLIR route does. In the image of a program only: the compiler keeps the body as it is written.
- `nb_name_reach.mind`: The limit of 16,384 local names between a read and the declaration of
  its name (`lane.source.local_names`), one pass over the tokens before every other pass.
- `nb_const_names.mind`: The table of the names of the constants of a parse: a range `for`
  over such a name takes the hidden-counter form. Also the places of their declarations by name.
- `nb_struct_reg.mind`: The struct registry: a growing table of structs and one of their fields.
- `nb_name_tables.mind`: Small growing tables of name spans: first struct, first fn, unsigned fence, and the readers of
  the result type of a fn in the return table.
- `nb_route.mind`: The route: the functions that the mic@3 twin refused, for the HOME path.
- `nb_struct_order.mind`: The order of the structs by name, made one time after the scan.
- `nb_code_back.mind`: The code in front of a place in the source, blanks and comments left out, and the word that ends there.
- `nb_twin_binds.mind`: The binding tables of the mic@3 twin, sized from the source of their region.
- `nb_region_tables.mind`: The name, carry, merge and break tables of the SSA path, sized from their function.
- `nb_seen_tags.mind`: The variants that the arms of a `match` named: a list with no last variant.
- `nb_code_window.mind`: The window of the code segment, and the refusal of code past its end.
- `nb_image_head.mind`: The program headers of an image: how many bytes stand in front of the code of a
  static image, one header as bytes, and the mark that the stack is not executable.
- `nb_frame.mind`: The prologue of a function, and the check of a frame of a page or more: each page is
  touched in order, so an overflow of the stack meets the gap below it.
- `nb_frame_array_block.mind`: A block of memory in the frame: the node that asks for it, its slots, its code.
- `nb_frame_array.mind`: Which array of a `let` takes such a block: one that nothing keeps longer than the
  block of its `let`. Each other array keeps its memory from the allocator.

## The std text in front of a program

A native compile gets the whole std text in front of the user file. One part keeps the names
of the two texts apart, and two parts keep the cost of the std text small:

- `nb_own_names.mind`: Behind the lexer, where a program declares a name that std declares too,
  the std words of that name get a spelling that no program can write. So a std body means std,
  and the program means its own. The mark `nbowns01` stands for this rule.

- `nb_std_trim.mind`: Before the first pass after the lexer, a std fn that no kept token names
  is reduced to `fn NAME ( ) { }`. The note and the image do not change: a pruned fn gives
  them one placeholder row.
- `nb_std_trim_scan.mind`: The token scans of the trim: the name key, the end of a body or a
  parameter list, and the tests that say whether a fn may be reduced.

`nb_lastdef.mind` also holds the name index of the emitted fns (the call check and the call
patch) and the cursor search of the kept list. The string walk of `nb_lane_str.mind` reads the
last-definition table. None of them scans all fns for each call.
