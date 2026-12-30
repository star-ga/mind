# Semantic profile: construct x target x profile

What this tree is shown to do, one line for each construct. Made by `scripts/semantic_profile.py --write` from the test
tables and the source; the docs-claims job is red when it is not fresh. Do not edit it by hand.

- Search the full list by name: `grep -P '^op/add\t' docs/semantic-profile.tsv`. The tables below are its short form.
- A cell says what one named test shows for one use of the construct. It is not a proof for every use.
- `works <gate>:<test>`: this test uses the construct (for a value: in the part that runs), and its gate demands the right
  result. A row that pins no value, or whose program does not read a name that it declares, gives no native `works`. A row
  of `OD` that demands a trap gives no `works`. A reference of `NM` is approved when an approval row names it.
- `refused <code> <gate>:<test>`: the compiler refuses it with this code (`E####`, `lane.*`); `no-code`: the table
  names none. In the tables below a refused cell shows only the code.
- `not supported <place>`: the text at this place says so. `SP`: the specification forbids the program (file and
  production, at the revision that `docs/lang-conformance.md` names). `RG`: the intrinsic registry `src/intrinsics.rs` gives the row to the native backend only (MLIR: E2041).
- `no test`: no test that this list reads shows it. It does not say that the construct works, and not that it fails.
- `; gap <class>: <key>` (below: `*`): a known difference from the specification, as the gap table has it. With
  `not supported` it means: the specification forbids the program, and the compiler does not catch it.
- An import needs no read, also in `std/<name>`: `works` says that the target takes the module, not that each function is right.
- The head of the tsv has the version of the list. `--write` gives it the next number when a cell changed; the check is red
  when a cell changed and the number did not. Name the version when you cite a cell.
- `tensor-op/<name>`: a row of the registry `src/ops/core_v1.rs`. This list looks for no program that uses it.
- Edge cases (division by zero, `u64` division, NaN) are not cells: read `docs/determinism.md` and `docs/errors.md`.

Targets: `check` (`mindc check`), `check-mind` (the check driver written in MIND; no build uses it), `native-x86-64`
(`--backend native`; a cell of `OD` or `VS` rests on `--native-profile bounded`, whose seed is another file), `mlir-x86-64`,
`mlir-arm64`, `interpreter` (`mind eval`). This list measures the open compiler, which emits for the CPU. The GPU and TPU back
ends are a part of the commercial MIND runtime and are not measured here.

## Sources

| key | source | a green row proves | gate | job of ci.yml |
|---|---|---|---|---|
| LC | `tests/lang_conformance/ROWS.tsv, KNOWN_GAPS.tsv` | check, native build and run give the verdict of the specification | `examples/mindc_mind/lang_conformance_gate.py` | `mindcraft_self_host` |
| CD | `tests/lang_conformance/ROWS.tsv, CD_KNOWN_GAPS.tsv` | the check driver written in MIND gives the check verdict | `examples/mindc_mind/lang_conformance_cd_gate.py` | `mindcraft_self_host` |
| OD | `examples/mindc_mind/native_lane_op_differential_smoke.py` | native (bounded), MLIR and interpreter give the value of a model | `examples/mindc_mind/native_lane_op_differential_smoke.py` | `mindcraft_self_host`, `cross_substrate_identity` |
| VS | `examples/mindc_mind/native_lane_value_shapes_smoke.py, _value_shape_data.py` | native (bounded) and MLIR images give a value computed on its own | `examples/mindc_mind/native_lane_value_shapes_smoke.py` | `mindcraft_self_host` |
| NC | `examples/mindc_mind/testdata/native_canaries/NATIVE_CANARIES.tsv` | a gated fixture gives the reference output; a refused one the listed key | `examples/mindc_mind/native_canary_gate.py` | `mindcraft_self_host` |
| XS | `tests/cross_substrate_identity/*/reference_hashes.toml` | MLIR output has the committed hash on x86-64 and on arm64 | `tests/cross_substrate_identity.rs` | `cross_substrate_identity` |
| NM | `tests/native_canaries/fixtures/*/reference_hashes.toml` | MLIR output has the hash of the reference file on x86-64 and on arm64 | `examples/mindc_mind/native_canary_gate.py` | `cross_substrate_identity` |
| EX | `examples/<name>/main.mind, the names that the gate runs` | the MLIR image exits with 0 and prints the known answer | `.github/actions/std-example-programs/action.yml` | `std_mind_programs` |

A source that no gate keeps true gives no `works`. The head of the tsv names the stamped sources, each with its hash. Not
stamped: the programs that `XS`, `NM`, `NC`, `VS` and `EX` cells name, the modules that a gate imports, `ci.yml` and the error codes
in `src/`; there only a change that alters a cell makes the list stale. Of `docs/determinism.md` only the sentence on the CPU is
read, and the check is red when it is gone. Not read: `tests/conformance/cpu_baseline` and `tests/conformance/gpu_profile`
(its program wants `backend unavailable`).

## Profile rule

The profile of a construct is read from its text (a program or a module without comments and strings; for a
kernel, an intrinsic, a type and an operator the name and the operand class). The first rule that holds decides, the
weakest contract first:

1. `relaxed`: it calls an operation that `src/ir/fp_mode.rs` does not hold strict: a name of its lists of relaxed or
   not reproducible calls, or a tensor reduction or contraction (sum, mean, dot, matmul, conv2d) on floats;
2. `float-strict`: it names `f16`, `bf16`, `f32` or `f64`, or holds a float literal;
3. `q16`: it names `q16`, the fixed-point type, and no float;
4. `strict-int`: all other text. No value in it is a float.

An operator or a tensor operation has one row for each operand class, thus it can stand in more than one profile.

## Totals by target

| target | works | refused | not supported | no test | all |
|---|---|---|---|---|---|
| check | 212 | 85 | 39 | 292 | 628 |
| check-mind | 195 | 65 | 76 | 292 | 628 |
| native-x86-64 | 158 | 126 | 58 | 286 | 628 |
| mlir-x86-64 | 68 | 0 | 141 | 419 | 628 |
| mlir-arm64 | 65 | 0 | 141 | 422 | 628 |
| interpreter | 17 | 0 | 101 | 510 | 628 |
| all | 715 | 276 | 556 | 2221 | 3768 |

## Totals by profile

| profile | works | refused | not supported | no test | all |
|---|---|---|---|---|---|
| strict-int | 625 | 213 | 480 | 1742 | 3060 |
| q16 | 8 | 4 | 0 | 90 | 102 |
| float-strict | 82 | 56 | 67 | 359 | 564 |
| relaxed | 0 | 3 | 9 | 30 | 42 |

## control/

| name | profile | what | check | check-mind | native-x86-64 |
|---|---|---|---|---|---|
| `block_arg` | strict-int | block expression as call argument | works | works | `lane.source.block`* |
| `block_expr` | strict-int | block expression with one expression | works | works | `lane.source.block`* |
| `block_expr_stmts` | strict-int | block expression with statements | works | works | `lane.source.block`* |
| `block_tail` | strict-int | block with statements as function tail | works | works | `lane.source.block`* |
| `compound_mod` | strict-int | compound assignment %= (not listed) | not supported* | not supported* | not supported |
| `defer_body` | strict-int | defer with a body statement | `E2002`* | works | no test |
| `else_if` | strict-int | else if chain | works | refused* | works |
| `expr_stmt_semi` | strict-int | expression statement with semicolon | works | works | works |
| `final_expr_no_semi` | strict-int | final expression without semicolon | works | works | works |
| `for_literal_pat` | strict-int | for with literal pattern (negative) | refused | not supported* | refused |
| `if_expr` | strict-int | if as expression value | works | refused* | works |
| `let_infer` | strict-int | let, inferred type | works | works | works |
| `let_tuple_typed` | strict-int | let with tuple pattern and type | `E1001`* | refused* | no test |
| `let_typed` | strict-int | let with type | works | works | works |
| `let_wild` | strict-int | let with wildcard pattern | works | works | works |
| `match_binding` | strict-int | bare identifier binding pattern | works | works | `lane.source.match`* |
| `match_block_arm` | strict-int | match arm with a block body | works | works | `lane.source.match`* |
| `match_e2301` | strict-int | bare binding colliding with enum variant (E2301) | `E2301` | not supported* | refused |
| `match_enum_multi_payload` | strict-int | enum multi-field payload pattern | works | works | `lane.call.unknown`* |
| `match_enum_payload` | strict-int | enum single-payload pattern | works | refused* | `lane.call.unknown`* |
| `match_enum_unit` | strict-int | enum unit-variant pattern | works | refused* | `lane.source.unbound`* |
| `match_int_literal` | strict-int | match integer literal pattern | not supported* | refused | not supported |
| `match_nested_tuple` | strict-int | nested tuple pattern | works | works | `lane.source.tuple`* |
| `match_payload_wild` | strict-int | enum payload wildcard pattern | works | works | `lane.call.unknown`* |
| `match_struct` | strict-int | struct pattern in a match arm | works | works | `lane.type.named`* |
| `match_tuple` | strict-int | tuple pattern | works | works | `lane.source.tuple`* |
| `match_wildcard` | strict-int | match with a wildcard arm | works | refused* | `lane.source.match`* |
| `neg_expr_no_semi` | strict-int | non-final expression statement without semicolon (negative) | not supported* | not supported* | not supported |
| `neg_for_no_in` | strict-int | for without `in` (negative) | refused | not supported* | refused |
| `neg_if_no_block` | strict-int | if without block (negative) | refused | not supported* | refused |
| `neg_let_literal_pat` | strict-int | let with literal pattern (negative) | refused | not supported* | refused |
| `neg_let_no_init` | strict-int | let without initializer (negative) | refused | not supported* | refused |
| `neg_let_struct_pat` | strict-int | let with a record pattern | works | `E2002`* | `lane.type.named`* |
| `neg_match_missing_comma` | strict-int | match arm without comma (negative) | not supported* | not supported* | not supported |
| `neg_while_no_block` | strict-int | while without block (negative) | refused | not supported* | refused |
| `return_bare` | strict-int | bare return in unit function | works | refused* | refused* |
| `return_early` | strict-int | early return from nested block | works | refused* | works |
| `return_value` | strict-int | return with expression | works | refused* | works |

No cell works and none is refused: mlir-x86-64, mlir-arm64, interpreter.

## expressions/

| name | profile | what | check | check-mind | native-x86-64 |
|---|---|---|---|---|---|
| `array_card_mismatch` | strict-int | array cardinality mismatch | `E2001` | not supported* | refused |
| `array_empty` | strict-int | empty array `[]` | works | works | `lane.source.array_element`* |
| `array_slice_range` | strict-int | index range `a[1..3]`: `1..3` is a malformed numeric literal | not supported* | refused* | not supported |
| `array_slice_step` | float-strict | slice of a tensor with a step `t[0:4:2]` | `E1001`* | refused* | no test |
| `assoc_div` | strict-int | left associativity of `/` | works | works | works |
| `assoc_shift` | strict-int | left associativity of `>>` | works | works | works |
| `assoc_sub` | strict-int | left associativity of `-` | works | works | works |
| `bit_and` | strict-int | bitwise `&` | works | works | works |
| `bit_or` | strict-int | bitwise `\|` | works | works | works |
| `bit_xor` | strict-int | bitwise `^` | works | works | works |
| `bool_true` | strict-int | boolean `true` | works | works | works |
| `char_literal` | strict-int | character literal `'a'` | not supported* | not supported* | not supported |
| `cmp_eq` | strict-int | comparison `==` | works | works | works |
| `cmp_ge` | strict-int | comparison `>=` | works | works | works |
| `cmp_gt` | strict-int | comparison `>` | works | works | works |
| `cmp_le` | strict-int | comparison `<=` | works | works | works |
| `cmp_lt` | strict-int | comparison `<` | works | works | works |
| `cmp_ne` | strict-int | comparison `!=` | works | works | works |
| `compound_bitshift` | strict-int | bitwise+shift compound | works | works | works |
| `compound_logic` | strict-int | comparison+logical compound | works | works | works |
| `compound_mixed` | strict-int | mixed compound expression | works | works | works |
| `ew_add` | float-strict | elementwise `.+` on two tensors | works | refused* | refused* |
| `ew_mul` | float-strict | elementwise `.*` on two tensors | works | refused* | refused* |
| `ew_sub` | float-strict | elementwise `.-` on two tensors | works | refused* | refused* |
| `field_access` | strict-int | struct field access on a parameter | works | refused* | `lane.type.named`* |
| `float_plus` | float-strict | `+` sign on float literal | `E1001`* | works | no test |
| `grouping` | strict-int | parenthesized expression | works | works | works |
| `int_bad_empty_hex` | strict-int | malformed bare `0x` | `E1001`* | not supported* | not supported |
| `int_dec` | strict-int | decimal integer literal as the value of main | works | works | works |
| `int_neg` | strict-int | negative integer literal | works | works | works |
| `int_suffix_i64` | strict-int | integer suffix `1i64` | not supported* | not supported* | not supported |
| `int_underscore` | strict-int | underscore in decimal integer | works | works | no test |
| `lambda_expr` | strict-int | function expression / closure | `E1001`* | works | no test |
| `logic_and` | strict-int | logical `&&` | works | works | works |
| `logic_or` | strict-int | logical `\|\|` | works | works | works |
| `nan_ne` | float-strict | NaN `!=` semantics | works | works | works |
| `negzero_eq` | float-strict | -0.0 == 0.0 | works | works | works |
| `op_add` | strict-int | binary `+` on i64 | works | works | works |
| `op_div` | strict-int | binary `/` on i64 | works | works | works |
| `op_float_mod` | float-strict | binary `%` on f64 | works | works | `lane.type.mismatch`* |
| `op_mod` | strict-int | binary `%` on i64 | works | works | works |
| `op_mul` | strict-int | binary `*` on i64 | works | works | works |
| `op_sub` | strict-int | binary `-` on i64 | works | works | works |
| `op_unary_neg` | strict-int | unary `-` on a name | works | works | works |
| `op_unary_not` | strict-int | unary `!` on bool | works | works | works |
| `prec_bit_over_add` | strict-int | precedence bitwise over `+` | works | works | works |
| `prec_cmp_over_add` | strict-int | precedence comparison below additive | works | works | works |
| `prec_logical` | strict-int | precedence `&&` over `\|\|` | works | works | works |
| `prec_mul_over_add` | strict-int | precedence `*` over `+` | works | works | works |
| `prec_mul_over_bit` | strict-int | precedence `*` over bitwise | works | works | works |
| `prec_shift_bit` | strict-int | shift/bitwise same-level left-to-right | works | works | works |
| `prec_shift_over_sub` | strict-int | precedence shift over `-` | works | works | works |
| `shift_left` | strict-int | shift `<<` | works | works | works |
| `shift_right` | strict-int | shift `>>` | works | works | works |
| `slice_ref` | strict-int | slice parameter `&[T]` | works | refused* | `lane.type.slice`* |
| `str_esc_bs` | strict-int | escape `\\` | works | works | no test |
| `str_esc_n` | strict-int | escape `\n` | works | works | no test |
| `str_esc_quote` | strict-int | escape `\"` | works | works | no test |
| `str_esc_r` | strict-int | escape `\r` | works | works | no test |
| `str_esc_t` | strict-int | escape `\t` | works | works | no test |
| `str_rung_canary` | strict-int | String results and String locals (native string rung 1 canary) | works | works | works |
| `tensor_ctor_dtype` | float-strict | tensor constructor with dtype | `E1001`* | works | no test |
| `tensor_index` | float-strict | tensor indexing `t[0]` | works | refused* | `lane.type.tensor`* |
| `tensor_slice_colon` | float-strict | tensor slice `t[1:3]` | `E1001`* | refused* | no test |
| `try_op` | strict-int | error propagation `?` | not supported* | refused | not supported |
| `tuple_index` | strict-int | tuple index `.1` | not supported* | refused | not supported |
| `tuple_pair` | strict-int | tuple `(1, 2)` | works | works | `lane.source.tuple`* |
| `tuple_single` | strict-int | single-element tuple `(1,)` | works | works | `lane.source.tuple`* |

No cell works and none is refused: mlir-x86-64, mlir-arm64, interpreter.

## items/

| name | profile | what | check | check-mind | native-x86-64 |
|---|---|---|---|---|---|
| `attr_arg_expr` | strict-int | Attribute argument that is an expression `[name(a + b)]` | refused | not supported* | refused |
| `const_expression` | strict-int | Constant initialised by an expression | works | works | works |
| `const_missing_init` | strict-int | Constant with no initialiser | refused | not supported* | refused |
| `const_no_semi` | strict-int | Typed constant without `;` | works | works | works |
| `const_typed` | strict-int | Typed module constant with `;` | works | works | works |
| `const_untyped` | strict-int | Untyped module constant | works | works | refused* |
| `enum_empty` | strict-int | Enum with an empty variant list | works | works | no test |
| `enum_empty_payload` | strict-int | Enum variant with empty payload `A()` | works | works | no test |
| `enum_generic` | strict-int | Generic enum `enum E<T>` | `E1001`* | works | no test |
| `enum_payload` | strict-int | Enum with payload variants (one and several fields) | works | works | no test |
| `enum_payload_trailing_comma` | strict-int | Trailing comma in an enum payload list | not supported* | not supported* | not supported |
| `enum_trailing_comma` | strict-int | Trailing comma in an enum variant list | works | works | no test |
| `enum_unit` | strict-int | Enum with unit variants | works | works | no test |
| `export_fn` | strict-int | `export fn ...` form | refused | not supported* | refused |
| `export_struct` | strict-int | `export` of a struct name | works | works | `lane.source.top_level`* |
| `fn_basic` | strict-int | Function declaration with parameters and return type | works | works | works |
| `fn_function_type_param` | strict-int | Function type in a parameter position | `E1001`* | works | no test |
| `fn_function_type_return` | strict-int | Function type in a return position | `E1001`* | works | no test |
| `fn_keyword_ident` | strict-int | Reserved keyword `fn` used as a function name | not supported* | not supported* | not supported |
| `fn_missing_param_type` | strict-int | Parameter without a type annotation | refused | not supported* | refused |
| `fn_noparams` | strict-int | Function with empty parameter list | works | works | works |
| `fn_noreturn` | strict-int | Function with no return type (unit) | works | works | works |
| `fn_trailing_param_comma` | strict-int | Trailing comma in parameter list | works | works | works |
| `import_coloncolon` | strict-int | `import std::vec;` (old `::` form) | refused | not supported* | refused |
| `import_trailing_dot` | strict-int | Import path ending in `.` | refused | not supported* | refused |
| `module_block` | strict-int | Inline `module m { ... }` block | works | works | `lane.source.top_level`* |
| `module_empty` | strict-int | Empty module block | works | works | no test |
| `module_with_import` | strict-int | Module block containing an import | works | works | no test |
| `struct_basic` | strict-int | Struct declaration with typed fields, used as a parameter type | works | works | `lane.type.named`* |
| `struct_empty` | strict-int | Struct with an empty field list | works | works | no test |
| `struct_generic` | strict-int | Generic struct `struct Pair<T>` | `E1001`* | works | no test |
| `struct_missing_field_type` | strict-int | Struct field without a type | refused | not supported* | refused |
| `struct_no_braces` | strict-int | Struct declaration without a body | refused | not supported* | refused |
| `struct_trailing_comma` | strict-int | Trailing comma in a struct field list | works | works | no test |
| `trait_empty` | strict-int | Trait with no items | works | works | no test |
| `trait_generic` | strict-int | Generic trait `trait Box<T>` | `E1001`* | works | no test |
| `trait_method_body` | strict-int | Trait method with a body | refused | not supported* | refused |
| `trait_multi` | strict-int | Trait with two method signatures, the second without `;` | refused | not supported* | refused |
| `trait_signature` | strict-int | Trait method signature ending in `;` | works | works | `lane.source.top_level`* |
| `trait_signature_no_semi` | strict-int | Trait method signature without `;` | not supported* | not supported* | not supported |
| `trait_supertrait` | strict-int | Trait with a supertrait bound | `E1001`* | works | no test |
| `trait_supertrait_multi` | strict-int | Trait with several supertrait bounds | `E1001`* | works | no test |
| `type_alias` | strict-int | Type alias to a primitive | works | works | `lane.source.top_level`* |
| `type_alias_missing_rhs` | strict-int | Type alias with no right-hand type | refused | not supported* | refused |
| `type_alias_no_semi` | strict-int | Type alias without the required `;` | not supported* | not supported* | not supported |
| `type_alias_struct` | strict-int | Type alias to a struct type | works | works | refused* |
| `type_alias_tuple` | strict-int | Type alias to a tuple type | works | works | `lane.source.top_level`* |
| `use_dot` | strict-int | `use std.vec;` | works | works | works |
| `use_no_semi` | strict-int | `use std.vec` without `;` | works | works | refused* |

No cell works and none is refused: mlir-x86-64, mlir-arm64, interpreter.

## lexical/

| name | profile | what | check | check-mind | native-x86-64 |
|---|---|---|---|---|---|
| `err_E1001_utf8` | strict-int | err_E1001_utf8 | refused* | not supported* | not supported |
| `err_E2001_type` | strict-int | a bool value bound to an i64 local (E2001) | not supported* | not supported* | not supported |
| `err_E2002_unknown` | strict-int | err_E2002_unknown | `E2002` | `E2002` | refused |
| `err_E2004_dtype` | float-strict | an integer plus a float literal (E2004) | `E2013`* | `E2004` | not supported |
| `err_E2007_arity` | strict-int | err_E2007_arity | `E2005`* | refused* | not supported |
| `err_E2026_struct` | strict-int | err_E2026_struct | `E2026` | refused* | refused |
| `err_E2036_narrow` | strict-int | a string stored into a u8 array element (E2036) | `E2036` | not supported* | refused |
| `err_E2037_fnval` | strict-int | err_E2037_fnval | `E2037` | not supported* | refused |
| `err_E2300_mut` | strict-int | a push on an `array<i64>` parameter used as a call argument (E2300) | `E2300` | refused* | refused |
| `err_E2301_variant` | strict-int | bare enum variant name before the final arm, scrutinee is a parameter (E2301) | `E2301` | refused* | refused |
| `err_log_of_int` | relaxed | log of an integer (E2005 and E2006 both apply) | refused | not supported* | refused |
| `lex_block_comment` | strict-int | lex_block_comment | `E1001`* | works | no test |
| `lex_block_comment_unterminated` | strict-int | lex_block_comment_unterminated | `E1001`* | not supported* | not supported |
| `lex_bom` | strict-int | lex_bom | `E1001`* | works | no test |
| `lex_bool_false` | strict-int | lex_bool_false | works | works | no test |
| `lex_bool_true` | strict-int | lex_bool_true | works | works | no test |
| `lex_float_exp_empty` | float-strict | lex_float_exp_empty | `E1001`* | not supported* | not supported |
| `lex_float_exp_no_dot` | float-strict | lex_float_exp_no_dot | not supported* | not supported* | not supported |
| `lex_float_leading_dot` | float-strict | lex_float_leading_dot | refused | not supported* | refused |
| `lex_float_trailing_dot` | float-strict | lex_float_trailing_dot | `E1001`* | not supported* | not supported |
| `lex_float_two_dots` | float-strict | lex_float_two_dots | `E1005` | not supported* | refused |
| `lex_id_ascii` | strict-int | lex_id_ascii | works | works | works |
| `lex_id_dollar` | strict-int | lex_id_dollar | `E1001`* | not supported* | not supported |
| `lex_id_start_digit` | strict-int | lex_id_start_digit | `E1001`* | not supported* | not supported |
| `lex_id_underscore` | strict-int | lex_id_underscore | works | works | works |
| `lex_id_unicode_alpha` | strict-int | lex_id_unicode_alpha | `E1001`* | refused* | no test |
| `lex_id_unicode_continue` | strict-int | lex_id_unicode_continue | `E1001`* | refused* | no test |
| `lex_int_bin_bad_digit` | strict-int | lex_int_bin_bad_digit | `E1001`* | not supported* | not supported |
| `lex_int_binary` | strict-int | lex_int_binary | works | works | works |
| `lex_int_binary_us` | strict-int | lex_int_binary_us | works | works | no test |
| `lex_int_dec` | strict-int | lex_int_dec | works | works | works |
| `lex_int_double_underscore` | strict-int | lex_int_double_underscore | `E2002`* | works | no test |
| `lex_int_empty_binary` | strict-int | lex_int_empty_binary | `E1001`* | not supported* | not supported |
| `lex_int_hex` | strict-int | lex_int_hex | works | works | works |
| `lex_int_hex_bad_digit` | strict-int | lex_int_hex_bad_digit | `E1001`* | not supported* | not supported |
| `lex_int_hex_lower` | strict-int | lex_int_hex_lower | works | works | works |
| `lex_int_hex_upper_prefix` | strict-int | lex_int_hex_upper_prefix | not supported* | not supported* | not supported |
| `lex_int_leading_zero` | strict-int | lex_int_leading_zero | works | works | works |
| `lex_int_oct_bad_digit` | strict-int | lex_int_oct_bad_digit | `E1001`* | not supported* | not supported |
| `lex_int_octal` | strict-int | lex_int_octal | works | works | works |
| `lex_int_sign_neg` | strict-int | lex_int_sign_neg | works | works | works |
| `lex_int_sign_pos` | strict-int | lex_int_sign_pos | `E1001`* | works | no test |
| `lex_int_underscore` | strict-int | lex_int_underscore | works | works | no test |
| `lex_kw_defer` | strict-int | lex_kw_defer | not supported* | not supported* | not supported |
| `lex_kw_else` | strict-int | lex_kw_else | not supported* | not supported* | not supported |
| `lex_kw_export` | strict-int | lex_kw_export | not supported* | not supported* | not supported |
| `lex_kw_fn` | strict-int | lex_kw_fn | not supported* | not supported* | not supported |
| `lex_kw_for` | strict-int | lex_kw_for | not supported* | not supported* | not supported |
| `lex_kw_if` | strict-int | lex_kw_if | not supported* | not supported* | not supported |
| `lex_kw_import` | strict-int | lex_kw_import | not supported* | not supported* | not supported |
| `lex_kw_let` | strict-int | lex_kw_let | not supported* | not supported* | not supported |
| `lex_kw_match` | strict-int | lex_kw_match | not supported* | not supported* | not supported |
| `lex_kw_return` | strict-int | lex_kw_return | not supported* | not supported* | not supported |
| `lex_kw_struct` | strict-int | lex_kw_struct | not supported* | not supported* | not supported |
| `lex_kw_trait` | strict-int | lex_kw_trait | not supported* | not supported* | not supported |
| `lex_kw_type` | strict-int | lex_kw_type | not supported* | not supported* | not supported |
| `lex_kw_where` | strict-int | lex_kw_where | not supported* | not supported* | not supported |
| `lex_kw_while` | strict-int | lex_kw_while | not supported* | not supported* | not supported |
| `lex_line_comment` | strict-int | lex_line_comment | works | works | works |
| `lex_string_basic` | strict-int | lex_string_basic | works | works | no test |
| `lex_string_invalid_escape` | strict-int | lex_string_invalid_escape | `E1001`* | not supported* | not supported |
| `lex_string_null` | strict-int | lex_string_null | works | works | no test |
| `lex_string_raw_newline` | strict-int | lex_string_raw_newline | not supported* | not supported* | not supported |
| `lex_string_unicode_escape` | strict-int | lex_string_unicode_escape | `E1001`* | works | no test |
| `lex_string_unterminated` | strict-int | lex_string_unterminated | `E1001`* | not supported* | not supported |
| `lex_utf8_comment` | strict-int | lex_utf8_comment | works | works | works |
| `lex_utf8_string` | strict-int | lex_utf8_string | works | works | no test |
| `lex_ws_blank_lines` | strict-int | lex_ws_blank_lines | works | works | works |
| `lex_ws_cr_only` | strict-int | lex_ws_cr_only | works | works | works |
| `lex_ws_crlf` | strict-int | lex_ws_crlf | works | works | works |
| `lex_ws_many_spaces` | strict-int | lex_ws_many_spaces | works | works | works |
| `lex_ws_tabs` | strict-int | lex_ws_tabs | works | works | works |
| `std_core` | strict-int | core `assert` without an import | works | works | works |
| `std_io_import` | strict-int | import of the std.io module | works | works | works |
| `std_map` | strict-int | import of the std.map module | works | works | works |
| `std_math` | strict-int | math `abs` without an import | works | refused* | works |
| `std_string` | strict-int | import of the std.string module | works | works | works |
| `std_tensor` | strict-int | tensor `zeros` without an import | `E2003`* | works | no test |
| `std_vec` | strict-int | import of the std.vec module | works | works | works |

No cell works and none is refused: mlir-x86-64, mlir-arm64, interpreter.

## types/

| name | profile | what | check | check-mind | native-x86-64 |
|---|---|---|---|---|---|
| `array_f64` | float-strict | array of f64 | works | works | `lane.source.array_element`* |
| `array_i64` | strict-int | fixed array [T; n] with exactly n elements | works | refused* | no test |
| `array_if_branch` | strict-int | if expression with array literal branches as the initializer of [i64; 2] | works | refused* | `lane.source.array_literal`* |
| `array_index` | strict-int | indexing an array | works | refused* | no test |
| `array_nested_ok` | strict-int | nested array literal satisfies each corresponding extent | works | works | `lane.source.array_element`* |
| `array_type_alias` | strict-int | type alias to a fixed array | works | refused* | `lane.source.top_level`* |
| `c_cast_i64_f64_inner` | float-strict | postfix `as` cast to f64 | works | works | no test |
| `c_f64_inner` | float-strict | f64 is a listed primitive | works | refused* | no test |
| `c_infer_float_inner` | float-strict | unannotated let infers a float | works | works | no test |
| `c_narrow_let` | strict-int | a genuine implicit i64 to i32 assignment requires the narrowing diagnostic | `E2004`* | `E2001` | not supported |
| `cast_bool_i64` | strict-int | postfix `as` cast from bool | works | works | no test |
| `cast_f64_i64` | float-strict | postfix `as` cast to i64 | works | works | no test |
| `cast_i64_i32` | strict-int | postfix `as` cast between integer widths | works | works | `lane.type.int_width`* |
| `const_array_ok` | strict-int | const binding with matching cardinality | works | refused* | `lane.source.array_literal`* |
| `dyn_array` | strict-int | `array<i64>` value passed to `&[i64]` | works | refused* | `lane.type.slice`* |
| `gap_generic_alias` | strict-int | type declarations may carry TypeParameters | `E1001`* | works | no test |
| `neg_array_card_high` | strict-int | a 5-element literal MUST NOT initialize [i64; 4] | `E2001` | refused* | refused |
| `neg_array_card_low` | strict-int | a 3-element literal MUST NOT initialize [i64; 4] | `E2001` | refused* | refused |
| `neg_array_card_paren` | strict-int | parentheses do not change literal cardinality | `E2001` | refused* | refused |
| `neg_array_elem_float` | float-strict | an array literal with float elements initializes [i64; 2] | `E2001` | refused* | refused |
| `neg_array_loop_card` | strict-int | cardinality applies inside a while body | `E2001` | not supported* | refused |
| `neg_array_nested_inner` | strict-int | each nested array literal MUST satisfy its extent | `E2001` | refused* | refused |
| `neg_const_array_card` | strict-int | const cardinality mismatch MUST be rejected | `E2001` | not supported* | refused |
| `neg_infer_conflict` | float-strict | inference failure MUST be diagnosed with conflicting types | `E2015`* | `E2001` | not supported |
| `neg_option_bad_payload` | strict-int | Option<i64> holds a T=i64 payload | not supported* | not supported* | not supported |
| `neg_option_two_args` | strict-int | Option<T> takes exactly one type argument | not supported* | not supported* | not supported |
| `neg_result_one_arg` | strict-int | Result<T,E> takes exactly two type arguments | not supported* | not supported* | not supported |
| `neg_slice_cap_erase` | strict-int | capability erasure MUST produce E2033 | `E2033` | refused* | refused |
| `neg_slice_explicit_local` | strict-int | an explicit slice-typed local binding MUST be refused with E2032 | `E2032` | not supported* | refused |
| `neg_slice_readonly_mutate` | strict-int | read-only slices do not permit indexed assignment (E2033) | `E2033` | refused* | refused |
| `neg_slice_scalar_arg` | strict-int | a scalar argument to &[T] MUST be refused with E2032 | `E2032` | refused* | refused |
| `neg_slice_wrong_elem` | float-strict | an `array<f64>` parameter passed to `&[i64]` MUST be refused with E2032 | `E2032` | refused* | refused |
| `neg_struct_to_scalar` | strict-int | a known struct binding replaced with a numeric scalar (E2026) | `E2026` | not supported* | refused |
| `neg_tensor_add_broadcast_bad` | float-strict | incompatible shapes MUST produce a shape error | `E2101`* | refused* | not supported |
| `neg_tensor_add_dtype_mismatch` | float-strict | operands MUST share a dtype | not supported* | refused* | not supported |
| `neg_tensor_add_result` | float-strict | the result shape of add is [2], not the declared [3] (E2001) | not supported* | refused* | not supported |
| `neg_tensor_matmul_rank1` | relaxed | matmul requires rank-2 or greater; rank 1 must be a shape error | not supported* | refused* | not supported |
| `neg_tensor_negative_dim` | float-strict | a shape is a sequence of positive integers | `E1001`* | not supported* | not supported |
| `neg_tensor_zero_dim` | float-strict | the verifier rejects tensors with a zero extent | not supported* | not supported* | not supported |
| `neg_tuple_arity` | strict-int | a (i64,i64) annotation requires a two-element tuple | `E2001` | not supported* | refused |
| `neg_tuple_elem_type` | float-strict | tuple element types must agree with the annotation | `E2001` | not supported* | refused |
| `option_none` | strict-int | Option<T> None and unwrap_or | works | refused* | `lane.source.unbound`* |
| `option_some` | strict-int | Option<T> with Some(T) | works | works | `lane.call.unknown`* |
| `prim_bool` | strict-int | bool is a listed primitive, tested by an if | works | works | works |
| `prim_f32` | float-strict | f32 is a listed primitive | works | works | `lane.type.non_f64_float`* |
| `prim_i16_ext` | strict-int | i16 is a documented width extension up to 64 bits | works | works | `lane.type.int_width`* |
| `prim_i32` | strict-int | i32 is a listed primitive | works | works | `lane.type.int_width`* |
| `prim_i8_ext` | strict-int | i8 is a documented width extension up to 64 bits | works | works | `lane.type.int_width`* |
| `prim_u16_ext` | strict-int | u16 is a documented width extension up to 64 bits | works | works | `lane.type.int_width`* |
| `prim_u8_ext` | strict-int | u8 is a documented width extension up to 64 bits | works | works | `lane.type.int_width`* |
| `prim_unit_empty_fn` | strict-int | unit function with no return expression | works | works | no test |
| `result_err` | strict-int | Result<T,E> with Err(E) and unwrap_or | works | refused* | `lane.call.unknown`* |
| `result_ok` | strict-int | Result<T,E> with Ok(T) | works | works | `lane.call.unknown`* |
| `slice_mut` | strict-int | a mutable slice parameter accepts an `array<T>` value and an array literal | works | works | `lane.type.slice`* |
| `slice_read_literal` | strict-int | array literal to a read-only slice parameter | works | refused* | `lane.type.slice`* |
| `slice_return` | strict-int | a declared slice return may preserve a compatible slice capability | works | refused* | `lane.type.slice`* |
| `tensor_canonical` | float-strict | Tensor<dtype, [dims]> canonical annotation | works | refused* | `lane.type.tensor`* |
| `tensor_dtype_i64` | strict-int | i64 is a listed tensor dtype | works | refused* | `lane.type.tensor`* |
| `tensor_rank0_canon` | float-strict | rank-0 tensor type `Tensor<f32, []>` | works | refused* | `lane.type.tensor`* |
| `tuple_destructure` | strict-int | tuple pattern binding | works | refused* | `lane.source.tuple`* |
| `tuple_return` | strict-int | tuple return type | works | refused* | `lane.type.tuple`* |
| `tuple_type` | float-strict | tuple type with elements of two types (parameter) | works | works | `lane.type.tuple`* |
| `unit_param` | strict-int | unit as a parameter type | works | works | no test |

No cell works and none is refused: mlir-x86-64, mlir-arm64, interpreter.

## op/

| name | profile | what | check | check-mind | native-x86-64 | mlir-x86-64 | mlir-arm64 | interpreter |
|---|---|---|---|---|---|---|---|---|
| `add` | strict-int | `+` on scalars | works | works | works | works | works | works |
| `add` | float-strict | `+` on scalars | no test | no test | works | works | works | no test |
| `bit_and` | strict-int | `&` on scalars | works | works | works | works | works | works |
| `bit_or` | strict-int | `\|` on scalars | works | works | works | works | works | works |
| `bit_shl` | strict-int | `<<` on scalars | works | works | works | works | works | works |
| `bit_shr` | strict-int | `>>` on scalars | works | works | works | works | works | works |
| `bit_xor` | strict-int | `^` on scalars | works | works | works | works | works | works |
| `div` | strict-int | `/` on scalars | works | works | works | works | works | works |
| `div` | float-strict | `/` on scalars | no test | no test | works | works | works | no test |
| `eq` | strict-int | `==` on scalars | works | works | works | works | works | works |
| `eq` | float-strict | `==` on scalars | works | works | works | no test | no test | no test |
| `ew_add` | float-strict | `.+` on tensor elements | works | refused* | refused* | no test | no test | no test |
| `ew_mul` | float-strict | `.*` on tensor elements | works | refused* | refused* | no test | no test | no test |
| `ew_sub` | float-strict | `.-` on tensor elements | works | refused* | refused* | no test | no test | no test |
| `ge` | strict-int | `>=` on scalars | works | works | works | works | works | works |
| `gt` | strict-int | `>` on scalars | works | works | works | works | works | works |
| `gt` | float-strict | `>` on scalars | no test | no test | no test | works | works | no test |
| `le` | strict-int | `<=` on scalars | works | works | works | works | works | works |
| `logic_and` | strict-int | `&&` on bool | works | works | works | works | works | no test |
| `logic_or` | strict-int | `\|\|` on bool | works | works | works | works | works | no test |
| `lt` | strict-int | `<` on scalars | works | works | works | works | works | works |
| `lt` | float-strict | `<` on scalars | no test | no test | no test | works | works | no test |
| `mod` | strict-int | `%` on scalars | works | works | works | works | works | works |
| `mod` | float-strict | `%` on scalars | works | works | `lane.type.mismatch`* | no test | no test | no test |
| `mul` | strict-int | `*` on scalars | works | works | works | works | works | works |
| `mul` | float-strict | `*` on scalars | no test | no test | works | works | works | no test |
| `ne` | strict-int | `!=` on scalars | works | works | works | works | works | works |
| `ne` | float-strict | `!=` on scalars | works | works | works | works | works | no test |
| `neg` | strict-int | unary `-` on scalars | works | works | works | works | no test | no test |
| `not` | strict-int | unary `!` on bool | works | works | works | works | works | no test |
| `sub` | strict-int | `-` on scalars | works | works | works | works | works | works |
| `sub` | float-strict | `-` on scalars | no test | no test | works | works | works | no test |

No test on any target: `bit_not` (strict-int), `ew_add` (strict-int), `ew_add` (q16), `ew_div` (strict-int), `ew_div` (q16), `ew_div` (float-strict), `ew_mul` (strict-int), `ew_mul` (q16), `ew_sub` (strict-int), `ew_sub` (q16), `ge` (float-strict), `le` (float-strict), `neg` (float-strict).

## type/

| name | profile | check | check-mind | native-x86-64 | mlir-x86-64 | mlir-arm64 | interpreter |
|---|---|---|---|---|---|---|---|
| `bool` | strict-int | works | works | works | works | works | no test |
| `f32` | float-strict | works | works | `lane.type.non_f64_float`* | works | works | no test |
| `f64` | float-strict | works | works | works | works | works | no test |
| `i16` | strict-int | works | works | `lane.type.int_width`* | works | works | no test |
| `i32` | strict-int | works | works | `lane.type.int_width`* | works | works | no test |
| `i64` | strict-int | works | works | works | works | works | works |
| `i8` | strict-int | works | works | `lane.type.int_width`* | works | works | no test |
| `u16` | strict-int | works | works | `lane.type.int_width`* | works | works | no test |
| `u32` | strict-int | no test | no test | works | works | works | no test |
| `u64` | strict-int | no test | no test | `lane.type.int_width` | works | works | no test |
| `u8` | strict-int | works | works | `lane.type.int_width`* | works | works | no test |

No test on any target: `isize`, `usize`.

## std/

| name | profile | what | check | check-mind | native-x86-64 | mlir-x86-64 | mlir-arm64 |
|---|---|---|---|---|---|---|---|
| `detmath` | float-strict | import of `std.detmath` | no test | no test | no test | works | no test |
| `io` | strict-int | import of `std.io` | works | works | works | works | works |
| `json` | strict-int | import of `std.json` | no test | no test | no test | works | works |
| `json_canon` | strict-int | import of `std.json_canon` | no test | no test | refused | works | works |
| `map` | strict-int | import of `std.map` | works | works | works | no test | no test |
| `string` | float-strict | import of `std.string` | works | works | works | works | no test |
| `vec` | strict-int | import of `std.vec` | works | works | works | no test | no test |

No cell works and none is refused: interpreter.

No test on any target: `aes_gcm`, `arena`, `async`, `bignum`, `bignum_text`, `blas`, `chacha20_poly1305`, `cli`, `cpu_affinity`, `cpu_affinity_sys`, `detmath_arc`, `detmath_circle`, `detmath_exp`, `detmath_hypot`, `detmath_limbs`, `detmath_power`, `detmath_power_rows`, `detmath_sine`, `detmath_whole`, `dns`, `ecdsa_p256`, `entropy`, `evidence`, `evidence_mic`, `fs`, `fs_checked`, `fs_dir`, `fs_text`, `hkdf`, `hpack`, `http`, `http2_frame`, `https`, `https_errors`, `https_http1`, `https_io`, `https_probe`, `https_record`, `https_url`, `io_canon`, `iouring`, `keccak`, `llvm`, `mic_record`, `mic_record_table`, `mic_record_wire`, `mic_results`, `mlir`, `mlkem768`, `net`, `num`, `os_evidence`, `p256_ecdh`, `p256_field`, `posix`, `posix_sys`, `process`, `procgroup`, `procgroup_sys`, `procgroup_text`, `rational`, `reactor`, `regex`, `ring`, `rsa_pss`, `sha256`, `sha512`, `string_edit`, `string_f64`, `string_f64_core`, `string_f64_parse`, `string_text`, `string_utf8`, `time`, `tls13_client_api`, `tls13_client_core`, `tls13_client_hello`, `tls13_client_kex`, `tls13_finished`, `tls13_handshake`, `tls13_keyschedule`, `tls13_record`, `toml`, `toml_date`, `toml_dump`, `toml_float`, `toml_number`, `toml_scan`, `toml_string`, `toml_table`, `toml_value`, `tui`, `x25519`, `x25519mlkem768`, `x509`, `x509_bignum`, `x509_bundle`, `x509_der`, `x509_evidence`, `x509_ext`, `x509_name`, `x509_nc`, `x509_p384`, `x509_path`, `x509_record`, `x509_sig`.

## kernel/

| name | profile | native-x86-64 | mlir-x86-64 | mlir-arm64 |
|---|---|---|---|---|
| `__mind_blas_dot_f32_v` | float-strict | `lane.call.unknown` | works | works |
| `__mind_blas_dot_i16_v` | strict-int | `lane.call.unknown` | works | works |
| `__mind_blas_dot_l1_q16_v` | q16 | `lane.call.unknown` | works | works |
| `__mind_blas_dot_q16_v` | q16 | `lane.call.unknown` | works | works |
| `__mind_blas_matmul_mm_i8_mt_v` | strict-int | `lane.call.unknown` | works | works |
| `__mind_blas_matmul_mm_i8_v` | strict-int | `lane.call.unknown` | works | works |
| `__mind_blas_matmul_mm_q16_v` | q16 | `lane.call.unknown` | works | works |
| `__mind_blas_matmul_rmajor_f32_v` | float-strict | `lane.call.unknown` | works | works |
| `__mind_blas_matmul_rmajor_i16_v` | strict-int | `lane.call.unknown` | works | works |
| `__mind_blas_matmul_rmajor_q16_v` | q16 | `lane.call.unknown` | works | works |

No cell works and none is refused: check, check-mind, interpreter.

No test on any target: `__mind_blas_dot_f32`, `__mind_blas_dot_l1_f32`, `__mind_blas_dot_l1_f32_v`, `__mind_blas_dot_l1_q16`, `__mind_blas_dot_linf_f32`, `__mind_blas_dot_linf_f32_v`, `__mind_blas_dot_q16`, `__mind_blas_gemv_q16_mt`, `__mind_blas_matmul_mm_q16_mt_v`, `__mind_blas_matmul_rmajor_f32`.

## intrinsic/

| name | profile | native-x86-64 | mlir-x86-64 | mlir-arm64 |
|---|---|---|---|---|
| `__mind_alloc` | strict-int | works | works | works |
| `__mind_argc` | strict-int | works | works | works |
| `__mind_argv` | strict-int | works | works | works |
| `__mind_atomic_load_acquire_i64` | strict-int | works | not supported | not supported |
| `__mind_atomic_store_release_i64` | strict-int | works | not supported | not supported |
| `__mind_bits_to_f64` | float-strict | works | works | works |
| `__mind_cpu_features_v1` | strict-int | no test | not supported | not supported |
| `__mind_cpu_relax` | strict-int | no test | not supported | not supported |
| `__mind_f64_to_bits` | float-strict | works | works | works |
| `__mind_group_acc32_i64` | strict-int | no test | not supported | not supported |
| `__mind_group_accrows_i64` | strict-int | no test | not supported | not supported |
| `__mind_group_bank_i64` | strict-int | no test | not supported | not supported |
| `__mind_lfence_v1` | strict-int | works | not supported | not supported |
| `__mind_load_i16` | strict-int | works | works | works |
| `__mind_load_i32` | strict-int | works | works | works |
| `__mind_load_i64` | strict-int | works | works | works |
| `__mind_load_i8` | strict-int | works | works | works |
| `__mind_rdtscp_v1` | strict-int | no test | not supported | not supported |
| `__mind_read` | strict-int | works | no test | no test |
| `__mind_realloc` | strict-int | works | works | works |
| `__mind_store_i16` | strict-int | works | works | works |
| `__mind_store_i32` | strict-int | works | works | works |
| `__mind_store_i64` | strict-int | works | works | works |
| `__mind_store_i8` | strict-int | works | works | works |
| `__mind_sys_fork` | strict-int | works | no test | no test |
| `__mind_sys_mmap` | strict-int | works | not supported | not supported |
| `__mind_sys_munmap` | strict-int | works | not supported | not supported |
| `__mind_sys_perf_event_open` | strict-int | no test | not supported | not supported |
| `__mind_sys_pipe2` | strict-int | works | no test | no test |
| `__mind_sys_sched_setaffinity` | strict-int | no test | not supported | not supported |
| `__mind_sys_wait4` | strict-int | works | no test | no test |
| `__mind_vmovdqu_i32x8` | strict-int | no test | not supported | not supported |
| `__mind_vpaddb_i8x32` | strict-int | no test | not supported | not supported |
| `__mind_vpaddd_i32x8` | strict-int | no test | not supported | not supported |
| `__mind_vpaddq_i64x4` | strict-int | no test | not supported | not supported |
| `__mind_vpshufb_i8x32` | strict-int | no test | not supported | not supported |
| `__mind_vpsubd_i32x8` | strict-int | no test | not supported | not supported |
| `__mind_vpsubq_i64x4` | strict-int | no test | not supported | not supported |
| `__mind_write` | strict-int | works | works | works |
| `__mind_ymm_vmovdqu_ld` | strict-int | works | not supported | not supported |
| `__mind_ymm_vmovdqu_st` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpaddb_i8x32_m` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpaddb_i8x32_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpaddd_i32x8_m` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpaddd_i32x8_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpaddq_i64x4_m` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpaddq_i64x4_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpand_i64x4_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpcmpgtq_i64x4_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpmuludq_i64x4_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpor_i64x4_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpshufb_i8x32_m` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpshufb_i8x32_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpsllq_i64x4_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpsrlq_i64x4_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpsubd_i32x8_m` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpsubd_i32x8_r` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpsubq_i64x4_m` | strict-int | works | not supported | not supported |
| `__mind_ymm_vpsubq_i64x4_r` | strict-int | works | not supported | not supported |

No cell works and none is refused: check, check-mind, interpreter.

No test on any target: `__mind_alloc_checked`, `__mind_assert_fail`, `__mind_conv_f64`, `__mind_free`, `__mind_nerve_blas_attnv_q16_i64`, `__mind_nerve_blas_dot_q16_i64`, `__mind_nerve_blas_matmul_q16_i64`, `__mind_nerve_blas_matmul_score_q16_i64`, `__mind_nerve_blas_qkt_q16_i64`, `__mind_nerve_lut_exp_h`, `__mind_nerve_lut_recip_h`, `__mind_nerve_lut_rsqrt_h`, `__mind_nerve_lut_tanh_h`, `__mind_nerve_rt_exit`, `__mind_nerve_rt_file_size`, `__mind_nerve_rt_getenv`, `__mind_nerve_rt_monotonic_ns`, `__mind_nerve_rt_os_entropy`, `__mind_nerve_rt_read_file`, `__mind_nerve_rt_read_stdin`, `__mind_nerve_rt_write_stderr`, `__mind_nerve_rt_write_stdout`, `__mind_open`, `__mind_string_eq`, `__mind_sys_clock_gettime`, `__mind_sys_close`, `__mind_sys_close_range`, `__mind_sys_dup2`, `__mind_sys_execveat`, `__mind_sys_exit_group`, `__mind_sys_fchdir`, `__mind_sys_fcntl`, `__mind_sys_flock`, `__mind_sys_fstat`, `__mind_sys_fsync`, `__mind_sys_getdents64`, `__mind_sys_getpgid`, `__mind_sys_getrlimit`, `__mind_sys_getuid`, `__mind_sys_kill`, `__mind_sys_lseek`, `__mind_sys_memfd_create`, `__mind_sys_nanosleep`, `__mind_sys_newfstatat`, `__mind_sys_openat`, `__mind_sys_prctl`, `__mind_sys_renameat`, `__mind_sys_rt_sigaction`, `__mind_sys_setpgid`, `__mind_sys_setrlimit`, `__mind_sys_umask`, `__mind_sys_unlinkat`, `__mind_sys_waitid`, `__mind_vec_zeroed`, `byte`.

## tensor-op/


No cell works and none is refused: check, check-mind, native-x86-64, mlir-x86-64, mlir-arm64, interpreter.

Not compared with a program: `add` (strict-int), `add` (float-strict), `div` (float-strict), `mul` (strict-int), `mul` (float-strict), `sub` (strict-int), `sub` (float-strict), `tensor.conv2d` (relaxed), `tensor.dot` (relaxed), `tensor.expand_dims` (strict-int), `tensor.expand_dims` (float-strict), `tensor.gather` (float-strict), `tensor.index` (strict-int), `tensor.index` (float-strict), `tensor.matmul` (relaxed), `tensor.mean` (relaxed), `tensor.relu` (float-strict), `tensor.reshape` (strict-int), `tensor.reshape` (float-strict), `tensor.slice` (strict-int), `tensor.slice` (float-strict), `tensor.squeeze` (strict-int), `tensor.squeeze` (float-strict), `tensor.sum` (relaxed), `tensor.transpose` (strict-int), `tensor.transpose` (float-strict).
