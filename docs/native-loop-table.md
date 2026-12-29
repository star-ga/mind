# The loop table of the native lowering

The parts `examples/mindc_mind/nb_loop_*.mind` say what a function tells about its loops, and whether a
rule for loops could fire there. They hold facts and decisions only. No rule exists, no tree changes,
and `main.mind` does not import them, so no image and no seed depends on them. A test program fills the
table (`tests/native_loop_table`, started by `tests/native_loop_table.rs`).

`nlt_fill(source, function, functions, count, mark)` gives the table of one function. It reads the tree
of the parser. Its place in the lowering is behind the step that writes small functions in place and in
front of the hoist (`nb_opt_licm.mind`): before the first a loop holds only calls, behind the second the
names are hidden.

## Rows

| row | what it says |
|---|---|
| loop | the loop around it, whether it is a range, its counter, first value and end, what leaves it |
| name | a name that the loop assigns or binds, or whose address the function takes |
| chain | `x = x + s`: one write in the loop, and `s` does not change in it |
| access | a load or a store, its bytes, the form of its address |
| check | `if a < b \|\| .. { assert(false); }`, and whether each side has a form |
| index | a masked index `e & m` (m from 1 to 255) or `e % n` (n from 2 to 256), and its sign |
| value | the largest expression that only the counter moves, or only one masked index; its weight |

A range is a loop that the parser made from `for x in a..b`. A `while` with the same look is none.

A form is a sum of products of fixed names, numbers, the counter (`#`) and an index (`@`), for example
`at + 3*#*w + 3*x`. Only `+ - *` of i64 give one. The names of another type, a division and a load do not.

Weights: add, bits, compare and select 1, `*` 3, a cast from or to a float 4, a load 4, `/` or `%` by a
number 5 and by a name 20, `/` of floats 13, a call 20.

## Rules

| rule | fires when |
|---|---|
| R, the row test | a check stands in the loop and its sides have forms, so the first and the last round tell the rest |
| B, a value of the counter | the value reads no memory, only fixed names and the counter of a range inside a range, weight 12 or more |
| C, a value of a masked index | the index cannot be negative, the rest is fixed, no store of the loop meets a load of the value, weight 12 or more |

The line of a rule names the tests that the program makes in front of the loop: `range` (the check holds
for both ends, each made with an overflow test; an index of `%` goes to both sides of 0), `rounds` (enough
rounds for a table) and `blocks_meet` (the ranges of the loads and the stores do not meet). When a test
fails, the loop stays as it is.

## Reasons

The words of `tests/loop_rules/decisions.tsv`: `marked_function`, `early_exit`, `start_moves`,
`effect_of_call`, `reads_memory`, `changes_in_outer_loop`, `not_in_each_round`, `too_cheap`,
`changes_in_loop`, `no_mask`, `key_may_be_negative`, `blocks_meet`. And those of this table:

| word | meaning |
|---|---|
| `unknown_kind` | the function has a kind of node that the table does not know. No rule fires in it |
| `calls_itself` | the function can reach itself, so a table in its frame could grow without an end |
| `no_range` | the loop is no range, or for rule B the loop around it is none |
| `no_outer_loop` | rule B needs a loop around the loop |
| `end_moves` | the end of the range is not shown to be fixed |
| `type_not_known` | an operand has a type that the table cannot tell |
| `no_known_range` | an address, or a side of a check, has no form |
| `no_check`, `no_value` | the loop has none |

In doubt a rule does not fire. A name whose address is taken, a name that the function does not bind and
a name that is bound again in the loop count as moving. A call that is no known load, store, stop or
conversion has an effect that is not known, also when a function of the program has the name of one.

## Tests

`cases.txt` has small programs with their whole table, `fires.tsv` each rule that fires in the programs of
`tests/loop_rules`, and `mutants.tsv` planted faults that the cases must show. Some of those programs call
their own small functions in the loop. `in_place` has them with the bodies written in place, and that form
answers for the row of `decisions.tsv`.
