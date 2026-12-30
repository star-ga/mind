# The loop table of the native lowering

The parts `examples/mindc_mind/nb_loop_*.mind` say what a function tells about its loops, and whether a
rule for loops could fire there. They hold facts and decisions only. A test program fills the table
(`tests/native_loop_table`, started by `tests/native_loop_table.rs`). One rule reads it: the row test,
at the end of this page.

`nlt_fill(source, function, functions, mark)` gives the table of one function. It reads the tree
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
| check | `if a < b \|\| .. { assert(false); }`, or with `__mind_sys_exit_group(number)`, and whether each side has a form |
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
| R, the row test | a check with `<`, `>`, `<=` or `>=` stands in the loop and its sides have forms, so the first and the last round tell the rest |
| B, a value of the counter | the value reads no memory, only fixed names and the counter of a range inside a range, weight 12 or more |
| C, a value of a masked index | the rest is fixed, no store of the loop meets a load of the value, weight 12 or more, and the loop shows the index already |

The line of a rule names the tests that the program makes in front of the loop: `range` (the check holds
for both ends, each made with an overflow test; an index of `%` goes to both sides of 0), `rounds` (enough
rounds for a table) and `blocks_meet` (the ranges of the loads and the stores do not meet). `index_sign`
says that the index can be negative: each round tests that its index is in the table. When a test fails,
the loop stays as it is.

The time of a loop with a table shows which of its indexes are equal. So rule C wants a load that runs in
each round, with no condition around it, at `c0 + c * index` with the same index node and a number c of 64
bytes or more: each index has a cache line of its own there, and the loop as written shows it. A value that
is only calculated from the index stays as it is.

Rule C stays out of a function that can reach itself, because each open call would hold a table. It also
stays out of a loop of the program that holds a node from the standard library: small functions are written
in place first, and the place of a node in the source says where it comes from.

## Reasons

The words of `tests/loop_rules/decisions.tsv`: `marked_function`, `early_exit`, `start_moves`,
`effect_of_call`, `reads_memory`, `changes_in_outer_loop`, `not_in_each_round`, `too_cheap`,
`changes_in_loop`, `no_mask`, `blocks_meet`. And those of this table:

| word | meaning |
|---|---|
| `unknown_kind` | the function has a kind of node that the table does not know. No rule fires in it |
| `calls_itself` | the function can reach itself, so a table in its frame could grow without an end |
| `no_range` | the loop is no range, or for rule B the loop around it is none |
| `no_outer_loop` | rule B needs a loop around the loop |
| `end_moves` | the end of the range is not shown to be fixed |
| `type_not_known` | an operand has a type that the table cannot tell |
| `no_known_range` | an address, or a side of a check, has no form, or a check compares with `==` or `!=`: the ends of a range say nothing about those |
| `key_not_shown` | no load of the loop shows the index of the value |
| `no_check`, `no_value` | the loop has none |

In doubt a rule does not fire. A name whose address is taken, a name that the function does not bind and
a name that is bound again in the loop count as moving. A call that is no known load, store, stop or
conversion has an effect that is not known, also when a function of the program has the name of one.

## Tests

`cases.txt` has small programs with their whole table, `fires.tsv` each rule that fires in the programs of
`tests/loop_rules`, and `mutants.tsv` planted faults that the cases must show. Some of those programs call
their own small functions in the loop. `in_place` has them with the bodies written in place, and that form
answers for the row of `decisions.tsv`. `changed.tsv` has the rows that a later rule about the index changed.

## The row test

`nb_loop_test*.mind` make the checks of a range loop one time, in front of the loop. They run under
`// mind: native_opt = full` only, in functions of the program and not of the standard library. An attribute
that says nothing to a rule for loops (`inline`, `test`, `repr`, `protection`, `raw_memory`) changes nothing.
Each other name keeps the rules away from its function (`nbrt_says`), a new one too.

```
if end - first >= 16 {
    if T { the loop without the checks }
}
the loop as written
```

T says that no round stops: for each comparison of a check, the difference of its two sides is 0 or more
at each corner of the ranges of the counter and of the index in it, and each name is so small that no
side can overflow. T is one comparison, `((x + 2^b | y + 2^b ..) >> (b + 1) | (d | e ..) >> 63) == 0`, with the
names x, y and the differences d, e: an `|` has a sign, or a bit from some place on, exactly when one of its
numbers has it. A difference that two checks share stands in T one time. When T holds, the new loop runs and
the loop as written has no round left. When it does not hold, the loop as written runs all rounds, so a stop
comes in the same round as before.

| stays as written | why |
|---|---|
| a loop with a `break` or with a loop in it | the loop behind the new one would go on; only innermost loops |
| an `if` with statements beside the stop, or with a status that is a name | it is no check of the table |
| a check with `==` or `!=`, `if a && b { STOP }`, `if a \|\| b { } else { STOP }` | the ends of the range do not decide it |
| a check that reads memory, calls a function or can stop by itself | without it the program would do less |
| a side with a name that the loop writes, or with the counter times itself | it has no form, or it is not linear |
| a function that can call itself | its frame would grow |

A check can also say what must hold, `if c { } else { STOP }`, as the parser writes `assert c`, with `&&` and
with `(a as u64) <= (b as u64)`. It can stand under an `if` or behind a `continue`: T holds for all rounds, so
also for those that come there.

The index `(pos as i64) % n` starts at 0 when pos starts in 0.0 to 2^52, grows only by `pos = pos + step`
with a step in 0.0 to 2^21, and the loop has at most 2^31 rounds. The program tests this in front of the loop.
Without it the index is taken as -(n-1) to n-1.

`nb_loop_test_check.mind` reads the finished tree again, with no function of the rule. A tree that it cannot
follow is dropped and the function is lowered as written, so a reading that is too strict costs time and
never a program. A compiler that a test builds with `nbrv_test_mode()` = 1 gives no image there and the
message `opt.rowtest.illegal` with the number of the point. The programs of the rule are in
`examples/mindc_mind/testdata/native_row_test`: `yes_*` must change and `no_*` must not, and the output and the
status are those of the program without the rule.

## What a test build says

The three rules have a switch each, a function that gives 0 in the shipped compiler: `nbrv_test_mode` (row
test), `nbfc_test_mode` (rule C) and `nbkc_test_mode` (rule B). A test builds a compiler with another number
there and reads the lines on stderr.

| number | line | meaning |
|---|---|---|
| 1 | `opt.rowtest.illegal N`, `opt.fill.illegal`, `opt.keep.illegal` | a second reading said no, and the program is refused |
| 2 | `opt.fill.taken`, `opt.fill.std`, `opt.fill.no NN` | the decision of rule C about each innermost loop; `std` says that only code of the standard library in the loop keeps the rule out |
| 2 | `opt.keep.taken` | a pair of loops with a table of rule B |
| 3 | `opt.back.rowtest`, `opt.back.fill`, `opt.back.keep` | one loop that a second reading gave back; it is lowered as written |
