# Copyright 2026 STARGA Inc.
# Licensed under the Apache License, Version 2.0.
"""Rows for the shared walk over a body (nb_walk.mind): statements in an `if` that is a value.

WALK_CASES: (id, source, expected exit status), in the form of EXIT_CASES_BASE. The first rows give their value. In each
later row (`loop_effect_place_branch`) the body is compared with the value of a reference interpreter: 1 is right.
Effects: continue, break, return, a write, a compound assignment, a shadow, a nested loop. Places: a let, an assignment,
an argument, a return, a condition, an operand, three values deep. Pure data: no behaviour.
"""

WALK_CASES = [
    ("a1_for_write_in_value_if",
     "fn v() -> i64 { let mut s: i64 = 0; for i in 0..5 { let w: i64 = if i == 2 { i = 9; 2 } else { 2 }; s = s + "
     "w; } return s; }\nfn main() -> i64 { return v(); }", 10),
    ("a2_continue_in_value_if",
     "fn v() -> i64 { let mut s: i64 = 0; let mut k: i64 = 0; for i in 0..5 { k = k + 1; if k > 40 { return 99; } "
     "let w: i64 = if i == 1 { continue; } else { i }; s = s + w; } return s; }\nfn main() -> i64 { return v(); }", 9),
    ("a3_nested_shadow",
     "fn main() -> i64 { let mut x: i64 = 5; let c: i64 = x; if c == 5 { let mut x: i64 = 60; if c == 5 { x = 61; "
     "} x } else { 0 } return x; }", 5),
    ("ctl_for",
     "fn v() -> i64 { let mut s: i64 = 0; for i in 0..5 { s = s + 2; } return s; }\nfn main() -> i64 { return v(); "
     "}", 10),
    ("shadow_stmt_if_3deep",
     "fn main() -> i64 { let mut x: i64 = 5; let c: i64 = x; if c == 5 { let mut x: i64 = 60; if c == 5 { if c > "
     "1 { x = 61; } } x = x + 1; } return x; }", 5),
    ("shadow_in_while_in_branch",
     "fn main() -> i64 { let mut x: i64 = 7; let mut i: i64 = 0; if i == 0 { let mut x: i64 = 1; while i < 3 { if "
     "i < 2 { x = x + 1; } i = i + 1; } } return x; }", 7),
    ("shadow_in_if_in_while",
     "fn main() -> i64 { let mut x: i64 = 7; let mut i: i64 = 0; while i < 3 { if i < 2 { let mut x: i64 = 1; if "
     "i < 1 { x = 5; } i = i + x - x; } i = i + 1; } return x; }", 7),
    ("shadow_while_while",
     "fn main() -> i64 { let mut x: i64 = 7; let mut i: i64 = 0; let mut j: i64 = 0; if i == 0 { while i < 2 { "
     "let mut x: i64 = 1; j = 0; while j < 2 { x = x + 1; j = j + 1; } i = i + 1; } } return x; }", 7),
    ("write_then_shadow_nested",
     "fn main() -> i64 { let mut x: i64 = 5; let c: i64 = 1; if c == 1 { if c == 1 { x = 6; } let mut x: i64 = "
     "60; if c == 1 { x = 61; } } return x; }", 6),
    ("shadow_else_tail",
     "fn main() -> i64 { let mut x: i64 = 5; let c: i64 = 2; if c == 1 { x = 9; } else { let mut x: i64 = 60; if "
     "c == 2 { x = 61; } } return x; }", 5),
    ("shadow_param",
     "fn f(x: i64, c: i64) -> i64 { if c == 1 { let mut x: i64 = 40; if c == 1 { x = 41; } } return x; } fn "
     "main() -> i64 { return f(3, 1); }", 3),
    ("shadow_elseif_chain",
     "fn main() -> i64 { let mut x: i64 = 5; let c: i64 = 3; if c == 0 { x = 1; } else { let mut x: i64 = 9; if c "
     "== 1 { x = 2; } else if c == 3 { x = 4; } else { x = 6; } } return x; }", 5),
    ("write_top_let_if",
     "fn main() -> i64 { let mut n: i64 = 1; let c: i64 = 2; let y: i64 = if c == 2 { n = 9; 2 } else { 3 }; "
     "return n + y; }", 11),
    ("write_top_let_if_else",
     "fn main() -> i64 { let mut n: i64 = 1; let c: i64 = 2; let y: i64 = if c != 2 { 2 } else { n = 9; 3 }; "
     "return n + y; }", 12),
    ("write_return_operand",
     "fn main() -> i64 { let mut n: i64 = 5; return n + if n == 5 { n = 9; 1 } else { 0 } + n; }", 15),
    ("write_cond",
     "fn main() -> i64 { let mut n: i64 = 5; if (if n == 5 { n = 9; 1 } else { 0 }) == 1 { return n; } return 1; }", 9),
    ("write_while_cond",
     "fn main() -> i64 { let mut n: i64 = 0; while (if n < 4 { n = n + 1; 1 } else { 0 }) == 1 { let z: i64 = n; "
     "} return n; }", 4),
    ("return_in_let_if",
     "fn main() -> i64 { let c: i64 = 2; let y: i64 = if c == 2 { return 42; } else { 3 }; return y; }", 42),
    ("return_in_arg_if",
     "fn f(a: i64, b: i64) -> i64 { return a + b; } fn main() -> i64 { let c: i64 = 2; let y: i64 = f(1, if c == "
     "2 { return 42; } else { 3 }); return y; }", 42),
    ("break_inner_in_value",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { let w: i64 = if i >= 0 { let mut k: i64 = 0; while k "
     "< 9 { k = k + 1; if k == 2 { break; } } k } else { 0 }; s = s + w; } return s; }", 10),
    ("continue_inner_in_value",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { let w: i64 = if i >= 0 { let mut k: i64 = 0; let mut "
     "q: i64 = 0; while k < 4 { k = k + 1; if k == 2 { continue; } q = q + 1; } q } else { 0 }; s = s + w; } "
     "return s; }", 15),
    ("continue_inner_for_in_value",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..3 { let w: i64 = if i >= 0 { let mut q: i64 = 0; for k "
     "in 0..3 { if k == 1 { continue; } q = q + 1; } q } else { 0 }; s = s + w; } return s; }", 6),
    ("for_end_written_in_value",
     "fn main() -> i64 { let mut n: i64 = 6; let mut s: i64 = 0; for i in 0..n { let w: i64 = if i == 1 { n = 50; "
     "1 } else { 1 }; s = s + w; if s > 40 { return 99; } } return s; }", 6),
    ("for_both_continues",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { if i == 0 { continue; } let w: i64 = if i == 3 { "
     "continue; } else { i }; s = s + w; } return s; }", 7),
    ("for_continue_in_and",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { if i == 3 && s < 90 { continue; } s = s + i; } "
     "return s; }", 7),
    ("for_continue_value_in_stmt_if",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { if i > 0 { let w: i64 = if i == 3 { continue; } else "
     "{ i }; s = s + w; } } return s; }", 7),
    ("for_continue_in_arg",
     "fn f(a: i64, b: i64) -> i64 { return a + b; } fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { s = "
     "f(s, if i == 3 { continue; } else { i }); } return s; }", 7),
    ("for_continue_3deep",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { let a: i64 = if i >= 0 { let b: i64 = if i >= 0 { "
     "let c: i64 = if i == 3 { continue; } else { i }; c } else { 0 }; b } else { 0 }; s = s + a; } return s; }", 7),
    ("for_write_3deep",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { let a: i64 = if i >= 0 { let b: i64 = if i >= 0 { "
     "let c: i64 = if i == 3 { i = 90; 2 } else { 2 }; c } else { 0 }; b } else { 0 }; s = s + a; } return s; }", 10),
    ("for_compound_in_value",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { let w: i64 = if i == 1 { i += 7; 2 } else { 2 }; s = "
     "s + w; } return s; }", 10),
    ("break_in_value",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { let w: i64 = if i == 3 { break; } else { i }; s = s "
     "+ w; } return s; }", 3),
    ("break_in_value_while",
     "fn main() -> i64 { let mut s: i64 = 0; let mut i: i64 = 0; while i < 5 { let w: i64 = if i == 3 { break; } "
     "else { i }; s = s + w; i = i + 1; } return s; }", 3),
    ("carry_from_value_while",
     "fn main() -> i64 { let mut s: i64 = 0; let mut i: i64 = 0; while i < 5 { let w: i64 = if i == 3 { s = s + "
     "10; 1 } else { 1 }; s = s + w; i = i + 1; } return s; }", 15),
    ("alias_then_write_in_arg",
     "fn f(a: i64) -> i64 { return a; } fn main() -> i64 { let mut c: i64 = 5; let v: i64 = c; let z: i64 = f(if "
     "c == 5 { c = 9; 1 } else { 2 }); return v; }", 5),
    ("for_continue_let_then",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; for i in 0..5 { let mut t: i64 = if (i) == (2) { continue; } else {  3 }; s = (s + t); "
     "} let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn main() -> i64 { if "
     "row() == 211588 { return 1; } return 2; }", 1),
    ("for_continue_assign_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; for i in 0..5 { s = if (i) != (2) {  3 } else { continue; }; } let mut h: i64 = 7; h = "
     "h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn main() -> i64 { if row() == 211578 { return 1; } "
     "return 2; }", 1),
    ("for_writevar_assign_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; for i in 0..5 { s = if (i) != (2) {  3 } else { i = (i + 1); 2 }; } let mut h: i64 = 7; "
     "h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn main() -> i64 { if row() == 211578 { return "
     "1; } return 2; }", 1),
    ("for_writevar_addto_then",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; for i in 0..5 { s += if (i) == (2) { i = (i + 1); 2 } else {  3 }; } let mut h: i64 = "
     "7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn main() -> i64 { if row() == 211590 { "
     "return 1; } return 2; }", 1),
    ("forfor_continue_arg_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; for j in 0..2 { for i in 0..4 { s = (s + g(if (i) != (2) {  3 } else { continue; }, "
     "b)); } a += 1; } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn main() "
     "-> i64 { if row() == 213522 { return 1; } return 2; }", 1),
    ("forfor_continue_return_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; for j in 0..2 { for i in 0..4 { if (i) == (3) { return if (i) != (2) {  3 } else { "
     "continue; }; } s += 1; } a += 1; } let mut h: i64 = 7; return h; }\nfn main() -> i64 { if row() == 3 { "
     "return 1; } return 2; }", 1),
    ("forfor_writevar_arg_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; for j in 0..2 { for i in 0..4 { s = (s + g(if (i) != (2) {  3 } else { i = (i + 1); 2 "
     "}, b)); } a += 1; } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn "
     "main() -> i64 { if row() == 213524 { return 1; } return 2; }", 1),
    ("forfor_writevar_return_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; for j in 0..2 { for i in 0..4 { if (i) == (3) { return if (i) != (2) {  3 } else { i = "
     "(i + 1); 2 }; } s += 1; } a += 1; } let mut h: i64 = 7; return h; }\nfn main() -> i64 { if row() == 3 { "
     "return 1; } return 2; }", 1),
    ("whilefor_continue_return_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut j: i64 = 0; while j < 2 { j = j + 1; for i in 0..4 { if (i) == (3) { return if "
     "(i) != (2) {  3 } else { continue; }; } s += 1; } a += b; } let mut h: i64 = 7; return h; }\nfn main() -> "
     "i64 { if row() == 3 { return 1; } return 2; }", 1),
    ("whilefor_continue_nest3_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut j: i64 = 0; while j < 2 { j = j + 1; for i in 0..4 { let mut t: i64 = if (b) > "
     "(0) { let mut n: i64 = if (s) > (-9) { let mut m: i64 = if (i) != (2) {  3 } else { continue; }; (m + 1) } "
     "else {  0 }; n } else {  1 }; s += t; } a += b; } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h "
     "* 31 + s; return h; }\nfn main() -> i64 { if row() == 221210 { return 1; } return 2; }", 1),
    ("whilefor_writevar_return_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut j: i64 = 0; while j < 2 { j = j + 1; for i in 0..4 { if (i) == (3) { return if "
     "(i) != (2) {  3 } else { i = (i + 1); 2 }; } s += 1; } a += b; } let mut h: i64 = 7; return h; }\nfn main() "
     "-> i64 { if row() == 3 { return 1; } return 2; }", 1),
    ("whilefor_writevar_nest3_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut j: i64 = 0; while j < 2 { j = j + 1; for i in 0..4 { let mut t: i64 = if (b) > "
     "(0) { let mut n: i64 = if (s) > (-9) { let mut m: i64 = if (i) != (2) {  3 } else { i = (i + 1); 2 }; (m + "
     "1) } else {  0 }; n } else {  1 }; s += t; } a += b; } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; "
     "h = h * 31 + s; return h; }\nfn main() -> i64 { if row() == 221216 { return 1; } return 2; }", 1),
    ("while_write_cond_then",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; if (if (i) == (2) { b = (b + i); 2 } else "
     "{  3 }) > (2) { s += b; } else { s += 5; } } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 "
     "+ s; return h; }\nfn main() -> i64 { if row() == 211669 { return 1; } return 2; }", 1),
    ("while_write_let_then",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; let mut t: i64 = if (i) == (2) { b = (b + "
     "i); 2 } else {  3 }; s = (s + t); } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; "
     "return h; }\nfn main() -> i64 { if row() == 211652 { return 1; } return 2; }", 1),
    ("while_compound_nest3_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; let mut t: i64 = if (b) > (0) { let mut n: "
     "i64 = if (s) > (-9) { let mut m: i64 = if (i) != (2) {  3 } else { b *= 3; 2 }; (m + 1) } else {  0 }; n } "
     "else {  1 }; s += t; } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn "
     "main() -> i64 { if row() == 211905 { return 1; } return 2; }", 1),
    ("while_compound_assign_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; s = if (i) != (2) {  3 } else { b *= 3; 2 "
     "}; } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn main() -> i64 { if "
     "row() == 211888 { return 1; } return 2; }", 1),
    ("while_deepif_assign_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; s = if (i) != (2) {  3 } else { if (b) > "
     "(4) { b = (b + 2); } else { a = 8; } 2 }; } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 "
     "+ s; return h; }\nfn main() -> i64 { if row() == 211640 { return 1; } return 2; }", 1),
    ("while_deepif_arg_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; s = (s + g(if (i) != (2) {  3 } else { if "
     "(b) > (4) { b = (b + 2); } else { a = 8; } 2 }, b)); } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; "
     "h = h * 31 + s; return h; }\nfn main() -> i64 { if row() == 211647 { return 1; } return 2; }", 1),
    ("while_loop_assign_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; s = if (i) != (2) {  3 } else { let mut "
     "w9: i64 = 0; while w9 < 2 { w9 = w9 + 1; b = (b + 1); } 2 }; } let mut h: i64 = 7; h = h * 31 + a; h = h * "
     "31 + b; h = h * 31 + s; return h; }\nfn main() -> i64 { if row() == 211640 { return 1; } return 2; }", 1),
    ("while_loop_arg_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; s = (s + g(if (i) != (2) {  3 } else { let "
     "mut w9: i64 = 0; while w9 < 2 { w9 = w9 + 1; b = (b + 1); } 2 }, b)); } let mut h: i64 = 7; h = h * 31 + a; "
     "h = h * 31 + b; h = h * 31 + s; return h; }\nfn main() -> i64 { if row() == 211647 { return 1; } return 2; }", 1),
    ("while_break_addto_then",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; s += if (i) == (2) { break; } else {  3 }; "
     "} let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn main() -> i64 { if "
     "row() == 211579 { return 1; } return 2; }", 1),
    ("while_break_stmtarg_then",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; g(1, if (i) == (2) { break; } else {  3 "
     "}); s += 1; } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn main() -> "
     "i64 { if row() == 211577 { return 1; } return 2; }", 1),
    ("while_return_arg_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; s = (s + g(if (i) != (2) {  3 } else { "
     "return (s + 40); }, b)); } let mut h: i64 = 7; return h; }\nfn main() -> i64 { if row() == 45 { return 1; } "
     "return 2; }", 1),
    ("while_return_return_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 0; while i < 5 { i = i + 1; if (i) == (3) { return if (i) != (2) {  3 "
     "} else { return (s + 40); }; } s += 1; } let mut h: i64 = 7; return h; }\nfn main() -> i64 { if row() == 3 { "
     "return 1; } return 2; }", 1),
    ("none_write_stmtarg_then",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 2; g(1, if (i) == (2) { b = (b + i); 2 } else {  3 }); s += 1; i = 3; "
     "g(1, if (i) == (2) { b = (b + i); 2 } else {  3 }); s += 1; let mut h: i64 = 7; h = h * 31 + a; h = h * 31 "
     "+ b; h = h * 31 + s; return h; }\nfn main() -> i64 { if row() == 211640 { return 1; } return 2; }", 1),
    ("none_write_cond_then",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 2; if (if (i) == (2) { b = (b + i); 2 } else {  3 }) > (2) { s += b; } "
     "else { s += 5; } i = 3; if (if (i) == (2) { b = (b + i); 2 } else {  3 }) > (2) { s += b; } else { s += 5; "
     "} let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn main() -> i64 { if "
     "row() == 211650 { return 1; } return 2; }", 1),
    ("none_shadow_return_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 2; if (i) == (3) { return if (i) != (2) {  3 } else { let mut b: i64 = "
     "(b + 7); b = (b * 2); b }; } s += 1; i = 3; if (i) == (3) { return if (i) != (2) {  3 } else { let mut b: "
     "i64 = (b + 7); b = (b * 2); b }; } s += 1; let mut h: i64 = 7; return h; }\nfn main() -> i64 { if row() == 3 "
     "{ return 1; } return 2; }", 1),
    ("none_shadow_nest3_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 2; let mut t: i64 = if (b) > (0) { let mut n: i64 = if (s) > (-9) { "
     "let mut m: i64 = if (i) != (2) {  3 } else { let mut b: i64 = (b + 7); b = (b * 2); b }; (m + 1) } else {  "
     "0 }; n } else {  1 }; s += t; i = 3; let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; "
     "return h; }\nfn main() -> i64 { if row() == 211601 { return 1; } return 2; }", 1),
    ("none_return_nest3_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 2; let mut t: i64 = if (b) > (0) { let mut n: i64 = if (s) > (-9) { "
     "let mut m: i64 = if (i) != (2) {  3 } else { return (s + 40); }; (m + 1) } else {  0 }; n } else {  1 }; s "
     "+= t; i = 3; let mut h: i64 = 7; return h; }\nfn main() -> i64 { if row() == 41 { return 1; } return 2; }", 1),
    ("none_return_assign_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; let mut i: i64 = 2; s = if (i) != (2) {  3 } else { return (s + 40); }; i = 3; s = if "
     "(i) != (2) {  3 } else { return (s + 40); }; let mut h: i64 = 7; return h; }\nfn main() -> i64 { if row() == "
     "41 { return 1; } return 2; }", 1),
    ("for_shadowvar_nest3_else",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; for i in 0..5 { let mut t: i64 = if (b) > (0) { let mut n: i64 = if (s) > (-9) { let "
     "mut m: i64 = if (i) != (2) {  3 } else { let mut i: i64 = 30; i = (i + 1); i }; (m + 1) } else {  0 }; n } "
     "else {  1 }; s += t; } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; }\nfn "
     "main() -> i64 { if row() == 211624 { return 1; } return 2; }", 1),
    ("for_shadowvar_let_then",
     "fn g(x: i64, y: i64) -> i64 { return x * 3 - y; }\nfn row() -> i64 { let mut a: i64 = 3; let mut b: i64 = 5; "
     "let mut s: i64 = 1; for i in 0..5 { let mut t: i64 = if (i) == (2) { let mut i: i64 = 30; i = (i + 1); i } "
     "else {  3 }; s = (s + t); } let mut h: i64 = 7; h = h * 31 + a; h = h * 31 + b; h = h * 31 + s; return h; "
     "}\nfn main() -> i64 { if row() == 211619 { return 1; } return 2; }", 1),
    ("for_var_shadow_in_value",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..4 { let w: i64 = if i == 2 { let mut i: i64 = 5; i = i + "
     "1; i } else { i }; s = s + w; } return s; }", 10),
    ("for_continue_match_arm",
     "fn main() -> i64 { let mut s: i64 = 0; for i in 0..5 { match i { 3 => { continue; }, _ => { s = s + i; }, } "
     "} return s; }", 7),
    ("index_assign_in_value",
     "fn main() -> i64 { let a: [i64; 3] = [1, 2, 3]; let c: i64 = 1; let y: i64 = if c == 1 { a[1] = 7; 2 } else "
     "{ 0 }; return a[1] + y; }", 9),
    ("narrow_write_in_value",
     "fn main() -> i64 { let mut x: i8 = 100; let c: i64 = 1; let z: i64 = if c == 1 { x = x + 100; 0 } else { 0 "
     "}; let w: i64 = x as i64; return w + 100 + z; }", 44),
    ("narrow_param_while_in_value",
     "fn f(x: i32, n: i64) -> i64 { let y: i64 = if n > 0 { let mut k: i64 = 0; while k < n { k = k + 1; } k } "
     "else { 0 }; return y + (x as i64); } fn main() -> i64 { return f(4, 3); }", 7),
    ("branch_let_continue",
     "fn main() -> i64 { let mut s: i64 = 0; let mut z: i64 = 0; for i in 0..5 { z = z + 1; if z > 30 { return 99;"
     " } if i == 2 { let i: i64 = 2; s = s + i - 2; continue; } s = s + 3; } return s; }", 12),
    ("narrow_readonly_loop",
     "fn f(x: i32, n: i64) -> i64 { let mut k: i64 = 0; while k < n { k = k + 1; } return (x as i64) + k; } fn "
     "main() -> i64 { return f(4, 5); }", 9),
    ("narrow_carried",
     "fn f(x: i8, n: i64) -> i64 { let mut k: i64 = 0; while k < n { k = k + 1; x = x + 1; } return (x as i64) + "
     "128; } fn main() -> i64 { return f(127, 5); }", 4),
    ("alias_let_in_loop",
     "fn main() -> i64 { let mut c: i64 = 1; let mut r: i64 = 0; while c < 4 { let v: i64 = c; c = c + 1; r = v; }"
     " return r; }", 3),
    ("alias_let_straight",
     "fn main() -> i64 { let mut c: i64 = 5; let mut k: i64 = 0; let mut r: i64 = 0; while k < 2 { let v: i64 = c;"
     " c = c + 4; if k == 0 { r = v; } k = k + 1; } return r; }", 5),
    ("alias_arg_write",
     "fn f(a: i64) -> i64 { return a; } fn main() -> i64 { let mut c: i64 = 5; let mut k: i64 = 0; let mut r: i64 "
     "= 0; while k < 1 { let v: i64 = c; let z: i64 = f(if k == 0 { c = 9; 1 } else { 2 }); r = v; k = k + 1; } "
     "return r; }", 5),
    ("else_write",
     "fn main() -> i64 { let mut c: i64 = 5; let k: i64 = 1; let z: i64 = if k == 0 { 1 } else { c = 9; 2 }; "
     "return c; }", 9),
]
