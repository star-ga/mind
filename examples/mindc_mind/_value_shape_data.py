# Copyright 2025 STARGA Inc.
# Licensed under the Apache License, Version 2.0.
"""Data rows of native_lane_value_shapes_smoke.py, moved out so that the smoke keeps free lines.

EXIT_CASES_BASE: (id, source, expected exit status) rows. A store result is the defined value 0.
BANK_*, EPI_FORMS*: expected bytes and objdump forms of the AVX2 bank rows. Data, and the one rule for a row that the host refuses.
"""
import pathlib


def _walk_rows() -> list[list[str]]:
    text = (pathlib.Path(__file__).parent / "testdata/value_shape_walk_rows.tsv").read_text(encoding="utf-8")
    return [line.split("\t") for line in text.splitlines() if not line.startswith("#")]


def walk_cases() -> list[tuple[str, str, int]]:
    """The rows for the shared walk over a body, in the form of EXIT_CASES_BASE."""
    return [(row[0], row[2].replace("\\n", "\n"), int(row[1])) for row in _walk_rows()]


# id -> the key with which `mindc build --backend native` refuses the program; the compiler image alone builds it.
HOST_REFUSES = {row[0]: row[3] for row in _walk_rows() if len(row) > 3}


def host_refusal(cid: str, native: bool, built: tuple[int, str], image_alone) -> tuple[int | str, str]:
    """The (status, stderr) of a build. A row of HOST_REFUSES needs the refusal with its key first, then the image alone builds it."""
    key = HOST_REFUSES.get(cid) if native else None
    if key is None:
        return built
    return (image_alone(), "") if built[0] == 3 and f"({key})" in built[1] else (f"{built[0]}, want the refusal {key}", built[1])


DIRTY = (
    "fn dirty(a: i64) -> i64 { let b: i64 = a + 1; let c: i64 = b * 3; let d: i64 = c + b; "
    "let e: i64 = d - 2; let f: i64 = e * e; let g: i64 = f + d; g }\n"
)
# The one test in front of a box (nb_opt_surf.mind): its numbers are at most 2^31 - 1. The block of nb_opt_surf_bytes.mind has the
# second word; a function that lost its register homes has the scalar form. ROWS_IN_A_BOX: rows of ROWS.tsv, ROWS_CHECKS.tsv that are drawn as one box.
BOX_TEST, BOX_BLOCK = "$0x7fffffff,%", "movabs $0x1000001000001,%rsi"
ROWS_IN_A_BOX = {"boxes", "box_of_rows", "box_in_a_loop", "box_with_a_moved_let", "box_with_a_let_around", "box_that_leaves_the_function",
                 "record_and_assert", "record_and_assert_fires"}


def _box_rows(name: str) -> list[list[str]]:
    text = (pathlib.Path(__file__).parent / "testdata/native_rows" / name).read_text(encoding="utf-8")
    return [line.split("\t") for line in text.splitlines() if not line.startswith("#")]


def box_cases(directive: str) -> list[dict]:
    """The box rule: its two forms against the assembler, and each program of BOXES.tsv with `directive` absent and present.

    A box that is taken asks if its numbers are small in one place; no other program of the table does."""
    kernels = {"id": "box_rule_kernels", "family": "boxes", "compiler_driver": True, "expect_exit": 0, "fixture": "testdata/native_rows/box_kernels_driver.mind",
               "expect_stdout": b"".join(bytes.fromhex(row[2]) for row in _box_rows("BOX_KERNELS.tsv"))}
    return [kernels, *({"id": f"box_{row[0]}_{tag}", "family": "boxes", "direct_feed": True, "pending_seed": True, "expect_exit": int(row[2]), "fixture": pre + row[3],
                        **({"objdump_required": [BOX_TEST, BOX_BLOCK]} if pre and row[1] == "1" else {"objdump_forbidden": [BOX_TEST]})}
                       for row in _box_rows("BOXES.tsv") for tag, pre in (("off", ""), ("on", directive)))]


ALLOC = "let p: i64 = __mind_alloc(8);"

# (id, source, expected exit status). A store result is the defined value 0.
EXIT_CASES_BASE = [
    ("tail_i64", DIRTY + "fn w(p: i64) -> i64 { __mind_store_i64(p, 99) }\n"
     f"fn main() -> i64 {{ {ALLOC} let z: i64 = dirty(5); w(p) + 7 + (z - z) }}", 7),
    ("tail_i8", DIRTY + "fn w(p: i64) -> i64 { __mind_store_i8(p, 99) }\n"
     f"fn main() -> i64 {{ {ALLOC} let z: i64 = dirty(5); w(p) + 9 + (z - z) }}", 9),
    ("tail_i32", DIRTY + "fn w(p: i64) -> i64 { __mind_store_i32(p, 99) }\n"
     f"fn main() -> i64 {{ {ALLOC} let z: i64 = dirty(5); w(p) + 11 + (z - z) }}", 11),
    ("let_init", DIRTY + f"fn main() -> i64 {{ {ALLOC} let z: i64 = dirty(3); "
     "let x: i64 = __mind_store_i64(p, 77); x + 5 + (z - z) }", 5),
    ("assign", f"fn main() -> i64 {{ {ALLOC} let mut x: i64 = 40; x = __mind_store_i64(p, 77); "
     "x + __mind_load_i64(p) - 70 }", 7),
    ("return_value", "fn w(p: i64, v: i64) -> i64 { return __mind_store_i64(p, v); }\n"
     f"fn main() -> i64 {{ {ALLOC} w(p, 41) + __mind_load_i64(p) }}", 41),
    ("binop", f"fn main() -> i64 {{ {ALLOC} return 13 + 6 * __mind_store_i8(p, 9); }}", 13),
    ("call_arg", "fn id(v: i64) -> i64 { v + 2 }\n"
     f"fn main() -> i64 {{ {ALLOC} id(__mind_store_i64(p, 50)) }}", 2),
    ("nested_store_arg", "fn main() -> i64 { let p: i64 = __mind_alloc(16); "
     "__mind_store_i64(p + 8, __mind_store_i64(p, 33)); "
     "__mind_load_i64(p + 8) + __mind_load_i64(p) }", 33),
    ("if_cond", f"fn main() -> i64 {{ {ALLOC} if __mind_store_i64(p, 5) == 0 {{ return 21; }} "
     "return 3; }", 21),
    ("while_cond", f"fn main() -> i64 {{ {ALLOC} let mut i: i64 = 0; "
     "while __mind_store_i64(p, i) + i < 6 { i = i + 1; } i + __mind_load_i64(p) }", 12),
    # A branch that writes a number of the other type than the last write of its twin branch gives no value.
    ("if_writes_f64_name", "fn main() -> i64 { let mut b = 1.0; let d = 4.0; if d > 2.0 { b = d; } return b as i64; }", 4),
    ("if_writes_f64_not_taken", "fn main() -> i64 { let mut b = 1.0; let d = 4.0; if d > 5.0 { b = d; } return b as i64; }", 1),
    ("if_writes_two_types", "fn f(c: i64, d: f64) -> i64 { let mut b = d; let mut n = 5; if c > 1 { n = 1; } else { if c > 0 { b = 2.5; } "
     "else { b = d * 3.0; } } return (b * 2.0) as i64 * 10 + n; }\nfn main() -> i64 { return f(0, 1.0) + f(1, 1.0) + f(2, 1.0); }", 141),
    ("if_writes_f64_in_loop", "fn main() -> i64 { let mut b = 1.0; let mut n = 0; let d = 4.0; for i in 0..6 { if i % 2 == 0 { if i > 2 { b = d; } } "
     "else { n = n + 1; } } return b as i64 * 10 + n; }", 43),
    ("value_if", f"fn main() -> i64 {{ {ALLOC} let c: i64 = 0; let y: i64 = if c == 1 {{ 5 }} "
     "else { __mind_store_i8(p, 77) }; y + 3 }", 3),
    ("nested_value_if", f"fn main() -> i64 {{ {ALLOC} let c: i64 = 1; let d: i64 = 1; "
     "let y: i64 = if c == 1 { if d == 1 { __mind_store_i64(p, 70) } else { 2 } } else { 3 }; "
     "y + 5 }", 5),
    ("deep_value_if", f"fn main() -> i64 {{ {ALLOC} let c: i64 = 1; "
     "let y: i64 = 40 + if c == 1 { __mind_store_i64(p, 70) } else { 2 }; y }", 40),
    ("stmt_if_both_stores", "fn f(p: i64, k: i64) -> i64 { if k == 0 { __mind_store_i64(p, 4); } "
     "else { __mind_store_i64(p, 6); } __mind_load_i64(p) }\n"
     f"fn main() -> i64 {{ {ALLOC} f(p, 0) * 10 + f(p, 1) }}", 46),
    ("store_as_f64", f"fn main() -> i64 {{ {ALLOC} let f: f64 = __mind_store_i64(p, 70) as f64; "
     "let g: f64 = f + 2.5; g as i64 }", 2),
    ("logic_and_bits", f"fn main() -> i64 {{ {ALLOC} if !__mind_store_i64(p, 1) && "
     "__mind_load_i64(p) == 1 { return __mind_store_i64(p, 255) | 19; } 2 }", 19),
    ("loop_accumulate", "fn w(p: i64) -> i64 { let mut i: i64 = 0; let mut acc: i64 = 0; "
     "while i < 5 { let x: i64 = __mind_store_i64(p, i + 100); acc = acc + x + 1; i = i + 1; } acc }\n"
     f"fn main() -> i64 {{ {ALLOC} w(p) + __mind_load_i64(p) - 100 }}", 9),
    ("deep_dirty_then_tail", DIRTY + "fn w(p: i64, a: i64, b: i64, c: i64) -> i64 { "
     "let s: i64 = a * b + c; __mind_store_i64(p, s) }\n"
     f"fn main() -> i64 {{ {ALLOC} let z: i64 = dirty(9); let r: i64 = w(p, 3, 4, 5); "
     "r + __mind_load_i64(p) + (z - z) }", 17),
    ("w_set_shape", "fn w_get(w_addr: i64, i: i64) -> i64 { __mind_load_i64(w_addr + i * 8) }\n"
     "fn w_set(w_addr: i64, i: i64, v: i64) -> i64 { __mind_store_i64(w_addr + i * 8, v) }\n"
     "fn main() -> i64 { let w: i64 = __mind_alloc(64); let mut i: i64 = 0; let mut bad: i64 = 0; "
     "while i < 8 { bad = bad + w_set(w, i, i * 3 + 1); i = i + 1; } w_get(w, 7) + bad }", 22),
    ("diverging_else", "fn f(first: i64) -> i64 { let mut width: i64 = 0; let mut cp: i64 = 0; "
     "if first < 128 { width = 1; cp = first; } else { if first >= 194 && first <= 223 { "
     "width = 2; cp = first & 31; } else { return 0 - 1; } } width * 100 + cp }\n"
     "fn main() -> i64 { f(5) + f(200) - f(250) - 309 }", 5),
    ("diverging_loop_exits", "fn f(n: i64) -> i64 { let mut i: i64 = 0; let mut s: i64 = 0; "
     "while i < n { if i == 3 { s = s + 10; } else { if i > 6 { break; } else { i = i + 1; "
     "continue; } } i = i + 1; } s + i }\nfn main() -> i64 { f(20) }", 17),
    ("native_opt_directive", "// mind: native_opt = full\nfn step(i: i64) -> i64 { i * 3 + 1 }\n"
     "fn main() -> i64 { let mut s: i64 = 0; let mut i: i64 = 0; "
     "while i < 10 { s = s + step(i); i = i + 1; } s - 100 }", 45),
] + walk_cases()
BANK_ACC8 = bytes.fromhex(  # bank_acc8 / _layer_a / _scalar: the 8 x 32 accumulator bytes
    "9c8e009863ffe67daae54b1a710a7d36b89488eb7f8da524c65bb2fc8d481118d4fa8a169bfbbe13e2310a9ea966ab11"
    "f0c04d86b7490126fe6709ecc564c9cd0ce77636d3771a151afec5f9e142c920286d0c37ef85988736f4b5f5fd00e9c6"
    "445374920b74e9fe524aaf7f199f46026099749327425ba56e00e85e351de0187c3f336b43f01bfc8a16f697517b93b2"
    "984536375f7e3969a68ccfe26db91e17b4ab63677beca1a5c262ca8089d71f4cd0710184973a230bde989c72a5d51413"
    "ec97b553b3686bc2fa2e5c0ec1b35bc7081e8661cf7608d116257ff5dd71321c2404d9e2eb646807327bdb6af90fb7ba"
    "404a74fd0733d9ce4e31a708158ee7bf"
)
BANK_FORMS = bytes.fromhex(  # bank_forms / _scalar: the 14 forms, 448 bytes
    "46c2140f4783a1d0de69dfe64aecbf94745f628ae90805dce20d17073e8228f0828948fd5d6d0f6bd03e1c5874c14386"
    "d62c4724712bdcd1b2d2a59bf2aa370646c1140e4782a1cfde69dee64aebbf94745f618ae90804dbe20d16063e8128ef"
    "46c2140f4883a1d0de69dfe64aecbf94745f628ae90805dce20d17073f8228f0828948fd5c6d0f6bd03e1c5874c14386"
    "d62c4724712bdcd1b2d2a59bf2aa3706825ef9e3e18266982fbc812bedb67820420fab67fd44985495c2eda329d97f7a"
    "51f393349d214ec5ba700f308e32743eed2206279974419145c69192972450b7c2697f194b4a22a37911652049f0f993"
    "64ffbb6c1a41ae7d609ffc06d8e8faabc7d8227a1c1019e87017a8d0025fc17bba428494250231317ac733cf9aa22053"
    "853cc067373873f10e8bb926237ce6487fc33b072388ed7ff6602045d657e852b339a2a3fb32d7d63b8239aac57d58e2"
    "4734e0be49f51978b3c867c747f2c95e7082007469f8000000e36969004b4bf81800a900a90000000000f800001800ce"
    "7082007469f8000000e36969004b4bf81800a900a90000000000f800001800cebc1d362c1fd26012f0a8defa1ebd1367"
    "e0586fc83d6fecf6872092b8d939f540"
)
# bank_forms: every bank op it emits, as objdump decodes it (an independent decoder).
BANK_FORMS_ASM = [
    "vmovdqu (%rax),%ymm8", "vmovdqu (%rax),%ymm9", "vpaddd %ymm9,%ymm8,%ymm10", "vmovdqu %ymm10,(%rax)",
    "vpsubd %ymm9,%ymm8,%ymm11", "vmovdqu %ymm11,0x20(%rax)", "vpaddb %ymm9,%ymm8,%ymm12",
    "vmovdqu %ymm12,0x40(%rax)", "vpaddq %ymm9,%ymm8,%ymm13", "vmovdqu %ymm13,0x60(%rax)",
    "vpsubq %ymm9,%ymm8,%ymm14", "vmovdqu %ymm14,0x80(%rax)", "vmovdqu 0x20(%rax),%ymm1",
    "vpaddd 0x20(%rax),%ymm1,%ymm1", "vmovdqu %ymm1,0xa0(%rax)", "vmovdqu 0x40(%rax),%ymm2",
    "vpsubd 0xc8(%rax),%ymm2,%ymm2", "vmovdqu %ymm2,0xc0(%rax)", "vmovdqu 0x60(%rax),%ymm3",
    "vpaddb 0x60(%rax),%ymm3,%ymm3", "vmovdqu %ymm3,0xe0(%rax)", "vmovdqu 0x80(%rax),%ymm12",
    "vpaddq 0x80(%rax),%ymm12,%ymm12", "vmovdqu %ymm12,0x100(%rax)", "vmovdqu 0xa0(%rax),%ymm13",
    "vpsubq 0xa0(%rax),%ymm13,%ymm13", "vmovdqu %ymm13,0x120(%rax)", "vmovdqu -0x40(%rax),%ymm4",
    "vmovdqu %ymm4,0x140(%rax)", "vmovdqu 0xc0(%rax),%ymm5", "vpshufb 0xe0(%rax),%ymm5,%ymm6",
    "vmovdqu %ymm6,0x160(%rax)", "vmovdqu 0xe0(%rax),%ymm7", "vpshufb %ymm7,%ymm5,%ymm14",
    "vmovdqu %ymm14,0x180(%rax)", "vmovdqu (%rax),%ymm0", "vmovdqu %ymm0,(%rax)",
]
EPI_FORMS = bytes.fromhex(  # bank_epi_forms / bank_epi_scalar: the six R-02e rows, 320 bytes
    "c26902f29bd79b2a70b25e1f75fade1f080ce0608115da250a54a47db455ab513e000801e0e14b21048440210f2c28a9"
    "4008720a0081003288106084180a6401ff8f69dff8f9fffd9cfdfbb3fffffbff66b9f7fff2f7fbfffbbdef9cdd7aff9d"
    "ffffffffffffffffffffffffffffffffffffffffffffffff000000000000000000000000000000000000000000000000"
    "0000000000000000ffffffffffffffff4c3942cf5faa0300171a7d764b6f0700b45b810fde9703002ca7ccd2f8eb0400"
    "00c0470129133efc0080a3323fe6a75700802867de5be016004017468d91538d00000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "c0470129133efc3f80a3323fe6a75767802867de5be016e04017468d91538d3c"
)
# bank_epi_forms: every epilogue op it emits, as objdump decodes it.
EPI_FORMS_ASM = ["vpmuludq %ymm8,%ymm7,%ymm0", "vpand  %ymm7,%ymm8,%ymm14", "vpor   %ymm8,%ymm7,%ymm0", "vpcmpgtq %ymm8,%ymm7,%ymm14", "vpcmpgtq %ymm7,%ymm8,%ymm0", "vpsrlq %xmm14,%ymm7,%ymm0", "vpsllq %xmm14,%ymm8,%ymm0", "vpsllq %xmm14,%ymm8,%ymm7", "vpsllq %xmm14,%ymm8,%ymm8"]
BANK_CANARY = bytes.fromhex("fff6c2ffffffffff4239d2ffffffffff857be1ffffffffffc8bdf0ffffffffff50f8540100000000")  # bank_canary / _scalar
