#!/usr/bin/env python3
"""RI-B1 native-ELF scalar-f64 gate (zero MLIR/LLVM).

The pure-MIND native-ELF backend is otherwise i64-only. `selftest_native_elf_fp`
in main.mind emits x86-64 SSE2 scalar-double machine code directly (movabs/movq
bridge for the const, addsd/subsd/mulsd/divsd, cvttsd2si) and wraps it in a real
runnable ELF via the same nb_write_elf scaffold the integer path uses.

No frozen float oracle exists (the deleted Rust native backend returned
Unsupported(ConstF64)), so byte-identity is impossible here by construction. The
oracle is EXECUTION CORRECTNESS: emit the ELF, run it, assert the exit code equals
trunc(a OP b). The CPU is the reference. A wrong SSE encoding either faults or
returns the wrong integer, so this is a genuine, non-fakeable proof.

The second part reads the registers of the blocks of constant bytes (a table, its rows, the inner
column, the remainder of two f64) and compares them with the lists that the proof of the register
homes keeps by hand: testdata/BLOCK_LISTS.tsv and testdata/BLOCK_PAIRS.tsv. The frozen seed makes
its compilers from this tree.

Usage:
  MINDC_SO=/path/to.so python3 self_host_native_fp_smoke.py
"""
import concurrent.futures as cf
import ctypes
import os
import pathlib
import stat
import struct
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))
from _native_rows import _DATA, _FULL, block_compiler, exec_run, loop_run, proof_right, rows_of  # noqa: E402
from _selfhost_so import resolve_so  # noqa: E402
from _selfhost_sources import core_limit_argv  # noqa: E402


def dbits(x: float) -> int:
    return struct.unpack("<q", struct.pack("<d", x))[0]


def mind_fp_elf(lib, a: float, b: float, op_sel: int, entry: str = "selftest_native_elf_fp") -> bytes:
    fn = getattr(lib, entry)
    fn.restype = ctypes.c_int64
    fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    es = fn(dbits(a), dbits(b), op_sel)
    rd = lambda addr, o=0: ctypes.cast(addr + o, ctypes.POINTER(ctypes.c_int64))[0]
    sh = rd(es, 0)  # buf: String handle (addr/len/cap)
    return ctypes.string_at(rd(sh, 0), rd(sh, 8))


def run_elf(elf: bytes, tmp: pathlib.Path) -> int:
    p = tmp / "mind_fp.elf"
    p.write_bytes(elf)
    p.chmod(p.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return subprocess.run(core_limit_argv([str(p)])).returncode


# ------------------------------------------- what a block of constant bytes does to the registers
_LIST_DRIVER = tuple(f"testdata/compiler_parts/{n}.mind" for n in ("block_reader", "block_lists_driver"))

ROWS_AT_LEAST = {"BLOCK_LISTS": 56, "BLOCK_PAIRS": 10}


def table_rows(table: str) -> list[list[str]]:
    """The rows of a table; a table that lost rows stops the run, so no check passes over nothing."""
    rows = [[c.replace("\\n", "\n") for c in row] for row in rows_of(table)]
    if len(rows) < ROWS_AT_LEAST.get(table, 1):
        raise SystemExit(f"FAIL  testdata/{table}.tsv has {len(rows)} rows, want {ROWS_AT_LEAST[table]} or more")
    return rows


def check_block_lists(wd) -> int:
    """block_lists_driver.mind reads the bytes of each block and finds no register that a list by hand misses; each planted
    compiler of testdata/BLOCK_LISTS.tsv makes the lines of its rows, and no other one."""
    rows, plants, want = table_rows("BLOCK_LISTS"), {"right": []}, {}
    for who, old, new, lines in rows:
        plants.setdefault(who, []).extend([(old, new)] if old else [])
        want.setdefault(who, []).extend(lines.split("; "))

    def lines_of(who: str) -> list[str]:
        r = exec_run([str(block_compiler(wd, f"lists {who}", *plants[who], driver=_LIST_DRIVER))], capture_output=True, timeout=60)
        out = r.stdout.decode().splitlines()
        return out + [f"status {r.returncode}"] * (r.returncode != sum(" without:" in ln for ln in out))
    with cf.ThreadPoolExecutor(3) as pool:
        got = dict(zip(plants, pool.map(lines_of, plants)))
    # The two blocks of `print` (nbpb_) call the system, which the reader of bytes does not know: native_print/ of LOOPS.tsv tests their registers.
    known = (HERE / "nb_table_bytes.mind").read_text(encoding="utf-8")
    blocks = known.count("return nbtc_is(") - known.count("return nbtc_is(code, n, p, nbpb_")
    fails = 0
    for who, lines in got.items():
        ok = lines == want[who] and sum(" bytes, written " in ln for ln in lines) == blocks if who == "right" else (
            sorted(ln for ln in lines if " bytes, written " not in ln and " more:" not in ln) == sorted(want[who]))
        fails += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  the registers of the {blocks} blocks of constant bytes, "
              f"{'no list misses one' if who == 'right' else f'planted lists {who}: {len(want[who])} lines'}{'' if ok else f': {lines}'}")
    return fails


def check_block_pairs(wd) -> int:
    """testdata/BLOCK_PAIRS.tsv: without a register in the mask the proof alone is red, and without it in the model too the
    program is built and wrong. An EMPTY row: no image of its programs changes, so no value stands there over the block."""
    rows, fails = table_rows("BLOCK_PAIRS"), 0
    blind = [(old, new) for folder, who, old, new, _ in table_rows("LOOPS") if (folder, who) == ("native_masked_copy", "blind")]
    with cf.ThreadPoolExecutor(3) as pool:
        made = {}

        def build(*changes):
            return made.setdefault(changes, pool.submit(block_compiler, wd, f"pairs {len(made)}", *changes) if changes not in made else None)
        clean = build()
        plan = [(row, *([build(tuple(row[3:5]), *blind)] * 2 if row[2].startswith("EMPTY ") else
                        [build(tuple(row[3:5])), build(tuple(row[3:5]), tuple(row[5:7]))])) for row in rows]
        for (block, regs, where, _, _, mark, _), mask, both in plan:
            if where.startswith("EMPTY "):
                files = sorted(_DATA.glob(f"{where[6:]}.mind"))
                base, free = ([im for im, _, _ in pool.map(lambda f, st=st: loop_run(st.result(), _FULL, wd, f), files)] for st in (clean, mask))
                got = [f.stem for f, a, b in zip(files, base, free) if a != b or bytes.fromhex(mark) not in a]
                ok, say = bool(files) and not got, f"EMPTY, {len(files)} programs, another image or no block: {got}"
            else:
                path, fn = where.split(":")
                got = proof_right(clean.result(), mask.result(), both.result(), wd, _DATA / f"{path}.mind", fn)
                said = loop_run(both.result(), _FULL, wd, _DATA / f"{path}.mind")[1]
                ok, say = bool(got) and not said, f"red by the proof alone, without it in the model: {got} {said or ''}"
            fails += not ok
            print(f"  {'PASS' if ok else 'FAIL'}  {block} without {regs}: {say}")
    return fails


def main() -> int:
    so = str(resolve_so())  # MINDC_SO verbatim, else fresh build (never stale)
    if not so or not os.path.exists(so):
        print(f"FAIL  MINDC_SO not set or missing: {so!r}")
        return 1
    lib = ctypes.CDLL(so)

    # (a, b, op_sel, name) -> expected exit = int(trunc(a OP b)), all small +ints.
    cases = [
        (1.5, 2.5, 0, "addsd", 4),   # 4.0
        (7.5, 2.5, 1, "subsd", 5),   # 5.0
        (2.0, 3.0, 2, "mulsd", 6),   # 6.0
        (7.5, 2.5, 3, "divsd", 3),   # 3.0
        (1.5, 2.5, 2, "mulsd-trunc", 3),  # 3.75 -> 3 (truncation is real)
    ]
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for a, b, op, name, expected in cases:
            elf = mind_fp_elf(lib, a, b, op)
            if not (len(elf) > 120 and elf[:4] == b"\x7fELF"):
                print(f"  FAIL  {name}: not a runnable ELF (len={len(elf)})")
                all_ok = False
                continue
            got = run_elf(elf, tmp)
            ok = got == expected
            all_ok = all_ok and ok
            print(
                f"  {'PASS' if ok else 'FAIL'}  {name}: "
                f"trunc({a} op {b}) exit={got} expected={expected} "
                f"(elf {len(elf)}B, SSE2 native, zero MLIR/LLVM)"
            )

        # Memory-operand (stack-slot) forms: every value round-trips through an
        # [rbp+disp32] slot (movsd-load/store F2 0F 10/11 85 + binop-mem F2 0F <opc> 85).
        if not hasattr(lib, "selftest_native_elf_fp_mem"):
            print("  FAIL  selftest_native_elf_fp_mem: symbol absent (encoder not built)")
            all_ok = False
        else:
            for a, b, op, name, expected in cases:
                elf = mind_fp_elf(lib, a, b, op, entry="selftest_native_elf_fp_mem")
                if not (len(elf) > 120 and elf[:4] == b"\x7fELF"):
                    print(f"  FAIL  mem-{name}: not a runnable ELF (len={len(elf)})")
                    all_ok = False
                    continue
                got = run_elf(elf, tmp)
                ok = got == expected
                all_ok = all_ok and ok
                print(
                    f"  {'PASS' if ok else 'FAIL'}  mem-{name}: "
                    f"trunc({a} op {b}) exit={got} expected={expected} "
                    f"(elf {len(elf)}B, SSE2 mem-operand [rbp+d32], zero MLIR/LLVM)"
                )
        all_ok = check_block_lists(tmp) + check_block_pairs(tmp) == 0 and all_ok
    if all_ok:
        print(
            "ALL PASS  native-ELF scalar-f64 "
            "(reg-form + mem-operand stack-slot: const/add/sub/mul/div/trunc) — zero MLIR/LLVM"
        )
        return 0
    print("FAIL  native-ELF scalar-f64 gate")
    return 1


if __name__ == "__main__":
    sys.exit(main())
