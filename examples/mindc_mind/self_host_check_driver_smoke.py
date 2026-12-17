"""
Self-hosted `check` driver smoke (Rust-independence RI-C, task #109 slice B).

Compiles the pure-MIND `check` driver (examples/mindc_mind/check_driver.mind,
appended after the seeded stdlib + main.mind) to a native x86-64 ELF via the
self-hosted native-ELF path, then runs that ELF as a real subprocess feeding a
.mind source on STDIN. Asserts:
  * a CLEAN source  -> exit 0 (typecheck report has no "ERROR:")
  * an ERROR source -> exit 1 (return-type mismatch flagged)
plus the flag-recognition behavior (--no-typecheck gates the pass; --fix is
recognized + surfaced as a stub) AND the machine reporters: `--reporter json`
emits a stable JSON array of {code, severity, file, line, col, message}
diagnostics and `--reporter lsp` emits an LSP publishDiagnostics array
({uri, range, severity, source, message, code}). Both are validated by parsing
the emitted bytes with the stdlib json module and asserting each field.

This is the load-bearing proof that lex -> parse -> TYPECHECK (which uses the
pure-MIND Map/env) EXECUTE correctly through the native-ELF runtime — not just
the self-compile emitter path the loop gate exercises. Execution-correctness
gated (no frozen byte-oracle; a dummy PT_NOTE is fed, loader-ignored).

Source is read from stdin (not the path args) this slice — reading by path needs
__mind_open (task #228). The path/flag args are still parsed by the driver.

Run:  MINDC_SO=<self-host .so> python3 examples/mindc_mind/self_host_check_driver_smoke.py
"""

import ctypes
import json
import pathlib
import stat
import subprocess
import sys
import tempfile

_HERE = pathlib.Path(__file__).parent
_REPO = _HERE.parent.parent
sys.path.insert(0, str(_HERE))
from _selfhost_so import resolve_so  # noqa: E402
from _selfhost_sources import compiler_library, start_child  # noqa: E402

SO = resolve_so()

_STDLIB_MODULES = [
    "arena", "async", "blas", "cli", "fs", "io", "io_canon", "iouring",
    "json", "map", "net", "process", "reactor", "regex", "ring", "sha256",
    "string", "time", "toml", "tui", "vec",
]
_DUMMY_HASH = bytes(range(32))
# The check driver and its passes, appended in this order after the compiler library.
CHECK_DRIVER_FILES = ("check_driver.mind", "check_rules.mind")


def build_check_elf(lib) -> bytes:
    """Compile std ++ main.mind ++ the check driver files to a native ELF (the check tool)."""
    std_dir = _REPO / "std"
    parts = [(std_dir / f"{m}.mind").read_bytes() for m in _STDLIB_MODULES]
    std_blob = b"\n".join(parts) + b"\n"
    main = compiler_library()
    driver = b"\n".join((_HERE / name).read_bytes() for name in CHECK_DRIVER_FILES)
    combined = std_blob + main + b"\n" + driver
    user_lo = len(std_blob)
    sb = ctypes.create_string_buffer(combined, len(combined))
    hb = ctypes.create_string_buffer(_DUMMY_HASH, 32)
    es = lib.selftest_native_elf_hb(
        ctypes.cast(sb, ctypes.c_void_p).value,
        len(combined),
        ctypes.cast(hb, ctypes.c_void_p).value,
        user_lo,
    )
    rd = lambda a, o=0: ctypes.cast(a + o, ctypes.POINTER(ctypes.c_int64))[0]
    sh = rd(es, 0)
    return ctypes.string_at(rd(sh, 0), rd(sh, 8)) if rd(sh, 8) > 0 else b""


def run_check(elf_path: pathlib.Path, source: str, extra_args: list[str]) -> tuple[int, str]:
    """stdin-fallback mode: no positional path, source piped on stdin."""
    proc = start_child(
        [str(elf_path), *extra_args],
        source.encode(),
        capture_output=True,
    )
    return proc.returncode, proc.stdout.decode(errors="replace")


def run_check_path(elf_path: pathlib.Path, src_file, extra_args: list[str]) -> tuple[int, str]:
    """BY-PATH mode (RI-C #228): pass a real file path as a positional arg, no stdin."""
    proc = start_child(
        [str(elf_path), *extra_args, str(src_file)],
        b"",
        capture_output=True,
    )
    return proc.returncode, proc.stdout.decode(errors="replace")


# Clean: `return 42;` is i64, matches the default i64 return type -> no ERROR.
CLEAN_SRC = "fn f() -> i64 {\n    let x: i64 = 5;\n    return 42;\n}\n"
# Error: `return 1 < 2;` is bool, mismatches the expected i64 -> "ERROR:".
ERROR_SRC = "fn g() -> i64 {\n    return 1 < 2;\n}\n"


# (label, source, expected exit): 0 = clean, 1 = a "return type mismatch" ERROR.
RESULT_TYPE_ROWS = (
    ("literal returned from a String fn", 'fn f() -> String {\n    return "x";\n}\n', 0),
    ("literal as the tail of a String fn", 'fn f() -> String {\n    "x"\n}\n', 0),
    ("literal returned from an i64 fn", 'fn f() -> i64 {\n    return "x";\n}\n', 1),
    ("int literal returned from a String fn", 'fn f() -> String {\n    return 5;\n}\n', 1),
    ("call times literal plus literal in an i64 fn",
     'fn f() -> i64 {\n    return 1;\n}\nfn g() -> i64 {\n    return f() * 10 + 2;\n}\n', 0),
    ("literal plus call in an i64 fn",
     'fn f() -> i64 {\n    return 1;\n}\nfn g() -> i64 {\n    return 1 + f();\n}\n', 0),
    ("call plus literal in a String fn",
     'fn f() -> i64 {\n    return 1;\n}\nfn g() -> String {\n    return f() + 1;\n}\n', 1),
)


def main() -> int:
    if not SO.exists():
        print(f"SKIP: {SO} not built")
        return 0

    lib = ctypes.CDLL(str(SO))
    lib.selftest_native_elf_hb.restype = ctypes.c_int64
    lib.selftest_native_elf_hb.argtypes = [ctypes.c_int64] * 4

    elf = build_check_elf(lib)
    if len(elf) == 0:
        print("  FAIL  check_driver compiled to an empty ELF (native emit failed closed)")
        return 1
    print(f"  ok    check driver -> native ELF ({len(elf)} bytes)")

    ok = True
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "check.elf"
        p.write_bytes(elf)
        p.chmod(p.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

        clean_f = pathlib.Path(td) / "clean.mind"
        clean_f.write_text(CLEAN_SRC)
        bad_f = pathlib.Path(td) / "bad.mind"
        bad_f.write_text(ERROR_SRC)

        # (1) BY-PATH clean file -> exit 0 (RI-C #228: reads the real file via __mind_open)
        code, out = run_check_path(p, clean_f, [])
        good = code == 0
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  BY-PATH clean file -> exit {code} (expected 0)")
        print(f"          stdout: {out.strip()!r}")

        # (2) BY-PATH type-error file -> exit 1, stdout contains ERROR:
        code, out = run_check_path(p, bad_f, [])
        good = code == 1 and "ERROR:" in out
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  BY-PATH error file -> exit {code} (expected 1), "
              f"'ERROR:' in stdout: {'ERROR:' in out}")
        print(f"          stdout: {out.strip()!r}")

        # (3) --no-typecheck gates the pass: error file reported clean -> exit 0
        code, out = run_check_path(p, bad_f, ["--no-typecheck"])
        good = code == 0
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  --no-typecheck BY-PATH error file -> exit {code} (expected 0)")

        # (4) --reporter json on a CLEAN source -> empty JSON array, exit 0, no
        # stray "note:" (machine output is not polluted with the --fix stub note).
        code, out = run_check_path(p, clean_f, ["--fix", "--reporter", "json"])
        good = code == 0 and out.strip() == "[]" and "note:" not in out
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  --reporter json clean -> '[]' BY-PATH "
              f"(exit {code}, out={out.strip()!r}, no note: {'note:' not in out})")

        # (4b) --reporter json on an ERROR source -> a stable JSON array with one
        # diagnostic carrying code/severity/file/line/col/message. Parsed with the
        # stdlib json module (proves the emitted bytes are valid JSON), then the
        # fields are asserted individually. exit 1.
        code, out = run_check_path(p, bad_f, ["--reporter", "json"])
        jgood = False
        try:
            diags = json.loads(out)
            d = diags[0]
            jgood = (
                code == 1
                and len(diags) == 1
                and d["severity"] == "error"
                and d["message"] == "return type mismatch"
                and d["code"] == "type_check"
                and d["line"] == 2
                and d["col"] == 5
                and d["file"] == str(bad_f)
            )
        except Exception as e:  # noqa: BLE001
            print(f"          json.loads/field error: {e}")
        ok = ok and jgood
        print(f"  {'PASS' if jgood else 'FAIL'}  --reporter json error -> structured diagnostic (exit {code})")
        print(f"          stdout: {out.strip()!r}")

        # (4c) --reporter lsp on an ERROR source -> an LSP publishDiagnostics array:
        # {uri, range{start,end}, severity(1=Error), source, message, code}. LSP
        # line/character are 0-based (line 2 -> 1, col 5 -> character 4). exit 1.
        code, out = run_check_path(p, bad_f, ["--reporter", "lsp"])
        lgood = False
        try:
            items = json.loads(out)
            it = items[0]
            lgood = (
                code == 1
                and len(items) == 1
                and it["severity"] == 1
                and it["source"] == "mindc"
                and it["message"] == "return type mismatch"
                and it["code"] == "type_check"
                and it["uri"] == f"file://{bad_f}"
                and it["range"]["start"] == {"line": 1, "character": 4}
                and it["range"]["end"] == {"line": 1, "character": 4}
            )
        except Exception as e:  # noqa: BLE001
            print(f"          json.loads/field error: {e}")
        ok = ok and lgood
        print(f"  {'PASS' if lgood else 'FAIL'}  --reporter lsp error -> LSP Diagnostic (exit {code})")
        print(f"          stdout: {out.strip()!r}")

        # (4d) --reporter json STDIN-fallback error -> file field is the "<stdin>"
        # sentinel (deterministic; no positional path).
        code, out = run_check(p, ERROR_SRC, ["--reporter", "json"])
        sgood = False
        try:
            d = json.loads(out)[0]
            sgood = code == 1 and d["file"] == "<stdin>" and d["severity"] == "error"
        except Exception as e:  # noqa: BLE001
            print(f"          json.loads/field error: {e}")
        ok = ok and sgood
        print(f"  {'PASS' if sgood else 'FAIL'}  --reporter json STDIN error -> '<stdin>' file (exit {code})")
        print(f"          stdout: {out.strip()!r}")

        # (5) nonexistent path -> "cannot read source" + exit 1, no crash. The
        # message covers BOTH an open(2) failure and a mid-read failure (see
        # fs_read_fd_all / ckd_read_stdin) — no longer "cannot open path".
        code, out = run_check_path(p, pathlib.Path(td) / "does_not_exist.mind", [])
        good = code == 1 and "cannot read source" in out
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  nonexistent path -> exit {code} (expected 1), "
              f"'cannot read source' note: {'cannot read source' in out}")
        print(f"          stdout: {out.strip()!r}")

        # (6) STDIN fallback (no positional path): clean source on stdin -> exit 0
        code, out = run_check(p, CLEAN_SRC, [])
        good = code == 0
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  STDIN-fallback clean -> exit {code} (expected 0)")

        # (7) STDIN fallback: error source on stdin -> exit 1
        code, out = run_check(p, ERROR_SRC, [])
        good = code == 1 and "ERROR:" in out
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  STDIN-fallback error -> exit {code} (expected 1)")

        # (8) Oversized source (> the driver's 4 MiB read cap) BY-PATH -> exit 1,
        # "source too large" note. Before the overflow probe, this silently
        # truncated to the first 4 MiB and typechecked a partial file with no
        # diagnostic at all.
        big_f = pathlib.Path(td) / "big.mind"
        big_f.write_bytes(b"// x\n" * ((4 * 1024 * 1024) // 5 + 1))
        code, out = run_check_path(p, big_f, [])
        good = code == 1 and "source too large" in out
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  oversized source BY-PATH -> exit {code} (expected 1), "
              f"'source too large' note: {'source too large' in out}")
        print(f"          stdout: {out.strip()!r}")

        # (9) Declared result type: a string literal returned from a `-> String` fn is
        # accepted, as a tail expression too; the same literal returned from an i64 fn,
        # and an int literal returned from a String fn, are refused (the rule reads the
        # declared result type, it does not accept every literal). An arithmetic result
        # beside an i64 operand is i64 even when the other operand is a call (a call
        # result is untyped here), and is still refused where String is declared.
        for label, src, want in RESULT_TYPE_ROWS:
            row_f = pathlib.Path(td) / "string_ret.mind"
            row_f.write_text(src)
            code, out = run_check_path(p, row_f, [])
            good = code == want and (want == 0 or "ERROR:" in out)
            ok = ok and good
            print(f"  {'PASS' if good else 'FAIL'}  result type: {label} -> exit {code} (expected {want})")
            if not good:
                print(f"          stdout: {out.strip()!r}")

    if ok:
        print("\nALL PASS  (by-path __mind_open read + stdin fallback; self-hosted lex+parse+TYPECHECK in native ELF)")
        return 0
    print("\nFAIL  check driver smoke")
    return 1


if __name__ == "__main__":
    sys.exit(main())
