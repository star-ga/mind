"""The self-test of lang_conformance_gate.py (`--self-test`): the planted corpora, stand-in compilers and the cases that
prove the gate. A part of lang_conformance_gate.py, moved unchanged out of it to keep each file under 400 lines."""
from __future__ import annotations

import concurrent.futures
import os
import pathlib
import re
import sys
import tempfile

from _lang_conformance_aux import (
    FAKES, IMAGE, IMAGES, LIMITS, PLANTS, WORK, _exit_path_cases, _later_cases, _ratchet_cases, _safe)
from _lang_conformance_corpus import (
    BUILD_REFUSAL, CHECK_STATUS, GAP_FIELDS, LATER_GAP, REPO, ROW_FIELDS, TIMEOUTS, CorpusError, _tsv, load_gaps, load_rows,
    resolve_mindc)
from _lang_conformance_judge import (
    check_key, difference, judge, measure, measure_all, refusal_key, render_status, status_fresh)

def self_test(mindc: pathlib.Path, workers: int) -> int:
    results: list[tuple[bool, str]] = []
    with tempfile.TemporaryDirectory(prefix="lang-conformance-self-") as tmp:
        root = pathlib.Path(tmp)
        (root / "plant").mkdir()
        for name, text in PLANTS.items():
            (root / "plant" / f"{name}.mind").write_text(text, encoding="utf-8")
        (root / "plant" / "gap.mind").write_text("// planted gap\n" + PLANTS["reject"], encoding="utf-8")
        head = "\t".join(ROW_FIELDS)
        plain = ["plant/accept\taccept\taccept\t3\t\t-\tplanted\tplanted",
                 "plant/reject\treject\treject\t-\t-\t-\tplanted\tplanted",
                 "plant/gap\taccept\taccept\t-\t-\t-\tplanted\tplanted"]

        def corpus(rows: list[str], gaps: list[str]) -> pathlib.Path:
            (root / "ROWS.tsv").write_text("\n".join([head, *rows]) + "\n", encoding="utf-8")
            (root / "KNOWN_GAPS.tsv").write_text("\n".join(["\t".join(GAP_FIELDS), *gaps]) + "\n", encoding="utf-8")
            return root

        try:  # a crash of the loader or of measure is a red case, not a traceback
            rows = load_rows(corpus(plain, []))
            measured = measure_all(mindc, root, rows, workers)
        except Exception as error:
            print(f"[FAIL] self-test: the planted corpus loads and is measured: {type(error).__name__}: {error}")
            return 1
        key = measured["plant/gap"]["check_key"]
        gap_line = f"plant/gap\tconformance-gap\t{key}"
        by_id = {r["id"]: r for r in rows}

        def outcome(rows_txt: list[str], gaps_txt: list[str]) -> bool | str:
            """True when the gate would be green on this planted corpus."""
            c = corpus(rows_txt, gaps_txt)
            lines = _safe(lambda: judge(load_rows(c), load_gaps(c)[0], measured)[0])  # a refusal is a string too
            return lines if isinstance(lines, str) else all(ok for ok, _ in lines)

        def stand_in(fake: str) -> None:
            """Write the stand-in compiler `fake`."""
            body = FAKES[fake] if fake in FAKES else IMAGE.format(image=f"#!{sys.executable} -I\n{IMAGES.get(fake, '')}")
            tool = root / f"fake-{fake}"
            # image3 writes an image and exits with the refusal status 3
            tool.write_text(f"#!{sys.executable} -I\n{body}" + ("    raise SystemExit(3)\n" * (fake == "image3")),
                            encoding="utf-8")
            tool.chmod(0o755)

        def staged(fake: str) -> dict:
            """The measure of the planted reject program when the compiler is the stand-in `fake`."""
            limits = dict(zip(TIMEOUTS, LIMITS.get(fake, (WORK,) * 3)))
            return _safe(measure, root / f"fake-{fake}", root / "plant" / "reject.mind", root / "crash" / f"w-{fake}", limits)

        fakes = [*FAKES, *IMAGES, "image3"]
        # every stand-in is closed before the first one starts: a child that another thread starts during a write
        # holds the open file, and the start of that stand-in then fails with "Text file busy"
        for fake in fakes:
            stand_in(fake)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            got_m = dict(zip(fakes, pool.map(staged, fakes)))
        rej, acc = by_id["plant/reject"], by_id["plant/accept"]
        run_row = dict(acc, exit="-", stdout="-")  # an accept row that pins no value
        code = measured["plant/reject"]["code"]

        def judged(row: dict, m: dict) -> tuple[str, str] | str | None:
            return _safe(difference, row, m)

        def crashed(fake: str, row: dict = rej) -> tuple[str, str] | str | None:
            return judged(row, got_m[fake])

        (root / "plant" / "twin.mind").write_text(PLANTS["accept"], encoding="utf-8")
        try:
            load_rows(corpus([*plain, "plant/twin\taccept\taccept\t3\t\t-\tplanted\tplanted"], [gap_line]))
            twin = ""
        except CorpusError as error:
            twin = str(error)
        (root / "plant" / "twin.mind").unlink()
        accept_row = plain[0]
        (root / "plant" / "sub").mkdir()
        (root / "plant" / "sub" / "x.mind").write_text("// not a row\n" + PLANTS["accept"], encoding="utf-8")
        (root / "head.tsv").write_text("id\tclass\n", encoding="utf-8")
        (root / "empty.tsv").write_text("# only a note\n", encoding="utf-8")

        def refused(fn, want: str) -> bool:
            try:
                fn()
            except Exception as error:  # a crash is not a refusal
                return isinstance(error, CorpusError) and want in str(error)
            return False

        def bad(row: str, want: str, gaps: list[str] | None = None) -> bool:
            """`row` replaces the planted row of its id (it is added when it is equal to it or names no planted row)."""
            same = [r for r in plain if r.split("\t")[0] == row.split("\t")[0] and r != row]
            rows_txt = [row if r in same else r for r in plain] + ([] if same else [row])
            return refused(lambda: load_gaps(corpus(rows_txt, gaps or [gap_line])) and load_rows(root), want)

        rej_row, field = plain[1], "\t-\t-\t-\tp\tp"
        refusals = [
            ("a row given twice", bad(accept_row, "given twice")),
            ("an id outside the id form", bad("plant/sub/x\taccept\taccept" + field, "names no program")),
            ("a row with no program", bad("plant/missing\taccept\taccept" + field, "names no program")),
            ("a check verdict that is not accept or reject", bad("plant/accept\tmaybe\taccept" + field, "accept or reject")),
            ("a build verdict that is not accept or reject", bad("plant/accept\taccept\tmaybe" + field, "accept or reject")),
            ("a reject row with build accept", bad(rej_row.replace("\treject\treject\t", "\treject\taccept\t"), "has build reject")),
            ("a build-reject row with an exit", bad("plant/accept\taccept\treject\t3\t-\t-\tp\tp", "no run value")),
            ("a build-reject row with a stdout", bad("plant/accept\taccept\treject\t-\tx\t-\tp\tp", "no run value")),
            ("an accept row with a code", bad(accept_row.replace("\t-\tplanted", "\tE1001\tplanted", 1), "no error code")),
            ("an exit above 255", bad(accept_row.replace("\t3\t", "\t256\t"), "exit is 0..255")),
            ("a stdout that no run prints (a lone backslash)", bad(accept_row.replace("\t3\t\t", "\t3\ta\\q\t"), "stdout is -")),
            ("an exit that is not a number", bad(accept_row.replace("\t3\t", "\tx\t"), "exit is 0..255")),
            ("a code outside the E#### form", bad(rej_row.replace("\t-\tplanted", "\tE12\tplanted", 1), "E#### or -")),
            ("a data line with a wrong field count", bad("plant/x\taccept", "has 2 fields")),
            ("a gap listed twice", bad("", "listed twice", [gap_line, gap_line])),
            ("a gap of an unknown class", bad("", "class is one of", ["plant/gap\tmaybe\tk"])),
            ("a gap with an empty key", bad("", "key is not empty", ["plant/gap\tloose\t"])),
            ("a missing file", refused(lambda: _tsv(root / "none.tsv", GAP_FIELDS), "file is missing")),
            ("a wrong header", refused(lambda: _tsv(root / "head.tsv", GAP_FIELDS), "header must be")),
            ("a file with no header", refused(lambda: _tsv(root / "empty.tsv", GAP_FIELDS), "header must be")),
        ]
        cases = [(f"the corpus is refused: {label}", got, True) for label, got in refusals] + [
            ("blank lines and `#` lines of a data file are not rows",
             outcome([plain[0], "", "# a note", *plain[1:]], [gap_line, "# a note"]), True),
            ("two rows with byte-equal programs are refused", "byte-equal programs" in twin, True),
            ("the planted accept row runs and exits 3", measured["plant/accept"].get("exit") == 3, True),
            ("the planted reject row is refused by check", measured["plant/reject"]["check"] == "reject", True),
            ("differences equal to the list give green", outcome(plain, [gap_line]), True),
            ("a new difference (gap not listed) gives red", outcome(plain, []), False),
            ("a listed gap that no longer differs gives red",
             outcome(plain, [gap_line, "plant/accept\tconformance-gap\tE1001"]), False),
            ("a listed gap of the wrong class gives red", outcome(plain, ["plant/gap\tnative-only-gap\t" + key]), False),
            ("a listed gap with the wrong key gives red", outcome(plain, ["plant/gap\tconformance-gap\tE0000"]), False),
            ("a wrong expected exit status is caught",
             outcome([accept_row.replace("\t3\t", "\t4\t"), *plain[1:]], [gap_line]), False),
            ("a wrong expected stdout is caught",
             outcome([accept_row.replace("\t3\t\t", "\t3\tplanted\\n\t"), *plain[1:]], [gap_line]), False),
            ("a wrong expected check verdict is caught",
             outcome([accept_row.replace("accept\taccept\t3\t\t", "reject\treject\t-\t-\t"), *plain[1:]], [gap_line]),
             False),
            ("a wrong expected native build verdict is caught",
             outcome([accept_row.replace("accept\taccept\t3\t\t", "accept\treject\t-\t-\t"), *plain[1:]], [gap_line]),
             False),
            ("a wrong expected error code is caught",
             outcome([accept_row, plain[1].replace("\t-\tplanted", "\tE9999\tplanted", 1), plain[2]], [gap_line]),
             False),
            ("a reject row whose native build accepts differs (loose)",
             judged(by_id["plant/reject"], dict(measured["plant/reject"], build="accept")),
             ("loose", "native build accepts")),
            ("a compiler killed by a signal on a reject row differs", crashed("segv"),
             ("conformance-gap", "check: signal 11")),
            ("a compiler that hangs on a reject row differs", crashed("hang"), ("conformance-gap", "check: timeout")),
            ("a build that panics (exit 101) on a reject row differs", crashed("panic"),
             ("conformance-gap", "build: exit 101")),
            ("a build that hangs on a reject row differs", crashed("bhang"), ("conformance-gap", "build: timeout")),
            ("a build that exits 1 (compilation error) on a reject row gives no difference", crashed("berr"), None),
            ("a build that takes 4 s and then exits 1 gives no difference (a slow stage is no crash)", crashed("slow"), None),
            ("a check with an undocumented status (101) differs", crashed("check101"),
             ("conformance-gap", "check: exit 101")),
            ("a check or a build that exits 2 (next to a documented status) on a reject row differs",
             [crashed("check2"), crashed("build2")], [("conformance-gap", "check: exit 2"), ("conformance-gap", "build: exit 2")]),
            ("the documented statuses: check 0 accept and 1 reject, build 1 and 3 a refusal; every other status is a crash",
             (CHECK_STATUS, BUILD_REFUSAL), ({0: "accept", 1: "reject"}, (1, 3))),
            ("a build that exits 0 with no image differs", crashed("noimage", run_row),
             ("native-only-gap", "build: exit 0, no image")),
            ("a build that writes an image and exits 3 differs", crashed("image3", run_row),
             ("native-only-gap", "build: exit 3, image written")),
            ("a native refusal with a lane key is a native-only gap", crashed("lane", run_row),
             ("native-only-gap", "lane.plant.key_1")),
            ("a native refusal with no lane key is an unkeyed refusal", crashed("plain", run_row),
             ("unkeyed-refusal", "error: no native form")),
            ("an expected native refusal gives no difference", crashed("lane", dict(run_row, build="reject")), None),
            ("an image killed by signal 1 (status -1, next to the run range 0..255) differs (run key)",
             crashed("run-hup", run_row), ("native-only-gap", "run: signal 1")),
            ("an image that does not end in the run limit differs (run key)", crashed("run-hang", run_row),
             ("native-only-gap", "run: timeout")),
            ("an image that prints, on a row whose stdout is -, gives no difference", crashed("run-print", run_row), None),
            ("an image that exits 255 on a row that pins 255 gives no difference",
             crashed("run-255", dict(run_row, exit="255")), None),
            ("an exit of 255 loads and is judged", outcome([accept_row.replace("\t3\t", "\t255\t"), *plain[1:]], [gap_line]),
             False),
            ("a wrong exit and a wrong stdout are native-only gaps, a wrong code a conformance gap, with their keys",
             [judged(dict(acc, exit="4"), measured["plant/accept"]), judged(dict(acc, stdout="x"), measured["plant/accept"]),
              judged(dict(rej, code="E9999"), measured["plant/reject"])],
             [("native-only-gap", "run: exit 3, not 4"), ("native-only-gap", "run: stdout differs"),
              ("conformance-gap", f"{measured['plant/reject']['check_key']} for E9999")]),
            ("a native build that accepts on a build-reject row is loose",
             judged(dict(run_row, build="reject"), measured["plant/accept"]), ("loose", "native build accepts")),
            ("the stdout of an image is compared in its escaped form",
             crashed("run-print", dict(run_row, stdout="x\\\\y\\tz\\n")), None),
            ("a stdout that is not UTF-8 keeps each byte (backslash form)",
             crashed("run-bytes", dict(run_row, stdout="\\\\xff\\n")), None),
            ("an image that ends on a row that pins no value gives no difference",
             judged(run_row, measured["plant/accept"]), None),
            ("a reject row whose check accepts differs (loose)", judged(rej, measured["plant/accept"]),
             ("loose", "check accepts")),
            ("a row that check accepts with the warning of release 0.11 is no row of the class later before it is listed so",
             [_safe(lambda g=g: judge([rej], g, {rej["id"]: got_m["warns"]})[0][0][0])
              for g in ({rej["id"]: ("loose", "check accepts")}, {})], [True, False]),
            ("a listed row of the class later is green with its warning, red without it and red when check refuses it",
             [_safe(lambda m=m: judge([rej], {rej["id"]: LATER_GAP}, {rej["id"]: m})[0][0][0])
              for m in (got_m["warns"], got_m["silent"], measured["plant/reject"])], [True, False, False]),
            ("a reject row with its measured code gives no difference",
             (bool(re.fullmatch(r"E\d{4}", code)), judged(dict(rej, code=code), measured["plant/reject"])),
             (True, None)),
            ("the check key is the catalog code, else the tag, else the text (one space, 80 characters, no end space)",
             _safe(lambda: [check_key("a: warning: w\na: error: x [E1001]"),
                            check_key("note: n\nError: x [parse:a]\nerror: y [E2001]"), check_key("note:  a\n"),
                            check_key(""), check_key("error:\t" + "b" * 90), check_key("error: " + "b" * 72 + " c")]),
             [("E1001", "E1001"), ("parse:a", "-"), ("note: a", "-"), ("no message", "-"), ("error: " + "b" * 73, "-"),
              ("error: " + "b" * 72, "-")]),
            ("the refusal key is the lane key, else the first error text",
             _safe(lambda: [refusal_key("error: x (lane.a.b_1) y"), refusal_key("lane.c\nerror:  y\tz"),
                            refusal_key("error: " + "c" * 90), refusal_key("error: " + "c" * 72 + " d")]),
             ["lane.a.b_1", "error: y z", "error: " + "c" * 73, "error: " + "c" * 72]),
        ]
        for label, got, want in cases:
            results.append((got == want, label))
        results += _ratchet_cases(root) + _later_cases(root)
        try:  # a crash of a planted gate run or of the loader is a red case, not a traceback
            results += _exit_path_cases(root, mindc, workers, plain, gap_line)
            status = root / "status.md"
            c = corpus(plain, [gap_line])
            status.write_text(render_status(load_rows(c), load_gaps(c)[0]), encoding="utf-8")
            fresh = status_fresh(c, status) == ""
            status.write_text(status.read_text(encoding="utf-8").replace("| 3 |", "| 4 |", 1), encoding="utf-8")
            stale = status_fresh(c, status) != ""
            missing = status_fresh(c, root / "no-status.md") != ""
            results.append((fresh and stale and missing,
                            "the freshness check passes a new table and refuses an edited or a missing one"))
        except Exception as error:
            results.append((False, f"the exit path and freshness cases run: {type(error).__name__}: {error}"))
        saved, found = os.environ.get("MINDC_BIN"), []
        for path in (root / "no-such-compiler", root / "plant", root / "status.md", mindc, None):
            os.environ.pop("MINDC_BIN") if path is None else os.environ.__setitem__("MINDC_BIN", str(path))
            found.append(_safe(resolve_mindc))
        default = REPO / "target" / "release" / "mindc"  # MINDC_BIN unset: the compiler of this tree, never PATH
        default = default if default.is_file() and os.access(default, os.X_OK) else None
        if saved is not None:  # the loop ends with MINDC_BIN unset
            os.environ["MINDC_BIN"] = saved
        results.append((found == [None, None, None, mindc, default], "the compiler is an executable file (not missing, "
                        "not a folder, not a file without the execute bit), else the one of this tree"))
    for ok, label in results:
        print(f"[{'PASS' if ok else 'FAIL'}] self-test: {label}")
    return 0 if all(ok for ok, _ in results) else 1
