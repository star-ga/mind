"""Planted self-test of native_canary_gate.py, imported by its --self-test; not a gate by itself.

The first case builds a gated row with the real compiler and must give the committed row; when it does not
(no compiler, a file that is not the compiler), the self-test prints one FAIL line and asserts nothing more.
The other cases prove each red verdict: a planted reference, a planted kernel constant, stand-in compilers,
planted table cells, a planted table history, planted images with a source note, a planted history of the
closed lists, and child runs of the gate.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

import native_canary_gate as g
from lang_conformance_gate import CorpusError, _git, _ratchet_cases, _safe
from _selfhost_sources import start_child

REAL_ROW, KERNEL_ROW, REFUSED_ROW = "q16-arith-chain", "collatz", "u64-ops"
NOTE_PROGRAM, PLAIN_PROGRAM = "expressions/logic_and", "control/return_value"  # n_type 2 and n_type 1 today
STUB_SIZE = 1245  # the size of the launcher stub that an emit of no real image once wrote
# Stand-in compilers (argv: build p.mind --backend native --no-cache --out image); {image} is replaced.
WRITE = "import pathlib, sys\nout = pathlib.Path(sys.argv[-1])\nout.write_bytes({image})\nout.chmod(0o755)\n"
STANDINS = {"vary": "import time\n" + WRITE.replace("{image}", "b'#!/bin/sh\\n# ' + str(time.time_ns()).encode()"),
            "silent": WRITE.replace("{image}", "b'#!/bin/sh\\nexit 0\\n'"),
            "stub": WRITE.replace("{image}", f"b'#!/bin/sh\\nexit 0\\n' + b'#' * {STUB_SIZE - 18} + b'\\n'"),
            "refuse": "print('error: no native form (lane.plant.refuse)')\nraise SystemExit(3)\n",
            "segv": "import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)\n"}


def note_elf(*types: int) -> bytes:
    """A minimal ELF64 header with one PT_NOTE that holds one MIND note per n_type."""
    notes = b"".join(struct.pack("<III", 5, 32, t) + b"MIND\x00\x00\x00\x00" + bytes(32) for t in types)
    ehdr = b"\x7fELF\x02\x01\x01" + bytes(9) + struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0, 64, 0, 0, 64, 56, 1, 0, 0, 0)
    return ehdr + struct.pack("<IIQQQQQQ", 4, 4, 120, 0, 0, len(notes), len(notes), 4) + notes


def _standin(root: pathlib.Path, name: str, body: str) -> pathlib.Path:
    tool = root / f"standin-{name}"
    tool.write_text(f"#!{sys.executable} -I\n{body}", encoding="utf-8")
    tool.chmod(0o755)
    return tool


def _flip(text: str, at: int) -> str:
    return text[:at] + ("0" if text[at] != "0" else "1") + text[at + 1:]


def _commit(repo: pathlib.Path, msg: str) -> bool:
    return _git(repo, "add", "-A")[0] == 0 and _git(
        repo, "-c", "user.name=plant", "-c", "user.email=plant@example.invalid", "-c", "commit.gpgsign=false",
        "-c", "core.hooksPath=/dev/null", "commit", "-q", "--no-verify", "--allow-empty", "-m", msg)[0] == 0


def _table_text(rows: list[dict]) -> str:
    return "\n".join(["\t".join(g.FIELDS)] + ["\t".join(r[f] for f in g.FIELDS) for r in rows]) + "\n"


def _row_cases(ctx: g.Ctx, rows: dict, real_m: dict, root: pathlib.Path) -> list[tuple[bool, str]]:
    """The seven mutation proofs of the gated row, and the refused-row ratchet."""
    root.mkdir(parents=True)
    row, ref = rows[REAL_ROW], g.reference(ctx.fixtures, REAL_ROW)
    out = []

    def red(label: str, faults: list[str] | str, want: str) -> None:
        text = faults if isinstance(faults, str) else "; ".join(faults)
        out.append((want in text, f"{label} is red ({want})" + ("" if want in text else f": measured {text!r}")))

    fx = root / "fx"
    shutil.copytree(ctx.fixtures / REAL_ROW, fx / REAL_ROW)
    toml = fx / REAL_ROW / "reference_hashes.toml"
    clean = toml.read_text(encoding="utf-8")
    both = clean.replace(ref[0], _flip(ref[0], 7))
    toml.write_text(both, encoding="utf-8")
    red("1 a reference with one hex digit flipped", g.row_faults(row, real_m, g.reference(fx, REAL_ROW), ctx.seed),
        "!= committed reference")
    toml.write_text(clean.replace(f'avx2 = "{ref[0]}"', f'avx2 = "{_flip(ref[0], 7)}"'), encoding="utf-8")
    red("1b an avx2 line that differs from the neon line", g.row_faults(row, real_m, g.reference(fx, REAL_ROW),
                                                                        ctx.seed), "!= neon")
    planted = root / "repo2"
    shutil.copytree(ctx.repo / "tests" / "native_canaries", planted / "tests" / "native_canaries")
    src = (ctx.repo / "examples" / "collatz.mind").read_text(encoding="utf-8")
    (planted / "examples").mkdir()
    (planted / "examples" / "collatz.mind").write_text(src.replace("1000003", "1000004"), encoding="utf-8")
    ctx2 = dataclasses.replace(ctx, repo=planted, drivers=planted / "tests" / "native_canaries")
    m2 = g.measure_row(ctx2, rows[KERNEL_ROW], root / "m2")
    red("2 a kernel constant changed (1000003 -> 1000004), real compiler",
        g.row_faults(rows[KERNEL_ROW], m2, g.reference(ctx.fixtures, KERNEL_ROW), ctx.seed), "!= committed reference")
    stand = {n: dataclasses.replace(ctx, mindc=_standin(root, n, b)) for n, b in STANDINS.items()}
    got = {n: g.measure_row(c, row, root / f"s-{n}") for n, c in stand.items()}
    red("3 a compiler that writes other bytes on each build", g.row_faults(row, got["vary"], ref, ctx.seed),
        "image differs between builds")
    red("4 an image that prints nothing", g.row_faults(row, got["silent"], ref, ctx.seed), "empty output")
    stub_ok = got["stub"]["kind"] == "image" and (root / "s-stub" / "build0" / "w" / "image").stat().st_size == STUB_SIZE
    red(f"4b a {STUB_SIZE}-byte stub image", g.row_faults(row, got["stub"], ref, ctx.seed) if stub_ok else "no stub",
        "empty output")
    red("5 a compiler that refuses a gated row", g.row_faults(row, got["refuse"], ref, ctx.seed), "gated row refused")
    red("5b a compiler that crashes on a gated row", g.row_faults(row, got["segv"], ref, ctx.seed), "gated row crash")
    bad_image = dict(row, image_sha256=_flip(row["image_sha256"], 5))
    red("6 an image column with one hex digit flipped", g.row_faults(bad_image, real_m, ref, ctx.seed), "!= table image")
    bad_seed = dict(row, seed_sha256=_flip(row["seed_sha256"], 5))
    red("7 a seed column that is not the seed", g.row_faults(bad_seed, real_m, ref, ctx.seed), "seed changed")
    m_ref = g.measure_row(ctx, rows[REFUSED_ROW], root / "refused")
    ok, text = g.judge_row(rows[REFUSED_ROW], m_ref, (None, ""), ctx.seed)
    out.append((ok, f"a refused row with its key holds, real compiler ({text})"))
    red("a refused row whose key changed", g.judge_row(dict(rows[REFUSED_ROW], key="lane.plant.other"), m_ref,
                                                        (None, ""), ctx.seed)[1], "listed key lane.plant.other")
    builds_now = dict(row, status="refused", key="lane.plant.key", image_sha256="-", seed_sha256="-")
    red("a refused row that builds now", g.judge_row(builds_now, real_m, ref, ctx.seed)[1], "refused row builds now")
    return out


def _table_cases(ctx: g.Ctx, rows: dict, root: pathlib.Path) -> list[tuple[bool, str]]:
    """Inventory, table refusals, and the gated-set history on a planted git history."""
    root.mkdir(parents=True)
    every = list(rows.values())
    out = [(g.inventory_error(ctx.fixtures, every) == "", "the table names each fixture folder once"),
           ("fixtures with no row" in g.inventory_error(ctx.fixtures, every[1:]), "a fixture with no row is red"),
           ("rows with no fixture" in g.inventory_error(ctx.fixtures, every + [dict(every[0], id="plant-x")]),
            "a row with no fixture is red")]
    main_root, second = root / "two" / "cross_substrate_identity", root / "two" / "native_canaries" / "fixtures"
    shutil.copytree(ctx.fixtures / REAL_ROW, main_root / REAL_ROW)
    shutil.copytree(ctx.fixtures / REAL_ROW, second / "plant-native")
    named = second / "plant-native" / "manifest.toml"
    named.write_text('name = "plant-native"\n', encoding="utf-8")
    pair = [rows[REAL_ROW], dict(rows[REAL_ROW], id="plant-native")]
    ref = g.reference(main_root, "plant-native")
    out += [(g.inventory_error(main_root, pair) == "" and ref[0] is not None and ref == g.reference(main_root, REAL_ROW),
             "a fixture of the native-only root is counted and its reference is read"),
            ("fixtures with no row" in g.inventory_error(main_root, pair[:1]),
             "a fixture of the native-only root with no row is red")]
    shutil.copytree(main_root / REAL_ROW, second / REAL_ROW)
    out.append(("in both roots" in g.inventory_error(main_root, pair), "a fixture folder in both roots is red"))
    shutil.rmtree(second / REAL_ROW)
    named.unlink()
    out.append(("no manifest.toml" in g.inventory_error(main_root, pair), "a native-only fixture with no manifest is red"))
    path = root / "t" / "table.tsv"
    path.parent.mkdir()
    gated, refused = rows[REAL_ROW], rows[REFUSED_ROW]
    for label, bad in (("a row given twice", [gated, gated]), ("a status that is not gated or refused",
                       [dict(gated, status="pending")]), ("a gated row with a key", [dict(gated, key="lane.x")]),
                       ("a refused row with no key", [dict(refused, key="-")]),
                       ("a gated row with no image", [dict(gated, image_sha256="-")])):
        path.write_text(_table_text(bad), encoding="utf-8")
        out.append((isinstance(_safe(g.load_table, path), str), f"the table is refused: {label}"))
    hist = root / "hist"
    hist.mkdir()
    table = hist / "table.tsv"
    ok = _git(hist, "init", "-q")[0] == 0
    table.write_text(_table_text([gated, refused]), encoding="utf-8")
    ok = ok and _commit(hist, "gated")
    now_refused = [dict(gated, status="refused", key="lane.x", image_sha256="-", seed_sha256="-"), refused]
    table.write_text(_table_text(now_refused), encoding="utf-8")
    ok = ok and _commit(hist, "refused")
    out += [(ok and "not gated now: q16-arith-chain" in g.gated_history_error(table, now_refused),
             "a fixture gated in a committed version and refused now is red"),
            (ok and g.gated_history_error(table, [gated, refused]) == "", "the gated set of every version held passes")]
    ok = ok and _git(root, "clone", "-q", "--depth", "1", f"file://{hist}", "shallow")[0] == 0
    out.append((ok and "full git history" in g.gated_history_error(root / "shallow" / "table.tsv", [gated]),
                "the gated-set history is refused in a shallow clone"))
    return out


def _note_cases(ctx: g.Ctx, root: pathlib.Path, workers: int) -> list[tuple[bool, str]]:
    """The source-note ratchet: the ELF note reader, planted images, the real list, the count ratchet."""
    root.mkdir(parents=True)
    out = [(g.note_types(note_elf(1)) == [1] and g.note_types(note_elf(2)) == [2], "the note reader gives n_type 1, 2"),
           (g.note_types(note_elf(1, 2)) == [1, 2] and g.note_types(b"#!/bin/sh\n") is None,
            "the note reader gives each MIND note; a file that is not an ELF64 image gives none")]
    prog = root / "plant.mind"
    prog.write_text("fn main() -> i64 {\n    return 2;\n}\n", encoding="utf-8")
    image = WRITE.replace("{image}", repr(note_elf(2)))
    tool = dataclasses.replace(ctx, mindc=_standin(root, "note2", image)).mindc
    m = g.measure_notes(tool, {"plant/x": prog}, workers)
    out += [(m == {"plant/x": "n_type 2"} and not all(ok for ok, _ in g.judge_notes(set(), m)) and any(
             "new source note plant/x" in t for _, t in g.judge_notes(set(), m)),
             "a planted image with a source note that is not listed is red"),
            (all(ok for ok, _ in g.judge_notes({"plant/x"}, m)), "the same image, listed, holds")]
    two = dataclasses.replace(ctx, mindc=_standin(root, "note12", WRITE.replace("{image}", repr(note_elf(1, 2))))).mindc
    m2 = g.measure_notes(two, {"plant/y": prog}, workers)
    out.append((not all(ok for ok, _ in g.judge_notes(set(), m2)), "an image with two MIND notes is red"))
    listed = g.load_notes(g.NOTES).union(*(g.load_notes(p) for _, p in g.CLOSED_LISTS))  # each built by the real compiler
    progs = {p: g.CORPUS / f"{p}.mind" for p in sorted(listed | {PLAIN_PROGRAM})}
    real = g.measure_notes(ctx.mindc, progs, workers)
    lines = g.judge_notes(listed, real)
    out.append((all(ok for ok, _ in lines) and real[PLAIN_PROGRAM] == "n_type 1",
                f"the listed programs give n_type 2 and {PLAIN_PROGRAM} n_type 1, real compiler ({lines[-1][1]})"))
    less = g.judge_notes(listed - {NOTE_PROGRAM}, real)
    out.append((any(not ok and f"new source note {NOTE_PROGRAM}" in t for ok, t in less),
                f"a listed program removed from the list ({NOTE_PROGRAM}) is red"))
    more = g.judge_notes(listed | {PLAIN_PROGRAM}, real)
    out.append((any(not ok and "has no source note now" in t for ok, t in more), "a listed program with n_type 1 is red"))
    path = root / "notes.tsv"
    for label, body in (("a wrong class", f"{NOTE_PROGRAM}\tgap\t{g.NOTE_KEY}"),
                        ("a program listed twice", f"{NOTE_PROGRAM}\t{g.NOTE_CLASS}\t{g.NOTE_KEY}\n" * 2)):
        path.write_text("id\tclass\tkey\n" + body.rstrip("\n") + "\n", encoding="utf-8")
        out.append((isinstance(_safe(g.load_notes, path), str), f"the source-note list is refused: {label}"))
    for label, path in g.CLOSED_LISTS:
        out += _closed_cases(root / f"closed-{label}", path.name, label)
    return out + _ratchet_cases(root)


def _closed_cases(hist: pathlib.Path, name: str, label: str) -> list[tuple[bool, str]]:
    """A closed list on a planted history of two committed versions: rows a/x and a/y, then a/x only."""
    hist.mkdir()
    path, ok = hist / name, _git(hist, "init", "-q")[0] == 0
    for ids in (("a/x", "a/y"), ("a/x",)):
        path.write_text("id\tclass\tkey\n" + "".join(f"{i}\t{g.NOTE_CLASS}\t{g.NOTE_KEY}\n" for i in ids), encoding="utf-8")
        ok = ok and _commit(hist, f"plant {len(ids)}")
    return [(ok and g.closed_list_error(path, {"a/x"}) == "" and g.closed_list_error(path, set()) == "",
             f"the closed {label} list that only lost rows holds"),
            (ok and g.closed_list_error(path, {"a/x", "a/y"}).startswith("a/y: not a row of every committed version"),
             f"a row that left the closed {label} list and is back is red"),
            (ok and g.closed_list_error(path, {"a/x", "a/z"}).startswith("a/z: not a row of every committed version"),
             f"a new row of the closed {label} list is red")]


def _exit_cases(ctx: g.Ctx, rows: dict, root: pathlib.Path) -> list[tuple[bool, str]]:
    """This gate as a child on a planted table, fixture, corpus and list in their own git history."""
    rep = root / "exit"
    (rep / "fixtures").mkdir(parents=True)
    shutil.copytree(ctx.fixtures / REAL_ROW, rep / "fixtures" / REAL_ROW)
    corpus_rows = [ln for ln in (g.CORPUS / "ROWS.tsv").read_text(encoding="utf-8").splitlines()
                   if ln.split("\t")[0] in (NOTE_PROGRAM, PLAIN_PROGRAM) or ln.startswith("id\t")]
    for p in (NOTE_PROGRAM, PLAIN_PROGRAM):
        (rep / "corpus" / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(g.CORPUS / f"{p}.mind", rep / "corpus" / f"{p}.mind")
    (rep / "corpus" / "ROWS.tsv").write_text("\n".join(corpus_rows) + "\n", encoding="utf-8")
    table, notes, toml = rep / "table.tsv", rep / "notes.tsv", rep / "fixtures" / REAL_ROW / "reference_hashes.toml"
    note_row = f"{NOTE_PROGRAM}\t{g.NOTE_CLASS}\t{g.NOTE_KEY}"
    table.write_text(_table_text([rows[REAL_ROW]]), encoding="utf-8")
    notes.write_text(f"id\tclass\tkey\n{note_row}\n", encoding="utf-8")
    strings, units = rep / g.STRING_NOTES.name, rep / g.UNIT_NOTES.name  # the closed lists: no row in a committed version
    strings.write_text("id\tclass\tkey\n", encoding="utf-8")
    units.write_text("id\tclass\tkey\n", encoding="utf-8")
    clean_cons = g.CONSTRUCTS.read_text(encoding="utf-8")
    (rep / g.CONSTRUCTS.name).write_text(clean_cons, encoding="utf-8")
    ok = _git(rep, "init", "-q")[0] == 0 and _commit(rep, "plant")

    def child(env_mindc: str = str(ctx.mindc)) -> tuple[int | str, str]:
        argv = [sys.executable, "-I", str(pathlib.Path(g.__file__).resolve()), "--table", str(table), "--notes",
                str(notes), "--corpus", str(rep / "corpus"), "--fixtures", str(rep / "fixtures"), "--workers", "2"]
        try:
            p = start_child(argv, None, capture_output=True, stdin=subprocess.DEVNULL, timeout=900,
                            env=dict(os.environ, MINDC_BIN=env_mindc))
        except subprocess.TimeoutExpired:
            return "timeout", ""
        return p.returncode, (p.stdout or b"").decode("utf-8", "replace") + (p.stderr or b"").decode("utf-8", "replace")

    out = []

    def case(label: str, want_rc: int, want: str, **kw) -> None:
        rc, text = child(**kw)
        out.append((ok and rc == want_rc and want in text, f"gate run exits {want_rc}: {label}"
                    + ("" if rc == want_rc and want in text else f" (exit {rc}: {text[-300:]!r})")))

    case("the planted rows hold", 0, f"[PASS] {REAL_ROW}: gated: image {rows[REAL_ROW]['image_sha256']}")
    clean = toml.read_text(encoding="utf-8")
    ref = g.reference(rep / "fixtures", REAL_ROW)[0] or "-" * 64
    toml.write_text(clean.replace(ref, _flip(ref, 3)), encoding="utf-8")
    case("a planted reference", 1, "!= committed reference")
    toml.write_text(clean, encoding="utf-8")
    native = rep / "native_canaries" / "fixtures" / "plant"
    native.mkdir(parents=True)
    (native / "reference_hashes.toml").write_text("changed\n", encoding="utf-8")
    (rep / g.BASELINE).write_text(f"plant\t{g.sha(b'x')}\n", encoding="utf-8")
    case("a changed native-only reference", 1, "(plant: reference_hashes.toml changed with no approval row")
    shutil.rmtree(rep / "native_canaries")
    cons = rep / g.CONSTRUCTS.name
    cons.write_text("".join(ln for ln in clean_cons.splitlines(True) if not ln.startswith("node:While")), encoding="utf-8")
    case("a construct with no row", 1, "node:While: the native backend builds it and the table does not name it")
    cons.write_text(clean_cons, encoding="utf-8")
    notes.write_text("id\tclass\tkey\n", encoding="utf-8")
    case("a listed program removed from the list", 1, f"new source note {NOTE_PROGRAM}")
    notes.write_text(f"id\tclass\tkey\n{note_row}\n{PLAIN_PROGRAM}\t{g.NOTE_CLASS}\t{g.NOTE_KEY}\n", encoding="utf-8")
    case("a source-note list longer than a committed one", 1, "the count may never grow")
    notes.write_text(f"id\tclass\tkey\n{note_row}\n", encoding="utf-8")
    strings.write_text(f"id\tclass\tkey\n{note_row}\n", encoding="utf-8")
    case("a program in both source-note lists", 1, f"is a row of {notes.name} too")
    notes.write_text("id\tclass\tkey\n", encoding="utf-8")
    case("a row moved to the closed String list", 1, "the list is closed")
    units.write_text(f"id\tclass\tkey\n{note_row}\n", encoding="utf-8")
    case("a program in both closed lists", 1, f"is a row of {strings.name} too")
    strings.write_text("id\tclass\tkey\n", encoding="utf-8")
    case("a row moved to the closed unit list", 1, "the list is closed")
    notes.write_text(f"id\tclass\tkey\n{note_row}\n", encoding="utf-8")
    units.write_text("id\tclass\tkey\n", encoding="utf-8")
    table.write_text(_table_text([dict(rows[REAL_ROW], status="refused", key="lane.plant.key", image_sha256="-",
                                       seed_sha256="-")]), encoding="utf-8")
    case("a gated row edited to refused", 1, "gated in a committed version and not gated now")
    table.write_text(_table_text([rows[REAL_ROW]]), encoding="utf-8")
    false = root / "fresh-false"
    shutil.copyfile("/bin/false", false)
    false.chmod(0o755)
    for label, handle in (("no compiler", root / "no-such-mindc"), ("a compiler handle that is a copy of /bin/false", false)):
        rc, text = child(env_mindc=str(handle))
        out.append((rc == 1 and "FAIL  no compiler" in text and "[PASS]" not in text,
                    f"gate run exits 1 and asserts nothing: {label}"))
    return out


def _route_cases(ctx: g.Ctx, rows: dict, root: pathlib.Path) -> list[tuple[bool, str]]:
    """The --route verdicts on a planted native-only fixture, with stand-in compilers (no toolchain)."""
    main_root, second = root / "cross_substrate_identity", root / "native_canaries" / "fixtures" / REAL_ROW
    main_root.mkdir(parents=True)
    second.mkdir(parents=True)
    toml = second / "reference_hashes.toml"
    ref = g.sha(b"plant")
    toml.write_text("".join(f'{s} = "{ref}"\n' for s in g.SUBSTRATES), encoding="utf-8")
    prints = _standin(root, "route", WRITE.replace("{image}", "b'#!/bin/sh\\nprintf plant\\n'"))
    c = dataclasses.replace(ctx, mindc=prints, fixtures=main_root)
    ok, text = g.route_row(c, rows[REAL_ROW], "mlir", root / "good")
    out = [(ok, f"route: a program that prints the reference output holds ({text})")]
    toml.write_text("".join(f'{s} = "{_flip(ref, 9)}"\n' for s in g.SUBSTRATES), encoding="utf-8")
    ok, text = g.route_row(c, rows[REAL_ROW], "mlir", root / "digit")
    out.append((not ok and "!= committed reference" in text, "route: a reference with one hex digit changed is red"))
    none = dataclasses.replace(c, mindc=pathlib.Path("/bin/true"))
    ok, text = g.route_row(none, rows[REAL_ROW], "mlir", root / "none")
    out.append((not ok and "build crash" in text, "route: a compiler that writes no image is red"))
    shutil.copytree(second, second.with_name("plant-rowless"))
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        rc = g.route_gate(c, g.TABLE, "mlir")
    out.append((rc == 1 and "[FAIL] route mlir: 2 native-only fixtures" in printed.getvalue(), "route: a fixture with no row is red"))
    shutil.rmtree(second.parent)
    second.parent.mkdir()
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        rc = g.route_gate(c, g.TABLE, "mlir")
    out.append((rc == 1 and "[FAIL] route mlir: 0 native-only fixtures" in printed.getvalue(),
                "route: a tree with no native-only fixture is red"))
    return out


def _guard_cases(root: pathlib.Path) -> list[tuple[bool, str]]:
    """The approval guard of the native-only references on a planted git history."""
    def release() -> str:
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            return f"{g.main(['--release', '--fixtures', str(main_root), '--notes', str(data / 'notes.tsv')])} {printed.getvalue()}"

    fx, main_root, data = root / "native_canaries" / "fixtures" / "plant", root / "cross_substrate_identity", root / "data"
    for folder in (fx, main_root, data):
        folder.mkdir(parents=True)
    toml, base, again = fx / "reference_hashes.toml", data / g.BASELINE, data / "REFERENCE_REBLESS.tsv"
    draft, final, other = "# PROPOSED\na\n", "# approved\na\n", g.sha(b"x\n")
    one, two = g.sha(draft.encode()), g.sha(final.encode())
    toml.write_text(draft, encoding="utf-8")
    base.write_text(f"plant\t{one}\n", encoding="utf-8")
    ok = _git(root, "init", "-q")[0] == 0 and _commit(root, "plant")
    state = "0 approved with an approval row, 1 proposed and NOT approved (plant)"
    out = [(ok and g.reference_guard_error(main_root, data) == "" and g.reference_state(main_root, data) == state,
            "guard: a proposed reference equal to its baseline row holds, and the output calls it proposed")]
    out.append((release().startswith("1 [FAIL] release: native-only references: 0 approved"), "release: a proposed reference is red"))
    toml.write_text(final, encoding="utf-8")
    good = f"plant\tk.mind\t{one}\t{two}\tplanted reason\n"
    for label, row in (("no approval row", ""), ("a row for another new sha", good.replace(two, other)),
                       ("a row for another old sha", good.replace(one, other)), ("a row with a blank reason", good.replace("planted reason", " "))):
        again.write_text(row, encoding="utf-8")
        out.append(("changed with no approval row" in g.reference_guard_error(main_root, data), f"guard: a changed reference with {label} is red"))
    again.write_text(good, encoding="utf-8")
    state = "1 approved with an approval row, 0 proposed and NOT approved"
    out.append((g.reference_guard_error(main_root, data) == "" and g.reference_state(main_root, data) == state,
                "guard: the same change with an approval row holds, and the output calls it approved"))
    out.append((release().startswith("0 [PASS] release: native-only references: 1 approved"), "release: an approved reference holds"))
    toml.write_text(draft, encoding="utf-8")
    again.write_text(good.replace(two, one), encoding="utf-8")
    out.append(("says PROPOSED and has an approval row" in g.reference_guard_error(main_root, data) and release().startswith("1 [FAIL]"),
                "guard: an approved reference whose file says PROPOSED is red, in a release run too"))
    base.write_text("", encoding="utf-8")
    out.append(("plant: no row in" in g.reference_guard_error(main_root, data), "guard: a reference with no baseline row is red"))
    base.write_text(f"plant\t{two}\n", encoding="utf-8")
    out.append(("differs from a committed one" in g.reference_guard_error(main_root, data),
                "guard: a rewritten baseline row is red"))
    return out


def self_test(ctx: g.Ctx, workers: int) -> int:
    try:
        rows = {r["id"]: r for r in g.load_table(g.TABLE)}
    except CorpusError as error:
        print(f"FAIL  self-test: table: {error}")
        return 1
    with tempfile.TemporaryDirectory(prefix="native-canary-self-") as tmp:
        root = pathlib.Path(tmp)
        real_m = g.measure_row(ctx, rows[REAL_ROW], root / "real")
        ok, text = g.judge_row(rows[REAL_ROW], real_m, g.reference(ctx.fixtures, REAL_ROW), ctx.seed)
        if not ok:  # the compiler is absent or is not the compiler: nothing else is asserted
            print(f"FAIL  self-test: the compiler does not give the committed row: {text}")
            return 1
        results = [(ok, f"the real compiler gives the committed row ({text})")]
        for part in (lambda: _row_cases(ctx, rows, real_m, root / "rows"), lambda: _table_cases(ctx, rows, root / "tb"),
                     lambda: _note_cases(ctx, root / "notes", workers), lambda: _exit_cases(ctx, rows, root / "ex"),
                     lambda: _route_cases(ctx, rows, root / "route"), lambda: _guard_cases(root / "guard"),
                     lambda: g.construct_cases(ctx.repo, {i: g.compose(ctx, r) for i, r in rows.items() if r["status"] == "gated"})):
            try:
                results += part()
            except Exception as error:  # a crash of the code under test is a red case
                results.append((False, f"a part of the self-test runs: {type(error).__name__}: {error}"))
    for ok, label in results:
        print(f"[{'PASS' if ok else 'FAIL'}] self-test: {label}")
    return 0 if all(ok for ok, _ in results) else 1
