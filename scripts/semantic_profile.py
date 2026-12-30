#!/usr/bin/env python3
"""The list CONSTRUCT x TARGET x PROFILE of this tree, made from the committed test tables and the source.

  semantic_profile.py --write      write docs/semantic-profile.tsv and docs/semantic-profile.md
  semantic_profile.py --check      red when a new run gives other bytes, when a source is missing or empty, when a named
                                   test does not exist or its gate does not run in CI, when a listed gap reads as works,
                                   when a code is unknown, when a family has fewer rows than its floor, or when a cell
                                   changed and the version of the list did not
  semantic_profile.py --self-test  the planted faults of tests/semantic_profile_plants.toml, each judged red

The makers only join what the tables hold. The judge (`problems`) reads the text again: the cited test must run and use it.
"""
from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import pathlib
import re
import subprocess
import sys
import tempfile
import tomllib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.dont_write_bytecode = True  # the tree tracks no Python build products

import semantic_profile_sources as src  # noqa: E402
from semantic_profile_sources import NO_CODE, TARGETS  # noqa: E402

TSV, TEXT = "docs/semantic-profile.tsv", "docs/semantic-profile.md"
PLANTS = "tests/semantic_profile_plants.toml"
PROFILES = ("strict-int", "q16", "float-strict", "relaxed")
FIELDS = ("construct", "profile", "what", *TARGETS)
KINDS = ("works", "refused", "not supported", "no test")
# The rows of each family. A number may only fall in the change that takes the constructs out of the language.
FLOORS = {"control": 38, "expressions": 68, "items": 49, "lexical": 79, "types": 63, "op": 45, "type": 13, "std": 81,
          "kernel": 20, "intrinsic": 114, "tensor-op": 26}
VERSION = re.compile(r"^# version (\d+) cells=([0-9a-f]{64})$", re.M)
CELL = re.compile(r"(?:(works) (\w\w):([\w./-]+)|(refused) ([\w.-]+) (\w\w):([\w./-]+)|(not supported) (\w\w):(.+?)|(no test))"
                  r"(?: ; gap ([\w-]+): (.+))?")


def _tag(c: src.Construct) -> str:
    tag = src.opdiff._OP_NAME.get(c.token, "")
    return tag if c.name in (f"op/{tag}", f"op/bit_{tag}") and c.profile == "strict-int" else ""


def program_cells(row: dict, gap: tuple | None, cd: tuple | None, codes: set[str], shown: bool) -> dict[str, str]:
    """The cells of a program of ROWS.tsv. A stage that a listed gap does not describe is not claimed; `shown`: a run
    demands a value (exit `-`: any status) that shows the program."""
    at, valid = f"LC:{row['id']}", row["check"] == "accept"
    rest = "no test" if valid else f"not supported SP:{row['spec']}"
    cells = dict.fromkeys(TARGETS, rest)
    note = f" ; gap {gap[0]}: {gap[1]}" if gap else ""
    pinned = src.code_in(row["code"], codes) if row["code"] != "-" and not gap else NO_CODE
    if gap and re.match(r"(?:check|build): ", gap[1]):  # a stage that crashed gave no verdict
        cells["check" if gap[1].startswith("check") else "native-x86-64"] = f"no test{note}"
    elif gap is None:
        cells["check"] = f"works {at}" if valid else f"refused {pinned} {at}"
        cells["native-x86-64"] = f"refused {NO_CODE} {at}" if row["build"] != "accept" else (
            f"works {at}" if shown else "no test")
    elif gap[0] == "conformance-gap":
        cells["check"] = f"refused {src.code_in(gap[1], codes)} {at}{note}"
    elif gap[0] in ("loose", "later"):  # check accepts what the specification forbids, with a warning or without one
        cells["check" if not valid else "native-x86-64"] = f"not supported SP:{row['spec']}{note}"
        cells["check"] = f"works {at}" if valid else cells["check"]
    else:  # check accepts, the native backend refuses or its image runs wrong
        refused = gap[0] == "unkeyed-refusal" or gap[1].startswith("lane.")
        cells["check"] = f"works {at}"
        cells["native-x86-64"] = (f"refused {src.code_in(gap[1], codes)} {at}" if refused else "no test") + note
    at = f"CD:{row['id']}"
    if cd is None:
        code = src.code_in(row["code"], codes) if row["code"] != "-" else NO_CODE
        cells["check-mind"] = f"works {at}" if valid else f"refused {code} {at}"
    else:
        head = {"accepts-forbidden": f"not supported SP:{row['spec']}", "crash": "no test"}.get(
            cd[0], f"refused {src.code_in(cd[1], codes)} {at}")
        cells["check-mind"] = f"{head} ; gap {cd[0]}: {cd[1].replace(';', ',')}"
    return cells


def other_cells(c: src.Construct, own: dict[str, str], proofs: list[src.Proof], table: dict) -> dict[str, str]:
    """The cells of an operator, a type, a module, a kernel or an intrinsic."""
    cells = dict.fromkeys(TARGETS, "no test") | own
    if c.kind == "tensor-op":
        return cells
    canary = table.get(c.workload) if c.workload else None
    for p in proofs:
        if p.key == "OD" and c.kind == "op":
            hit = _tag(c) and re.fullmatch(r"(?:arith|cmp)_%s_\d" % _tag(c), p.test)
        elif c.kind in ("std", "kernel") and p.key in ("XS", "NC", "NM"):
            hit = p.test == c.workload and src.shows(c, p.text)
        else:
            mixed = c.kind == "op" and c.profile == "float-strict" and re.search(src.INT, p.text)
            hit = not mixed and src.shows(c, p.text)
        for t in p.targets if hit else ():
            if cells[t] == "no test":
                cells[t] = f"works {p.key}:{p.test}"
    if cells["native-x86-64"] == "no test":
        if canary and canary["status"] == "refused" and (c.kind == "kernel" or f"`std.{c.token}`" in canary["key"]):
            code = canary["key"].split(" ")[0] if canary["key"].startswith("lane.") else NO_CODE
            cells["native-x86-64"] = f"refused {code} NC:{c.workload}"
        elif c.kind == "type":
            for rid, r in sorted(table.items()):
                text = next(p.text for p in proofs if p.key == "NC" and p.test == rid)
                if re.match(r"lane\.type\.(int_width|non_f64_float)\b", r["key"]) and src.uses(c, text):
                    cells["native-x86-64"] = f"refused {r['key'].split(' ')[0]} NC:{rid}"
                    break
    return cells | dict.fromkeys(("mlir-x86-64", "mlir-arm64") if c.native_only else (), f"not supported RG:{c.token}")


def cells_hash(tsv: str) -> str:
    """The sha256 of the rows. The head is not in it: another source with the same cells is the same version."""
    return hashlib.sha256("\n".join("\t".join(ln) for ln in _lines(tsv)).encode()).hexdigest()


def reused(tsv: str, log: str) -> list[str]:
    """The version line against each version line that the history of the list (`git log -p`) added: one number, one set of cells."""
    number, cells = VERSION.search(tsv).groups()
    return [f"{TSV}: version {number} already stands for other cells ({old[:12]}): give the list the next number"
            for n, old in dict.fromkeys(re.findall(VERSION.pattern.replace("^", r"^\+"), log, re.M)) if n == number and old != cells]


@functools.lru_cache(maxsize=None)
def history() -> str:
    """What the commits of this repository changed in the version line."""
    run = subprocess.run(["git", "-C", str(src.REPO), "log", "-p", "--format=", "-G^# version ", "--", TSV], capture_output=True, text=True)
    if run.returncode:
        raise src.CorpusError(f"{TSV}: the older versions can not be read: {run.stderr.strip()}")
    return run.stdout


def stands(root: pathlib.Path) -> tuple[int, str]:
    """(number, hash of the cells) of the version line of the list in `root`; (0, "") when it has none."""
    found = VERSION.search((root / TSV).read_text(encoding="utf-8")) if (root / TSV).is_file() else None
    return (int(found[1]), found[2]) if found else (0, "")


def generate(root: pathlib.Path) -> tuple[str, str]:
    """(docs/semantic-profile.tsv, docs/semantic-profile.md). The version steps when a cell is not that of the list in `root`."""
    corpus = root / src.CORPUS
    rows = {r["id"]: r for r in src.some(src.load_rows(corpus), "ROWS.tsv")}
    gaps = src.some(src.load_gaps(corpus)[0], "KNOWN_GAPS.tsv")
    cd_gaps = src.some(src.load_cd_gaps(corpus), "CD_KNOWN_GAPS.tsv")
    for name, listed in (("KNOWN_GAPS.tsv", gaps), ("CD_KNOWN_GAPS.tsv", cd_gaps)):
        if set(listed) - set(rows):
            raise src.CorpusError(f"{name}: a gap names no row: {', '.join(sorted(set(listed) - set(rows)))}")
    if src.CPU_ONLY not in src.read(root, src.DETERMINISM):
        raise src.CorpusError(f"{src.DETERMINISM} no longer holds the sentence that the head repeats: {src.CPU_ONLY}")
    codes, (proofs, table) = src.known_codes(root), src.proofs(root)
    cons = src.constructs(root, list(rows.values()))
    texts = {i: src.code_of(src.read(root, f"{src.CORPUS}/{i}.mind")) for i in rows}
    profiles = {c.name: c.profile for c in cons if c.kind == "program"}
    shown = {c.name for c in cons if c.kind == "program" and rows[c.name]["exit"] != "-" and src.shows(c, texts[c.name])}
    cells = {i: program_cells(r, gaps.get(i), cd_gaps.get(i), codes, i in shown) for i, r in rows.items()}
    lines = []
    for c in cons:
        own = cells[c.name] if c.kind == "program" else other_cells(
            c, src.from_rows(c, rows, texts, profiles, cells), proofs, table)
        lines.append([c.name, c.profile, c.what, *(own[t] for t in TARGETS)])
    lines.sort(key=lambda ln: (list(FLOORS).index(ln[0].split("/")[0]), ln[0], PROFILES.index(ln[1])))
    head = ["# Made by scripts/semantic_profile.py --write. Do not edit by hand. How to read it: docs/semantic-profile.md.",
            *(f"# source {name} files={n} sha256={digest}" for name, n, digest in src.stamp(root))]
    tsv = "\n".join([*head, "\t".join(FIELDS), *("\t".join(ln) for ln in lines)]) + "\n"
    (number, old), cells = stands(root), cells_hash(tsv)
    line = f"# version {number + (old != cells)} cells={cells}"
    return tsv.replace("\n", f"\n{line}\n", 1), render(lines)


HEAD = """# Semantic profile: construct x target x profile

What this tree is shown to do, one line for each construct. Made by `scripts/semantic_profile.py --write` from the test
tables and the source; the docs-claims job is red when it is not fresh. Do not edit it by hand.

- Search the full list by name: `grep -P '^op/add\\t' docs/semantic-profile.tsv`. The tables below are its short form.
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
"""


def _short(cell: str) -> str:
    kind = next(k for k in KINDS if cell.startswith(k))
    code = cell.split(" ")[1] if kind == "refused" else ""
    return (f"`{code}`" if code and code != NO_CODE else kind) + ("*" if " ; gap " in cell else "")


def _table(title: str, heads: list[str], body: list[list]) -> list[str]:
    return ["", f"## {title}", "", *([f"| {' | '.join(heads)} |", "|" + "---|" * len(heads)] if body else []),
            *("| " + " | ".join(str(c).replace("|", "\\|") for c in ln) + " |" for ln in body)]


def count(lines: list[list[str]], keep=lambda name, profile, target: True) -> list[int]:
    found = collections.Counter(next(k for k in KINDS if cell.startswith(k)) for ln in lines
                                for t, cell in zip(TARGETS, ln[3:]) if keep(ln[0], ln[1], t))
    return [found[k] for k in KINDS] + [sum(found.values())]


def render(lines: list[list[str]]) -> str:
    heads = [*KINDS, "all"]
    out = HEAD.splitlines() + _table("Sources", ["key", "source", "a green row proves", "gate", "job of ci.yml"], [
        [k, f"`{s}`", what, f"`{gate}`", ", ".join(f"`{j}`" for j in dict.fromkeys(j for j, *_ in steps))]
        for k, (s, what, gate, steps) in src.GATES.items()])
    out += ["", "A source that no gate keeps true gives no `works`. The head of the tsv names the stamped sources, each with its hash. Not",
            "stamped: the programs that `XS`, `NM`, `NC`, `VS` and `EX` cells name, the modules that a gate imports, `ci.yml` and the error codes",
            "in `src/`; there only a change that alters a cell makes the list stale. Of `docs/determinism.md` only the sentence on the CPU is",
            "read, and the check is red when it is gone. Not read: `tests/conformance/cpu_baseline` and `tests/conformance/gpu_profile`",
            "(its program wants `backend unavailable`).",
            "", "## Profile rule", "", *src.RULE.splitlines()]
    out += _table("Totals by target", ["target", *heads], [
        [t, *count(lines, lambda _, __, u, t=t: u == t)] for t in TARGETS] + [["all", *count(lines)]])
    out += _table("Totals by profile", ["profile", *heads], [
        [p, *count(lines, lambda _, q, __, p=p: q == p)] for p in PROFILES])
    for family in FLOORS:
        part = [ln for ln in lines if ln[0].startswith(family + "/")]
        shown = [n for n, _ in enumerate(TARGETS, 3) if any(ln[n].startswith(("works", "refused")) for ln in part)]
        quiet = [ln for ln in part if all(ln[n] == "no test" for n in shown)]
        said = family in ("op", "tensor-op") or "/" in part[0][0] and f"`{part[0][0].split('/', 1)[1]}`" not in part[0][2]
        body = [[f"`{ln[0].split('/', 1)[1]}`", ln[1], *([ln[2]] if said else []), *(_short(ln[n]) for n in shown)]
                for ln in part if ln not in quiet]
        out += _table(f"{family}/", ["name", "profile", *(["what"] if said else []), *(FIELDS[n] for n in shown)], body)
        hidden = [t for n, t in enumerate(TARGETS, 3) if n not in shown]
        if hidden:
            out += ["", f"No cell works and none is refused: {', '.join(hidden)}."]
        if quiet:
            names = [f"`{ln[0].split('/', 1)[1]}`" + (f" ({ln[1]})" if family in ("op", "tensor-op") else "") for ln in quiet]
            out += ["", f"{'Not compared with a program' if family == 'tensor-op' else 'No test on any target'}: {', '.join(names)}."]
    return "\n".join(out) + "\n"


def _lines(tsv: str) -> list[list[str]]:
    return [ln.split("\t") for ln in tsv.splitlines() if not ln.startswith("#")][1:]  # the first one is FIELDS


def problems(root: pathlib.Path, tsv: str, text: str) -> list[str]:
    """What is wrong with the two written texts, by rules that do not use the makers of the cells."""
    bad = src.unwired(root)
    if [cells for _, cells in VERSION.findall(tsv)] != [cells_hash(tsv)]:
        bad.append(f"{TSV}: the cells are not those of its version line")
    corpus, rows = root / src.CORPUS, {r["id"]: r for r in src.load_rows(root / src.CORPUS)}
    gaps, cd_gaps = src.load_gaps(corpus)[0], src.load_cd_gaps(corpus)
    codes, (proofs, table) = src.known_codes(root) | {NO_CODE}, src.proofs(root)
    runs = {(p.key, p.test, t) for p in proofs for t in p.targets}
    cons = {(c.name, c.profile): c for c in src.constructs(root, list(rows.values()))}

    def used(c: src.Construct | None, key: str, test: str, value: bool) -> bool:
        """The cited program uses the construct (a program: is it), and for a value of a run its result can show the use."""
        if c is None or c.kind == "program" and test != c.name:
            return False
        cited = [p.text for p in proofs if (p.key, p.test) == (key, test)]
        if key in ("LC", "CD") and test in rows:
            code = src.code_of(src.read(root, f"{src.CORPUS}/{test}.mind"))
            cited = [src.reached(code) if value and c.kind != "program" else code]
        mixed = c.kind == "op" and c.profile == "float-strict" and not test.endswith(c.aliases[0])
        rule = src.shows if value else src.uses
        return any(rule(c, text) and not (mixed and re.search(src.INT, text)) for text in cited)

    native_only = {name for name, only in src._registry(root) if only}
    listed = [dict(zip(FIELDS, ln, strict=True)) for ln in _lines(tsv)]
    for family, floor in FLOORS.items():
        n = sum(r["construct"].startswith(family + "/") for r in listed)
        if n < floor:
            bad.append(f"{family}/: {n} rows, the floor is {floor}")
    seen = collections.Counter((r["construct"], r["profile"]) for r in listed)
    bad += [f"{name} ({profile}) stands {n} times" for (name, profile), n in seen.items() if n > 1]
    for r in listed:
        name = r["construct"]
        if r["profile"] not in PROFILES:
            bad.append(f"{name}: {r['profile']} is no profile")
        for target in TARGETS:
            at, m = f"{name} {target}", CELL.fullmatch(r[target])
            if not m:
                bad.append(f"{at}: `{r[target]}` is none of the four kinds of a cell")
                continue
            key, test = m.group(2) or m.group(6), m.group(3) or m.group(7)
            row, gap = rows.get(test), (gaps if key == "LC" else cd_gaps).get(test)
            if key and not used(cons.get((name, r["profile"])), key, test, m.group(1) and not target.startswith("check")):
                bad.append(f"{at}: the program of {key}:{test} does not use it")
            if m.group(1):
                if key in ("LC", "CD"):
                    stage = {"check": "LC", "native-x86-64": "LC", "check-mind": "CD"}.get(target) == key
                    clean = gap is None or (target == "check" and gap[0] in ("native-only-gap", "unkeyed-refusal"))
                    want = row and (row["build"] if row["exit"] != "-" else "") if target.startswith("native") else row and row["check"]
                    if not (stage and want == "accept" and clean):
                        bad.append(f"{at}: works, but {key}:{test} does not show it" + (f" (listed {gap[0]})" if gap else ""))
                elif (key, test, target) not in runs:
                    bad.append(f"{at}: works, but no program {key}:{test} runs on this target")
            elif m.group(4):
                if m.group(5) not in codes:
                    bad.append(f"{at}: unknown code {m.group(5)}")
                known = row if key in ("LC", "CD") else key == "NC" and table.get(test, {}).get("status") == "refused"
                said = gap[1] if gap else table.get(test, {}).get("key", "-") if not row else (
                    "-" if target == "native-x86-64" else row["code"])  # the code column is about the check alone
                about = gap and (target != "check" or gap[0] == "conformance-gap")
                if not known or (row and row["check"] == "accept" and not about) or m.group(5) != src.code_in(said, codes):
                    bad.append(f"{at}: refused, but {key}:{test} does not show it")
            elif m.group(8):
                place = {"SP": name in rows and rows[name]["check"] == "reject" and rows[name]["spec"],
                         "RG": name.split("/")[-1] if name.split("/")[-1] in native_only else ""}.get(m.group(9))
                if place != m.group(10):
                    bad.append(f"{at}: not supported, but {m.group(9)}:{m.group(10)} does not say so")
        for listed_gap in (g for g in (gaps.get(name), cd_gaps.get(name)) if g):
            if not any(f" ; gap {listed_gap[0]}: " in r[t] for t in TARGETS):
                bad.append(f"{name}: the listed {listed_gap[0]} is not shown")
    if text.index("\n## ") > len("\n".join(text.splitlines()[:30])):
        bad.append(f"{TEXT}: the head is longer than 30 lines")
    return bad


def check(root: pathlib.Path) -> list[str]:
    """Every fault of the committed files of `root`; [] when they are fresh and each cell holds."""
    try:
        made = generate(root)
        bad = [f"{rel} is not what a new run gives: run --write and commit it" for rel, want in zip((TSV, TEXT), made)
               if not (root / rel).is_file() or (root / rel).read_bytes() != want.encode()]
        if (number := stands(root)[0]) and f"\n# version {number} " not in made[0]:
            bad.append(f"{TSV}: a cell changed and the version is still {number}")
        return bad + reused(made[0], history()) + problems(root, *made)
    except src.CorpusError as error:
        return [str(error)]


def _plant(root: pathlib.Path, rel: str, *change: str) -> None:
    """One edit (its forms: head of PLANTS) in a tree of links; each folder on its way becomes a real folder of links."""
    at, real = root, src.REPO
    for part in pathlib.PurePath(rel).parts[:-1]:
        at, real = at / part, real / part
        if at.is_symlink():
            at.unlink()
            at.mkdir()
            for child in real.iterdir():
                (at / child.name).symlink_to(child)
    path, old = root / rel, (root / rel).read_text(encoding="utf-8")
    path.unlink()
    if change:
        new = old + change[0] if len(change) == 1 else old.replace(*change, 1) if len(change) == 2 else re.sub(
            change[0], change[1], old, flags=re.M)
        if new == old:
            raise AssertionError(f"the plant in {rel} changed nothing")
        path.write_text(new, encoding="utf-8")


def self_test() -> int:
    """Each rule on a tree of links to this one with one planted fault; the same tree without it is green."""
    tsv, text = generate(src.REPO)
    plants = tomllib.loads(src.read(src.REPO, PLANTS))
    ok = True

    def case(good: bool, label: str) -> None:
        nonlocal ok
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {label}")

    def line_of(listed: str, at: list[str]) -> str:
        return next(ln for ln in listed.splitlines() if ln.startswith("\t".join(at[:2]) + "\t"))

    for p in plants["steps"] + plants["planted"]:
        with tempfile.TemporaryDirectory(prefix="semantic-profile-") as tmp:
            root = pathlib.Path(tmp)
            for child in src.REPO.iterdir():
                (root / child.name).symlink_to(child)
            for rel, fresh in ((TSV, tsv), (TEXT, text)):  # the green twin: the same way of planting, the right bytes
                _plant(root, rel, "\n")
                (root / rel).write_text(fresh, encoding="utf-8")
            for edit in p["edits"]:
                _plant(root, *edit)
            got = check(root) if "want" in p else [
                line_of(generate(root)[0], p["at"]).split("\t")[3 + TARGETS.index(p["at"][2])]]
        want = p.get("want", p.get("cell"))
        case(any(want in g for g in got) if want else not got, f"{p['label']}: {got[0][:110] if got else 'no fault'}")

    for p in plants["judged"]:
        old, new = p.get("old") or line_of(tsv, p["at"]), p.get("new")
        if new is None:
            cells = old.split("\t")
            cells[3 + TARGETS.index(p["at"][2])] = p["cell"]
            new = "\t".join(cells)
        case(old in tsv and any(p["want"] in b for b in problems(src.REPO, tsv.replace(old, new, 1), text)), p["label"])
    number, cells = VERSION.search(tsv).groups()
    for p in plants["versions"]:
        got = reused(tsv, p["log"].format(now=number, before=int(number) - 1, same=cells, other="0" * 64))
        case(bool(got) == p["red"], p["label"])
    case(any("longer than 30" in b for b in problems(src.REPO, tsv, "\n" * 30 + text)), "a head of more than 30 lines is red")
    for p in plants["profile"]:
        got = src.profile_of(src.code_of(p["code"]), src.relaxed_calls(src.REPO))
        case(got == p["want"], f"profile of `{p['code']}` is {got}, want {p['want']}")
    kinds = {(c.name, c.profile): c for c in src.constructs(src.REPO, src.load_rows(src.REPO / src.CORPUS))}
    for p in plants["use"]:
        case(src.uses(kinds[tuple(p["of"])], p["code"]) == p["is"], f"`{p['code']}` is {'a' if p['is'] else 'no'} use of {p['of'][0]}")
    runs = {(p.key, p.test, t) for p in src.proofs(src.REPO)[0] for t in p.targets}
    for key, test, target, want in plants["runs"]["rows"]:
        case(((key, test, target) in runs) == want, f"{key}:{test} {'shows' if want else 'does not show'} a run on {target}")
    row = {"fixture": "", "expect_exit": 0, "front_door": True}
    no_run = [{"front_door": None}, {"fixture": ...}, *({k: 1} for k in plants["runs"]["never"])]
    for n, r in enumerate([row, row | {"front_door": "mlir"}, {"fixture": "", "front_door": True}, *(row | k for k in no_run)]):
        case(src.ran(r) == (n < 2), f"a value-shape row is {'a' if n < 2 else 'no'} run: {r}")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    for flag in ("write", "check", "self-test"):
        mode.add_argument(f"--{flag}", action="store_true")
    ns = ap.parse_args(argv)
    if ns.self_test:
        return self_test()
    if ns.write:
        for rel, new in zip((TSV, TEXT), generate(src.REPO)):
            (src.REPO / rel).write_text(new, encoding="utf-8")
    bad = check(src.REPO)
    for line in bad:
        print(f"[FAIL] {line}")
    if not bad:
        listed = (src.REPO / TSV).read_text(encoding="utf-8")
        lines = _lines(listed)
        print(f"[PASS] version {VERSION.search(listed)[1]}")
        for t in TARGETS:
            print(f"[PASS] {t}: " + ", ".join(f"{n} {k}" for n, k in zip(count(lines, lambda _, __, u, t=t: u == t), KINDS)))
        for family in FLOORS:
            print(f"[PASS] {family}/: {sum(ln[0].startswith(family + '/') for ln in lines)} rows")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
