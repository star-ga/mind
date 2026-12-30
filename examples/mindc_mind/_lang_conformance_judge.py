"""The measuring and judging side of the language conformance gate: the git ratchet, the three stages of a row, the
difference of a measure from its expected verdict, the generated status table. A part of lang_conformance_gate.py,
moved unchanged out of it to keep each file under 400 lines."""
from __future__ import annotations

import concurrent.futures
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import time

from _lang_conformance_corpus import (
    BUILD_REFUSAL, CHECK_STATUS, CLASSES, GAP_FIELDS, LATER, LATER_GAP, LATER_MOST, LATER_TEXT, TIMEOUTS, load_gaps,
    load_rows)
from _selfhost_sources import core_limit_argv, start_child

def _git(repo: pathlib.Path, *args: str) -> tuple[int, str]:
    p = start_child(["git", "-C", str(repo), *args], None, capture_output=True, stdin=subprocess.DEVNULL)
    return p.returncode, (p.stdout or b"").decode("utf-8", "replace")


def ratchet_error(repo: pathlib.Path, rel: str, count: int, later: bool = False) -> str:
    """'' when `count` is not above the gap count of any committed version of `rel`, else why not. The rows of the class
    LATER are counted apart (`later`): at most LATER_MOST, and not above a version that has one or that follows it. A
    version from before the class, or of a branch without it, has none and says nothing."""
    rc, shallow = _git(repo, "rev-parse", "--is-shallow-repository")
    if rc != 0 or shallow.strip() != "false":
        return "the gap ratchet needs the full git history of this tree (no git checkout, or a shallow one)"
    rc, log = _git(repo, "log", "--format=%H", "--", rel)  # `rel` is relative to `repo`
    if rc != 0:
        return f"git log of {rel} gave exit {rc}"
    counts, behind = [], set()
    for rev in log.split():
        rc, text = _git(repo, "show", f"{rev}:./{rel}")
        if rc == 0:  # a commit that deleted the file has no version
            rows = [ln.split("\t") for ln in text.splitlines() if ln and not ln.startswith("#")
                    and ln != "\t".join(GAP_FIELDS)]
            counts.append((sum((row[1:2] == [LATER]) == later for row in rows), rev[:12]))
            if later and counts[-1][0]:
                rc, after = _git(repo, "rev-list", "--ancestry-path", f"{rev}..HEAD")
                if rc != 0:
                    return f"git rev-list of {rev[:12]} gave exit {rc}"
                behind |= {of[:12] for of in after.split()}
    if later:
        counts = [(n, rev) for n, rev in counts if n or rev in behind]
        if count > LATER_MOST:
            return f"{count} gaps of the class {LATER} listed, at most {LATER_MOST}: the count may never grow"
    if counts and count > min(counts)[0]:
        low, rev = min(counts)
        return f"{count} gaps listed, commit {rev} listed {low}: the count may never grow"
    return ""


def _first_error(text: str) -> str:
    for ln in text.splitlines():
        if "error" in ln.lower():
            return ln.strip()
    return text.strip().splitlines()[0].strip() if text.strip() else "no message"


def check_key(text: str) -> tuple[str, str]:
    """(key, code) of the first error: the catalog code when it has one, else its tag, else its text."""
    first = _first_error(text)
    code = re.search(r"\bE\d{4}\b", first)
    if code:
        return code.group(0), code.group(0)
    tag = re.search(r"\[([A-Za-z_:-]+)\]", first)
    return (tag.group(1) if tag else re.sub(r"\s+", " ", first)[:80].rstrip()), "-"


def refusal_key(text: str) -> str:
    key = re.search(r"\((lane\.[A-Za-z0-9_.]+)\)", text)
    return key.group(1) if key else re.sub(r"\s+", " ", _first_error(text))[:80].rstrip()


class CpuBudget(float):
    """A stage limit counted in CPU seconds of the child, that is in its work, not in wall time. The self-tests give it to
    their stand-in stages: a loaded host stretches the wall time of a start-up, never its CPU time."""


WALL_BACKSTOP = 120  # wall seconds: a stand-in that ends in no budget raises (a defect of the test), it gives no verdict


def _cpu_seconds(pid: int) -> float:
    """utime + stime of a process, read from /proc (0.0 once it has ended)."""
    try:
        text = pathlib.Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return 0.0
    fields = text.rsplit(")", 1)[1].split()  # the name field may hold spaces: count from the state field on
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def _start_counted(argv: list[str], cwd: pathlib.Path, budget: float, env: dict) -> tuple[int | str, str, bytes]:
    p = start_child(core_limit_argv(argv), None, popen=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    env=env, stdin=subprocess.DEVNULL)
    end = time.monotonic() + WALL_BACKSTOP
    while True:
        try:
            out, err = p.communicate(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            if _cpu_seconds(p.pid) > budget:
                p.kill()
                p.communicate()
                return "timeout", "", b""
            if time.monotonic() > end:
                p.kill()
                p.communicate()
                raise RuntimeError(f"{argv[0]} ended in no CPU budget of {budget} s and no wall backstop of {WALL_BACKSTOP} s")
    return p.returncode, out.decode("utf-8", "replace") + err.decode("utf-8", "replace"), out


def _start(argv: list[str], cwd: pathlib.Path, timeout: int | CpuBudget) -> tuple[int | str, str, bytes]:
    env = dict(os.environ, LC_ALL="C")
    if isinstance(timeout, CpuBudget):
        return _start_counted(argv, cwd, float(timeout), env)
    try:
        p = start_child(core_limit_argv(argv), None, cwd=cwd, capture_output=True, timeout=timeout, env=env,
                        stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return "timeout", "", b""
    text = (p.stdout or b"").decode("utf-8", "replace") + (p.stderr or b"").decode("utf-8", "replace")
    return p.returncode, text, p.stdout or b""


def _crash(stage: str, rc: int | str) -> str:
    return f"{stage}: timeout" if rc == "timeout" else f"{stage}: signal {-rc}" if rc < 0 else f"{stage}: exit {rc}"


def measure(mindc: pathlib.Path, program: pathlib.Path, work: pathlib.Path, timeouts: dict = TIMEOUTS) -> dict:
    """Run one program through the three stages in its own folder."""
    work.mkdir(parents=True)
    src = work / program.name
    shutil.copyfile(program, src)
    rc, text, _ = _start([str(mindc), "check", "--no-fmt", src.name], work, timeouts["check"])
    if rc in CHECK_STATUS:
        key, code = check_key(text) if rc else ("", "-")
        m = {"check": CHECK_STATUS[rc], "check_key": key, "code": code, "later": LATER_TEXT in text}
    else:
        m = {"check": "crash", "check_key": _crash("check", rc), "code": "-"}
    rc, text, _ = _start([str(mindc), "build", src.name, "--backend", "native", "--out", "image"], work,
                         timeouts["build"])
    image = work / "image"
    if rc == 0 and image.is_file():
        m["build"], m["build_key"] = "accept", ""
    elif rc in BUILD_REFUSAL and not image.exists():
        m["build"], m["build_key"] = "reject", refusal_key(text)
    else:  # a signal, a timeout, a panic, an undocumented status, or an image with a refusal status
        m["build"] = "crash"
        m["build_key"] = _crash("build", rc) + (", no image" if rc == 0 else ", image written" if image.exists() else "")
        return m
    if m["build"] == "accept":
        rc, _, out = _start([str(image)], work, timeouts["run"])
        m["exit"], m["stdout"] = rc, out.decode("utf-8", "backslashreplace")
    return m


def stdout_field(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")


def difference(row: dict, m: dict) -> tuple[str, str] | None:
    """(class, key) when the measured verdict differs from the expected one, else None."""
    if m["check"] == "crash":
        return "conformance-gap", m["check_key"]
    if row["check"] == "accept":
        if m["check"] == "reject":
            return "conformance-gap", m["check_key"]
        if m["build"] == "crash":
            return "native-only-gap", m["build_key"]
        if row["build"] == "reject":
            return None if m["build"] == "reject" else ("loose", "native build accepts")
        if m["build"] == "reject":
            key = m["build_key"]
            return ("native-only-gap" if key.startswith("lane.") else "unkeyed-refusal"), key
        ran = m["exit"]
        if not isinstance(ran, int) or not 0 <= ran <= 255:
            return "native-only-gap", _crash("run", ran)
        if row["exit"] != "-" and ran != int(row["exit"]):
            return "native-only-gap", f"run: exit {ran}, not {row['exit']}"
        if row["stdout"] != "-" and stdout_field(m["stdout"]) != row["stdout"]:
            return "native-only-gap", "run: stdout differs"
        return None
    if m["check"] == "accept":
        return "loose", "check accepts"
    if row["code"] != "-" and m["code"] != row["code"]:
        return "conformance-gap", f"{m['check_key']} for {row['code']}"
    if m["build"] == "crash":
        return "conformance-gap", m["build_key"]
    if m["build"] == "accept":
        return "loose", "native build accepts"
    return None


def measure_all(mindc: pathlib.Path, corpus: pathlib.Path, rows: list[dict], workers: int) -> dict[str, dict]:
    with tempfile.TemporaryDirectory(prefix="lang-conformance-") as tmp:
        root = pathlib.Path(tmp)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {r["id"]: pool.submit(measure, mindc, corpus / f"{r['id']}.mind", root / f"w{n}")
                    for n, r in enumerate(rows)}
            return {rid: job.result() for rid, job in jobs.items()}


def judge(rows: list[dict], gaps: dict, measured: dict[str, dict]) -> tuple[list[tuple[bool, str]], dict]:
    """One (ok, text) per row, plus a line per listed gap that names no row; and the measured differences."""
    found = {}
    lines = []
    for r in sorted(rows, key=lambda r: r["id"]):
        got, want = difference(r, measured[r["id"]]), gaps.get(r["id"])
        if want == LATER_GAP and got == ("loose", "check accepts") and measured[r["id"]].get("later"):
            got = LATER_GAP  # a row that is listed as `loose` stays there, also with the warning
        if got:
            found[r["id"]] = got
        if got == want:
            lines.append((True, f"{r['id']}: " + ("expected verdict" if got is None else f"listed {got[0]} ({got[1]})")))
        elif want is None:
            lines.append((False, f"{r['id']}: new difference {got[0]} ({got[1]}); fix it or list it"))
        elif got is None:
            lines.append((False, f"{r['id']}: listed {want[0]} no longer differs; remove it from KNOWN_GAPS.tsv"))
        else:
            lines.append((False, f"{r['id']}: listed {want[0]} ({want[1]}), measured {got[0]} ({got[1]})"))
    ids = {r["id"] for r in rows}
    lines += [(False, f"{gid}: listed gap names no row of ROWS.tsv") for gid in sorted(set(gaps) - ids)]
    return lines, found


def render_status(rows: list[dict], gaps: dict) -> str:
    fams = sorted({r["id"].split("/")[0] for r in rows})
    out = ["# Language conformance status", "",
           "Generated by `examples/mindc_mind/lang_conformance_gate.py --write-status` from",
           "`tests/lang_conformance/ROWS.tsv` and `tests/lang_conformance/KNOWN_GAPS.tsv`. Do not edit by hand:",
           "the gate fails when this file differs from a new generation. See `docs/lang-conformance.md`.", "",
           "A row is accepted end to end when it is not in the gap list: check, native build and run give the",
           "verdict that the specification demands.", "",
           "| family | rows | valid rows | reject rows | rows as expected | valid rows accepted end to end | share |",
           "|---|---|---|---|---|---|---|"]

    def line(name: str, part: list[dict]) -> str:
        valid = [r for r in part if r["check"] == "accept"]
        good = [r for r in valid if r["id"] not in gaps]
        share = f"{100 * len(good) / len(valid):.1f} %" if valid else "-"
        ok = sum(r["id"] not in gaps for r in part)
        return f"| {name} | {len(part)} | {len(valid)} | {len(part) - len(valid)} | {ok} | {len(good)} | {share} |"

    out += [line(f, [r for r in rows if r["id"].startswith(f + "/")]) for f in fams]
    out += [line("all", rows), "", "## Gaps by class", "", "| class | rows |", "|---|---|"]
    out += [f"| {c} | {sum(g[0] == c for g in gaps.values())} |" for c in CLASSES]
    by_id = {r["id"]: r for r in rows}
    for c in CLASSES:
        listed = sorted(gid for gid, g in gaps.items() if g[0] == c)
        out += ["", f"### {c}", ""]
        if not listed:
            out.append("None.")
            continue
        out += ["| row | measured key | specification reference |", "|---|---|---|"]
        for gid in listed:
            spec = by_id[gid]["spec"] if gid in by_id else "-"
            out.append(f"| `{gid}` | `{gaps[gid][1].replace('|', chr(92) + '|')}` | {spec.replace('|', chr(92) + '|')} |")
    return "\n".join(out) + "\n"


def write_gaps(path: pathlib.Path, gaps: dict) -> None:
    body = ["# Rows where the compiler of this tree differs from the expected verdict (see docs/lang-conformance.md).",
            "# The count may never grow: the gate compares it with every committed version of this file.",
            "\t".join(GAP_FIELDS)]
    body += [f"{gid}\t{c}\t{k}" for gid, (c, k) in sorted(gaps.items())]
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def status_fresh(corpus: pathlib.Path, status: pathlib.Path) -> str:
    """'' when the committed table equals a new generation, else why not."""
    want = render_status(load_rows(corpus), load_gaps(corpus)[0])
    have = status.read_text(encoding="utf-8") if status.is_file() else None
    return "" if have == want else f"{status.name} is stale: run --write-status and commit it"
