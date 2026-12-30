"""Planted stand-ins and the two longest case groups of the self-test of lang_conformance_gate.py (the ratchet cases and
the exit-path cases). A part of lang_conformance_gate.py, moved out of it to keep each file under 400 lines."""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

from _lang_conformance_corpus import GAP_FIELDS, HERE, LATER, LATER_MOST, LATER_TEXT, ROW_FIELDS, load_gaps, load_rows
from _lang_conformance_judge import CpuBudget, _git, _start, ratchet_error, render_status
from _selfhost_sources import start_child

def _image_runner(script: bytes, timeout: int):
    """The runner core_limit_check proves the core limit on: a script image run as a row image is run."""
    with tempfile.TemporaryDirectory(prefix="lang-conformance-core-") as tmp:
        image = pathlib.Path(tmp) / "image"
        image.write_bytes(script)
        image.chmod(0o755)
        rc, _, out = _start([str(image)], pathlib.Path(tmp), timeout)
        return None if rc == "timeout" else (rc, out)


PLANTS = {"accept": "fn main() -> i64 {\n    return 3;\n}\n", "reject": "fn main() -> i64 {\n    return @;\n}\n"}
# Stand-in compilers of the stage cases. argv is `check --no-fmt p.mind` or `build p.mind --backend native --out image`.
# Stage limits of the stand-ins are CPU seconds (CpuBudget): the load of the host changes no verdict. A stand-in that does no
# work (python start-up, a sleep) never meets its limit. A hang is a busy loop: it meets the 1 s of its stage, and the other
# stages of its stand-in get WORK, so each stage limit is under test.
FAKES = {"segv": "import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)\n", "hang": "import sys\nif sys.argv[1] == 'check':\n    while True:\n        pass\n",
         # check rejects as documented, build panics with the panic status of the host compiler
         "panic": "import sys\nif sys.argv[1] == 'check':\n    print('p.mind:2:12: error: unexpected token [E1001]')\n"
                  "    sys.exit(1)\nprint(\"thread 'main' panicked\", file=sys.stderr)\nsys.exit(101)\n",
         "bhang": "import sys\nif sys.argv[1] == 'check':\n    print('p.mind:2:12: error: unexpected token [E1001]')\n"
                  "    sys.exit(1)\nwhile True:\n    pass\n",
         "berr": "print('p.mind:2:12: error: unexpected token [E1001]')\nraise SystemExit(1)\n",  # both stages exit 1
         # a build that takes 4 s and then exits 1: a slow stage on a loaded host, ended inside its limit
         "slow": "import sys, time\nif sys.argv[1] == 'check':\n    print('p.mind:2:12: error: unexpected token [E1001]')\n"
                 "    sys.exit(1)\ntime.sleep(4)\nprint('p.mind:2:12: error: unexpected token [E1001]')\nraise SystemExit(1)\n",
         "check101": "print(\"thread 'main' panicked\")\nraise SystemExit(101)\n",  # an undocumented check status
         "noimage": "",  # check and build exit 0, and the build writes no image
         # a status next to the documented ones: check exits 2; check exits 1 and build exits 2 with no image
         "check2": "raise SystemExit(2)\n", "build2": "import sys\nraise SystemExit(1 if sys.argv[1] == 'check' else 2)\n",
         # check accepts, with the warning and without it; the build refuses
         "warns": f"import sys\nif sys.argv[1] == 'check':\n    print('p.mind:2:9: warn: x; it is a warning now, and {LATER_TEXT}')\n"
                  "    sys.exit(0)\nsys.exit(3)\n", "silent": "import sys\nraise SystemExit(0 if sys.argv[1] == 'check' else 3)\n",
         "lane": "import sys\nif sys.argv[1] == 'build':\n    print('error: no native  form (lane.plant.key_1)', file=sys.stderr)"
                 "\n    sys.exit(3)\n",
         "plain": "import sys\nif sys.argv[1] == 'build':\n    print('note: n\\nerror:  no   native form\\n')\n    sys.exit(3)\n"}
# The build writes an image (a script) and exits 0; IMAGES are the images of the run cases.
IMAGE = ("import pathlib, sys\nif sys.argv[1] == 'build':\n    out = pathlib.Path(sys.argv[-1])\n"
         "    out.write_text({image!r})\n    out.chmod(0o755)\n")
IMAGES = {"run-hup": "import os, signal\nsignal.signal(signal.SIGHUP, signal.SIG_DFL)\nos.kill(os.getpid(), signal.SIGHUP)\n",
          "run-hang": "while True:\n    pass\n",  # ends inside the check and build limits, not in the run limit
          "run-print": "print('x\\\\y\\tz')\n", "run-255": "raise SystemExit(255)\n",
          "run-bytes": "import sys\nsys.stdout.buffer.write(b'\\xff\\n')\n"}  # a stdout that is not UTF-8
WORK, LOW = CpuBudget(30), CpuBudget(1)
LIMITS = {"hang": (LOW, WORK, WORK), "bhang": (WORK, LOW, WORK), "run-hang": (WORK, WORK, LOW),
          "slow": (CpuBudget(1),) * 3}  # check, build, run


def _safe(fn, *args):
    """fn(*args), or the name of the exception it raised: a crash of the code under test is a red self-test case."""
    try:
        return fn(*args)
    except Exception as error:
        return f"raised {type(error).__name__}: {error}"


def _ratchet_cases(root: pathlib.Path) -> list[tuple[bool, str]]:
    """The ratchet on a planted history of gaps.tsv: counts 3, 2, deleted, 2, 3 (with `#` lines: the newest version is
    above an older one), flat.tsv: 3 each time; a shallow clone of it, a repo with no commit and a folder with no git."""
    repo, rel = root / "history", "gaps.tsv"
    repo.mkdir()
    ok = _git(repo, "init", "-q")[0] == 0
    for k, n in enumerate((3, 2, 0, 2, 3)):  # 0: a commit that deletes the file
        for name, m, tag in (("flat.tsv", 3, f"f{k}"), (rel, n, "g")):  # flat.tsv: other gaps, the same count
            lines = ["# a", "# b", "\t".join(GAP_FIELDS)] + [f"plant/{tag}{i}\tloose\tcheck accepts" for i in range(m)]
            if m:
                (repo / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        ok = ok and _git(repo, "add", "flat.tsv")[0] == 0
        ok = ok and _git(repo, "add", rel)[0] == 0 if n else ok and _git(repo, "rm", "-q", rel)[0] == 0
        ok = ok and _git(
            repo, "-c", "user.name=plant", "-c", "user.email=plant@example.invalid", "-c", "commit.gpgsign=false",
            "-c", "core.hooksPath=/dev/null", "commit", "-q", "--no-verify", "-m", f"plant {n}")[0] == 0
    (root / "no-git").mkdir()
    ok = ok and _git(root, "clone", "-q", "--depth", "1", f"file://{repo}", "shallow")[0] == 0
    ok = ok and _git(root, "init", "-q", "empty")[0] == 0
    return [(ok and _safe(ratchet_error, repo, rel, 2) == "", "a gap count not above any committed count passes the ratchet "
             "(a commit that deleted the list gives no count)"),
            (ok and _safe(ratchet_error, repo, rel, 3) != "", "the gap count of the newest committed version is refused when "
             "an older version is below it (`#` lines and the header are not gaps)"),
            (ok and _safe(ratchet_error, repo, "flat.tsv", 3) == "",
             "the same count passes when no committed version is below it"),
            (ok and _safe(ratchet_error, repo, "never.tsv", 9) == "", "a list with no committed version has no committed count"),
            (ok and _safe(ratchet_error, root / "shallow", rel, 1) != "", "the ratchet is refused in a shallow clone"),
            (ok and "git log" in _safe(ratchet_error, root / "empty", rel, 0), "the ratchet is refused when git log fails"),
            (_safe(ratchet_error, root / "no-git", rel, 0) != "", "the ratchet is refused with no git history")]


def _later_cases(root: pathlib.Path) -> list[tuple[bool, str]]:
    """The ratchet of the class LATER on a planted history: a version with 2 gaps and none of the class, then one row of it,
    then none; and on a branch from before the class, joined behind the row."""
    repo, rel, ident = root / "later", "gaps.tsv", ("-c", "user.name=plant", "-c", "user.email=plant@example.invalid")
    repo.mkdir()
    ok = _git(repo, "init", "-q", "-b", "main")[0] == 0

    def commit(gaps: int, late: int) -> bool:
        lines = ["\t".join(GAP_FIELDS)] + [f"plant/g{i}\tloose\tcheck accepts" for i in range(gaps)]
        lines += [f"plant/l{i}\t{LATER}\tcheck warns" for i in range(late)]
        (repo / rel).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return _git(repo, "add", rel)[0] == 0 and _git(
            repo, *ident, "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", "commit", "-q", "--no-verify",
            "-m", f"plant {gaps} {late}")[0] == 0

    ok = ok and commit(2, 0) and _git(repo, "branch", "side")[0] == 0 and commit(2, 1)
    first = [_safe(ratchet_error, repo, rel, n, late) for n, late in ((2, False), (3, False), (1, True), (LATER_MOST + 1, True))]
    # a side branch that never had the class changes the list later, and is joined
    ok = ok and _git(repo, "checkout", "-q", "side")[0] == 0 and commit(3, 0) and _git(repo, "checkout", "-q", "main")[0] == 0
    ok = ok and _git(repo, *ident, "-c", "commit.gpgsign=false", "merge", "-q", "-s", "ours", "-m", "join", "side")[0] == 0
    joined = _safe(ratchet_error, repo, rel, 1, True)
    ok = ok and commit(2, 0)
    return [(ok and first[0] == "" and first[1] != "" and first[2] == "", "a row of the class later is not counted with the "
             "other gaps, and one more of the others is still refused"),
            (ok and "at most" in first[3], "one row too many of the class later is refused"),
            (ok and joined == "", "a branch from before the class later says nothing of its count"),
            (ok and _safe(ratchet_error, repo, rel, 1, True) != "", "a row of the class later that is gone does not come back")]


def _exit_path_cases(root: pathlib.Path, mindc: pathlib.Path, workers: int, rows: list[str],
                     gap_line: str) -> list[tuple[bool, str]]:
    """Run this script as a child on a planted corpus in its own git history and read its exit status."""
    repo = root / "exit-path"
    shutil.copytree(root / "plant", repo / "plant")
    head = "\t".join(ROW_FIELDS)
    status = root / "exit-path-status.md"

    def plant(rows_txt: list[str], gaps_txt: list[str]) -> None:
        (repo / "ROWS.tsv").write_text("\n".join([head, *rows_txt]) + "\n", encoding="utf-8")
        (repo / "KNOWN_GAPS.tsv").write_text("\n".join(["\t".join(GAP_FIELDS), *gaps_txt]) + "\n", encoding="utf-8")
        status.write_text(render_status(load_rows(repo), load_gaps(repo)[0]), encoding="utf-8")

    plant(rows, [gap_line])
    ok = _git(repo, "init", "-q")[0] == 0 and _git(repo, "add", ".")[0] == 0 and _git(
        repo, "-c", "user.name=plant", "-c", "user.email=plant@example.invalid", "-c", "commit.gpgsign=false",
        "-c", "core.hooksPath=/dev/null", "commit", "-q", "--no-verify", "-m", "plant")[0] == 0

    def child(*extra: str, tool: pathlib.Path = mindc, python: str = sys.executable) -> tuple[int | str, str]:
        argv = [str(python), "-I", str(HERE / "lang_conformance_gate.py"), "--corpus", str(repo),
                "--status", str(status), "--workers", str(workers), *extra]
        env = dict(os.environ, MINDC_BIN=str(tool))
        try:
            p = start_child(argv, None, capture_output=True, stdin=subprocess.DEVNULL, env=env, timeout=600)
        except subprocess.TimeoutExpired:
            return "timeout", ""
        return p.returncode, (p.stdout or b"").decode("utf-8", "replace") + (p.stderr or b"").decode("utf-8", "replace")

    results = []

    def case(label: str, want_rc: int, want_text: str) -> None:
        rc, text = child()
        results.append((ok and rc == want_rc and want_text in text, f"gate run exits {want_rc}: {label}"))

    case("differences equal to the list", 0, "[PASS] plant/gap: listed conformance-gap")
    rc, text = child(tool=root / "no-such-compiler")
    results.append((ok and rc == 1 and "no compiler" in text, "gate run exits 1: no compiler"))
    longpy = root / ("p" * 200) / ("y" * 80)  # the "#!" line of the probe image is then over the exec limit (255)
    longpy.parent.mkdir()
    longpy.symlink_to(sys.executable)
    rc, text = child(python=longpy)
    results.append((ok and rc == 1 and "core limit start check" in text, "gate run exits 1: the core limit check fails"))
    want = status.read_text(encoding="utf-8")
    status.write_text("old\n", encoding="utf-8")
    rc, _ = child("--write-status")
    results.append((rc == 0 and status.read_text(encoding="utf-8") == want, "--write-status exits 0 and writes the table"))
    (repo / "ROWS.tsv").write_text("\n".join([head, *rows, "plant/none\taccept\taccept\t-\t-\t-\tp\tp"]) + "\n",
                                   encoding="utf-8")
    rc, text = child("--write-status")
    results.append((rc == 1 and text.startswith("error: ROWS.tsv: row plant/none names no program"),
                    "--write-status exits 1 on a corpus it refuses"))
    plant(rows, [])
    case("a new difference", 1, "[FAIL] plant/gap: new difference")
    plant(rows, ["plant/none\tloose\tcheck accepts"])
    case("a listed gap that names no row", 1, "[FAIL] plant/none: listed gap names no row")
    plant(rows, [gap_line, "plant/accept\tloose\tcheck accepts"])
    case("a gap count above the committed count", 1, "the count may never grow")
    plant(rows, [gap_line])
    status.write_text(status.read_text(encoding="utf-8").replace("| 3 |", "| 4 |", 1), encoding="utf-8")
    case("a stale status table", 1, "is stale")
    plant(rows, [gap_line])
    (repo / "plant" / "extra.mind").write_text(PLANTS["accept"], encoding="utf-8")
    case("a program with no row", 1, "FAIL  corpus: ROWS.tsv: programs with no row: plant/extra")
    (repo / "plant" / "extra.mind").unlink()
    for gaps_txt, want_rc, label in (([], 1, "a new difference is never added"),
                                     (["plant/accept\tloose\tcheck accepts"], 1, "a closed gap is dropped"),
                                     (["plant/gap\tconformance-gap\tstale"], 0, "a changed key is updated")):
        plant(rows, gaps_txt)
        rc, _ = child("--write-gaps")
        listed = [ln for ln in (repo / "KNOWN_GAPS.tsv").read_text(encoding="utf-8").splitlines()
                  if ln and not ln.startswith("#")][1:]
        results.append((ok and rc == want_rc and listed == ([gap_line] if want_rc == 0 else []),
                        f"--write-gaps exits {want_rc}: {label}"))
    return results
