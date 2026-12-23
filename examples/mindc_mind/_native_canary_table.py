"""The table side of the native canary gate: the constants, the loader of NATIVE_CANARIES.tsv, the fixture inventory, the
reference hashes, the text of a row's program and the history ratchets of the table and of the closed list. A part of
native_canary_gate.py, moved unchanged out of it to keep each file under 400 lines."""
from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import re

from lang_conformance_gate import CorpusError, _git, _tsv  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]

FIXTURES = REPO / "tests" / "cross_substrate_identity"
DRIVERS = REPO / "tests" / "native_canaries"
DATA = HERE / "testdata" / "native_canaries"
TABLE = DATA / "NATIVE_CANARIES.tsv"
NOTES = DATA / "SOURCE_NOTES.tsv"
STRING_NOTES = DATA / "SOURCE_NOTES_STRING.tsv"  # closed list, a sibling of the --notes file
UNIT_NOTES = DATA / "SOURCE_NOTES_UNIT.tsv"  # a second closed list beside it
CLOSED_LISTS = (("String", STRING_NOTES), ("unit", UNIT_NOTES))
CORPUS = REPO / "tests" / "lang_conformance"
FIELDS = ("id", "status", "source", "fns", "driver", "key", "image_sha256", "seed_sha256")
STATUSES = ("gated", "refused")
SUBSTRATES = ("avx2", "neon")
HELPERS = "xsi_native_helpers.mind"
BUILDS = 3
RUNS = 16  # DETERMINISM_RUNS of tests/cross_substrate_identity.rs
TIMEOUTS = {"build": 300, "run": 60}
NOTE_CLASS, NOTE_KEY = "source-note", "n_type 2"
HEX64 = re.compile(r"[0-9a-f]{64}")
IMPORT = re.compile(r"^import [A-Za-z0-9_.]+;[ \t]*$", re.M)


@dataclasses.dataclass(frozen=True)
class Ctx:
    """Where one run reads its inputs; the self-test plants its own."""
    mindc: pathlib.Path
    repo: pathlib.Path = REPO
    fixtures: pathlib.Path = FIXTURES
    drivers: pathlib.Path = DRIVERS
    seed: str = ""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_table(path: pathlib.Path) -> list[dict]:
    rows, seen = _tsv(path, FIELDS), set()
    for r in rows:
        rid = r["id"]
        if rid in seen:
            raise CorpusError(f"{path.name}: row {rid} is given twice")
        seen.add(rid)
        if r["status"] not in STATUSES:
            raise CorpusError(f"{path.name}: row {rid}: status is one of {', '.join(STATUSES)}")
        if r["fns"] != "*" and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(,[A-Za-z_][A-Za-z0-9_]*)*", r["fns"]):
            raise CorpusError(f"{path.name}: row {rid}: fns is * or a comma list of function names")
        pinned = HEX64.fullmatch(r["image_sha256"]) and HEX64.fullmatch(r["seed_sha256"])
        if r["status"] == "gated" and (r["key"] != "-" or not pinned or r["driver"] == "-"):
            raise CorpusError(f"{path.name}: row {rid}: a gated row has a driver, key -, an image and a seed sha256")
        if r["status"] == "refused" and (r["key"] in ("", "-") or r["image_sha256"] != "-" or r["seed_sha256"] != "-"):
            raise CorpusError(f"{path.name}: row {rid}: a refused row has a key and image and seed -")
    return rows


def inventory_error(fixtures: pathlib.Path, rows: list[dict]) -> str:
    """'' when the rows name exactly the fixture folders (each with a reference_hashes.toml), else why not."""
    folders = {p.parent.name for p in fixtures.glob("*/reference_hashes.toml")}
    ids = {r["id"] for r in rows}
    if not folders:
        return f"no fixture folder under {fixtures}"
    if folders != ids:
        return f"fixtures with no row: {sorted(folders - ids)}; rows with no fixture: {sorted(ids - folders)}"
    return ""


def reference(fixtures: pathlib.Path, rid: str) -> tuple[str | None, str]:
    """(sha, '') from the `<substrate> = "<sha>"` lines (the rule of reference_hash() in the Rust gate)."""
    path = fixtures / rid / "reference_hashes.toml"
    if not path.is_file():
        return None, f"{path} is missing"
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            found.setdefault(k.strip(), v.strip().strip('"'))
    got = [found.get(s) for s in SUBSTRATES]
    if not all(g and HEX64.fullmatch(g) for g in got):
        return None, f"{path.name} has no sha256 line for each of {', '.join(SUBSTRATES)}"
    if len(set(got)) != 1:
        return None, f"{path.name}: avx2 {got[0][:12]} != neon {got[1][:12]}"
    return got[0], ""


def _rust_string(text: str, name: str) -> str:
    raw = re.search(r'const %s: &str = r#"\n(.*?)\n"#;' % re.escape(name), text, re.S)
    if raw:
        return raw.group(1) + "\n"
    lit = re.search(r'const %s: &str = "((?:[^"\\]|\\.)*)";' % re.escape(name), text, re.S)
    if not lit:
        raise CorpusError(f"no string constant {name}")
    body = re.sub(r"\\\n\s*", "", lit.group(1))  # a line continuation drops the newline and the indent
    esc = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}
    return re.sub(r"\\(x[0-9a-fA-F]{2}|.)", lambda m: chr(int(m.group(1)[1:], 16)) if m.group(1)[0] == "x"
                  else esc[m.group(1)], body)


def source_text(repo: pathlib.Path, spec: str) -> str:
    """The text of `path` or of the string constant `path#NAME` of a Rust file."""
    rel, _, name = spec.partition("#")
    path = repo / rel
    if not path.is_file():
        raise CorpusError(f"source {rel} is missing")
    text = path.read_text(encoding="utf-8")
    return _rust_string(text, name) if name else text


def fn_text(src: str, name: str) -> str:
    """The text of one top-level fn: from its line to the next top-level fn or `//` line."""
    out, on = [], False
    for ln in src.split("\n"):
        if re.match(r"^(pub )?fn %s\(" % re.escape(name), ln):
            on = True
        elif on and (re.match(r"^(pub )?fn ", ln) or ln.startswith("//")):
            break
        if on:
            out.append(ln)
    if not out:
        raise CorpusError(f"no top-level fn {name}")
    return "\n".join(out).rstrip() + "\n"



def _versions(path: pathlib.Path) -> tuple[str, list[str]]:
    """('', texts of every committed version of `path`) or (why not, [])."""
    rc, shallow = _git(path.parent, "rev-parse", "--is-shallow-repository")
    if rc != 0 or shallow.strip() != "false":
        return "the ratchet needs the full git history of this tree (no git checkout, or a shallow one)", []
    rc, log = _git(path.parent, "log", "--format=%H", "--", path.name)
    if rc != 0:
        return f"git log of {path.name} gave exit {rc}", []
    texts = []
    for rev in log.split():
        rc, text = _git(path.parent, "show", f"{rev}:./{path.name}")
        if rc == 0:  # a commit that deleted the file has no version
            texts.append(text)
    return "", texts


def gated_history_error(path: pathlib.Path, rows: list[dict]) -> str:
    """'' when every fixture gated in a committed version of the table is gated now, else why not."""
    why, texts = _versions(path)
    if why:
        return why
    now = {r["id"] for r in rows if r["status"] == "gated"}
    ever = set()
    for text in texts:
        lines = [ln.split("\t") for ln in text.splitlines() if ln and not ln.startswith("#")]
        ever |= {c[0] for c in lines[1:] if len(c) == len(FIELDS) and c[1] == "gated"}
    lost = sorted(ever - now)
    return f"gated in a committed version and not gated now: {', '.join(lost)}" if lost else ""


def closed_list_error(path: pathlib.Path, ids: set[str]) -> str:
    """'' when each id is a row of every committed version of the list `path` (a row may only leave), else why not."""
    why, texts = _versions(path)
    if why:
        return why
    new = sorted(i for i in ids if any(i not in {ln.split("\t")[0] for ln in t.splitlines()} for t in texts))
    return f"{', '.join(new)}: not a row of every committed version: the list is closed" if new else ""
