"""The table side of the native canary gate: the constants, the loader of NATIVE_CANARIES.tsv, the fixture inventory, the
reference hashes, the text of a row's program and the history ratchets of the table and of the closed list. A part of
native_canary_gate.py, kept apart from it so that each file stays under 400 lines. The last part reads the gated programs
and holds CONSTRUCTS.tsv: each construct that the native backend builds is used by a gated canary or named with a reason."""
from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import re
import struct
import tempfile

from _lang_conformance_corpus import Program
from lang_conformance_gate import CorpusError, _git, _tsv  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]

FIXTURES = REPO / "tests" / "cross_substrate_identity"
DRIVERS = REPO / "tests" / "native_canaries"
DATA = HERE / "testdata" / "native_canaries"
TABLE = DATA / "NATIVE_CANARIES.tsv"
NOTES = DATA / "SOURCE_NOTES_CLASS.tsv"
STRING_NOTES = DATA / "SOURCE_NOTES_STRING.tsv"  # closed list, a sibling of the --notes file
UNIT_NOTES = DATA / "SOURCE_NOTES_UNIT.tsv"  # a second closed list beside it
CONST_NOTES = DATA / "SOURCE_NOTES_CONST.tsv"  # a third one
CLOSED_LISTS = (("String", STRING_NOTES), ("unit", UNIT_NOTES), ("constant", CONST_NOTES),
                ("0.10.9", DATA / "SOURCE_NOTES_0109.tsv"))  # a fourth: the forms of that release
BASELINE, REBLESS = "REFERENCE_BASELINE.tsv", "REFERENCE_REBLESS.tsv"  # native-only references, siblings of it too
CONSTRUCTS = DATA / "CONSTRUCTS.tsv"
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


def fixture_roots(fixtures: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The fixtures of the MLIR suite, then the native-only ones beside them (an absent root holds none)."""
    return fixtures, fixtures.parent / "native_canaries" / "fixtures"


def inventory_error(fixtures: pathlib.Path, rows: list[dict]) -> str:
    """'' when the rows name exactly the fixture folders (each with a reference_hashes.toml), else why not."""
    found = [p.parent.name for root in fixture_roots(fixtures) for p in root.glob("*/reference_hashes.toml")]
    folders = set(found)
    if len(found) != len(folders):
        return f"fixtures in both roots: {sorted(i for i in folders if found.count(i) > 1)}"
    bare = sorted(p.parent.name for p in fixture_roots(fixtures)[1].glob("*/reference_hashes.toml")
                  if not (m := p.parent / "manifest.toml").is_file()
                  or f'name = "{p.parent.name}"' not in m.read_text(encoding="utf-8"))
    if bare:
        return f"native-only fixtures with no manifest.toml of their name: {bare}"
    ids = {r["id"] for r in rows}
    if not folders:
        return f"no fixture folder under {fixtures}"
    if folders != ids:
        return f"fixtures with no row: {sorted(folders - ids)}; rows with no fixture: {sorted(ids - folders)}"
    return ""


def reference(fixtures: pathlib.Path, rid: str) -> tuple[str | None, str]:
    """(sha, '') from the `<substrate> = "<sha>"` lines (the rule of reference_hash() in the Rust gate)."""
    paths = [root / rid / "reference_hashes.toml" for root in fixture_roots(fixtures)]
    path = next((p for p in paths if p.is_file()), paths[0])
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
        return None, f"{path.name}: avx2 {got[0]} != neon {got[1]}"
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


def _by_id(text: str) -> dict[str, list[str]]:
    return {c[0]: c for c in (ln.split("\t") for ln in text.splitlines() if ln and not ln.startswith("#"))}


def reference_guard_error(fixtures: pathlib.Path, data: pathlib.Path, states: dict[str, str] | None = None) -> str:
    """'' when each native-only reference file is the one of its BASELINE row (id, sha256 of reference_hashes.toml), or has
    a REBLESS row (id, source, old sha, new sha, reason), the form of the identity re-bless rows. A BASELINE row never
    changes once a commit holds it, so a changed kernel with a changed reference is red without an approval row. `states`
    receives the state of each reference: approved (a valid approval row) or proposed (no row, the file says PROPOSED)."""
    second = fixture_roots(fixtures)[1]
    ids = sorted(p.parent.name for p in second.glob("*/reference_hashes.toml"))
    if not ids:
        return ""
    if not (data / BASELINE).is_file():
        return f"no {BASELINE} in {data}"
    base = _by_id((data / BASELINE).read_text(encoding="utf-8"))
    again = _by_id((data / REBLESS).read_text(encoding="utf-8")) if (data / REBLESS).is_file() else {}
    why, texts = _versions(data / BASELINE)
    if why:
        return why
    for old in map(_by_id, texts):
        moved = sorted(i for i in old if i in base and base[i][1] != old[i][1])
        if moved:
            return f"{moved[0]}: its {BASELINE} row differs from a committed one: a change goes into {REBLESS}"
    for rid in ids:
        if rid not in base:
            return f"{rid}: no row in {BASELINE}"
        now, row = sha((second / rid / "reference_hashes.toml").read_bytes()), again.get(rid, [])
        approved = len(row) == 5 and row[2] == base[rid][1] and row[3] == now and row[4].strip()
        if now != base[rid][1] and not approved:
            return f"{rid}: reference_hashes.toml changed with no approval row in {REBLESS}"
        says = "PROPOSED" in (second / rid / "reference_hashes.toml").read_text(encoding="utf-8")
        if says == bool(approved):
            return f"{rid}: reference_hashes.toml {'says' if says else 'does not say'} PROPOSED and has {'an' if approved else 'no'} approval row"
        if states is not None:
            states[rid] = "approved" if approved else "proposed"
    return ""


def reference_state(fixtures: pathlib.Path, data: pathlib.Path) -> str:
    """What is true now: a native-only reference is approved when the guard accepts its approval row, else proposed."""
    states: dict[str, str] = {}
    why = reference_guard_error(fixtures, data, states)
    proposed = sorted(i for i, s in states.items() if s == "proposed")
    if why:
        return "state not known, the approval guard found a fault"
    return (f"{len(states) - len(proposed)} approved with an approval row, {len(proposed)} proposed and NOT approved"
            + (f" ({', '.join(proposed)})" if proposed else ""))


def release_verdict(fixtures: pathlib.Path, data: pathlib.Path) -> tuple[bool, str]:
    """The rule of the release path alone: every native-only reference is approved. The normal run only prints the state."""
    state = reference_state(fixtures, data)
    return re.match(r"[1-9]\d* approved with an approval row, 0 proposed", state) is not None, f"release: native-only references: {state}"


def note_types(image: bytes) -> list[int] | None:
    """The n_type of each MIND note of an ELF64 little-endian image, None when it is not one."""
    if image[:4] != b"\x7fELF" or image[4:6] != b"\x02\x01" or len(image) < 64:
        return None
    phoff, = struct.unpack_from("<Q", image, 32)
    phentsize, phnum = struct.unpack_from("<HH", image, 54)
    types = []
    for k in range(phnum):
        at = phoff + k * phentsize
        if at + 56 > len(image):
            return None
        p_type, = struct.unpack_from("<I", image, at)
        off, = struct.unpack_from("<Q", image, at + 8)
        size, = struct.unpack_from("<Q", image, at + 32)
        if p_type != 4:  # PT_NOTE
            continue
        pos, end = off, off + size
        while pos + 12 <= end <= len(image):
            namesz, descsz, n_type = struct.unpack_from("<III", image, pos)
            name = image[pos + 12:pos + 12 + namesz]
            if name == b"MIND\x00":
                types.append(n_type)
            pos += 12 + (namesz + 3) // 4 * 4 + (descsz + 3) // 4 * 4
    return types


# ---- the constructs: what the gated programs use, what the emitter builds, and the table between them ----
EMITTER = {"admit": "src/ir/native_lane_profile/admit.rs", "types": "src/ir/native_lane_profile/types.rs",
           "main": "examples/mindc_mind/main.mind", "ast": "examples/mindc_mind/nb_ast.mind",
           "std": "examples/mindc_mind/testdata/stdlib_manifest.txt"}


def _arms(text: str, indent: int, head: str) -> list[tuple[str, str]]:
    """(pattern with its guard, body) of each match arm at `indent` that starts with `head` and does not only refuse."""
    arms = re.findall(rf"^ {{{indent}}}({head}(?:.|\n)*?) => ((?:.|\n)*?)(?=^ {{{indent}}}\S|^ {{{indent - 4}}}\}}|\Z)", text, re.M)
    return [(p, b) for p, b in arms if not re.match(r"reject\(|Err\(", b)]


def _type_names(arms: list[tuple[str, str]]) -> set[str]:
    """The types of the arms: a Named type gives each name that its guard holds (`==` or `matches!`)."""
    return {n for p, _ in arms for n in set(re.findall(r"TypeAnn::(\w+)", p)) - {"Named"} | set(re.findall(r'"(\w+)"', p))
            } | {"Named" for p, _ in arms if "Named" in p and '"' not in p}


def _tags(text: dict[str, str], fn: str) -> set[str]:
    """The AST tags that `fn` of main.mind names, and those of each helper that receives its kind variable `k`."""
    src = text["main"] + text["ast"]
    body = text["main"].split(f"\npub fn {fn}(")[1].split("\n}\n")[0]
    out = set(re.findall(r"\bast_(\w+)\(\)", body))
    for helper in set(re.findall(r"\b(\w+)\((?:[^()]*,\s*)?k(?:\s*,[^()]*)?\)", body)):
        found = re.search(rf"^(?:pub )?fn {helper}\((?:.|\n)*?^}}", src, re.M)
        out |= (set(re.findall(r"\bast_(\w+)\(\)", found[0])) if found else set()) or {helper}
    return out


def emitter_constructs(text: dict[str, str]) -> set[str]:
    """What the native backend builds: the host admission of the native lane, and the dispatch of the MIND emitter."""
    walk, items = text["admit"].split("fn node_kind(")[1].split("/// User functions and")[0], text["admit"].split("let checked:")[1]
    rows = text["types"].split("fn intrinsic_signature(")[1].split("pub(super) fn equal(")[0]
    types = text["types"].split("fn scalar(")[1].split("\n}\n")[0]
    out = {f"node:{n}" for part in (walk, items) for pattern, _ in _arms(part, 12, "Node::")
           for n in re.findall(r"(?:Node|Literal)::(\w+)", pattern)} - {"node:Lit"}
    out |= {f"type:{n}" for n in _type_names(_arms(types, 8, "TypeAnn::"))}
    out |= {f"cast:{n}" for n in _type_names(_arms(walk, 20, "TypeAnn::"))}
    out |= {f"call:{n}" for n in re.findall(r'"(\w+)"(?=\s*(?:\||=>|if\b))', rows)} | {f"op:{n}" for n in re.findall(r"fn op_(\w+)\(", text["ast"])}
    for fn in ("nb_expr", "nb_stmt"):
        out |= {f"tag:{n}" for n in _tags(text, fn)}
    return out | {f"std:{ln.split()[0]}" for ln in text["std"].splitlines() if re.match(r"\w+\s+seed\s", ln)}


def construct_errors(repo: pathlib.Path, path: pathlib.Path, programs: dict[str, str], text: dict[str, str]) -> tuple[list, dict]:
    """(faults, rows by construct) of CONSTRUCTS.tsv against the gated `programs` and the emitter sources `text`."""
    used, rows = {i: Program(t).used for i, t in programs.items()}, {}
    for r in _tsv(path, ("construct", "status", "canary", "proof", "reason")):
        rows.setdefault(r["construct"], []).append(r)
    built, bad = emitter_constructs(text), [f"{c}: given twice" for c, rs in rows.items() if len(rs) > 1]
    bad += [f"{c}: the native backend builds it and the table does not name it" for c in sorted(built - set(rows))]
    bad += [f"{c}: a row of nothing that the native backend builds" for c in rows if not c.startswith("form:") and c not in built]
    proved = set()
    for c, (r, *_) in rows.items():
        proof = r["proof"].split(", ")
        if r["status"] == "canary":
            proved |= set(proof)
            bad += [f"{c}: the canary {r['canary']} does not use `{f}`" for f in proof if f not in used.get(r["canary"], ())]
        elif r["status"] != "named" or not r["reason"].strip("- ") or not (repo / r["proof"]).is_file():
            bad.append(f"{c}: a row is canary, or named with a file that exists and a reason")
        elif c.split(":")[1] not in (repo / r["proof"]).read_text(encoding="utf-8"):
            bad.append(f"{c}: {r['proof']} does not hold it")
    loose = {f: i for i, forms in used.items() for f in forms - proved}
    return bad + [f"`{f}` in the canary {i}: no row has it as proof" for f, i in sorted(loose.items())], rows


def emitter_sources(repo: pathlib.Path) -> dict[str, str]:
    return {k: (repo / rel).read_text(encoding="utf-8") for k, rel in EMITTER.items()}


def construct_text(bad: list[str], rows: dict[str, list[dict]]) -> str:
    held = sum(r[0]["status"] == "canary" for r in rows.values())
    gaps = [f"{c} ({r[0]['reason']})" for c, r in rows.items() if r[0]["reason"].startswith("not covered: ")]
    return (f"constructs: {len(rows)} rows, {held} used by a gated canary, {len(rows) - held} named with a reason"
            + "".join(f"; {gap}" for gap in gaps)
            + (f" ({len(bad)} faults: {'; '.join(bad)})" if bad else ""))


def construct_cases(repo: pathlib.Path, programs: dict[str, str]) -> list[tuple[bool, str]]:
    """The self-test of the construct table: a canary, a row and an emitter source, each changed alone."""
    text, table = emitter_sources(repo), CONSTRUCTS.read_text(encoding="utf-8")

    def red(label: str, want: str, prog: dict | None = None, src: dict | None = None, drop: str = "") -> tuple[bool, str]:
        with tempfile.TemporaryDirectory(prefix="native-canary-constructs-") as tmp:
            path = pathlib.Path(tmp) / CONSTRUCTS.name
            path.write_text("".join(ln for ln in table.splitlines(True) if not drop or not ln.startswith(drop)), encoding="utf-8")
            bad = construct_errors(repo, path, {**programs, **(prog or {})}, {**text, **(src or {})})[0]
        return (any(want in b for b in bad) if want else not bad), f"constructs: {label}" + ("" if want in str(bad) else f": {bad}")

    name, one = "native-bool-logic", programs["native-bool-logic"]
    arm, tag, row = "            Node::While { cond, body, .. } => {", "== ast_while()", '"__mind_free" |'
    ty = "        TypeAnn::ScalarI64 => Ok(Ty::I64),\n"
    return [red("the table, the canaries and the emitter agree", ""),
            red("a canary that lost its last `!` is red", f"{name} does not use `! i64`", {name: re.sub(r"!(?=[(!])", "", one) + "// !(a < b)\n"}),
            red("a construct only in a function that main does not reach is red", f"{name} does not use `! i64`",
                {name: one.replace("bl_not(20 + zero, zero)", "zero")}),
            red("a table that lost a node row is red", "node:Not: the native backend builds it", drop="node:Not\t"),
            red("a table that lost a form row is red", "no row has it as proof", drop="form:else if\t"),
            red("a new node of the admission is red", "node:Plant: the native", src={"admit": text["admit"].replace(
                arm, "            Node::Plant { .. } => Ok(Ty::I64),\n" + arm)}),
            red("a new tag of the emitter is red", "tag:plant: the native", src={"main": text["main"].replace(tag, tag + " || k == ast_plant()")}),
            red("a new intrinsic is red", "call:__mind_plant: the native", src={"types": text["types"].replace(row, '"__mind_plant" | ' + row)}),
            *(red(f"a new type is red ({how})", "type:Plant: the native", src={"types": text["types"].replace(ty, new)}) for how, new in (
                ("or-pattern", ty.replace("TypeAnn::", "TypeAnn::Plant | TypeAnn::", 1)), ("block body", ty + "        TypeAnn::Plant => {\n            Ok(Ty::I64)\n        }\n"),
                ("matches! guard", ty + '        TypeAnn::Named(name) if matches!(name.as_str(), "Plant") => Ok(Ty::I64),\n'))),
            red("a new intrinsic with no prefix is red", "call:plant: the native", src={"types": text["types"].replace(row, '"plant" | ' + row)}),
            red("a new tag that a helper tests is red", "tag:nb_is_plant: the native", src={"main": text["main"].replace(
                "\npub fn nb_expr(", "\npub fn nb_expr(\n    nb_is_plant(k)", 1)}),
            ("form:if with a value (not covered: a value-if that writes)" in construct_text([], construct_errors(repo, CONSTRUCTS, programs, text)[1]),
             "constructs: the printed line names what is not covered"),
            red("a new operator is red", "op:plant: the native", src={"ast": text["ast"] + "pub fn op_plant() -> i64 {\n"}),
            red("a new seed module is red", "std:plant: the native", src={"std": text["std"] + "plant\tseed\tbundled\n"})]


def note_elf(*types: int) -> bytes:
    """A minimal ELF64 header with one PT_NOTE that holds one MIND note per n_type."""
    notes = b"".join(struct.pack("<III", 5, 32, t) + b"MIND\x00\x00\x00\x00" + bytes(32) for t in types)
    ehdr = b"\x7fELF\x02\x01\x01" + bytes(9) + struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0, 64, 0, 0, 64, 56, 1, 0, 0, 0)
    return ehdr + struct.pack("<IIQQQQQQ", 4, 4, 120, 0, 0, len(notes), len(notes), 4) + notes
