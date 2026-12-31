#!/usr/bin/env python3
# 0.10.10: in MIND, with the lexer of arch-mind.
"""Parts of scripts/arch_gate.sh: the third look, and two rules that this release has of its own.

The gate asks the two rules, depth and purity, in the place of "no worse than the base". They stand in
.arch-mind/release_rules.tsv, one row each, the fields with a tab between them:

  depth      LIMIT                 the most modules on one import chain
  purity     VERSION FLOOR LATER   the floor up to VERSION, and the floor of each later version
  new-float  PATH TEST             a module that uses floats and that the last release does not have;
                                   TEST gives its bits on each target of the job build_test
  new-os     PATH CALLS            such a module that calls the system, with exactly these calls
  was-pure   PATH SIGNATURE        a module that is pure in the last release; exactly this function
                                   of it uses a float. One row at most, and it ends with VERSION

A module that is pure on the base stays pure and a new module is pure, but for these rows. Each row
has to be true of the tree, so a row that nobody needs is red. The numbers can only get stricter.
"""

import re
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

RULES = ".arch-mind/release_rules.tsv"
KINDS = ("new-float", "new-os", "was-pure")
# A test with one of these words in a condition does not run on each target of build_test.
ONE_TARGET = ("mlir-build", "unix", "windows", "target_", "ignore")
CONDITION = re.compile(r"#!?\[(?:cfg|ignore)\b.*?\]\s*$|\bcfg!\([^)]*\)", re.M | re.S)

Version = tuple[int, int, int]


@dataclass(frozen=True)
class Rules:
    depth: int
    until: Version
    floor: int
    later: int
    rows: dict[str, dict[str, str]]


@dataclass(frozen=True)
class Tree:
    root: Path
    paths: frozenset[str]
    reasons: dict[str, frozenset[str]]  # of each impure module: float, os-call
    floats: dict[str, tuple[str, ...]]  # the functions of a module that use a float
    calls: dict[str, tuple[str, ...]]  # the calls of the system of a module


def version_of(text: str) -> Version:
    found = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.]+)?", text)
    if not found:
        raise ValueError(f"{text!r} is no version")
    major, minor, patch = (int(part) for part in found.groups())
    return major, minor, patch


def shown(version: Version) -> str:
    return ".".join(str(part) for part in version)


def read_rules(path: Path) -> Rules:
    numbers: dict[str, list[str]] = {}
    rows: dict[str, dict[str, str]] = {kind: {} for kind in KINDS}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        kind, *fields = line.split("\t")
        if kind in KINDS and len(fields) == 2 and fields[0] not in rows[kind]:
            rows[kind][fields[0]] = fields[1]
        elif (kind, len(fields)) in (("depth", 1), ("purity", 3)) and kind not in numbers:
            numbers[kind] = fields
        else:
            raise ValueError(f"{path}: malformed or repeated row: {line}")
    if len(rows["was-pure"]) > 1:
        raise ValueError(f"{path}: one row was-pure at most, not {len(rows['was-pure'])}")
    until, floor, later = numbers["purity"]
    return Rules(int(numbers["depth"][0]), version_of(until), int(floor), int(later), rows)


def read_tree(root: Path) -> Tree:
    """The product modules of `root` as the pinned tools of arch-mind see them."""
    import mind_reflect as mr
    import rules_engine as eng
    import summary

    rules = root / ".arch-mind/rules.mind"
    scope = mr._scope.Scope.from_entries(eng.load_scope(rules))
    doc = mr.build_document(root, scope=scope)
    real = summary.real_module_ids(doc)
    effects = tuple(eng.parse_effect_modules(rules.read_text(encoding="utf-8")))
    pure = summary.purity_analysis(doc, real, effects)
    left_out = set(pure["report"]["effect_modules_honored"])
    path = {int(m["id"]): str(m["path"]) for m in doc["modules"] if int(m["id"]) in real}
    owner = {int(s["id"]): (int(s["module_id"]), str(s["name"])) for s in doc["symbols"]}
    floats: dict[str, set[str]] = {}
    for decl in doc["decls"]:
        module, name = owner[int(decl["symbol_id"])]
        if module in path and (int(decl["f32_uses"]) or int(decl["f64_uses"])):
            floats.setdefault(path[module], set()).add(name)
    return Tree(
        root=root,
        paths=frozenset(path.values()),
        reasons={
            path[module]: frozenset(why)
            for module, why in pure["reasons"].items()
            if why and path[module] not in left_out
        },
        floats={module: tuple(sorted(names)) for module, names in floats.items()},
        calls={
            path[int(m["id"])]: tuple(m.get("os_effects", ()))
            for m in doc["modules"]
            if int(m["id"]) in real
        },
    )


def signatures(text: str, name: str) -> list[str]:
    """The heads of the functions `name` in `text`, with one space for each gap."""
    heads = re.findall(rf"^\s*(?:pub\s+)?fn\s+({re.escape(name)}\s*\([^{{]*?)\s*\{{", text, re.M)
    return [" ".join(head.split()) for head in heads]


def test_fault(root: Path, module: str, test: str) -> str:
    """Why `test` does not give the bits of `module` on more than one target, or nothing."""
    file = root / test
    if not file.is_file():
        return f"{module}: its test {test} is no file"
    lines = file.read_text(encoding="utf-8").splitlines()
    code = "\n".join(line for line in lines if not line.lstrip().startswith("//"))
    if f'"{Path(module).stem}"' not in code:
        return f"{module}: its test {test} does not name it"
    conditions = " ".join(CONDITION.findall(code))
    words = [word for word in ONE_TARGET if word in conditions]
    return f"{module}: its test {test} does not run on each target: {words}" if words else ""


def row_faults(rules: Rules, head: Tree) -> list[str]:
    """The rows that are not true of the head."""
    faults = []
    for module, test in rules.rows["new-float"].items():
        if "float" not in head.reasons.get(module, ()):
            faults.append(f"{module}: the row new-float is not needed, it uses no float")
        faults.append(test_fault(head.root, module, test))
    for module, calls in rules.rows["new-os"].items():
        found = ",".join(head.calls.get(module, ()))
        if found != calls:
            faults.append(f"{module}: its calls of the system are '{found}', the row has '{calls}'")
    for module, wanted in rules.rows["was-pure"].items():
        file = head.root / module
        text = file.read_text(encoding="utf-8") if file.is_file() else ""
        found = [s for name in head.floats.get(module, ()) for s in signatures(text, name) or [name]]
        if found != [wanted]:
            faults.append(f"{module}: the functions with a float are {found}, the row has '{wanted}'")
        if "os-call" in head.reasons.get(module, ()):
            faults.append(f"{module}: the row was-pure allows no call of the system")
    return [fault for fault in faults if fault]


def module_faults(rules: Rules, base: Tree, head: Tree) -> list[str]:
    """The modules that are impure now, not on the base, and have no row."""
    faults = []
    for module, reasons in sorted(head.reasons.items()):
        if module in base.reasons:
            continue
        if module in base.paths:
            if module not in rules.rows["was-pure"]:
                faults.append(f"{module} is pure on the base and impure now: {sorted(reasons)}")
            continue
        for reason, kind in (("float", "new-float"), ("os-call", "new-os")):
            if reason in reasons and module not in rules.rows[kind]:
                faults.append(f"{module} is new, impure by {reason} and has no row {kind}")
    return faults


def looser(base: Rules, head: Rules) -> list[str]:
    """The numbers that are less strict than those of the base."""
    faults = []
    if head.depth > base.depth:
        faults.append(f"the limit of the import chain went up from {base.depth} to {head.depth}")
    if head.until > base.until:
        faults.append(f"the end of the lower floor moved from {shown(base.until)} to {shown(head.until)}")
    for name, old, new in (("floor", base.floor, head.floor), ("later floor", base.later, head.later)):
        if new < old:
            faults.append(f"the {name} of purity went down from {old} to {new}")
    return faults


class ReleaseRules:
    """The answers for scripts/arch_gate.sh: is the rule kept, and the lines that say why not."""

    def __init__(self, head_root: Path, base_root: Path) -> None:
        self.rules = read_rules(head_root / RULES)
        manifest = tomllib.loads((head_root / "Cargo.toml").read_text(encoding="utf-8"))
        self.version = version_of(manifest["package"]["version"])
        self.head, self.base = read_tree(head_root), read_tree(base_root)
        older = base_root / RULES
        self.looser = looser(read_rules(older), self.rules) if older.is_file() else []

    def depth(self, longest: int) -> tuple[bool, list[str]]:
        """`longest` is 0 where the imports have a cycle: such a tree has no depth."""
        limit = self.rules.depth
        faults = [fault for fault in self.looser if "chain" in fault]
        if not 0 < longest <= limit:
            faults.append(f"longest import chain {longest}, limit {limit}")
        return not faults, faults or [f"longest import chain {longest}, limit {limit}: kept"]

    def purity(self, share: int, not_worse: bool) -> tuple[bool, list[str]]:
        rules, now = self.rules, shown(self.version)
        ended = self.version > rules.until
        floor = rules.later if ended else rules.floor
        faults = [fault for fault in self.looser if "chain" not in fault]
        faults += row_faults(rules, self.head) + module_faults(rules, self.base, self.head)
        if share < floor:
            faults.append(f"purity {share} is under the floor {floor} of version {now}")
        if ended and not not_worse:
            faults.append(f"purity is worse than the base, and the lower floor ended with {shown(rules.until)}")
        if ended and rules.rows["was-pure"]:
            faults.append(f"the row was-pure ended with {shown(rules.until)}, and this is {now}")
        rows = sum(len(rules.rows[kind]) for kind in KINDS)
        return not faults, faults or [f"purity {share}, floor {floor} of version {now}, {rows} rows: kept"]


def evidence(tree, only=None):
    """Evidence calls (module, function, callee), branch words, and names where they are no call."""
    import mind_reflect as mr
    import rules_engine as eng
    import summary

    calls, words, names, call_at = Counter(), Counter(), Counter(), mr._fx._calls.call_at
    for rel in mr.select_files(Path(tree), mr._scope.Scope.from_entries(eng.load_scope(Path(tree, ".arch-mind/rules.mind")))):
        if (only is None or rel in only) and summary._is_architectural(mr.module_name_for_rel(rel)[0]):
            tokens = mr._lex.lex(text := Path(tree, rel).read_text(encoding="utf-8", errors="replace"))
            words[rel] = sum(t.kind in ("id", "op") and mr.RE_DECISION.fullmatch(t.text) is not None for t in tokens)
            enums = {j for i, t in enumerate(tokens) if t.text == "enum" for j in range(i, mr._lex.matching_brace(tokens, i))}
            names.update((rel, t.text) for i, t in enumerate(tokens) if t.kind == "id" and (i in enums or not call_at(tokens, i) or tokens[i - 2].text == "#"))
            calls.update((rel, it.name + " in a block" * (sum((t.text == "{") - (t.text == "}") for t in tokens[:it.head] if t.kind == "op") > 0),
                          f"{c.qualifier}.{c.name}".lstrip(".")) for it in mr._parse.scan(tokens, text) if it.kind == "fn"
                         for c in mr._fx.decl_facts(tokens, it.kw, it.last, it.name, text, bodiless=it.bodiless).calls
                         if mr.RE_EVIDENCE_CALL.fullmatch(c.name + "("))
    return calls, words, names

def third_look(tree, name):
    """Is no evidence call of `tree` lost? scripts/arch_gate.sh says when it asks."""
    old, old_words, old_names = evidence(tree) if tree else (Counter(),) * 3
    if not old:
        print(f"  third look: NOT_RUN: {name}{' holds no evidence call' if tree else ''}")
        return False
    mods, known = sorted({m for m, _, _ in old}), {c for _, _, c in old}
    new, new_words, new_names = evidence(".", mods)
    bad = [f"lost against {name}: {n} x {callee} in {fn} of {mod}" for (mod, fn, callee), n in sorted((old - new).items())]
    bad += sorted({f"the name {w} stands for two things in {m}" for m, fn, callee in old
                   for w, most in ((fn.split()[0], 1), (callee, old_names[m, callee])) if new_names[m, w] > most})
    for label, group in [(m, [m]) for m in mods] + [("these modules together", mods)]:
        (oc, ow), (nc, nw) = ((sum(n for (m, _, c), n in calls.items() if m in group and c in known), sum(w[m] for m in group))
                              for calls, w in ((old, old_words), (new, new_words)))
        bad += [f"the quotient of {label}"] * (nc * ow < oc * nw)
        print(f"  third look: {label}: evidence calls for 10000 branch words {10000 * oc / (ow or 1):.2f} ({oc}/{ow}) -> "
              f"{10000 * nc / (nw or 1):.2f} ({nc}/{nw}) {'LOWER' if nc * ow < oc * nw else 'not lower'}")
    print("".join(f"  third look: LOSS: {b}\n" for b in bad) + f"  third look: {'LOSS' if bad else 'no loss'} against {name}; it counts calls "
          "by name, no comment and no declaration, and does not ask whether a call is reached")
    return not bad
