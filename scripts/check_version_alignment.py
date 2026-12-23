#!/usr/bin/env python3
"""Versions agree across the repositories, as config/version_alignment.toml names them.

Usage: check_version_alignment.py [--local | --self-test] [--mirrors DIR] [--root DIR] [--config FILE]
Full mode (for a release) reads each other repository at its pinned commit, from the bare mirror DIR/<name>.git or by a
fetch of exactly that commit from its URL. Each object read is hashed, so what is read IS that commit.
--local (each push) checks the places of this repository only and names everything else as NOT_RUN.
Exit status: 0 agree, 1 a disagreement or a broken place, 2 nothing disagrees but something was NOT_RUN (full mode)."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

HERE, CONFIG, FULL_HASH = "mind", "config/version_alignment.toml", re.compile(r"[0-9a-f]{40}")


class Red(Exception):
    """A place or a rule that is wrong."""


class NotRun(Exception):
    """A repository or a place that could not be read."""


def git(repo: Path | None, *args: str) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"GIT_NO_REPLACE_OBJECTS": "1", "GIT_TERMINAL_PROMPT": "0"}
    where = ["-C", str(repo)] if repo else []
    try:
        done = subprocess.run(["git", *where, *args], capture_output=True, env=env, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise NotRun(f"git {args[0]}: {e}") from e
    if done.returncode:
        raise NotRun(f"git {args[0]}: {done.stderr.decode(errors='replace').strip()[:200]}")
    return done.stdout


def proven(repo: Path, kind: str, sha: str) -> bytes:
    """The bytes of one object, refused when they do not hash to its name."""
    body = git(repo, "cat-file", kind, sha)
    if hashlib.sha1(f"{kind} {len(body)}\0".encode() + body).hexdigest() != sha:
        raise NotRun(f"{kind} {sha} does not hash to its name")
    return body


class Pinned:
    """One other repository at one commit."""

    def __init__(self, name: str, pin: str, url: str, mirrors: Path | None, scratch: Path) -> None:
        if mirrors is not None:
            self.repo = mirrors / f"{name}.git"
            if not self.repo.is_dir():
                raise NotRun(f"no mirror {name}.git in the mirror folder")
        elif url:
            self.repo = scratch / name
            git(None, "init", "-q", "--bare", str(self.repo))
            git(self.repo, "fetch", "-q", "--depth=1", "--no-tags", "--end-of-options", url, pin)
        else:
            raise NotRun("the URL is open and no mirror folder is given")
        self.tree = proven(self.repo, "commit", pin).split(b"\n", 1)[0].removeprefix(b"tree ").decode()

    def read(self, path: str) -> bytes:
        sha, parts = self.tree, path.split("/")
        for i, part in enumerate(parts):
            data, found = proven(self.repo, "tree", sha), None
            while data:
                entry, data = data.split(b"\0", 1)
                sha_raw, data = data[:20], data[20:]
                if entry.split(b" ", 1)[1] == part.encode():
                    found = (entry.split(b" ", 1)[0], sha_raw.hex())
            if found is None or (found[0] == b"40000") != (i < len(parts) - 1):
                raise Red(f"{path}: no such file at the pinned commit")
            sha = found[1]
        return proven(self.repo, "blob", sha)


def value_of(place: dict, data: bytes | None) -> str | None:
    """The one value of a place in the bytes of its file. With no bytes only the form of the place is checked."""
    how = [k for k in ("toml", "json", "regex") if k in place]
    if len(how) != 1:
        raise Red("a place needs exactly one of toml, json, regex")
    try:
        if how[0] == "regex" and (place["regex"] or place.get("path")):  # both empty: an open place
            rx = re.compile(place["regex"], re.M)
            if rx.groups != 1:
                raise Red(f"the regular expression has {rx.groups} groups, it needs exactly one")
        if data is None:
            return None
        text = data.decode("utf-8")
        if how[0] == "regex":
            found = [m.group(1) or "" for m in rx.finditer(text)]
            if len(found) != 1:  # two rows in one expression: the loss of one of them would not show
                raise Red(f"the regular expression found {found or 'nothing'}, a place is exactly one match")
            return found[0]
        node = tomllib.loads(text) if how[0] == "toml" else json.loads(text)
        for key in place[how[0]].split("."):
            node = node[key]
    except (KeyError, TypeError) as e:
        raise Red(f"key {place[how[0]]!r} is not there") from e
    except (ValueError, re.error) as e:
        raise Red(f"can not be read: {e}") from e
    if not isinstance(node, str):
        raise Red(f"key {place[how[0]]!r} is not a string")
    return node


def numbers(text: str) -> tuple[int, ...]:
    """A version as numbers; 1.0 and 1.0.0 are the same."""
    if not re.fullmatch(r"[0-9]+(\.[0-9]+)*", text):
        raise Red(f"{text!r} is not a version of numbers and dots")
    return tuple(int(p) for p in re.sub(r"(\.0+)+$", "", text).split("."))


class Run:
    def __init__(self, root: Path, repos: dict, local: bool) -> None:
        self.root, self.repos, self.local = root, repos, local
        self.opened: dict[str, Pinned] = {}
        self.ids: set[str] = set()
        self.red = self.not_run = self.compared = 0
        self.values: dict[str, str | None] = {}

    def fail(self, text: str) -> None:
        self.red += 1
        print(f"[FAIL] {text}")

    def skip_note(self, text: str) -> None:
        self.not_run += 1
        print(f"NOT_RUN {text}")

    def report(self, what: str, e: Exception) -> None:
        (self.fail if isinstance(e, Red) else self.skip_note)(f"{what}: {e}")

    def passed(self, text: str) -> None:
        self.compared += 1
        print(f"[PASS] {text}")

    def open_all(self, facts: list, mirrors: Path | None, scratch: Path) -> None:
        """Every declared repository, also one that no fact reads. The form of a pin is checked in both modes."""
        used = {p.get("repo") for f in facts for p in (*f.get("places", []), f.get("allowed", {}))}
        for name, spec in sorted(self.repos.items()):
            if name not in used:
                self.fail(f"repository {name}: no fact has a place in it")
            try:
                if (pin := str(spec.get("pin", ""))) == "":
                    raise NotRun("the pin is open")
                if not FULL_HASH.fullmatch(pin):
                    raise Red(f"the pin {pin!r} is not a full 40-digit commit hash")
                if self.local:
                    raise NotRun("--local does not read it")
                self.opened[name] = Pinned(name, pin, spec.get("url", ""), mirrors, scratch)
            except (Red, NotRun) as e:
                self.report(f"repository {name}", e)

    def read(self, place: dict) -> str | None:
        repo, path = place.get("repo", ""), place.get("path", "")
        label = f"{repo}:{path or '(open place)'}"
        try:
            value_of(place, None)
            if self.local and repo in self.repos:
                return None
            if repo == HERE:
                if not path:
                    raise Red("a place of this repository can not be open")
                try:
                    data = (self.root / path).read_bytes()
                except OSError as e:
                    raise Red(f"can not be read: {e.strerror}") from e
            elif repo not in self.repos:
                raise Red("the repository is not declared")
            elif repo not in self.opened:
                raise NotRun(f"repository {repo} was not read")
            elif not path:
                raise NotRun("the place is open")
            else:
                data = self.opened[repo].read(path)
            return value_of(place, data)
        except (Red, NotRun) as e:
            return self.report(label, e)

    def fact(self, fact: dict) -> None:
        name, rule, places, of = fact.get("id"), fact.get("rule"), fact.get("places", []), fact.get("of")
        for wrong, why in (
                (not isinstance(name, str) or not name or name in self.ids, "needs an id that no earlier fact has"),
                (rule not in ("equal", "window", "member") or not places, "needs a rule equal, window or member and at least one place"),
                (rule == "equal" and len(places) < 2, "one place is compared with nothing"),
                (rule == "equal" and any(places.count(p) > 1 for p in places), "the same place stands twice"),
                (rule == "window" and any(p.get("bound") not in ("min", "max") for p in places), "each place needs the bound min or max"),
                (rule == "window" and of not in self.values, f"of = {of!r} names no earlier fact of the rule equal")):
            if wrong:
                return self.fail(f"{name}: {why}")
        self.ids.add(name)
        if rule == "equal":
            self.values[name] = None
        if rule == "member":  # before the values: a list of this repository that is gone is red in both modes
            fact = {**fact, "listed": self.read(fact.get("allowed", {}))}
        got = [(p, v) for p in places if (v := self.read(p)) is not None]
        if not got:
            return self.skip_note(f"fact {name}: no value was read")
        shown = ", ".join(f"{p['repo']}:{p['path']}={v}" for p, v in got)
        try:
            getattr(self, rule)(name, fact, got, shown)
        except (Red, NotRun) as e:
            self.report(f"fact {name}", e)

    def equal(self, name: str, fact: dict, got: list, shown: str) -> None:
        if len({numbers(v) for _, v in got}) != 1:
            raise Red(f"the places differ: {shown}")
        self.values[name] = got[0][1]
        if len(got) < 2:
            raise NotRun(f"only one value was read, compared with nothing: {shown}")
        self.passed(f"{name} = {got[0][1]} at {len(got)} places")

    def window(self, name: str, fact: dict, got: list, shown: str) -> None:
        ends = {}
        for end in ("min", "max"):
            values = [v for p, v in got if p.get("bound") == end]
            if not values:
                raise Red(f"no {end} bound was read")
            if len({numbers(v) for v in values}) != 1:
                raise Red(f"the {end} bounds differ: {shown}")
            ends[end] = values[0]
        if (have := self.values[fact["of"]]) is None:
            raise NotRun(f"the fact {fact['of']!r} gave no value")
        if not numbers(ends["min"]) <= numbers(have) < numbers(ends["max"]):
            raise Red(f"{have} is outside the window >={ends['min']}, <{ends['max']}")
        self.passed(f"{name}: {have} is in >={ends['min']}, <{ends['max']}")

    def member(self, name: str, fact: dict, got: list, shown: str) -> None:
        if fact["listed"] is None:
            raise NotRun("the allowed list was not read")
        allowed = re.findall(r'"([^"]+)"', fact["listed"])
        if any(v not in allowed for _, v in got):
            raise Red(f"not one of {allowed}: {shown}")
        self.passed(f"{name}: each of {len(got)} values is one of {allowed}")


def check(root: Path, config: Path, local: bool, mirrors: Path | None) -> int:
    try:
        doc = tomllib.loads(config.read_text(encoding="utf-8"))
        facts, repos = doc["fact"], doc.get("repos", {})
        if not facts or not isinstance(facts, list):
            raise ValueError("the fact list is empty or not a list")
        if not isinstance(repos, dict) or not all(isinstance(t, dict) for t in (*facts, *repos.values())):
            raise ValueError("a fact, [repos] or a repository is not a table")
    except (OSError, ValueError, KeyError) as e:
        print(f"[FAIL] {config.name}: no readable fact list ({e})")
        return 1
    with tempfile.TemporaryDirectory() as scratch:
        run = Run(root, repos, local)
        run.open_all(facts, mirrors, Path(scratch))
        for fact in facts:
            run.fact(fact)
    if run.compared == 0 and not run.red:
        run.fail("nothing was compared")
    status = 1 if run.red else 2 if run.not_run and not local else 0
    print(f"version alignment ({'local' if local else 'full'}): {run.compared} agree, {run.red} wrong, {run.not_run} NOT_RUN, exit {status}")
    return status


def self_test() -> int:
    bad = []

    def case(label: str, status: int, needle: str, config: str, local: bool = False, mirrors: bool = True) -> None:
        (base / "c.toml").write_text(config, encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                got = check(base / "mind", base / "c.toml", local, base / "mirrors" if mirrors else None)
            except SystemExit as e:  # an early exit is no verdict, also not exit 0
                got = repr(e)
        ok = got == status and needle in out.getvalue()
        print(f"[{'PASS' if ok else 'FAIL'}] self-test: {label}")
        if not ok:
            bad.append(label)
            print("  wanted exit", status, repr(needle), "got", got, out.getvalue().replace("[", "(")[-900:])

    def commit(**change: str) -> str:
        (dep / "sub").mkdir(parents=True, exist_ok=True)
        values = {"built": "0.10.6", "min": "0.9.12", "max": "0.11.0", "format": "mic@3", **change}
        (dep / "sub/dep.toml").write_text("".join(f'{k} = "{v}"\n' for k, v in values.items()), encoding="utf-8")
        for args in (["init", "-q"], ["add", "--all"], [*who, "commit", "-q", "-m", "planted"], ["init", "-q", "--bare", str(mirror)]):
            git(dep, *args)
        pin = git(dep, "rev-parse", "HEAD").decode().strip()
        git(mirror, "fetch", "-q", str(dep), f"HEAD:refs/heads/c{pin}")
        return pin

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        dep, mirror = base / "work", base / "mirrors" / "dep.git"
        who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]
        (base / "mind").mkdir()
        (base / "mind" / "v.toml").write_text(
            'version = "0.10.6"\nformats = ["mic@1", "mic@3"]\nlow = "0.10.5"\nup = "0.10.7"\none = "1.0"\nlong = "1.0.0"\n'
            'number = 5\nrow_a = "0.10.6"\nrow_b = "0.10.6"\n', encoding="utf-8")
        (base / "mind" / "a.json").write_text('{"p":{"":{"version":"0.10.6"}}}', encoding="utf-8")
        here, there = 'repo="mind", path="v.toml"', 'repo="dep", path="sub/dep.toml"'
        ver, low, high = f'{here}, toml="version"', f'{there}, toml="min"', f'{there}, toml="max"'
        same, unset = 'repo="mind", path="a.json", json="p..version"', 'repo="dep", path="", regex=""'
        conf = f"""fact = [
{{id="compiler", rule="equal", places=[{{{ver}}}, {{{same}}}, {{{there}, regex='^built = "(.*)"'}}]}},
{{id="window", rule="window", of="compiler", places=[{{{low}, bound="min"}}, {{{high}, bound="max"}}]}},
{{id="format", rule="member", allowed={{{here}, regex='^formats = \\[(.*)\\]'}}, places=[{{{there}, toml="format"}}]}}]
repos.dep = {{url = "", pin = "{(pin := commit())}"}}"""
        first, top, end, form, of = "fact = [", "repos.dep", 'bound="max"}', 'toml="format"', 'of="compiler"'
        vers, built, idle, lost = 'toml="version"', '^built = "(.*)"', "repos.idle = {}\n", 'of="compilr"'

        def equal(*places: str) -> str:
            return f'fact = [{{id="x", rule="equal", places=[{", ".join(f"{{{p}}}" for p in places)}]}},'

        for label, status, needle, old, new in (
                ("all agree", 0, "3 agree, 0 wrong, 0 NOT_RUN", "", ""), ("two rows", 1, "exactly one match", vers, """regex='^row_[ab] = "(.*)"'"""),
                ("0.10.6 is above 0.9.12", 0, "0.10.6 is in >=0.9.12", "", ""), ("the compiler is the max bound", 1, "outside the window", high, ver),
                ("the min bound is the compiler", 0, "0.10.6 is in >=0.10.6", low, ver), ("a missing repository", 2, "no mirror gone", "dep", "gone"),
                ("1.0 is 1.0.0", 0, "[PASS] x = 1.0 at 2 places", first, equal(f'{here}, toml="one"', f'{here}, toml="long"')),
                ("an equal fact is wrong", 1, "places differ", vers, 'toml="low"'), ("a gone file", 1, "no such file", "sub/dep.toml", "sub/no.toml"),
                ("a member fact is wrong", 1, "not one of", form, 'toml="min"'), ("a place with no bound", 1, "needs the bound", ', bound="max"', ""),
                ("an open pin", 2, "NOT_RUN repository dep: the pin", pin, ""), ("two groups", 1, "it needs exactly one", built, '^(built) = "(.*)"'),
                ("the compiler is below min", 1, "outside the window", low, f'{here}, toml="up"'), ("no reading key", 1, "exactly one of", ", " + form, ""),
                ("one bad value of two", 1, "not one of", form + "}", form + f"}}, {{{ver}}}"), ("a window of none", 1, "no earlier fact", of, lost),
                *((f"a pin {p}", 1, f"{p!r} is not a full 40-digit", pin, p) for p in ("main", pin[:12], pin + "0")),
                ("a missing commit", 2, "repository dep: git", pin, "1" * 40), ("local: no allowed list", 1, "found nothing", "^formats", "^absent"),
                ("a repository of no fact", 1, "repository idle: no fact", top, idle + top), ("no mirror: an open URL", 2, "the URL is open", "", ""),
                ("its open pin", 1, "NOT_RUN repository idle: the pin", top, idle + top), ("no fact list", 1, "no readable fact", first, "facts = ["),
                ("its branch name as pin", 1, "repository idle: the pin 'main'", top, idle.replace("{}", '{pin = "main"}') + top),
                ("an undeclared repository", 1, "[FAIL] x:sub/dep.toml: the repository is not", 'repo="dep"', 'repo="x"'),
                ("an open place", 2, "the place is open", f"{there}, {form}", f'repo="dep", path="", {form}'),
                ("an open place here", 1, "can not be open", 'path="v.toml"', 'path=""'), ("finds nothing", 1, "found nothing", "^built", "^absent"),
                ("a folder", 1, "no such file", "sub/dep.toml", "sub"), ("two reading keys", 1, "exactly one of", form, form + ', json="format"'),
                ("a key that is gone", 1, "not there", '="format"', '="no"'), ("an unknown rule", 1, "compiler: needs a rule", '"equal"', '"equals"'),
                ("a file of another form", 1, "can not be read", vers, 'json="p"'), ("local: what did not run", 0, "NOT_RUN repository dep", "", ""),
                ("a bad expression", 1, "can not be read", "^built", "^(built"), ("no min bound", 1, "no min bound", f'{{{low}, bound="min"}}, ', ""),
                ("two values", 1, "exactly one match", built, '= "([0-9.]+)"'), ("local: a window of no fact", 1, "names no earlier fact", of, lost),
                ("no version", 1, "not a version", "^built", "^format"), ("the same place twice", 1, "stands twice", first, equal(ver, ver)),
                ("no max bound", 1, "no max bound", f", {{{high}, {end}", ""), ("local: a gone file", 1, "[FAIL] mind:b.json", "a.json", "b.json"),
                ("a number as value", 1, "is not a string", vers, 'toml="number"'), ("a fact with one place", 1, "one place is", first, equal(ver)),
                ("a fact with no place", 1, "format: needs a rule", f"[{{{there}, {form}}}]", "[]"),
                ("one value of two is read", 2, "NOT_RUN fact x: only one", first, equal(ver, unset)),
                ("no value is read", 2, "NOT_RUN fact x: no value", first, equal(unset, 'repo="dep", path="", toml="b"')),
                ("two equal facts, one id", 1, "x: needs an id", first, equal(ver, same) + equal(same, ver).removeprefix(first)),
                ("two rules with one id", 1, "window: needs an id", 'id="format"', 'id="window"'),
                ("a fact with no id", 1, "None: needs an id", 'id="format", ', ""), ("a text as fact", 1, "is not a table", conf, 'fact = ["abc"]'),
                ("an empty fact list", 1, "list is empty", conf, "fact = []"), ("local: a difference", 1, "places differ", vers, 'toml="low"'),
                ("a misspelled bound", 1, "needs the bound", end, end + f', {{{here}, toml="low", bound="maximum"}}'),
                ("a text as fact list", 1, "not a list", conf, 'fact = "abc"'), ("local: a branch name as pin", 1, "not a full", pin, "main"),
                ("the min bounds differ", 1, "min bounds differ", end, end + f', {{{here}, toml="low", bound="min"}}'),
                ("the max bounds differ", 1, "max bounds differ", end, end + f', {{{here}, toml="up", {end}'),
                ("a window of no value", 1, "NOT_RUN fact window: the fact", "^built", "^min"),
                ("no allowed list", 1, "NOT_RUN fact format: the allowed", "^formats", "^absent"),
                ("a text as [repos]", 1, "is not a table", conf, f'repos = "x"\n{equal(ver, same)}]'),
                ("a text as repository", 1, "is not a table", conf, f'repos.dep = "x"\n{equal(ver, same)}]'),
                ("local: no expression in dep", 1, "has 0 groups", built, ""),
                ("local: a bad expression in dep", 1, "[FAIL] dep:sub/dep.toml: can not be read", "^built", "^(built"),
                ("local: a misspelled key in dep", 1, "[FAIL] dep:sub/dep.toml: a place needs", form, 'tomll="format"'),
                ("no mirror: the commit by URL", 0, "3 agree", 'url = ""', f'url = "{dep.as_uri()}"'),
                ("no mirror: a bad URL", 2, "repository dep: git", 'url = ""', f'url = "{base.as_uri()}/no"')):
            case(label, status, needle, conf.replace(old, new), label.startswith("local: "), not label.startswith("no mirror: "))
        git(dep, *who, "tag", "-a", "-m", "t", "t1", pin)
        git(mirror, "fetch", "-q", str(dep), "refs/tags/t1:refs/tags/t1")
        case("a tag object as pin", 2, "NOT_RUN repository dep", conf.replace(pin, git(dep, "rev-parse", "t1").decode().strip()))
        git(mirror, "replace", pin, other := commit(built="9.9.9"))
        case("a replaced object is not followed", 0, "3 agree", conf)
        for kind, at in (("blob", ":sub/dep.toml"), ("tree", "^{tree}")):
            ids = [git(dep, "rev-parse", c + at).decode().strip() for c in (pin, other)]
            real, fake = (mirror / "objects" / s[:2] / s[2:] for s in ids)
            real.chmod(0o644)
            real.write_bytes(fake.read_bytes())
            case(f"a {kind} that is not its name", 2, f"{kind} {ids[0]} does not hash to its name", conf)
        far = equal(low, high) + "]\nrepos.dep = {}"
        case("nothing compared", 1, "nothing was compared", far, local=True)
        args = [sys.executable, "-B", __file__, "--local", "--root", str(base / "mind"), "--config", str(base / "c.toml")]
        code = subprocess.run(args, capture_output=True, timeout=60).returncode
        case("the command exits with the verdict", code, "nothing was compared", far, local=True)
    print(f"version alignment self-test: {len(bad)} wrong")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group()
    for flag in ("--local", "--self-test"):
        mode.add_argument(flag, action="store_true")
    ap.add_argument("--mirrors", type=Path)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--config", type=Path)
    a = ap.parse_args()
    return self_test() if a.self_test else check(a.root, a.config or a.root / CONFIG, a.local, a.mirrors)


if __name__ == "__main__":
    raise SystemExit(main())
