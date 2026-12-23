#!/usr/bin/env python3
"""Versions agree across the repositories, as config/version_alignment.toml names them.

Usage: check_version_alignment.py [--local | --self-test] [--mirrors DIR] [--root DIR] [--config FILE]
Full mode (for a release) reads each other repository at its pinned commit, from the bare mirror DIR/<name>.git or by a
fetch of exactly that commit from its URL. Each object read is hashed, so what is read IS that commit.
--local (each push) checks the places of this repository only and names everything else as NOT_RUN.
Exit status: 0 agree, 1 a disagreement or a broken place, 2 nothing disagrees but something was NOT_RUN (full mode)."""

from __future__ import annotations

import argparse
import hashlib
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
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_REPLACE_OBJECTS="1", GIT_TERMINAL_PROMPT="0")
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

    def __init__(self, name: str, spec: dict, mirrors: Path | None, scratch: Path) -> None:
        pin, url = spec.get("pin", ""), spec.get("url", "")
        if pin == "":
            raise NotRun("the pin is open")
        if not FULL_HASH.fullmatch(pin):
            raise Red(f"the pin {pin!r} is not a full 40-digit commit hash")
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


def value_of(place: dict, data: bytes) -> str:
    """The one value of a place in the bytes of its file."""
    how = [k for k in ("toml", "json", "regex") if k in place]
    if len(how) != 1:
        raise Red("a place needs exactly one of toml, json, regex")
    try:
        text = data.decode("utf-8")
        if how[0] == "regex":
            rx = re.compile(place["regex"], re.M)
            if rx.groups != 1:
                raise Red(f"the regular expression has {rx.groups} groups, it needs exactly one")
            found = sorted({m.group(1) or "" for m in rx.finditer(text)})
            if len(found) != 1:
                raise Red(f"the regular expression found {'nothing' if not found else 'different values ' + str(found)}")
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
    parts = [int(p) for p in text.split(".")]
    while parts and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


class Run:
    def __init__(self, root: Path, repos: dict, local: bool, mirrors: Path | None, scratch: Path) -> None:
        self.root, self.repos, self.local, self.mirrors, self.scratch = root, repos, local, mirrors, scratch
        self.opened: dict[str, Pinned | Exception] = {}
        self.red = self.not_run = self.compared = 0
        self.values: dict[str, str] = {}

    def fail(self, text: str) -> None:
        self.red += 1
        print(f"[FAIL] {text}")

    def skip_note(self, text: str) -> None:
        self.not_run += 1
        print(f"NOT_RUN {text}")

    def passed(self, text: str) -> None:
        self.compared += 1
        print(f"[PASS] {text}")

    def repository(self, name: str) -> Pinned:
        if name not in self.opened:
            try:
                self.opened[name] = Pinned(name, self.repos[name], self.mirrors, self.scratch)
            except (Red, NotRun) as e:
                self.opened[name] = e
                (self.fail if isinstance(e, Red) else self.skip_note)(f"repository {name}: {e}")
        got = self.opened[name]
        if isinstance(got, Exception):
            raise NotRun(f"repository {name} was not read")
        return got

    def read(self, place: dict) -> str | None:
        repo, path = place.get("repo", ""), place.get("path", "")
        label = f"{repo}:{path or '(open place)'}"
        if repo != HERE and repo not in self.repos:
            self.fail(f"{label}: the repository is not declared")
            return None
        if repo != HERE and self.local:
            return None
        try:
            if repo == HERE:
                if not path:
                    raise Red("a place of this repository can not be open")
                try:
                    data = (self.root / path).read_bytes()
                except OSError as e:
                    raise Red(f"can not be read: {e.strerror}") from e
            else:
                source = self.repository(repo)
                if not path:
                    raise NotRun("the place is open")
                data = source.read(path)
            return value_of(place, data)
        except NotRun as e:
            self.skip_note(f"{label}: {e}")
        except Red as e:
            self.fail(f"{label}: {e}")
        return None

    def fact(self, fact: dict) -> None:
        name, rule, places = fact.get("id", "?"), fact.get("rule"), fact.get("places", [])
        if rule not in ("equal", "window", "member") or not places:
            return self.fail(f"{name}: needs a rule equal, window or member and at least one place")
        if rule == "equal" and len(places) < 2:
            return self.fail(f"{name}: one place is compared with nothing")
        got = [(p, v) for p in places if (v := self.read(p)) is not None]
        if not got:
            return self.skip_note(f"fact {name}: no value was read")
        shown = ", ".join(f"{p['repo']}:{p['path']}={v}" for p, v in got)
        try:
            getattr(self, rule)(name, fact, got, shown)
        except Red as e:
            self.fail(f"{name}: {e}")
        except NotRun as e:
            self.skip_note(f"fact {name}: {e}")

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
        if (have := self.values.get(fact.get("of"))) is None:
            raise NotRun(f"the fact {fact.get('of')!r} gave no value")
        if not numbers(ends["min"]) <= numbers(have) < numbers(ends["max"]):
            raise Red(f"{have} is outside the window >={ends['min']}, <{ends['max']}")
        self.passed(f"{name}: {have} is in >={ends['min']}, <{ends['max']}")

    def member(self, name: str, fact: dict, got: list, shown: str) -> None:
        listed = self.read(fact.get("allowed", {}))
        if listed is None:
            raise NotRun("the allowed list was not read")
        allowed = re.findall(r'"([^"]+)"', listed)
        if any(v not in allowed for _, v in got):
            raise Red(f"not one of {allowed}: {shown}")
        self.passed(f"{name}: each of {len(got)} values is one of {allowed}")


def check(root: Path, config: Path, local: bool, mirrors: Path | None) -> int:
    try:
        doc = tomllib.loads(config.read_text(encoding="utf-8"))
        facts, repos = doc["fact"], doc.get("repos", {})
    except (OSError, ValueError, KeyError) as e:
        print(f"[FAIL] {config.name}: no readable fact list ({e})")
        return 1
    if not facts:
        print(f"[FAIL] {config.name}: the fact list is empty")
        return 1
    with tempfile.TemporaryDirectory() as scratch:
        run = Run(root, repos, local, mirrors, Path(scratch))
        if local:
            for name in sorted(repos):
                run.skip_note(f"repository {name}: --local does not read it")
        for fact in facts:
            run.fact(fact)
    if run.compared == 0 and not run.red:
        run.fail("nothing was compared")
    mode = "local" if local else "full"
    status = 1 if run.red else 2 if run.not_run and not local else 0
    print(f"version alignment ({mode}): {run.compared} agree, {run.red} wrong, {run.not_run} NOT_RUN, exit {status}")
    return status


def make_repo(work: Path, files: dict[str, str]) -> str:
    work.mkdir(parents=True, exist_ok=True)
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    if not (work / ".git").exists():
        git(None, "init", "-q", str(work))
    for name, text in files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text(text, encoding="utf-8")
    git(work, "add", "--all")
    git(work, *who, "commit", "-q", "--allow-empty", "-m", "planted")
    return git(work, "rev-parse", "HEAD").decode().strip()


def planted_config(pin: str, url: str = "", facts: str | None = None) -> str:
    here, dep = 'repo="mind", path="v.toml"', 'repo="dep", path="sub/dep.toml"'
    return f'[repos.dep]\nurl = "{url}"\npin = "{pin}"\n' + (facts if facts is not None else f"""
[[fact]]
id = "compiler"
rule = "equal"
places = [{{{here}, toml="version"}}, {{repo="mind", path="a.json", json="p..version"}}, {{{dep}, regex='^built = "(.*)"'}}]
[[fact]]
id = "window"
rule = "window"
of = "compiler"
places = [{{{dep}, toml="min", bound="min"}}, {{{dep}, toml="max", bound="max"}}]
[[fact]]
id = "format"
rule = "member"
allowed = {{{here}, regex='^formats = \\[(.*)\\]'}}
places = [{{{dep}, toml="format"}}]
""")


def outcome(base: Path, config: str, local: bool = False, mirrors: bool = True) -> tuple[int, str]:
    (base / "c.toml").write_text(config, encoding="utf-8")
    args = [sys.executable, str(Path(__file__).resolve()), "--root", str(base / "mind"), "--config", str(base / "c.toml")]
    args += (["--local"] if local else []) + (["--mirrors", str(base / "mirrors")] if mirrors else [])
    done = subprocess.run(args, capture_output=True, text=True, timeout=60)
    return done.returncode, done.stdout + done.stderr


def self_test() -> int:
    bad = []

    def case(label: str, got: tuple[int, str], status: int, needle: str) -> None:
        ok = got[0] == status and needle in got[1]
        print(f"[{'PASS' if ok else 'FAIL'}] self-test: {label}")
        if not ok:
            bad.append(label)
            print("  wanted exit", status, repr(needle), "got", got[0], got[1].replace("[", "(")[-900:])

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        mine = {"v.toml": 'version = "0.10.6"\nformats = ["mic@1", "mic@3"]\n', "a.json": '{"p":{"":{"version":"0.10.6"}}}'}
        (base / "mind").mkdir()
        for name, text in mine.items():
            (base / "mind" / name).write_text(text, encoding="utf-8")
        good = {"built": "0.10.6", "min": "0.9.12", "max": "0.11.0", "format": "mic@3"}
        dep, who = base / "work", ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]

        def commit(**change: str) -> str:
            pin = make_repo(dep, {"sub/dep.toml": "".join(f'{k} = "{v}"\n' for k, v in {**good, **change}.items())})
            mirror = base / "mirrors" / "dep.git"
            if not mirror.exists():
                git(None, "init", "-q", "--bare", str(mirror))
            git(mirror, "fetch", "-q", str(dep), "HEAD")
            git(mirror, "update-ref", f"refs/heads/c{pin}", pin)
            return pin

        conf = planted_config(pin := commit())
        case("all agree", outcome(base, conf), 0, "3 agree, 0 wrong, 0 NOT_RUN")
        case("0.10.6 is above 0.9.12 by numbers", outcome(base, conf), 0, "0.10.6 is in >=0.9.12")
        case("fetch of the commit by URL", outcome(base, planted_config(pin, dep.as_uri()), mirrors=False), 0, "3 agree")
        case("an equal fact is wrong", outcome(base, planted_config(commit(built="0.10.5"))), 1, "places differ")
        case("the window excludes the compiler", outcome(base, planted_config(commit(max="0.10.6"))), 1, "outside the window")
        case("a member fact is wrong", outcome(base, planted_config(commit(format="mic@2"))), 1, "not one of")
        case("a branch name as pin", outcome(base, planted_config("main")), 1, "not a full 40-digit")
        case("a short hash as pin", outcome(base, planted_config(pin[:12])), 1, "not a full 40-digit")
        case("an open pin", outcome(base, planted_config("")), 2, "NOT_RUN repository dep: the pin is open")
        case("a missing commit", outcome(base, planted_config("1" * 40)), 2, "NOT_RUN repository dep")
        case("a missing repository", outcome(base, conf.replace("[repos.dep]", "[repos.gone]").replace('repo="dep"', 'repo="gone"')),
             2, "no mirror gone.git")
        case("a URL that can not be read", outcome(base, planted_config(pin, (base / "none").as_uri()), mirrors=False), 2,
             "NOT_RUN repository dep")
        case("an open place", outcome(base, conf.replace('path="sub/dep.toml", toml="format"', 'path="", toml="format"')), 2,
             "the place is open")
        git(dep, *who, "tag", "-f", "-a", "-m", "t", "t1", pin)
        git(base / "mirrors" / "dep.git", "fetch", "-q", str(dep), "refs/tags/t1:refs/tags/t1")
        tag = git(dep, "rev-parse", "t1").decode().strip()
        case("a tag object as pin", outcome(base, planted_config(tag)), 2, "NOT_RUN repository dep")
        other = commit(built="9.9.9")
        git(base / "mirrors" / "dep.git", "replace", pin, other)
        case("a replaced object is not followed", outcome(base, conf), 0, "3 agree")
        for label, old, new, needle in (
                ("a file that is gone", "sub/dep.toml", "sub/no.toml", "no such file"), ("a key that is gone", '="format"', '="no"', "not there"),
                ("finds nothing", "^built", "^absent", "found nothing"), ("two values", '^built = "(.*)"', '= "([0-9.]+)"', "different values"),
                ("two groups", '^built = "(.*)"', '^(built) = "(.*)"', "exactly one"), ("no reading key", 'toml="format"', "", "exactly one of"),
                ("an undeclared repository", 'repo="dep"', 'repo="x"', "not declared"), ("no version", "^built", "^format", "not a version"),
                ("an open place here", 'path="v.toml"', 'path=""', "can not be open"), ("no max bound", ', bound="max"', "", "no max"),
                ("a file that does not parse", 'toml="version"', 'json="p"', "can not be read")):
            case(label, outcome(base, conf.replace(old, new)), 1, needle)
        case("an empty fact list", outcome(base, "fact = []\n" + planted_config(pin, facts="")), 1, "fact list is empty")
        one = '[[fact]]\nid="x"\nrule="equal"\nplaces=[{repo="mind", path="v.toml", toml="version"}]\n'
        two = conf.replace('bound="min"}', 'bound="min"}, {repo="mind", path="v.toml", toml="version", bound="min"}')
        case("the window bounds differ", outcome(base, two), 1, "min bounds differ")
        far = '[[fact]]\nid="x"\nrule="equal"\nplaces=[{repo="dep", path="a", toml="v"}, {repo="dep", path="b", toml="v"}]\n'
        case("nothing compared", outcome(base, planted_config(pin, facts=far), local=True), 1, "nothing was compared")
        ids = [git(dep, "rev-parse", f"{c}:sub/dep.toml").decode().strip() for c in (pin, other)]
        real, fake = (base / "mirrors" / "dep.git" / "objects" / s[:2] / s[2:] for s in ids)
        kept = real.read_bytes()
        real.chmod(0o644)
        real.write_bytes(fake.read_bytes())
        case("an object that is not its name", outcome(base, conf), 2, "does not hash to its name")
        real.write_bytes(kept)
        case("a fact with one place", outcome(base, planted_config(pin, facts=one)), 1, "one place is compared")
        case("local mode names what did not run", outcome(base, conf, local=True), 0, "NOT_RUN repository dep")
        (base / "mind" / "a.json").write_text('{"p":{"":{"version":"0.10.7"}}}', encoding="utf-8")
        case("local mode is red on a difference", outcome(base, conf, local=True), 1, "places differ")
        (base / "mind" / "a.json").unlink()
        case("a file of this repository that is gone", outcome(base, conf, local=True), 1, "can not be read")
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
