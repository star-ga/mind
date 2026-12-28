#!/usr/bin/env python3
"""The tree holds source only: no compiled file and no archive outside one list.

Every path of the git index is judged by ``native_code.is_native`` on its name and its first
bytes. The bytes are those of the index, not of the working file: they are what a commit
records, and in a clean checkout both are the same. The list is read from the index too.

A hit passes only as a row of ``scripts/native_allowed.tsv``: exact path, SHA-256 of the whole
file and a reason in ASCII words, tab separated. A row of a ``.gitattributes`` that sets ``filter``,
``ident``, ``working-tree-encoding`` or ``eol=crlf`` is refused: a checkout would hold other bytes than
the index. A symbolic link is judged by its own name and its target text and can not be listed. A submodule entry and an unmerged path are refused, because their
bytes can not be judged.

    check_no_binaries.py [--tree] [--root DIR]     scan the repository
    check_no_binaries.py --self-test               planted cases, each one must be red
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

from native_code import HEAD, is_native  # noqa: E402

LIST_PATH = b"scripts/native_allowed.tsv"
_SHA = re.compile(r"[0-9a-f]{64}")
_REASON = re.compile(rb"[ -~]*[A-Za-z][ -~]*")  # a blank that no reader sees is no reason
_BLANK = re.compile(rb'[ \t\r"]+')  # git ends a word of a row at these three; a quoted pattern needs no blank behind it


class Unreadable(Exception):
    """Something the scan needs can not be read."""


def _git_env() -> dict[str, str]:
    # A replace ref would show other bytes than the commit records.
    return {**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"}


def _git(root: Path, *args: str) -> bytes:
    try:
        run = subprocess.run(["git", "-C", str(root), *args], capture_output=True, env=_git_env())
    except OSError as error:
        raise Unreadable(f"git is not available: {error}") from error
    if run.returncode != 0:
        raise Unreadable(f"git {args[0]} failed: {run.stderr.decode('utf-8', 'replace').strip()!r}")
    return run.stdout


def index_entries(root: Path) -> list[tuple[str, str, str, bytes]]:
    """(mode, object id, stage, path) of every index entry of the repository at *root*."""
    top = os.fsdecode(_git(root, "rev-parse", "--show-toplevel").rstrip(b"\n"))
    if os.path.realpath(top) != os.path.realpath(root):
        raise Unreadable(f"{str(root)!r} is not the top folder of a repository")
    entries = []
    for record in _git(root, "ls-files", "-s", "-z").split(b"\0"):
        if not record:
            continue
        meta, path = record.split(b"\t", 1)
        mode, oid, stage = meta.decode("ascii").split()
        entries.append((mode, oid, stage, path))
    return entries


class Blobs:
    """One ``git cat-file --batch`` process, asked for one object at a time."""

    def __init__(self, root: Path) -> None:
        self._process = subprocess.Popen(
            ["git", "-C", str(root), "cat-file", "--batch"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=_git_env(),
        )

    def read(self, oid: str) -> bytes:
        self._process.stdin.write(oid.encode("ascii") + b"\n")
        self._process.stdin.flush()
        header = self._process.stdout.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise Unreadable(f"object {oid} is not a readable file")
        data = self._process.stdout.read(int(header[2]) + 1)
        if len(data) != int(header[2]) + 1:
            raise Unreadable(f"object {oid} is cut short")
        return data[:-1]

    def close(self) -> None:
        self._process.stdin.close()
        self._process.stdout.close()
        self._process.wait()


def parse_list(text: bytes, failures: list[str]) -> dict[bytes, str]:
    """path -> SHA-256 of every well formed row; every other row is a failure."""
    rows: dict[bytes, str] = {}
    for number, line in enumerate(text.split(b"\n"), 1):
        if not line.strip() or line.startswith(b"#"):
            continue
        fields = line.split(b"\t")
        where = f"list line {number}"
        if len(fields) != 3 or not fields[0]:
            failures.append(f"{where}: malformed row, want path<TAB>sha256<TAB>reason")
            continue
        path, digest, reason = fields[0], fields[1].decode("ascii", "replace"), fields[2]
        if not _SHA.fullmatch(digest):
            failures.append(f"{where}: malformed row, the hash is not 64 lower case hex digits")
        elif not _REASON.fullmatch(reason):
            failures.append(f"{where}: no reason in ASCII words for {_show(path)}")
        elif path in rows:
            failures.append(f"{where}: doubled path {_show(path)}")
        else:
            rows[path] = digest
    return rows


def _show(path: bytes) -> str:
    """One printable line for any path."""
    return repr(path.decode("utf-8", "backslashreplace"))


def changing_attributes(text: bytes) -> list[str]:
    """The words of a .gitattributes, in a row for paths or for a macro, that let a checkout hold other bytes."""
    found = ["behind a NUL byte"] if b"\0" in text else []  # git ends the row there
    for line in text.removeprefix(b"\xef\xbb\xbf").split(b"\n"):
        words = _BLANK.split(line.lstrip(b" \t\r"))
        if words[0].startswith(b"#"):
            continue
        for word in words[1:]:
            if word.split(b"=")[0] in (b"filter", b"ident", b"working-tree-encoding") or word == b"eol=crlf":
                found.append(_show(word))
    return found


def scan(root: Path) -> tuple[list[str], int, list[bytes]]:
    """(failures, number of files judged, listed paths that are as their row says)."""
    failures: list[str] = []
    judged = 0
    good: list[bytes] = []
    try:
        entries = index_entries(root)
        blobs = Blobs(root)
        try:
            listed = [e for e in entries if e[3] == LIST_PATH and e[0].startswith("100") and e[2] == "0"]
            rows: dict[bytes, str] = {}
            if listed:
                rows = parse_list(blobs.read(listed[0][1]), failures)
            else:
                failures.append(f"the list {_show(LIST_PATH)} is not a file of the index")
            seen: set[bytes] = set()
            for mode, oid, stage, path in entries:
                seen.add(path)
                if stage != "0":
                    failures.append(f"{_show(path)}: unmerged path, it has no one content to judge")
                    continue
                if mode == "160000":
                    failures.append(f"{_show(path)}: submodule entry, its content can not be judged")
                    continue
                try:
                    data = blobs.read(oid)
                except Unreadable as error:
                    failures.append(f"{_show(path)}: {error}")
                    break  # the answer stream may be out of step now
                judged += 1
                if path.rsplit(b"/", 1)[-1].lower() == b".gitattributes":  # some systems ignore the case of a name
                    for word in changing_attributes(data):
                        failures.append(f"{_show(path)}: the attribute {word}, a checkout would hold other bytes than the index")
                native = is_native(path.decode("utf-8", "surrogateescape"), data[:HEAD])
                if path not in rows:
                    if native:
                        failures.append(f"{_show(path)}: compiled file or archive that the list does not name")
                elif mode == "120000":
                    failures.append(f"{_show(path)}: a symbolic link can not be listed")
                elif not native:
                    failures.append(f"{_show(path)}: listed, but no longer a compiled file or archive")
                elif hashlib.sha256(data).hexdigest() != rows[path]:
                    failures.append(f"{_show(path)}: changed, its SHA-256 is not the one in the list")
                else:
                    good.append(path)
            for path in rows:
                if path not in seen:
                    failures.append(f"{_show(path)}: listed, but gone from the tree")
        finally:
            blobs.close()
    except (Unreadable, OSError) as error:
        failures.append(str(error))
    if judged == 0:
        failures.append("the scan judged no file")
    return failures, judged, good


# --- self-test -------------------------------------------------------------------------------

_ELF = b"\x7fELF\x02\x01\x01" + bytes(64)
_GZIP = b"\x1f\x8b\x08\x00" + bytes(32)
# Each kind of native_code, written out again: a rule that is lost there leaves its case red here.
_HEADS = (
    b"!<arch>\n", b"!<thin>\n", b"\0asm", b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca", b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca",
    b"BC\xc0\xde", b"\xde\xc0\x17\x0b", b"\x64\x86", b"\x64\xaa", b"\x03\x02\x23\x07", b"\x07\x23\x02\x03",
    b"\x50\xed\x55\xba", b"MTLB", b"PK\x03\x04", b"PK\x05\x06", b"\xfd7zXZ\0", b"7z\xbc\xaf\x27\x1c",
    b"\x28\xb5\x2f\xfd", b"Rar!\x1a\x07", b"BZh11AY&SY", b"BZh91AY&SY", bytes(257) + b"ustar",
    *(b"\xcb%c\r\n\1" % version + bytes(11) for version in range(0x0C, 0x10)),
    b"\x4c\x01", b"\x04\x22\x4d\x18", b"\xed\xab\xee\xdb", b"MSCF", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
    b"MZ" + bytes(58) + b"\x40\0\0\0PE\0\0", b"MZ" + bytes(58) + b"\xff\xff\0\0",
)
_ENDINGS = (
    "so.6 so.6.0.33 DLL dylib pyd node ko a o lib obj exe elf wasm bc pyc pyo class metallib fatbin cubin spv zip whl "
    "egg jar apk tar tgz tbz tbz2 txz bz2 xz lzma zst lz4 br 7z rar deb rpm dmg msi cab iso"
).split()


def _row(path: bytes, data: bytes, reason: bytes = b"a planted image") -> bytes:
    return path + b"\t" + hashlib.sha256(data).hexdigest().encode() + b"\t" + reason + b"\n"


_KEPT = _row(b"ok/image.elf", _ELF)


class Plant:
    """A temporary repository: a text file, one listed image and the list."""

    def __init__(self, folder: str, listing: bytes | None = _KEPT, base: bool = True) -> None:
        self.root = Path(folder)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.git("init", "-q")
        if base:
            self.add(b"readme.txt", b"words\n")
            self.add(b"ok/image.elf", _ELF)
        if listing is not None:
            self.add(LIST_PATH, listing)

    def git(self, *args: str, data: bytes | None = None) -> bytes:
        return subprocess.run(
            ["git", "-C", str(self.root), *args], input=data, capture_output=True, check=True, env=self.env,
        ).stdout

    def entry(self, mode: str, oid: str, path: bytes, stage: int = 0) -> None:
        record = f"{mode} {oid} {stage}\t".encode() + path + b"\0"
        self.git("update-index", "-z", "--add", "--index-info", data=record)

    def add(self, path: bytes, data: bytes, mode: str = "100644", stage: int = 0) -> None:
        oid = self.git("hash-object", "-w", "--stdin", "--no-filters", data=data).decode().strip()
        self.entry(mode, oid, path, stage)


def _plants():
    """(name, listing, plant, the text its failure must hold or None for green)."""
    add = lambda *entry: lambda p: p.add(*entry)
    drop = lambda path: lambda p: p.git("update-index", "--force-remove", path)
    odd = [b"a b.txt", b"q'\"uote.txt", b"line\nbreak.txt", b"not-\xff-utf8.txt"]
    unnamed, keep = "does not name", _KEPT
    yield "control", keep, lambda p: None, None
    yield "by name only", keep, add(b"x.so", b"just text\n"), unnamed
    yield "by content only", keep, add(b"data.txt", _ELF), unnamed
    yield "archive by name", keep, add(b"x.tar.gz", b"text\n"), unnamed
    yield "archive by content", keep, add(b"blob.dat", _GZIP), unnamed
    yield "changed hash", keep, add(b"ok/image.elf", _ELF + b"x"), "changed"
    yield "listed file gone", keep, drop("ok/image.elf"), "gone"
    text_row = _row(b"ok/image.txt", b"text\n")
    yield "listed file is text now", keep + text_row, add(b"ok/image.txt", b"text\n"), "no longer"
    yield "doubled path", keep + keep, lambda p: None, "doubled path"
    for reason in (b" ", b"\xc2\xa0", b"\xe2\x80\x8b", b"-", b"words \xff"):
        yield f"no reason {reason!r}", _row(b"ok/image.elf", _ELF, reason), lambda p: None, "no reason"
    yield "two fields", keep + b"a\tb\n", lambda p: None, "want path<TAB>"
    yield "four fields", keep[:-1] + b"\tmore\n", lambda p: None, "want path<TAB>"
    yield "empty path", keep + _row(b"", _ELF), lambda p: None, "want path<TAB>"
    yield "bad hash", keep + b"a\tff\treason\n", lambda p: None, "64 lower case hex"
    yield "hash of 65 digits", keep.replace(b"\ta planted", b"0\ta planted"), lambda p: None, "64 lower case hex"
    for wide in (b"ok/*.elf", b"ok/", b"ok"):
        yield f"row {wide!r} is one path", keep + _row(wide, _ELF), add(b"ok/b.elf", _ELF), unnamed
    plain = b"\xef\xbb\xbf# *.dat filter=x\n \r# ident\n*.txt text eol=lf -ident !filter diff=ident\nident text\n"
    yield "attribute rows that change no byte", keep, add(b".gitattributes", plain), None
    changing = (b"filter=x", b"ident", b"working-tree-encoding=UTF-16", b"eol=crlf")
    rows = [b"*.dat " + word + b" diff=x\n" for word in changing] + [b"# note\n*.bin\t-text\t" + word for word in changing]
    rows += [b"*.dat\r" + word + b"\r\n" for word in changing] + [b"\r*.dat text " + word for word in changing]
    rows += [b"[attr]own " + word + b"\n*.dat own\n" for word in changing] + [b'"a b"' + word for word in changing]
    for row in rows + [b"*.dat ident\0\n", b"*.dat eol=crlf\0\n", b"*.dat ident\0x -ident\n", b"# note\0\n"]:
        yield f"attribute row {row!r}", keep, add(b"sub/.gitattributes", row), "other bytes than the index"
    yield "attribute file in another case", keep, add(b".GitAttributes", rows[0]), "other bytes than the index"
    yield "comment and blank", b"# note\n\n" + keep, lambda p: None, None
    for name in odd:
        yield f"odd name text {name!r}", keep, add(name, b"text\n"), None
        yield f"odd name image {name!r}", keep, add(name, _ELF), unnamed
    spaced = _row(b"an image '1'.elf", _ELF)
    yield "listed odd name", keep + spaced, add(b"an image '1'.elf", _ELF), None
    yield "listed name of no UTF-8", keep + _row(odd[3], _ELF), add(odd[3], _ELF), None
    yield "executable file", keep, add(b"data.txt", _ELF, "100755"), unnamed
    yield "link to text", keep, add(b"link", b"readme.txt", "120000"), None
    yield "link named as library", keep, add(b"x.so", b"readme.txt", "120000"), unnamed
    linked = _row(b"l.so", b"readme.txt")
    yield "listed link", keep + linked, add(b"l.so", b"readme.txt", "120000"), "can not be listed"
    yield "submodule", keep, lambda p: p.entry("160000", "1" * 40, b"sub"), "submodule entry"
    yield "unmerged", keep, lambda p: p.entry("100644", "1" * 40, b"m.txt", 2), "unmerged"
    yield "missing object", keep, lambda p: p.entry("100644", "1" * 40, b"m.txt"), "not a readable file"
    tree = lambda p: p.git("write-tree").decode().strip()
    yield "folder with the mode of a file", keep, lambda p: p.entry("100644", tree(p), b"m.txt"), "not a readable file"
    yield "no list", None, lambda p: None, "is not a file of the index"
    yield "list is a link", None, add(LIST_PATH, keep, "120000"), "is not a file of the index"
    yield "list is unmerged", None, add(LIST_PATH, keep, "100644", 2), "is not a file of the index"

    def cut_object(p: Plant) -> None:
        p.add(b"big.txt", b"".join(hashlib.sha256(b"%d" % i).digest() for i in range(9999)))
        oid = p.git("rev-parse", ":big.txt").decode().strip()
        stored = p.root / ".git/objects" / oid[:2] / oid[2:]
        data = stored.read_bytes()
        stored.unlink()  # git writes it read-only
        stored.write_bytes(data[: len(data) // 2])

    yield "object cut short", keep, cut_object, "is cut short"

    def staged_then_rewritten(p: Plant) -> None:
        p.add(b"data.txt", _ELF)
        (p.root / "data.txt").write_bytes(b"text\n")

    yield "index bytes, not work file", keep, staged_then_rewritten, unnamed

    def replaced_by_text(p: Plant) -> None:
        p.add(b"data.txt", _ELF)
        image, text = (p.git("rev-parse", f":{name}").decode().strip() for name in ("data.txt", "readme.txt"))
        p.git("replace", image, text)

    yield "replace ref hides an image", keep, replaced_by_text, unnamed


def _verdict(name: str, failures: list[str], want: str | None) -> bool:
    ok = not failures if want is None else any(want in failure for failure in failures)
    detail = "" if ok else f" (want {want!r}, got {failures!r})"
    print(f"[{'PASS' if ok else 'FAIL'}] self-test {name!r}{detail}")
    return ok


def self_test() -> int:
    for key in [k for k in os.environ if k.startswith("GIT_")]:
        del os.environ[key]  # a caller's repository must not stand in for a planted one
    results = []
    for name, listing, plant, want in _plants():
        with tempfile.TemporaryDirectory() as folder:
            repo = Plant(folder, listing)
            plant(repo)
            results.append(_verdict(name, scan(repo.root)[0], want))
    with tempfile.TemporaryDirectory() as folder:
        empty = Plant(folder, listing=None, base=False)
        results.append(_verdict("empty scan", scan(empty.root)[0], "judged no file"))
    kinds = {f"head-{i}.txt".encode(): head for i, head in enumerate(_HEADS)}
    kinds.update({f"x.{ending}".encode(): b"text\n" for ending in _ENDINGS})
    with tempfile.TemporaryDirectory() as folder:
        repo = Plant(folder)
        for path, data in kinds.items():
            repo.add(path, data)
        failures = scan(repo.root)[0]
    for path, data in kinds.items():
        own = [failure for failure in failures if failure.startswith(f"{_show(path)}:")]
        results.append(_verdict(f"kind {_show(path)} {data[:8]!r}", own, "does not name"))
    with tempfile.TemporaryDirectory() as folder:
        inner = Plant(folder).root / "inner"
        inner.mkdir()
        results.append(_verdict("folder inside a repository", scan(inner)[0], "not the top folder"))
        os.environ["GIT_CEILING_DIRECTORIES"] = folder  # git looks for no repository from here up
        results.append(_verdict("no repository", scan(inner)[0], "rev-parse failed"))
    with tempfile.TemporaryDirectory() as folder:
        repo = Plant(folder)
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--tree", "--root", str(repo.root)]
        for name, env, text in (
            ("command is green on the control", repo.env, None),
            ("git is missing", {**repo.env, "PATH": folder}, "git is not available"),
        ):
            run = subprocess.run(command, capture_output=True, text=True, env=env)
            got = [] if run.returncode == 0 else run.stdout.splitlines()
            results.append(_verdict(name, got, text))
    return 0 if results and all(results) else 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="no compiled file or archive in the tree")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tree", action="store_true", help="scan the repository (the default)")
    mode.add_argument("--self-test", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    failures, judged, good = scan(args.root)
    for path in good:
        print(f"[PASS] listed, unchanged: {_show(path)}")
    for failure in failures:
        print(f"[FAIL] {failure}")
    if not failures:
        print(f"[PASS] {judged} tracked files, {len(good)} of them compiled or archives, all listed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
