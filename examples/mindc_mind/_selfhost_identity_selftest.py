"""Self-tests of the identity partition rules (`--identity-vs`): the merged partition and the allocator
partition. The rules and their helpers stay in _selfhost_identity.py; these plants prove that each guard
of a rule catches its break. At the end: the identity against the seed of the last release (`--identity-vs release`),
its rule, and its controls on the programs of each run."""
import ast
import collections
import hashlib
import os
import pathlib
import re
import struct
import subprocess
import tempfile


def _prologue_elf() -> bytes:
    """A synthetic image whose entry starts with the allocator runtime prologue (has_runtime_prologue)."""
    prologue = bytearray(0x200)
    prologue[:4] = b"\x7fELF"
    struct.pack_into("<Q", prologue, 0x18, 0x400078)           # e_entry
    struct.pack_into("<Q", prologue, 0x20, 0x40)               # e_phoff
    struct.pack_into("<H", prologue, 0x38, 1)                  # e_phnum
    struct.pack_into("<IIQQQQ", prologue, 0x40, 1, 5, 0, 0x400000, 0, 0x200)
    prologue[0x78:0x82] = b"\x49\xb9" + struct.pack("<Q", 0x100_0000 + (1 << 30) - 4096)
    return bytes(prologue)


def _alloc_partition_selftest() -> bool:
    """The partition rule must catch a planted stray difference and a prologue on an identical image."""
    from _selfhost_identity import _alloc_partition_compare
    elf = b"\x7fELF" + bytes(0x100)
    prologue = _prologue_elf()
    ok = lambda b: (0, b, b"")
    stray = [("t/stray", ok(elf), ok(elf + b"\x01"))]                     # a plain image that differs
    allowed = [("t/allowed", ok(elf), ok(bytes(prologue)))]                 # a prologue image
    same_prologue = [("t/same", ok(bytes(prologue)), ok(bytes(prologue)))]  # identical but explicit-layout
    fake = lambda image: (0, b"")  # the synthetic images are never executed
    return (_alloc_partition_compare(stray, set(), 1, 0, True, fake)[0] == 1
            and _alloc_partition_compare(same_prologue, set(), 1, 0, True, fake)[0] == 1
            and _alloc_partition_compare(allowed, set(), 1, 0, True, fake)[0] == 0)


def _note_elf(note: bytes, mark: int) -> bytes:
    """Synthetic ELF whose only program header is a PT_NOTE. `mark` differs the image, not the note."""
    blob = bytearray(0x80 + len(note))
    blob[:4] = b"\x7fELF"
    struct.pack_into("<Q", blob, 0x20, 0x40)
    struct.pack_into("<H", blob, 0x38, 1)
    struct.pack_into("<IIQQQQ", blob, 0x40, 4, 4, 0x78, 0, 0, len(note))
    blob[0x78:0x78 + len(note)] = note
    blob[-1] = mark
    return bytes(blob)


def _row_shape_ok() -> bool:
    """expect_exit rows are admitted, refusal rows are not, and the identity row is the unknown-symbol site."""
    from _selfhost_identity import _REPO, _add_keys
    from _w8_native import _libc_admitted
    mind = _REPO / "examples/mindc_mind"
    table = ast.literal_eval((mind / "testdata/native_libc_rows/ROWS.txt").read_text())
    libc, _admit = _libc_admitted(table)
    refused = [f"examples/mindc_mind/{r['fixture']}" for r in table if r.get("refusal") and not r.get("front_door")]
    admitted = [f"examples/mindc_mind/{r['fixture']}" for r in table if "expect_exit" in r and not r.get("front_door")]
    if not refused or any(n in libc for n in refused) or any(n not in libc for n in admitted):
        return False
    name = "examples/mindc_mind/testdata/native_libc_io/generated_source.mind"
    keys: dict[str, set] = collections.defaultdict(set)
    pos: dict[str, dict] = collections.defaultdict(dict)
    _add_keys(keys, pos, name, (mind / "testdata/native_libc_io/identity_row.txt").read_text())
    return "lane.extern.unknown_symbol" in keys[name] and (1, 17) in pos[name].get("lane.extern.unknown_symbol", ())


def _merged_selftest() -> bool:
    """A clean set passes, and removing any class guard makes one planted case fail."""
    from _frozen_native_oracle import stack_mark_controls
    from _selfhost_alloc_rows import full_note_selftest
    from _selfhost_identity import _merged_partition
    elf = lambda tag: b"\x7fELF" + bytes(0x100) + tag
    pro, ok = _prologue_elf(), lambda b: (0, b, b"")
    pro_eq, pro_b = bytearray(pro), bytearray(pro)
    pro_eq[0x100], pro_b[0x101] = 9, 3
    pro_eq, pro_b = bytes(pro_eq), bytes(pro_b)
    note_a, note_b = _note_elf(b"AAAA", 1), _note_elf(b"BBBB", 2)
    generic = (3, b"", b"error[backend-native]: unsupported construct; use --backend=mlir\n")
    code = (3, b"", b"error[E2039]: extern block: this calling convention has no ABI\n")
    lane = (3, b"", b"error[native-lane]: the program is outside candidate native-lane-v1 (lane.extern.arity) at line 2\n")
    other = (3, b"", b"error[E0001]: no\n")
    runs = {elf(b"a"): (0, b"x"), elf(b"b"): (0, b"x"), elf(b"c"): (0, b"y"), elf(b"d"): (-11, b""), pro: (33, b""),
            elf(b"e"): (33, b""), elf(b"L"): (33, b"x"), pro_eq: (0, b"x"), pro_b: (33, b""),
            note_a: (0, b"q"), note_b: (0, b"q"), elf(b"T"): None, elf(b"U"): None, elf(b"r1"): (1, b"\x01" + bytes(7)),
            elf(b"c0"): (0, bytes(8)), elf(b"c2"): (2, bytes(8)), elf(b"s70"): (70, b""), elf(b"z3"): (3, b""),
            elf(b"t4"): (-4, b"ab"), elf(b"s7o"): (70, b"ab"), elf(b"c4"): (4, b"abX"), elf(b"c5"): (4, b"zz")}
    msg = b"error[native-lane]: the program is outside candidate native-lane-v1 ("
    keyed = lambda key, line: (3, b"", msg + key + b") in fn `f` at line " + line + b", column 1 of the composed user image.\n")
    at = lambda key, line, col: (3, b"", msg + key + b") at line " + line + b", column " + col + b" of the composed user image.\n")
    sres, ext = "fn f() -> String {\n    1\n}\n", keyed(b"lane.extern.type", b"1")
    std_site = lambda fn: (3, b"", msg + b"lane.string.result) in fn `" + fn + b"` in the std region. No artifact written.\n")
    std_g = "pub fn g(s: String) -> String {\n    1\n}\n"
    std_key = lambda key, fn: (3, b"", msg + key + b") in fn `" + fn + b"` in the std region. No artifact written.\n")
    std_b = "pub fn g(s: String) -> String {\n    let mut o: String = s;\n    o\n}\n"
    std_h = "pub fn h() -> i64 {\n    let mut o: String = s;\n    1\n}\n"
    std_c = "pub fn g(s: String) -> String {\n    // let mut o: String = s;\n    s\n}\n"
    plain_generic = (3, b"", b"error[backend-native]: unsupported construct\n")
    std_sha = "pub fn sha(n: i64) -> i64 {\n    let z: i64 = __mind_free(n);\n    return z;\n}\n"

    def fake(image, args=(), env=None):
        if args:
            return (len(args), b"")
        if env is not None:
            return (int(env.get("EXIT", "0")), b"")
        return runs[image] if image in runs else (0, b"")

    lit, plain = 'fn main() { print("a"); }\n', "fn main() { 1 }\n"
    free_loop = "fn main() -> i64 {\n    let mut i: i64 = 0;\n    while i < 2 {\n        let f: i64 = __mind_free(i);\n        i = i + 1;\n    }\n    return i;\n}\n"
    directed = "// mind: native_alloc = bump\n" + free_loop
    for_bound = "fn bound(n: i64) -> i64 {\n    let z: i64 = __mind_free(n);\n    return n;\n}\nfn main() -> i64 {\n    let mut a: i64 = 0;\n    for i in 0..bound(2) {\n        a = a + 1;\n    }\n    return a;\n}\n"
    sha_loop = "fn main() -> i64 {\n    let mut i: i64 = 0;\n    while i < 1 {\n        let r: i64 = sha(i);\n        i = i + 1;\n    }\n    return i;\n}\n"
    lit_loop = 'fn main() -> i64 {\n    while i < 2 {\n        let f: i64 = __mind_free(i);\n    }\n    print("z");\n    return 0;\n}\n'
    cond_free = "fn main() -> i64 {\n    while __mind_free(i) < 2 {\n        i = i + 1;\n    }\n    return i;\n}\n"
    via_g = "fn h() {\n    g()\n}\nfn main() {\n    h()\n}\n"
    ua_nol = "fn main() -> i64 {\n    let p: i64 = __mind_alloc(8);\n    return 0;\n}\n"  # a user allocation call, no ret0 line: no class
    ua = "// mind: native_alloc = ret0\n" + ua_nol  # the opt-in line: bit 5
    ua_note, ua_dir = "fn main() -> i64 {\n    // __mind_alloc(8)\n    return 0;\n}\n", "// mind: native_alloc = bump\n" + ua
    ua_re = ua.replace("__mind_alloc(8)", "__mind_realloc(0, 8)")
    rows = lambda keys=None, libc=(), alloc=None, admit=None, pos=None, alloc_class=None, std="": {"libc": frozenset(libc), "keys": keys or {}, "alloc": alloc or {}, "admit": admit or {}, "pos": pos or {}, "alloc_class": alloc_class or {}, "std": std}
    arity = {"named": frozenset({"lane.extern.arity"})}
    exf = rows({"ex": frozenset({"lane.extern.unknown_symbol"})}, pos={"ex": {"lane.extern.unknown_symbol": frozenset({(1, 17)})}})
    admit_ok, kb = rows(libc={"adm"}, admit={"adm": [(42, {"EXIT": "42"}, (), None)]}), "examples/mindc_mind/testdata/native_avx2/k3_bank.mind"
    k87, ref1, cand0 = "fn main() { __mind_group_bank_i64(0, 0, 0, 0, 35) }\n", ok(elf(b"r1")), ok(elf(b"c0"))

    cr_hash = bytes(range(32))
    cr_old, cr_new = _note_elf(bytes(32), 1), _note_elf(cr_hash, 1)
    cr_code = bytes(b if i != 0x10 else 9 for i, b in enumerate(cr_new))  # a code byte before the descriptor
    sn_old, sn_new = _note_elf(bytes(8), 1), _note_elf(b"\x01" * 8, 1)  # a PT_NOTE under 32 B has no descriptor: no class
    rust = lambda note=cr_hash, mic3=b"..__mind_alloc_checked..", none=False, gap=None: {**rows(), "rust_ref": lambda _t: None if none else (note, mic3), "gap_rows": gap or {}}
    other, row = bytes(range(1, 33)), {"cr": cr_hash.hex()}  # a reference hash that is not the candidate note; one row for the program "cr"

    def sn(kind, text=b"S" + plain.encode(), code=0):  # an image with a whole note: header, name, digest
        note = struct.pack("<III8s", 5, 32, kind, b"MIND") + hashlib.sha256(text).digest()
        image = bytearray(_note_elf(note, 0))
        image[0x10] = code
        return ok(bytes(image))
    code_row = lambda tag, want=None: {**rows(), "code_rows": {"cc": (hashlib.sha256(elf(tag)).hexdigest(), want)}}

    def v(name, text, ref, cand, facts):
        return _merged_partition({name: text}, [(name, ref, cand)], facts, 1, 0, True, fake)
    clean = [("lit", lit, ok(elf(b"a")), ok(elf(b"b"))), ("same", plain, ok(elf(b"a")), ok(elf(b"a"))),
             ("named", plain, generic, lane), ("kept", plain, lane, lane)]
    pairs = [(n, r, c) for n, _, r, c in clean]
    good = _merged_partition({n: t for n, t, _, _ in clean}, pairs, rows(arity), 1, 0, True, fake) == 0
    died = lambda alloc, text=free_loop: v("al", text, ok(elf(b"d")), ok(pro), rows(alloc=alloc))
    cases = [
        ("lit", lit, ok(elf(b"a")), ok(elf(b"c")), rows(), 1), ("stray", plain, ok(elf(b"a")), ok(elf(b"b")), rows(), 1),
        ("fo", plain, ok(elf(b"a")), ok(elf(b"b")), {**rows(), "full": {"fo": ""}}, 0), ("fo", plain, ok(elf(b"a")), ok(elf(b"c")), {**rows(), "full": {"fo": ""}}, 1),
        ("fo", plain, ok(elf(b"a")), ok(elf(b"b")), {**rows(), "full": {"fo": "type 2"}}, 1), ("fo", plain, ok(elf(b"a")), ok(elf(b"a")), {**rows(), "full": {"fo": "type 1"}}, 1),
        ("lit", lit, ok(elf(b"a")), ok(elf(b"a")), rows(), 1), ("nt", lit, ok(note_a), ok(note_b), rows(), 1),
        ("to", lit, ok(elf(b"T")), ok(elf(b"U")), rows(), 1), ("ip", plain, ok(pro), ok(pro), rows(), 1),
        ("lp", lit, ok(elf(b"a")), ok(pro_eq), rows(), 1), ("rp", free_loop, ok(pro), ok(pro_b), rows(), 1),
        ("adm", plain, generic, ok(elf(b"a")), rows(), 1), ("adm", plain, generic, ok(elf(b"a")), admit_ok, 2),
        ("adm", plain, generic, ok(elf(b"a")), rows(libc={"adm"}, admit={"adm": [(7, {"EXIT": "42"}, (), None)]}), 1),
        ("adm", plain, generic, ok(elf(b"a")), rows(libc={"adm"}, admit={"adm": [(1, {}, ("8",), b""), (0, {}, (), None)]}), 2),
        ("adm", plain, generic, ok(elf(b"a")), rows(libc={"adm"}, admit={"adm": [(1, {}, ("8",), b"x")]}), 1),
        (kb, k87, ref1, cand0, rows(), 0), (kb[:-5] + "_x.mind", k87, ref1, cand0, rows(), 1),
        (kb, k87, ok(elf(b"e")), cand0, rows(), 1), (kb, k87, ref1, ok(elf(b"c2")), rows(), 1),
        (kb, k87, ref1, ok(elf(b"c")), rows(), 1), (kb, k87, cand0, ref1, rows(), 1),
        ("adm", plain, other, ok(elf(b"a")), admit_ok, 1), ("named", plain, generic, lane, rows(), 1),
        ("named", plain, code, lane, rows(arity), 2), ("named", plain, ok(elf(b"a")), lane, rows(), 1),
        ("named", plain, ok(elf(b"a")), lane, rows(arity), 2),
        ("ex", plain, generic, at(b"lane.extern.unknown_symbol", b"1", b"17"), exf, 2),
        ("ex", plain, generic, at(b"lane.extern.callconv", b"1", b"17"), exf, 1),
        ("ex", plain, generic, at(b"lane.extern.unknown_symbol", b"9", b"1"), exf, 1),
        ("ex", plain, ok(elf(b"a")), at(b"lane.extern.callconv", b"1", b"1"), exf, 1),
        ("lv", free_loop, ok(elf(b"L")), ok(pro), rows(alloc={"lv": (33, ())}), 1),
        ("al", lit, ok(elf(b"d")), ok(elf(b"e")), rows(alloc={"al": (33, ())}), 0),
        ("s", sres, generic, keyed(b"lane.string.result", b"1"), rows(), 2),
        ("s", sres, generic, keyed(b"lane.string.result", b"2"), rows(), 1),
        ("s", sres, generic, keyed(b"lane.string.binding", b"1"), rows(), 1),
        ("s", plain, generic, std_site(b"g"), {**rows(), "std": std_g}, 1),
        ("s", "fn main() {\n    g()\n}\n", generic, std_site(b"g"), {**rows(), "std": std_g}, 2),
        ("s", "fn other() {\n    g()\n}\nfn main() { 1 }\n", generic, std_site(b"g"), {**rows(), "std": std_g}, 1),
        ("s", plain, generic, std_site(b"g"), {**rows({"s": frozenset({"lane.string.result"})}), "std": std_g}, 2),
        ("s", plain, generic, std_site(b"h"), {**rows(), "std": std_g}, 1),
        ("corpus/w3_extern_x", plain, generic, ext, rows(), 1), ("w3_extern_x", plain, generic, ext, rows(), 1),
        ("nf", plain, ok(elf(b"a")), ok(pro_eq), rows(), 1),
        ("bd", directed, ok(elf(b"d")), ok(pro), rows(alloc={"bd": (33, ())}), 1),
        ("bp", free_loop, ok(elf(b"d")), ok(pro), rows(alloc={"bp": (33, ())}, alloc_class={"bp": "BUMP"}), 1),
        ("fb", for_bound, ok(elf(b"d")), ok(pro), rows(alloc={"fb": (33, ())}), 1),
        ("rk", plain, ok(elf(b"d")), ok(pro), rows(alloc={"rk": (33, ())}, alloc_class={"rk": "RECLAIM"}), 0),
        ("sh", sha_loop, ok(elf(b"d")), ok(pro), rows(alloc={"sh": (33, ())}, std=std_sha), 0),
        ("lf", lit_loop, ok(elf(b"a")), ok(pro_eq), rows(), 1),
        ("wc", cond_free, ok(elf(b"d")), ok(pro), rows(alloc={"wc": (33, ())}), 0),
        ("s", via_g, generic, std_site(b"g"), {**rows(), "std": std_g}, 2),
        ("gt", plain, generic, plain_generic, rows(), 2), ("gt", plain, other, plain_generic, rows(), 1),
        ("gt", plain, generic, (3, b"", plain_generic[2] + b"more\n"), rows(), 1),
        ("gt", plain, generic, (1, b"", plain_generic[2]), rows(), 1),
        ("s", via_g, generic, std_key(b"lane.string.binding", b"g"), {**rows(), "std": std_b}, 2),
        ("s", via_g, generic, std_key(b"lane.string.binding", b"g"), {**rows(), "std": std_g}, 1),
        ("s", via_g, generic, std_key(b"lane.string.binding", b"g"), {**rows(), "std": std_g + std_h}, 1),
        ("s", via_g, generic, std_key(b"lane.string.binding", b"g"), {**rows(), "std": std_c}, 1),
        # user allocation returns 0: runs equal, or the reference stops (70) or dies and the candidate exits as its row
        ("ua", ua, ok(elf(b"a")), ok(elf(b"b")), rows(), 0), ("ua", ua_re, ok(elf(b"a")), ok(elf(b"b")), rows(), 0),
        ("ua", ua_note, ok(elf(b"a")), ok(elf(b"b")), rows(), 1), ("ua", ua_dir, ok(elf(b"a")), ok(elf(b"b")), rows(), 1),
        ("ua", ua_nol, ok(elf(b"a")), ok(elf(b"b")), rows(), 1),
        ("ua", ua, ok(elf(b"a")), ok(elf(b"c")), rows(), 1), ("ua", ua, ok(note_a), ok(note_b), rows(), 1),
        ("ua", ua, ok(elf(b"s70")), ok(elf(b"z3")), rows(alloc={"ua": (3, ())}), 0),
        ("ua", ua, ok(elf(b"s70")), ok(elf(b"z3")), rows(alloc={"ua": (4, ())}, alloc_class={"ua": "RECLAIM"}), 1),
        ("ua", ua, ok(elf(b"s70")), ok(elf(b"z3")), rows(), 0), ("ua", ua, ok(elf(b"s7o")), ok(elf(b"c5")), rows(), 1),
        ("ua", ua, ok(elf(b"d")), ok(elf(b"z3")), rows(alloc={"ua": (3, ())}), 0),
        ("ua", ua, ok(elf(b"a")), ok(pro), rows(), 1),
        # the reference stopped at the allocator (signal 4 / exit 70) and the candidate printed its bytes first: accepted
        ("ua", ua, ok(elf(b"t4")), ok(elf(b"c4")), rows(), 0), ("ua", ua, ok(elf(b"t4")), ok(elf(b"c5")), rows(), 1),
        ("ua", ua, ok(elf(b"d")), ok(elf(b"c4")), rows(), 1),
        ("ua", ua, ok(elf(b"t4")), ok(elf(b"c4")), rows(alloc={"ua": (5, ())}, alloc_class={"ua": "BUMP"}), 1),
        # checked record note: differs in the PT_NOTE descriptor only, equal to the Rust reference hash, reference names the callee
        ("cr", plain, ok(cr_old), ok(cr_new), rust(), 2), ("cr", plain, ok(cr_old), ok(_note_elf(cr_hash, 2)), rust(), 1), ("cr", plain, ok(cr_old), ok(cr_code), rust(), 1),
        ("cr", plain, ok(cr_old), ok(cr_new), rust(note=bytes(31) + b"\x01"), 1), ("cr", plain, ok(cr_old), ok(cr_new), rust(mic3=b"__mind_alloc"), 1),
        ("cr", plain, ok(cr_old), ok(cr_new), rust(none=True), 1), ("cr", plain, ok(cr_old), ok(cr_new), rows(), 1),
        ("cr", plain, ok(cr_old), ok(cr_new + b"\x00"), rust(), 1), ("cr", lit, ok(cr_old), ok(cr_new), rust(), 1),
        ("cr", plain, ok(cr_old), ok(cr_new), rust(note=cr_hash[:31] + b"\xff"), 1), ("cr", plain, ok(sn_old), ok(sn_new), rust(note=sn_new[0x60:0x80]), 1),
        ("cr", plain, ok(_note_elf(cr_hash[:4] + bytes(32), 1)), ok(_note_elf(cr_hash + bytes(4), 1)), rust(), 1),  # the hash is not the last 32 B of the PT_NOTE
        # note gap by its row: the row note, a reference hash that differs, the callee; a changed digit, an equal reference, no callee,
        # a changed code byte, a row of another program, or no row is red
        ("cr", plain, ok(cr_old), ok(cr_new), rust(note=other, gap=row), 2), ("cr", plain, ok(cr_old), ok(cr_new), rust(gap=row), 1),
        ("cr", plain, ok(cr_old), ok(cr_new), rust(note=other, gap={"cr": ("f" if cr_hash.hex()[0] != "f" else "e") + cr_hash.hex()[1:]}), 1),
        ("cr", plain, ok(cr_old), ok(cr_new), rust(note=other, mic3=b"__mind_alloc", gap=row), 1), ("cr", plain, ok(cr_old), ok(cr_code), rust(note=other, gap=row), 1),
        ("cr", plain, ok(cr_old), ok(cr_new), rust(note=other, gap={"cs": cr_hash.hex()}), 1), ("cr", plain, ok(cr_old), ok(cr_new), rust(note=other), 1),
        # source note: type 2, the hash of the std prefix and the program, no other byte; code by its row: its code, and a run that is
        # equal or the exit of its row
        ("sn", plain, sn(1, b"r"), sn(2), rows(std="S"), 2), ("sn", plain, sn(1, b"r"), sn(1), rows(std="S"), 1), ("sn", lit, sn(1, b"r"), sn(2, b"S" + lit.encode()), rows(std="S"), 1),
        ("sn", plain, sn(1, b"r"), sn(2), rows(std="T"), 1), ("sn", plain, sn(1, b"r"), sn(2, code=7), rows(std="S"), 1),
        ("cc", plain, ok(elf(b"a")), ok(elf(b"b")), code_row(b"b"), 0), ("cc", plain, ok(elf(b"a")), ok(elf(b"b")), code_row(b"a"), 1),
        ("cc", plain, ok(elf(b"a")), ok(elf(b"c")), code_row(b"c"), 1), ("cc", plain, ok(elf(b"a")), ok(elf(b"z3")), code_row(b"z3", 3), 0),
        ("cc", plain, ok(elf(b"a")), ok(elf(b"z3")), code_row(b"z3", 4), 1), ("cd", plain, ok(elf(b"a")), ok(elf(b"b")), code_row(b"b"), 1),
    ]
    return (good and _row_shape_ok() and not stack_mark_controls() and full_note_selftest() and all(v(*c[:5]) == c[5] for c in cases)
            and died({"al": (33, ())}) == 0 and died({"al": (2, ("a", "b"))}) == 0
            and died({"al": (34, ())}) == 1 and died({}) == 1 and _literal_partition_selftest())


def _partition_compare(source: dict[str, str], pairs: list, std_literals: int, jobs: int, min_images: int) -> int:
    """String-literal identity. A literal-free program keeps the same image; a program with a literal
    gets a different image that runs to the same exit and stdout. A refusal must repeat.
    0 = all hold, 1 = a violation, 2 = nothing compared."""
    from concurrent.futures import ThreadPoolExecutor
    from _selfhost_identity import elf_note, run_image, string_literals
    is_image = lambda r: r[0] == 0 and r[1][:4] == b"\x7fELF"
    bad, same, changed, refused = [], [], [], 0
    for name, ref, cand in pairs:
        lits = string_literals(source[name])
        if ref[0] < 0 or cand[0] < 0:
            bad.append(f"{name}: crash ref={ref[0]} cand={cand[0]}")
        elif not is_image(ref) and not is_image(cand):
            refused += 1
            if ref != cand:
                bad.append(f"{name}: refusal differs: ref rc={ref[0]} cand rc={cand[0]}")
        elif is_image(ref) != is_image(cand):
            bad.append(f"{name}: ref {'image' if is_image(ref) else 'refusal'}, cand {'image' if is_image(cand) else 'refusal'}")
        elif (ref[1] == cand[1]) == (lits == 0):
            (same if lits == 0 else changed).append((name, lits, ref[1], cand[1]))
        else:
            bad.append(f"{name}: {lits} string literal(s) in the text, image {'unchanged' if lits else 'changed'}")
    with ThreadPoolExecutor(jobs) as pool:
        runs = list(pool.map(lambda c: (run_image(c[2]), run_image(c[3])), changed))
    equal = unrun = 0
    for (name, lits, ref_image, cand_image), (ref_run, cand_run) in zip(changed, runs):
        if elf_note(ref_image) != elf_note(cand_image):
            bad.append(f"{name}: the PT_NOTE differs (the literal handle must not move the trace hash)")
            verdict = "NOTE DIFFERS"
        elif ref_run is None and cand_run is None:
            unrun += 1
            verdict = "unrun (both time out)"
        elif ref_run != cand_run:
            bad.append(f"{name}: ref run {ref_run if ref_run is None else ref_run[0]} cand run {cand_run if cand_run is None else cand_run[0]}, output differs")
            verdict = "RUN DIFFERS"
        else:
            equal += 1
            verdict = f"run equal exit={ref_run[0]} stdout={len(ref_run[1])}B"
        print(f"  DIFF  {name}: {lits} literal(s), image {len(ref_image)} -> {len(cand_image)} B, {verdict}")
    for name, _, image, _ in same:
        print(f"  SAME  {name}: no literal, image {len(image)} B")
    for b in bad:
        print("  FAIL  " + b)
    print(f"PARTITION programs={len(pairs)} literal_free_same={len(same)} literal_bearing_changed={len(changed)} "
          f"run_equal={equal} unrun={unrun} refusals_equal={refused} violations={len(bad)} std_blob_literals={std_literals}")
    return 1 if bad else 2 if len(same) + len(changed) < min_images or not changed else 0


def _literal_partition_selftest() -> bool:
    """The string-literal partition runs: an unchanged image with no literal gives 2 (nothing compared), a changed one
    gives 1, and an unchanged image of a text with a literal gives 1 (the literal counter is read)."""
    import contextlib
    import io
    a, b = (0, b"\x7fELF" + bytes(60), b""), (0, b"\x7fELF" + bytes(59) + b"\x01", b"")
    free, lit = {"p": "fn main() { 1 }\n"}, {"p": 'fn main() { print("a"); }\n'}
    with contextlib.redirect_stdout(io.StringIO()):
        return (_partition_compare(free, [("p", a, a)], 0, 1, 0) == 2 and _partition_compare(free, [("p", a, b)], 0, 1, 0) == 1
                and _partition_compare(lit, [("p", a, a)], 0, 1, 0) == 1)


SEED_FILE = "examples/mindc_mind/testdata/selfhost_loop/stage1.elf"
REFERENCE_FILE = "examples/mindc_mind/testdata/IDENTITY_REFERENCE.txt"
CROSSING_FILE = "examples/mindc_mind/testdata/IDENTITY_CROSSING.tsv"
RELEASE_FLOOR = (1362, 926)  # programs tried, programs that both compilers built and that were compared: the crossing. Only up.


def _reference_rows(text: str) -> tuple[str, str, tuple[int, int]]:
    """(commit, SHA-256 of its seed, the floors) of REFERENCE_FILE. A floor under RELEASE_FLOOR is an error."""
    rows = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    named, floors = (re.fullmatch(p, r) for p, r in zip((r"([0-9a-f]{40}) ([0-9a-f]{64})", r"(\d+) (\d+)"), rows + ["", ""]))
    if len(rows) != 2 or not named or not floors:
        raise ValueError(f"{REFERENCE_FILE}: it holds one line `commit sha256` and one line `tried compared`")
    floor = (int(floors[1]), int(floors[2]))
    if floor[0] < RELEASE_FLOOR[0] or floor[1] < RELEASE_FLOOR[1]:
        raise ValueError(f"{REFERENCE_FILE}: the floors {floor} are under {RELEASE_FLOOR}; a floor only goes up")
    return named[1], named[2], floor


def _is_image(got: tuple) -> bool:
    return got[0] == 0 and got[1][:4] == b"\x7fELF"


def _release_class_of(name: str, _text: str, ref: tuple, cand: tuple, facts: dict) -> tuple[str | None, str]:
    """(class, why); None is a violation. The reference is the seed of the last release: each program is equal, or a row names
    it. A row of testdata/native_lane_values/CODE_ROWS.tsv states the SHA-256 of another code, a row of a refusal its key, and a
    row of a program that is built now its exit. An image at level full may have other bytes: its note is checked, and it runs equal."""
    from _selfhost_identity import _KEY_NAME, _accepts_key, _no_note
    if ref[0] < 0 or cand[0] < 0:
        return None, f"crash ref={ref[0]} cand={cand[0]}"
    if ref == cand and not _is_image(cand):
        return "refusal equal", ""
    if not _is_image(cand):
        key = (_KEY_NAME.findall(cand[2].decode(errors="replace")) or [""])[0]
        if cand[0] == 3 and cand[1] == b"" and _accepts_key(name, key, cand[2], facts["keys"].get(name, frozenset()), facts):
            return ("refused by its row" if _is_image(ref) else "named refusal"), cand[2].decode(errors="replace").strip()
        return None, f"{'an image' if _is_image(ref) else 'a refusal'} in the release, now rc={cand[0]} {key or cand[2][:60]!r}, and no row names it"
    if not _is_image(ref):
        return ("newly admitted", f"candidate image {len(cand[1])} B") if name in facts["admit"] else (None, "refused in the release, built now, and no row states its exit")
    if name in facts["full"]:
        why = facts["full"][name]
        return (None, f"native_opt full note: {why}") if why else ("identical" if ref[1] == cand[1] else "native_opt full", "")
    if ref[1] == cand[1]:
        return "identical", ""
    code, row = hashlib.sha256(_no_note(cand[1])).hexdigest(), facts["code_rows"].get(name)
    return ("code by its row", code[:16]) if row and row[0] == code else (None, f"{len(ref[1])} -> {len(cand[1])} B, its code {code} has no row")


def _release_partition(source: dict[str, str], pairs: list, facts: dict, floor: tuple[int, int], jobs: int, quiet: bool = False, runner=None) -> int:
    """_merged_partition with the rule of the release. Red too: a program without a pair, or a count under its floor."""
    from _selfhost_identity import _merged_partition
    missing = sorted(set(source) - {name for name, *_ in pairs})
    built = sum(_is_image(ref) and _is_image(cand) for _, ref, cand in pairs)
    if not quiet:
        print(f"RELEASE programs tried={len(pairs)} (floor {floor[0]}) built by both={built} (floor {floor[1]}) missing={missing}")
    judged = _merged_partition(source, pairs, {**facts, "class_of": _release_class_of}, jobs, floor[1], quiet, runner)
    return 1 if missing or len(pairs) < floor[0] or built < floor[1] else judged


def _release_controls(source: dict[str, str], pairs: list, facts: dict, floor: tuple[int, int], seed: bytes, named) -> list[str]:
    """The planted cases that did not end as they must, on the programs of this run. Nothing that differs ends 0; one changed byte, one
    missing program and one new refusal end 1; and `named`, the check that the reference of this run passed, is red for one other byte."""
    same = [(name, ref, ref) for name, ref, _ in pairs]
    judge = lambda plant: _release_partition(source, plant, facts, floor, 1, True, lambda *_: (0, b""))  # noqa: E731
    at = next(i for i, (name, ref, _) in enumerate(same) if _is_image(ref) and name not in facts["full"])
    ref = same[at][1]
    put = lambda cand: same[:at] + [(same[at][0], ref, cand)] + same[at + 1:]  # noqa: E731
    byte = lambda data: data[:len(data) // 2] + bytes([data[len(data) // 2] ^ 1]) + data[len(data) // 2 + 1:]  # noqa: E731
    refusal = b"error[native-lane]: the program is outside candidate native-lane-v1 (lane.planted.refusal) at line 1, column 1 of the composed user image.\n"
    got = {"nothing differs": judge(same) == 0, "one changed byte": judge(put((0, byte(ref[1]), b""))) == 1,
           "one missing program": judge(same[:at] + same[at + 1:]) == 1, "one new refusal": judge(put((3, b"", refusal))) == 1,
           "a reference with one other byte": named(seed) and not named(byte(seed))}
    print("\n".join(f"  {'PASS' if right else 'FAIL'}  control: {case}" for case, right in got.items()))
    return [case for case, right in got.items() if not right]


def release_identity(candidate: str | None, extra: list[tuple[str, str]]) -> int:
    """The identity of `candidate` with the seed of the last release: what changed since that release. What changed up to it stands
    in CROSSING_FILE. 0 = each program is equal or named by a row, 1 = a violation or a reference that is not the named seed."""
    from _selfhost_identity import _REPO, _identity_pairs, _row_facts, core_limit_check, full_note_facts, full_note_selftest, run_image
    jobs, (commit, digest, floor) = len(os.sched_getaffinity(0)), _reference_rows((_REPO / REFERENCE_FILE).read_text())
    shown = subprocess.run(["git", "show", f"{commit}:{SEED_FILE}"], cwd=_REPO, capture_output=True)
    named = lambda data: hashlib.sha256(data).hexdigest() == digest  # noqa: E731
    if shown.returncode or not named(shown.stdout):
        print(f"FAIL  the reference: the seed of {commit} is not in this checkout or is not {digest}: {shown.stderr.decode(errors='replace').strip()[:200]}")
        return 1
    print(f"REFERENCE seed of {commit}, sha256={digest}. This step shows what changed since release 0.10.9; what changed up to it stands in {CROSSING_FILE}")
    if not candidate or not core_limit_check(run_image):
        return print("FAIL  --identity-vs release needs --compiler ELF and a core limit") or 1
    with tempfile.TemporaryDirectory() as td:
        reference = pathlib.Path(td, "release_seed.elf")
        reference.write_bytes(shown.stdout)
        reference.chmod(0o755)
        programs, std, pairs, compile_cand = _identity_pairs(str(reference), candidate, extra, _REPO, jobs, False)
    source, facts = dict(programs), _row_facts(_REPO, dict(programs))
    notes, types = full_note_facts(source, pairs, std, compile_cand, jobs)
    stated = {name: [(want, None, args, None)] for name, (want, args) in facts["alloc"].items()}
    facts |= {"full": notes, "admit": {**stated, **facts["admit"]}}
    if not full_note_selftest() or not types[1] or not types[2] or not _merged_selftest():
        print("FAIL  the note rule or the partition missed a planted break, or no image at level full was compared")
        return 1
    return 1 if _release_controls(source, pairs, facts, floor, shown.stdout, named) else _release_partition(source, pairs, facts, floor, jobs)
