#!/usr/bin/env python3
"""compose.py DRIVER OUT: compiles a test program for the parts nb_opt_side*.mind with the frozen native compiler.
The program is std, the parser parts with their imports, the parts of the rule and DRIVER, in the order of the imports.
compose.py --compiler OUT: the native compiler itself with the rule in it: main.mind in memory with one call more,
where a function is lowered. compose.py --run COMPILER PROGRAM OUT: compiles PROGRAM with such a compiler.
main.mind does not import the parts of the rule yet, so nothing else composes them."""
import pathlib
import re
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from _selfhost_sources import COMPILER_COMPONENTS, SELF_MAGIC, capture_bundle, start_child  # noqa: E402


def with_imports(roots: list[str]) -> list[str]:
    """The part files that the roots reach by `import`, each behind the parts that it imports."""
    order: list[str] = []
    seen: set[str] = set()

    def visit(name: str) -> None:
        path = HERE / f"{name}.mind"
        if name in seen or not path.is_file():
            return
        seen.add(name)
        for other in re.findall(r"(?m)^import (\w+);", path.read_text(encoding="utf-8")):
            visit(other)
        order.append(name)

    for root in roots:
        visit(root)
    return order


# The calls that main.mind gets when it imports the rule: (text of today, text with the rule).
SEAM = (
    ("""    if hm_route_home(buf, node, route) == 1 {
        return nb_lower_fn_home_ctx(""", """    let side: i64 = nbsv_verdict(buf, node, nbsd_fn(buf, node, ordered, n_fns, uses_argv / 64));
    if side != node {
        return nb_lower_fn_home_ctx(buf, side, is_entry, calls, ncalls0, srt, frt, uses_argv, ordered, n_fns, rod, ctx);
    }
    if hm_route_home(buf, node, route) == 1 {
        return nb_lower_fn_home_ctx("""),
    ("""    let dense: i64 = __mind_load_i64(hm_fn_counts(buf, node) + 16);
    if nb_arena_short(dense * 256""", """    let dense: i64 = nbsd_room(__mind_load_i64(hm_fn_counts(buf, node) + 16), body);
    if nb_arena_short(dense * 256"""),
    ("""+ nb_alloc_ret0_flag(tokens, src_addr, user_lo, src_len, ctx);""",
     """+ nb_alloc_ret0_flag(tokens, src_addr, user_lo, src_len, ctx);
    let uses_argv: i64 = if (uses_argv / 32) % 2 == 0 { uses_argv + user_lo * 64 } else { uses_argv };"""),
)


def compile_with(compiler: pathlib.Path, image: bytes, out: pathlib.Path) -> int:
    done = start_child([str(compiler)], image, capture_output=True)
    if done.returncode != 0 or not done.stdout.startswith(b"\x7fELF"):
        print(f"compose: exit {done.returncode}: {done.stderr[-600:].decode('utf-8', 'replace')}", file=sys.stderr)
        return 1
    out.write_bytes(done.stdout)
    out.chmod(0o755)
    return 0


def main() -> int:
    seed = HERE / "testdata/selfhost_loop/stage1.elf"
    rule = sorted(p.stem for p in HERE.glob("nb_opt_side*.mind"))
    if sys.argv[1] == "--run":
        bundle = capture_bundle(HERE.parents[1])
        source = bundle.std_prefix + pathlib.Path(sys.argv[3]).read_bytes()
        return compile_with(pathlib.Path(sys.argv[2]), struct.pack("<qq", bundle.user_lo, len(source)) + source, pathlib.Path(sys.argv[4]))
    if sys.argv[1] == "--compiler":
        bundle = capture_bundle(HERE.parents[1], COMPILER_COMPONENTS)
        library = bundle.library_bytes.decode("utf-8")
        for old, new in SEAM:
            if library.count(old) != 1:
                print(f"compose: the place of the call is not there one time: {old[:60]!r}", file=sys.stderr)
                return 1
            library = library.replace(old, new)
        parts = [library.encode("utf-8"), *((HERE / f"{p}.mind").read_bytes() for p in rule)]
        driver = bundle.by_role("driver")[0].data
    else:
        bundle = capture_bundle(HERE.parents[1])
        parts = [(HERE / f"{p}.mind").read_bytes() for p in with_imports(["nb_parse_top", "nb_lex_main", "nb_value_type", *rule])]
        driver = pathlib.Path(sys.argv[1]).read_bytes()
    source = bundle.std_prefix + b"\n".join(parts) + b"\n" + driver
    return compile_with(seed, SELF_MAGIC + struct.pack("<qq", bundle.user_lo, len(source)) + source, pathlib.Path(sys.argv[2]))


if __name__ == "__main__":
    sys.exit(main())
