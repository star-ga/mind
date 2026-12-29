#!/usr/bin/env python3
"""compose.py DRIVER OUT: compiles a test program for the parts nb_opt_side*.mind with the frozen native compiler.
The program is std, the parser parts with their imports, the parts of the rule and DRIVER, in the order of the imports.
main.mind does not import the parts of the rule yet, so nothing else composes them."""
import pathlib
import re
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from _selfhost_sources import SELF_MAGIC, capture_bundle, start_child  # noqa: E402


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


def main() -> int:
    driver, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    bundle = capture_bundle(HERE.parents[1])
    parts = with_imports(["nb_parse_top", "nb_lex_main", *sorted(p.stem for p in HERE.glob("nb_opt_side*.mind"))])
    source = bundle.std_prefix + b"\n".join((HERE / f"{p}.mind").read_bytes() for p in parts) + b"\n" + driver.read_bytes()
    seed = HERE / "testdata/selfhost_loop/stage1.elf"
    done = start_child([str(seed)], SELF_MAGIC + struct.pack("<qq", bundle.user_lo, len(source)) + source, capture_output=True)
    if done.returncode != 0 or not done.stdout.startswith(b"\x7fELF"):
        print(f"compose: exit {done.returncode}: {done.stderr[-600:].decode('utf-8', 'replace')}", file=sys.stderr)
        return 1
    out.write_bytes(done.stdout)
    out.chmod(0o755)
    return 0


if __name__ == "__main__":
    sys.exit(main())
