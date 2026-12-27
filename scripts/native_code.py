# Copyright 2026 STARGA, Inc.
"""Is a file compiled code, or an archive that can hold some? By its name or by its first bytes.

The repository holds source only. ``check_no_binaries.py`` asks this for each tracked file. An
archive is refused like compiled code, because nobody reads what lies in it.
"""

from __future__ import annotations

import re

_LIBRARY = r"so(?:\.\d+)*|dll|dylib|pyd|node|ko|a|o|lib|obj|exe|elf|wasm|bc|pyc|pyo|class|metallib|fatbin|cubin|spv"
_ARCHIVE = r"zip|whl|egg|jar|apk|tar|tgz|tbz2?|txz|gz|bz2|xz|lzma|zst|lz4|br|7z|rar|deb|rpm|dmg|msi|cab|iso"
_NAME = re.compile(rf"\.(?:{_LIBRARY}|{_ARCHIVE})$", re.IGNORECASE)
_MAGIC = (
    b"\x7fELF",
    b"!<arch>\n",
    b"!<thin>\n",
    b"\x00asm",
    b"\xfe\xed\xfa\xce",  # Mach-O, 32 and 64 bit, both byte orders
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",  # Mach-O for two processors, and a Java class
    b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf",
    b"\xbf\xba\xfe\xca",
    b"BC\xc0\xde",  # LLVM bitcode, plain and wrapped
    b"\xde\xc0\x17\x0b",
    b"\x64\x86",  # COFF object, x86-64 and ARM64
    b"\x64\xaa",
    b"\x4c\x01",  # COFF object, 32 bit x86
    b"\x03\x02\x23\x07",  # SPIR-V, both byte orders
    b"\x07\x23\x02\x03",
    b"\x50\xed\x55\xba",  # CUDA
    b"MTLB",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"\x1f\x8b",
    b"\xfd7zXZ\x00",
    b"7z\xbc\xaf\x27\x1c",
    b"\x28\xb5\x2f\xfd",
    b"Rar!\x1a\x07",
    b"\x04\x22\x4d\x18",  # LZ4 frame
    b"\xed\xab\xee\xdb",  # RPM
    b"MSCF",  # cabinet
    b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",  # OLE2, which an msi is
)
# Known by the name only, because the first HEAD bytes hold no mark: a brotli stream has none, that of
# an iso image is at 32769, that of a dmg is in its last 512 bytes, and an lzma stream begins with
# settings that a text can have too.
_BZIP2 = re.compile(rb"BZh[1-9]1AY&SY")
#: How many first bytes :func:`is_native` needs.
HEAD = 4096


def _is_pe(head: bytes) -> bool:
    """A Windows program: ``MZ``, then the place of its header at 0x3C. A header past *head* counts when *head* is no text."""
    if not head.startswith(b"MZ") or len(head) < 0x40:
        return False
    at = int.from_bytes(head[0x3C:0x40], "little")
    return head[at : at + 4] == b"PE\0\0" if at + 4 <= len(head) else b"\0" in head


def _is_python_bytecode(head: bytes) -> bool:
    """A version number of two bytes, CR LF, then flags that hold a zero byte."""
    return head[2:4] == b"\r\n" and 0x0C <= head[1] <= 0x0F and b"\0" in head[4:16]


def is_native(name: str, head: bytes) -> bool:
    """True when *name* or *head*, its first bytes, is that of a library, object, program, byte code or archive."""
    return bool(
        _NAME.search(name)
        or head.startswith(_MAGIC)
        or _BZIP2.match(head)
        or head[257:262] == b"ustar"
        or _is_pe(head)
        or _is_python_bytecode(head)
    )
