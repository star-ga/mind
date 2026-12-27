#!/usr/bin/env python3
"""The words of nb_list_text.mind, written from its `//|` lines: 8 bytes in each word, the first lowest.

  text_words.py --write   writes the functions behind the text lines
  text_words.py --check   exit 1 when the words are not the text, or when the last line does not end the
                          text as nb_list_tok.mind reads it
"""
import pathlib
import struct
import sys

PART = pathlib.Path(__file__).resolve().parents[2] / "nb_list_text.mind"
TAIL = "// 0 = __mind_list_len( __mind_list_get(\n"
STEP = 48


def functions(text: str) -> str:
    words = [struct.unpack("<q", text[i:i + 8].encode())[0] for i in range(0, len(text), 8)]
    out = f"\n// The length of the text in bytes.\npub fn nbgl_text_len() -> i64 {{\n    {len(text)}\n}}\n"
    names = []
    for start in range(0, len(words), STEP):
        names.append(f"nbgl_text_{len(names)}")
        rows = "".join(f"    __mind_store_i64(p + {i * 8}, {words[i]});\n" for i in range(start, min(len(words), start + STEP)))
        out += f"\npub fn {names[-1]}(p: i64) -> i64 {{\n{rows}    0\n}}\n"
    calls = "".join(f"    let _{chr(97 + i)}: i64 = {name}(p);\n" for i, name in enumerate(names))
    return out + f"\n// Write the text at p.\npub fn nbgl_text_put(p: i64) -> i64 {{\n{calls}    0\n}}\n"


def main() -> int:
    source = PART.read_text()
    lines = source.split("\n")
    text = "".join(line[4:] + "\n" for line in lines if line.startswith("//| "))
    head = source[:source.index("\n// The length of the text in bytes.")]
    if len(text) % 8 or not text.endswith(TAIL):
        print("FAIL the text has no whole number of words, or another last line")
        return 1
    want = head + functions(text)
    if sys.argv[1:] == ["--write"]:
        PART.write_text(want)
        return 0
    if sys.argv[1:] != ["--check"]:
        print(__doc__)
        return 2
    print(f"{'PASS' if want == source else 'FAIL'} {len(text) // 8} words of the list text")
    return int(want != source)


if __name__ == "__main__":
    sys.exit(main())
