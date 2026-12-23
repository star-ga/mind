# The Twelve Days of Christmas

Two MIND programs that print all twelve verses of the carol. Neither uses a loop: every repeat is recursion.

| Program | What it is |
|---------|------------|
| [`main.mind`](main.mind) | The readable version, with one small function per step |
| [`short/main.mind.txt`](short/main.mind.txt) | The obfuscated version: one line, 773 bytes, one recursive function and `main` |

Both print exactly [`expected_stdout.txt`](expected_stdout.txt) (2,359 bytes).

## Run

```bash
cd examples/twelve_days
mindc build --backend native --out twelve_days
./twelve_days | diff - expected_stdout.txt

cd short
mindc build --backend native --out twelve_days_short
./twelve_days_short | diff - ../expected_stdout.txt
```

The native backend needs an x86-64 Linux host.

## How it works

- **The key.** A 62-character string. Find a scrambled character in its first half; the real character is 31 places later.
- **The song.** 26 phrases, separated by `/`: "On the ", the twelve ordinals, the shared line, then the gifts from twelve down to one.
- **The short version.** The phrases that a verse needs are already in the right order in the string, so one pass per verse is enough. Each pass prints only the phrases of that day.

The short program ends in `.txt` because it is one line on purpose, and the format check in CI covers every `.mind` file under `examples/`. `mindc build` accepts it as the entry file.

## Credit and license

The two scrambled strings come from Ian Phillipps' entry in the 1988 International Obfuscated C Code Contest, ["Least likely to compile successfully"](https://www.ioccc.org/1988/phillipps/index.html). The contest publishes its entries under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The programs here adapt that entry: they keep the strings and replace the C code with MIND. The files in this folder are therefore under CC BY-SA 4.0, not the Apache-2.0 license of the rest of the repository.
