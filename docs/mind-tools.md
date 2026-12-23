# Tools of `mindc` that are written in MIND

`mindc` can start a tool that is a MIND program. There are two. The formatter does the whole command `mindc fmt` on
x86-64 Linux. The lint rule `lint::trailing_whitespace` runs beside its Rust rule on request. The Rust code that starts
them is `src/build/native_bridge/tool.rs`.

## Files

| File | Content |
|---|---|
| `tools/mind/<tool>.mind` | the source of a tool with one file, with its own `main` |
| `tools/<tool>/` | the source of a tool with more files: a project with a `Mind.toml` (`tools/fmt`) |
| `tools/mind/<tool>.elf` | the native image (x86-64 Linux) that `mindc build --backend native` makes from the source |
| `tools/mind/MANIFEST.txt` | one row for each image: file, size and SHA-256, with one tab between them |

The images are compiled into `mindc`. A start from a folder reads the written file back, computes its SHA-256 and
compares it with the row: a file that is not its row does not start. A start from memory has no checksum, because the
sealed memory file holds the bytes of `mindc` itself. A CI step builds each source and compares the bytes. `tests/mind_tool_seam.rs` builds each source and compares all bytes
with the stored image, so a stored image is always the build of its source. No environment variable replaces an image.

To change a tool, edit the source. Then run this in the root folder of the repository:

```sh
(
  cd tools/mind &&
    mindc build trailing_whitespace.mind --backend native --native-profile bounded --emit binary --out trailing_whitespace.elf &&
    printf 'trailing_whitespace.elf\t%s\t%s\n' "$(stat -c %s trailing_whitespace.elf)" \
      "$(sha256sum trailing_whitespace.elf | cut -d' ' -f1)"
)
```

It writes the image and prints its row. Put the printed row in the place of the old one in `tools/mind/MANIFEST.txt`,
and build `mindc` again. When the build of the tool fails, the command ends with an error and prints no row.
`--emit binary` is necessary, because the `Mind.toml` of this repository asks for a library.

For the formatter, edit `tools/fmt` or the parser that it uses, `tools/front`. Then run this in the root folder:

```sh
(
  for tool in front_check fmt fmt_check fmt_tool; do
    (cd "tools/$tool" && mindc lock && sed -i '/^source_resolved/d' Mind.lock) || exit 1
  done
  cd tools/fmt &&
    mindc build --backend native --native-profile bounded --release --emit binary --out ../mind/fmt.elf &&
    printf 'fmt.elf\t%s\t%s\n' "$(stat -c %s ../mind/fmt.elf)" "$(sha256sum ../mind/fmt.elf | cut -d' ' -f1)"
)
```

It writes the hashes of the changed sources into the `Mind.lock` files, writes the image and prints its row. Put the row
into `tools/mind/MANIFEST.txt` and build `mindc` again. The line `source_resolved` that `mindc lock` adds names a folder
of your machine, so the command removes it. The hash of a project covers its `Mind.lock`, so the order of the four counts.

A change of the native compiler that gives other code for a tool needs the same step.

## Request and answer

The tool reads the request from stdin and writes the answer to stdout. A word has 8 bytes and is little-endian. A
record is a word with its length, then its bytes.

| Part | Request | Answer |
|---|---|---|
| bytes 0 to 7 | `MINDREQ1` | `MINDANS1` |
| word at 8 | size of the records in bytes | size of the records in bytes |
| word at 16 | count of the arguments | the verdict of the tool |
| from 24 | the arguments, then the path and the source of each file | the records of the tool |

The exit status says if the answer is complete: 0 means that it is. The verdict of the tool is the word in the answer.
`mindc` refuses each other exit status, a signal, text on stderr, a wrong first word, a size that is not the size of the
bytes, and a record that passes the end. It never reads a part of an answer as an answer.

A lint tool gives one record for each finding, in the order of the files and then of the offsets. The record holds 7
records: the number of the file (word), the start and the end (words, byte offsets), the rule, the message, the help
text, and the text that replaces the range.

The environment of a tool is empty, so its answer depends only on its request.

A tool with a request only reads, writes and exits. `tests/mind_tool_seam.rs` refuses an image that has another system
call, a dynamic loader, or memory that is writable and executable. So a tool cannot start a process that lives longer
than the tool.

## A tool that is a command

`tools/fmt` does all of `mindc fmt`: it finds, reads and writes the files. `mindc` reads the command line and the indent
width of `Mind.toml`, and starts the tool one time for all files. The tool has the stdout, stderr and current folder of
`mindc`. It gets the paths on its stdin, each with a 0 byte after it, so their length has no limit of its own. With
`--stdin` it has the stdin of `mindc`. Its environment is empty. The exit status of `mindc fmt` is the exit status of the tool: 0, 1 or 2.

- **A start that fails is an error.** `mindc` prints `error[fmt]`, the name of the image and the reason, and the exit
  status is 1. It never uses the formatter in Rust in its place. No file changes and stdout is empty.
- **A tool that a signal ends is an error too**, and so is each other exit status. The text says that some files can be
  not done.
- **No text is lost**, also when the tool is killed or the disk is full. See "A write of a file".
- **When `mindc` ends, the tool ends.** The kernel does this, so a killed `mindc fmt` writes nothing more.
- It has no time limit, because it can wait for a person at stdin.
- It can use only the system calls that `tests/mind_tool_seam/image.rs` names for it. No call starts a process or opens
  a connection.

The formatter in Rust runs on the other systems, in a `mindc` with no `std-surface` feature, and in the compare mode.

## A write of a file

The formatter writes the complete new text to a new file beside the old one, `.mind-fmt.<number>.tmp`. A name that
exists is stepped over, and before the rename the run checks that the name is still its own file. A run that is killed
can leave such a file (`.mind-fmt.*.tmp`): no run removes it, and you can delete it when no `mindc fmt` runs. A rename puts it in place when
that file has the owner and group of the old one. When it cannot (root on the file of another user, a file whose group
would change), the formatter writes into the old file instead, after it synced the file beside it. Its owner, group, mode, second names (hard links) and
extended attributes stay. The file beside it is then `.NAME.fmt-keep` and is removed at the end.

A run that is killed during such a write leaves `.NAME.fmt-keep`. Either it or the source has the text in full: the
source when the run ended before it opened the source, the kept file later. The next run does not format that file. It
names both and exits with status 1. A write that fails puts the old text back. When the old file is not open for writing
to you, the rename is used, and the file gets your owner and group. A file that would be written in place and has a name of more than 245 bytes is not written: there is no room for the
name of the kept file, so the command says so and exits with status 1. No run removes a kept file that it did not make,
also when it is equal to the source: move it or delete it.

## Where an image starts

On Linux `mindc` writes the image to a sealed file in memory (`memfd_create`) and starts it from there. No folder is
necessary. When the system refuses such a file, has no `/proc` or does not start it, `mindc` uses the temporary folder.
The same holds for no other program: the compiler seeds of the native back end always use the folder.

## The temporary folder

For this way `mindc` writes the image to a new folder with mode 0700 in the temporary folder (`TMPDIR`, or `/tmp`). Another user who
could change a folder on that path could put another file in the place of the image. So the temporary folder and each
folder above it, up to the root, must pass these rules, after each link is resolved:

- it belongs to root or to you
- nobody else can write to it, unless it has the sticky bit (as `/tmp` has)
- write permission for a group is accepted only when the group is your primary group and has no other member

At a folder that does not pass, no image starts. The error names the folder and the reason. The compiler seeds of the
native back end follow the same rules.

## Limits

These hold for a tool with a request, and for the formatter in the compare mode.

| Limit | Value | At the limit |
|---|---|---|
| time | 120 s | the kernel ends the tool (`SIGALRM`). One second later `mindc` ends a tool that is stopped and gets no signal. The command fails |
| memory | the arena of the image, 768 MiB. The bounded profile: an address space of about 1.2 GiB | the tool ends by a signal and the command fails |
| answer | 256 MiB | the command fails |

## Compare mode

`MINDC_MIND_TOOLS=compare` makes `mindc check` run the tool beside the Rust rule, unless `--no-lint` is given. The
output is the output of the Rust rule. A difference, a tool that fails, and a host that cannot run the image are errors
with exit status 1. Without the variable no lint tool starts. On x86-64 Linux `check` still gives a file that it would
report as not formatted to the formatter written in MIND, to know if `mindc fmt` refuses it.

For `mindc check`, any other value of the variable is an error with exit status 1, also with `--no-lint` and in a folder
with no source. No file is checked or changed then.

`MINDC_MIND_TOOLS=compare` makes `mindc fmt` use the formatter in Rust, and give each source to the MIND formatter too.
Another text, another message or a tool that fails is an error for that file: it is not written, and the exit status
is 1. Any other value of the variable is an error with exit status 1, and no file is read.

`mindc check --fix` works in rounds. It compares each source of each round before it uses a finding of it. At a
difference it does not write that round, and the exit status is 1. What an earlier round wrote to the file stays.
