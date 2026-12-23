# tools/diag: the diagnostics of `mindc` in MIND

One record for each finding (code, severity, file, place, message, notes, help, fix), the reporters of
`mindc check` (human, json, lsp) and of the compiler (human, short, json), the order of the findings, the colours
and the exit status. The code prints findings. It does not search for them.

| folder | what it is |
|---|---|
| `tools/diag` | the library: no program, no file, no process, no read of the arguments |
| `tools/diag_tool` | the program `diag`: one request in, one report out |
| `tools/diag_check` | the self-check, the comparison tables, the end-to-end check and the fixtures |

## The functions that a caller uses

A caller adds `mindc_mind_diag = { path = "../diag" }` to its `[dependencies]` and imports `diag_buf`,
`diag_set` and `diag_report`. These are all the functions that it needs. The other `pub` functions are `pub`
only because another module or package of the diagnostics calls them.

| function | what it does |
|---|---|
| `dg_new()` | a new empty byte buffer |
| `dg_bytes(b, at, n)` | add the `n` bytes at `at` to the buffer |
| `dg_text(b, s)` | add the string `s` to the buffer |
| `dg_addr(b)` | the address of the bytes of the buffer |
| `dg_len(b)` | the count of bytes of the buffer |
| `ds_new()` | a new empty set of findings |
| `ds_file(set, path, path_len, text, text_len)` | add a file; the result is its number |
| `ds_add(set, file, severity, phase, code)` | add a finding; `phase` and `code` are strings |
| `ds_add_at(set, file, severity, phase, code)` | the same, `phase` and `code` are buffers |
| `ds_info()`, `ds_warning()`, `ds_error()` | the severities (also `ds_plain()`, `ds_remark()`) |
| `ds_span(set, finding, start, end)` | the place as byte offsets in the text of the file |
| `ds_place(finding, line, column, length)` | the place as a line and a column |
| `ds_message(finding, at, n)` | add bytes to the message (also `ds_message_text`, `ds_message_path`) |
| `ds_note(finding, at, n)` | add a note |
| `ds_help(finding, at, n)` | the help text (also `ds_help_text`) |
| `ds_fix(finding, start, end, at, n)` | the text that replaces the bytes `[start, end)` |
| `de_check_human()`, `de_check_json()`, `de_check_lsp()` | the forms of `mindc check` |
| `de_check(set, form)` | the report of all findings of the set |
| `de_compile(set, form, color)` | the report of the compiler; `de_compile_form(word)` gives the form |
| `de_out(report)` | the text for the standard output, a buffer |
| `de_err(report)` | the text for the error output, a buffer |
| `de_status(report)` | the exit status |

The paths, messages, notes, helps and fixes are copied into the set. The text of a file is not: it must stay
in its place until the report is made.

## The programs

| program | folder | build, from that folder | what it does |
|---|---|---|---|
| `main.mind` | `diag_tool` | `mindc build --backend native --out diag` | one request in, one report out (`diag_answer.mind`) |
| `diag_cases.mind` | `diag_check` | `mindc build --backend native --out cases diag_cases.mind` | the self-check, no input |
| `diag_replay.mind` | `diag_check` | `mindc build --backend native --out replay diag_replay.mind` | compares with stored answers of `mindc` |
| `diag_e2e.mind` | `diag_check` | `mindc build --backend native --out e2e diag_e2e.mind` | runs the built `diag` as a process and compares all bytes |

Run these in `tools/diag_check`:

    ./cases                                      # failures 0, exit status 0
    cat fixtures/host_*.tsv | ./replay           # failures 0, exit status 0
    ./replay < fixtures/planted_faults.tsv       # cases 9, failures 3, exit status 1
    cat fixtures/host_*.tsv fixtures/e2e.tsv | ./e2e ../diag_tool/diag    # programs run 250, checks 1003, failures 0

`fixtures/host_*.tsv` holds output that `mindc` gave for small programs, byte for byte. The rows are explained in
`diag_table.mind`. When a text or a reporter of `mindc` changes, the table must change with it.

After a change in `tools/diag` or `tools/diag_tool`, run `mindc lock` in each folder that depends on it.
The lock of a folder covers every file in it, also a built program. The lock of `diag_check` covers
`diag_tool`, so build the programs of `diag_check` before you build `diag` there, or give `diag` an `--out`
outside the folder. `mindc check .` does not follow the path dependencies; name the file of each program
(`mindc check main.mind`).

`diag_e2e` needs Linux on x86-64: it starts the program with raw system calls (`diag_run.mind`). The replay
calls the report function; only `diag_e2e` runs `main.mind`, so only it sees a fault between the standard input
and the standard output of the program. A loop with no end in the program ends by a limit of 5 CPU seconds:
that is a time limit, the check cannot count the steps of another process.

An MLIR build links every file of a folder, so build a program of `diag_check` in a copy that holds one
`fn main`.

A request that the caller built wrongly gets no answer and exit status 1: an argument that is no option, an
option that the report does not read, an option that stands twice, or a column above 16,777,216. A reporter word
that `mindc check` does not know is the fault of a user, so it gets the answer of the host: its text on the error
output and status 2. The compiler takes an unknown word for `--diagnostic-format` as the human form, and so does
the program.

No command of `mindc` uses these packages yet.
