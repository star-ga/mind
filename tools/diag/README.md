# tools/diag: the diagnostics of `mindc` in MIND

One record for each finding (code, severity, file, place, message, notes, help, fix), the reporters of
`mindc check` (human, json, lsp) and of the compiler (human, short, json), the order of the findings, the colours
and the exit status. The module prints findings. It does not search for them.

| program | build, from this folder | what it does |
|---|---|---|
| `main.mind` | `mindc build --backend native --out diag` | one request in, one report out (`diag_answer.mind`) |
| `diag_cases.mind` | `mindc build --backend native --out cases diag_cases.mind` | the self-check, no input |
| `diag_replay.mind` | `mindc build --backend native --out replay diag_replay.mind` | compares with stored answers of `mindc` |
| `diag_e2e.mind` | `mindc build --backend native --out e2e diag_e2e.mind` | runs the built `diag` as a process and compares all bytes |

    ./cases                                      # failures 0, exit status 0
    cat fixtures/host_*.tsv | ./replay           # failures 0, exit status 0
    ./replay < fixtures/planted_faults.tsv       # cases 9, failures 3, exit status 1
    cat fixtures/host_*.tsv fixtures/e2e.tsv | ./e2e ./diag    # programs run 250, checks 1003, failures 0

`fixtures/host_*.tsv` holds output that `mindc` gave for small programs, byte for byte. The rows are explained in
`diag_table.mind`. When a text or a reporter of `mindc` changes, the table must change with it.

`diag_e2e` needs Linux on x86-64: it starts the program with raw system calls (`diag_run.mind`). The replay
calls the report function; only `diag_e2e` runs `main.mind`, so only it sees a fault between the standard input
and the standard output of the program. A loop with no end in the program ends by a limit of 5 CPU seconds:
that is a time limit, the check cannot count the steps of another process.

An MLIR build links every file of the folder, so build each program in a copy that holds one `fn main`.

A request that the caller built wrongly gets no answer and exit status 1: an argument that is no option, an
option that the report does not read, an option that stands twice, or a column above 16,777,216. A reporter word
that `mindc check` does not know is the fault of a user, so it gets the answer of the host: its text on the error
output and status 2. The compiler takes an unknown word for `--diagnostic-format` as the human form, and so does
the module.

No command of `mindc` uses this module yet.
