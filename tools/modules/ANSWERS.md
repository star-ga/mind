# The module system in MIND: questions of the users and the answers

The column "Section" names a section of INTERFACE.md.

Check and type check:

| Question | Answer | Section |
|---|---|---|
| a set that the caller chose, with texts that are already read | `mo_begin_set`, `mo_add` with key 0, `mo_link`. The root of the keys is the deepest common folder | 2 |
| is a file of such a set left out when it does not parse? | It keeps its number and its key and has no declarations. Its error stands: the set does not become valid in silence. A user that reports errors of the parser itself passes over this code | 2, 7 |
| the text that was captured | `mo_set_text`, on each route with a named file | 2 |
| is there a module around the file? | `mo_alone` | 3 |
| is the project looked for only with a local import? | Yes, on the routes 1 and 3 | 2 |
| a `std` path that names nothing is the only reason to look | The project is read. If it cannot be used, the file is alone and only the import is an error | 2 |
| a named file that does not parse | Alone, with E1001 or E1108 and the result 1. The result 0 would say that no error stands | 2, 7 |
| another file does not parse | An error only when the entry reaches it. If not, only `mo_parsed` tells it | 7 |
| can `a.b` name the entry `a`? | Yes, when `a` declares `b`: then it is `import::self` in the entry. If not, E2002 | 5 |
| the text of E2042 and of two files with one key | E2042: the sentence of the host. Two files: the sentence of the host, `E2046`, with both paths | 7 |
| types in an `invariant` block or in a plain block | In a plain block: yes, in `mo_decl`. An `invariant` block has no declarations, as in the host | 3 |
| which front? | `tools/front` of this branch. A newer one takes its place without a change here when it keeps the functions that this package calls | |

Driver:

| Question | Answer | Section |
|---|---|---|
| the project before the route | `mo_open`. `mo_load` goes on with it | 2 |
| the path of an error after the result 2, and the second path | `mo_er_path` | 7 |
| which code for a missing import on route 3? | E2002, as on each route | 7 |
| build order on route 3 | `mo_in_build` equals `mo_linked`: the loop of section 1 | 1, 3 |
| one file without a project | Result 0 and one module, when it has no local import | 2 |
| does route 3 look at the lock when nothing local is imported? | No | 2 |
| errors of files that the entry does not reach | None on the routes 1 and 3. Two files with one key are an error of the set, also there | 7 |
| where does the search for a project end? | At a mount point too; for a named file at the folder of the repository | 9 |
| a folder that cannot be read | A note, and the walk goes on | 7 |
| a file that imports the entry | It names the entry. With an import back it is a cycle: a note on each route, also where the host refuses | 5 |
| a named file that is not the entry of the manifest | The file is the entry of the load, all else comes from its project. On route 2 without a declared list its folder is the source root | 2 |
| a folder as path | Route 0 walks it. Routes 1 to 3 refuse | 2 |
| `flags`, `mo_add` before `mo_load`, the key `std.x` | Must be 0; begins a set; allowed | 2 |
| is the text the one of the host? | Where the column says so. The rest holds the same facts in other words | 7 |
| not UTF-8; a target that nobody knows | E1001; `manifest::invalid` | 7 |
| `mo_root` and `mo_source_root` after the result 2 | Valid when known, else 0 | 2 |
| a shared library | Route 2 with `mo_linked`; section 8 says which errors do not count | 8 |
| equal function names | This package has only names with `mo_` | the head |

A command with more than one path:

| Question | Answer |
|---|---|
| no path, one path | `mo_load` with route 0 |
| two or more paths | Test first that each one exists. Then `mo_begin_set`, `mo_add` with key 0 for each file, `mo_link`. It is a set without a project, as in the host |
| one file twice, or a folder and a file in it | The package takes each `mo_add` as a module and gives `scope::duplicate_module_path`. Leave a repeated file out by its full path |
| one file is left after that | `mo_link` follows route 1 and uses the project of the file. The host does not |
| a folder among several paths | `mo_load` with route 0 on a second system gives its files: `mo_path` and `mo_src` of each module. When the folder has one file, that load follows route 1, so take only `mo_entry` |
