# The module system in MIND: interface

Version 2.2. `mo_interface()` gives 2. The check command, the type check, the driver and the lint
tool build on it. A later change of a function, of a cell or of the meaning of a code is version 3.
A new function, a new code or a better text is 2.3 and so on. Each one is named here.

**New in 2.2.** One function is new, and a tool that does not call it works as before.

- `mo_set_version`: the version of the running compiler. With it a project that asks for another
  compiler is refused (`manifest::toolchain`). Without it there is only a note (section 2, 7).
- Routes 1 and 3: a source of the project that is not UTF-8 is `source::unreadable` also when the
  entry does not reach it. One that the entry reaches had `scope::imported_file_does_not_parse`.
- A link to a device is refused as each link that leads out of the project. A pipe or a device with
  the name of a source is left out with a note.
- Section 8 names one refusal of a build that is not here: a source with no item.

**New in 2.1.** No function and no cell is new.

- Route 0: a project whose files import a dependency has the files of that dependency in its set,
  after its own files. `mo_dep` tells them apart. Without them each such import would name nothing.
- Route 0: the check of a project uses the keys of its build, so that one import names one module in
  both. A folder, or a set of the caller, takes the keys from the lowest common folder as before.
- `mo_load` gives -1 on a system that holds a load.
- `manifest::missing` is a new code. `manifest::not_covered` is not given any more: the reader knows
  all forms of TOML 1.0. `[workspace]` gives a note `manifest::not_checked`.
- Section 8 says how a driver reads route 2 for a shared library.

**New in 2**

| Change | Section |
|---|---|
| `mo_open`: find the project and test its trust, read no source | 2 |
| `mo_begin_set`: a set that the caller chose. `mo_add` takes the key 0, `mo_link` makes the keys | 2 |
| `mo_set_text`: the caller holds the text of the named file | 2 |
| `mo_alone`: the file is a unit with no module around it | 3 |
| `mo_er_path`: the file of an error, and the other file | 7 |
| `mo_in_build` equals `mo_linked` on the routes 1 and 3, so the loop of section 1 is the build order on each route | 3 |
| One file with no local import is a set of one module with the result 0, on the routes 1, 2 and 3 | 2 |
| Routes 1 and 3 read `Mind.toml` only when the file has a local import, or a `std` import that no shipped module has | 2 |
| An import whose last words name nothing in the module that it reaches is E2002 | 5 |
| Routes 1 and 3: a file that the entry does not reach gives no error. `mo_parsed` tells its state | 7 |
| `path` and `key` of `mo_add` are names. `flags` must be 0 | 2 |
| `mo_state` is a file that users import too | below |
| Codes: `dependency::not_used`, `manifest::entry_fallback`, `source::other_text` are new. `scope.unresolved_import` does not exist: it is E2002 | 7 |

**From 1.1**, which was not a new contract: an import that names nothing and a module that imports
itself are errors on each route, used or not. Two files with one key are an error in a build and a
note in a check, with both paths. A type does not count for "not reached". The order of a check is
by the parts of the paths. Section 9 tells the exit status when the memory runs out.

Section 11 answers the questions of the users one by one.

One package answers these questions for every tool: which files belong to a program, what is the
key of each file, what does each import name, in which order are the files built, and which of
these questions has no answer. It reads `Mind.toml`, `Mind.lock`, folders and sources. It does not
look into function bodies, except to find an `import` that stands in one.

    [dependencies]
    mindc_mind_modules = { path = "../modules" }
    mindc_mind_front = { path = "../front" }

Users: the check command, the type check, the driver, the lint tool. They import `mo_state` (`mo_new`,
`mo_set_place`, `mo_reset`, the names of section 4), `mo_load`, `mo_table`, `mo_find`, `mo_std` and
`mo_error`. All other files of the package are inside parts. Every name of the package begins with
`mo_`, because a native image has one flat space of function names. The names of `tools/front` have
no prefix: a user of both must not have a function with the name of one of them.

## 1. Words

| Word | Meaning |
|---|---|
| system | the record that `mo_new` gives. One load at one time |
| module | a number from 0. **The numbers are the order**: a loop from 0 to `mo_count - 1` that skips the modules with `mo_in_build` = 0 is the build order, on each route |
| name | a number of the name table of the system. Two equal texts have one number, so names are compared with `==`. 0 is no name |
| key | the name of a module path: `crate`, `crate.a`, `crate.n.a`, `std.vec` |
| offset | a byte offset in the source of a module, from 0 |
| route | what the user does: 0 check, 1 check of one file, 2 build, 3 native build |
| local import | an import whose path does not begin with `std` |
| alone | the state of one file with no module around it (`mo_alone`) |

## 2. Load

| Function | Gives |
|---|---|
| `mo_new() -> mo` | an empty system |
| `mo_set_place(mo, home, trust)` | two addresses of texts with a 0 byte at the end, or 0: the home folder (the search for a project stops there) and the one folder that is trusted without the owner rule. The package never reads the environment |
| `mo_set_version(mo, text)` | before `mo_open` and `mo_load`: the address of the version of the running compiler, for example `0.10.6`, with a 0 byte at the end, or 0. It stays after `mo_reset`, as the place does |
| `mo_set_std(mo, folder)` | the folder with the sources of the standard library, or 0. Only `mo_std_open` needs it |
| `mo_open(mo, path, path_len) -> r` | finds the project of a file, of a folder, or with length 0 of the current folder, and tests its trust. Reads no source, no lock and no value of `Mind.toml`. 0 found, 1 no project, 2 refused, with an error. `mo_root` answers after 0 |
| `mo_set_text(mo, path, addr, len)` | before `mo_load`: the text of the file that `mo_load` is going to name. `path` is the name (`mo_name`) of the same text. The file is then not read |
| `mo_load(mo, route, path, path_len, target, target_len) -> r` | reads the set. `path`: a file, on route 0 also a folder, or length 0 for the current folder. `target`: the target that the command line names, or length 0 |
| `mo_reset(mo)` | forgets the load. The next `mo_open`, `mo_load` or `mo_begin_set` can start |

`mo_load` gives -1 and does nothing when the system holds a load, or for a route that does not
exist: that is a fault of the caller. If not, it gives 0 when no error stands, 1 when the set is read and at least one error stands, and
2 when there is no set (no project, a manifest that is not valid, a source that is missing). With 2
there is at least one error and no module may be asked for. `mo_root` then gives the project when it
was found, `mo_source_root` gives the folder when the entry was read, and each gives 0 if not.

`mo_load` after `mo_open` with the same path takes the project that was found and does not search
again. With another path it searches. It begins with an empty list of errors, so an error of
`mo_open` counts only when the route needs the project.

One call reads one path. A command that takes several paths makes its own set.

### A set of the caller

    mo_begin_set(mo);
    mo_add(mo, mo_name(mo, path, path_len), 0, addr, len, 0);     // for each file
    let r: i64 = mo_link(mo);

| Function | Gives |
|---|---|
| `mo_begin_set(mo) -> r` | begins a set on an empty system: 0, or -1 when a load stands |
| `mo_add(mo, path, key, addr, len, flags) -> module` | adds one text that the caller holds. `path` and `key` are names. `flags` must be 0. -1 when nothing was added: a flag, or standard modules that are already open |
| `mo_link(mo) -> r` | makes the keys, resolves all imports and gives the result as `mo_load` does |

- The package reads none of these files. They need not be on the disk. `mo_path` gives the path as
  the caller wrote it.
- The order of the modules is the order of the calls.
- Key 0 in such a set: the package makes the key from the deepest folder that holds all files with
  key 0. This is not the source root of a project.
- **A set of one file with key 0 is route 1** with this text: `mo_link` looks for its project by the
  rules of route 1, and the other files of the project come after module 0. A set of two or more
  files, or with a key that the caller gives, follows route 0 and reads nothing.
- `mo_add` after `mo_load` adds to the set that was read, at its end. Key 0 is then made from the
  source root. On an empty system without `mo_begin_set` it begins a set.
- The key `std.x` is allowed: `import std.x` then names this module, as when a project supplies it.

### What a route reads

| | 0 check | 1 one file | 2 build | 3 native |
|---|---|---|---|---|
| set | the source set of the project; with no usable project or for a named folder: every `.mind` file below the folder | the project of the file, or the file alone | the project, or the file alone | as route 1 |
| the project is read | without a path | when the file has a local import, or a `std` import that no shipped module has | always, when there is one | as route 1. Without a path always, for the entry |
| dependencies of `Mind.toml` | what the project imports from them | yes | yes | yes |
| order | the parts of the paths, one after the other: `a/x` before `a.b`; then each dependency by its name | entry, then the keys | the bytes of the full path: `a.b` before `a/x`, or the declared list; then each dependency by its name | entry, then the keys |
| `mo_in_build` | 1 for each | `mo_linked` | 0 for "not reached" (section 5) | `mo_linked` |
| files whose errors count | each | those that the entry reaches | each in the build | those that the entry reaches |
| two files with one key | note with both paths; the later one is the module | error | error with both paths | error |
| import that names nothing | error | error | error | error |
| module that imports itself | error | error | error | error |
| ignore file of the repository | read for a walk without a project or of a named folder | no | no | no |

- Route 0 with a named file, or with a set of exactly one file, follows route 1.
- Route 0 looks at the dependencies only when an import names no file of the project. A dependency or
  a lock that cannot be used is then a note, and the import is the error.
- **Alone.** On the routes 1 and 3 a file without a local import is alone: its project, its lock and
  the files beside it are not looked at, so a broken `Mind.toml` there is no error. When the only
  reason to look is a `std` import that no shipped module has, a project that cannot be used means
  alone too, and only the import is an error. On route 2 a file is alone when no project holds it.
  A file that is alone is one module with the key `crate`. A local import in a file that no project
  holds is an error and the result is 2.
- **A named file that is not the entry of its project**, routes 1 to 3: the file is `mo_entry` and
  the start of the reach. Source root, declared list and dependencies come from the project of the file,
  and the entry of the manifest stays a file of the set.
- A path that is a folder is `source::unreadable` on the routes 1 to 3.

A host that accepts an import that names nothing, a self import or two files with one key in a
build differs here on purpose.

## 3. Questions on a module

`m` is a module number.

| Function | Gives |
|---|---|
| `mo_count(mo)` | count of modules, the standard library not included |
| `mo_entry(mo)` | the module of the entry or of the named file, or -1: route 0 with a set has none |
| `mo_alone(mo)` | 1 when the set is one file with no module around it (section 2). A user then has no current module |
| `mo_root(mo)`, `mo_source_root(mo)` | names of the project folder and of the folder that the keys start from |
| `mo_path(mo, m)`, `mo_key(mo, m)`, `mo_stem(mo, m)` | names: full path without links, key, file name without its ending |
| `mo_src(mo, m)`, `mo_src_len(mo, m)` | the source. 8 more bytes can be read after it |
| `mo_in_build(mo, m)` | 1, or 0 for a file that is not a part of the build. Routes 1 and 3: the same as `mo_linked`. Route 2: 0 for "not reached" (section 5) |
| `mo_linked(mo, m)` | 1 for the entry and each module that it reaches by imports. 0 for all when there is no entry |
| `mo_dep(mo, m)` | name of the dependency that holds the file, or 0 |
| `mo_parsed(mo, m)` | 0 parsed, 1 refused, 2 nested too deep, 3 not UTF-8 |
| `mo_tree(mo, m) -> st` | a state of the front with the tree of this source, or 0 when `mo_parsed` is not 0 |
| `mo_items(mo, m)` | the list of the items of that tree. Call `mo_tree` first |
| `mo_tree_drop(mo, m)` | gives the state back (section 6) |

Imports of a module, `k` from 0 to `mo_import_count(mo, m) - 1`, in the order of the text:

| Function | Gives |
|---|---|
| `mo_import(mo, m, k) -> im` | the import |
| `mo_im_path(im)`, `mo_im_alias(im)`, `mo_im_last(im)` | names: the dotted path, the word after `as` or 0, the last word of the path |
| `mo_im_at(im)` | offset of the import |
| `mo_im_pub(im)` | 1 for `pub import` |
| `mo_im_inside(im)` | 1 when it stands in a body and not between the items |
| `mo_im_target(im)` | the module that it names, or -1 |
| `mo_im_std(im)` | 0 not a `std` path, 1 a module of the standard library, 2 a `std` path that names nothing. A `std` module that the project supplies has a target and the value 0 |

Declarations of a module, `k` from 0 to `mo_decl_count(mo, m) - 1`, in the order of the text. Items
in a `module { }` block and in a bare `{ }` block between the items are items of the file. An
`invariant` block declares nothing. A file that does not parse has no imports and no declarations;
its key still names it:

| Function | Gives |
|---|---|
| `mo_decl(mo, m, k) -> de` | the declaration |
| `mo_de_kind(de)` | 1 function, 2 struct, 3 enum, 4 type, 5 constant, 6 external constant, 7 external function, 8 `let` |
| `mo_de_name(de)`, `mo_de_at(de)` | name, offset |
| `mo_de_node(de)` | the node in the tree of `mo_tree(mo, m)`. The same number in each new tree of the same source. 0 for a function that `#[bimap]` makes |
| `mo_de_pub(de)`, `mo_de_test(de)` | 1 when written so |
| `mo_de_out(de)` | 1 when another module can name it (section 5) |

## 4. Finding

| Function | Gives |
|---|---|
| `mo_name(mo, addr, len)`, `mo_name_of(mo, "text")` | the name of a text |
| `mo_name_addr(mo, n)`, `mo_name_len(mo, n)` | the text of a name |
| `mo_find_key(mo, key)` | the module with this key, or -1. With two, the later one: only a check goes on then |
| `mo_find_import(mo, m, path)` | what `import path;` names when it stands in module `m`: a module or -1 |
| `mo_owner(mo, m, q)` | what the qualifier `q` of `q.x` names in module `m`: a module; -1 nothing; -2 a module of the standard library; -3 two different modules |
| `mo_imports(mo, m, other)` | 1 when `m` imports `other` |
| `mo_out(mo, m, name, kind) -> de` | the declaration of `m` that another module can name so, or 0. `kind` 0 asks for each kind |
| `mo_out_name(mo, m, name)` | 1 when the `export` list has the name, also when nothing declares it |
| `mo_std_kind(mo, path)` | for the name of a dotted path, the sum of: 1 shipped, 2 built in (no source), 4 loaded without an import, 8 in the native seed. 0: no module of the standard library |
| `mo_std_open(mo) -> n` | loads the standard modules that the set needs as modules `mo_count` to `mo_count + n - 1`: those without an import, those that are imported, and what these import. -1 when the folder is missing or does not hold them |

`mo_owner` looks at the imports of the module: the whole path, the word after `as`, the last word
of the path, and the key of the target with and without `crate.`. An import may stand below its use.
It does not look at local variables. The rule "a local name hides a module" belongs to the user.

## 5. Rules

**Key.** The path below the source root, `.mind` removed (each one at the end of a part), parts
joined with `.`, after `crate.`. A last part `main`, `lib` or `mod` is the folder itself. The
source root is the folder of the entry, with a declared list the project folder. A check of a folder
or of a set of the caller has no project: there it is the lowest folder that holds all files.

**Import path to module.** The key as it is, then `crate.` and the path. A path of one word then
names the only file with that stem. Two files with the stem: the import names nothing. The file of
the entry has no stem here: only its key names it.

A longer path names the longest beginning that is a module, **when that module declares the next
word or has a `pub import`**. (`a.mod` is the file `a/mod.mind`, whose key is that of `a`.) If not, the path names nothing: `import crate.missing;` is not an import of
the entry. The entry is a candidate as each other file. So in the entry `a`, `import a.b;` is
`import::self` when `a` declares `b`, and E2002 when it does not. In another file it is an import of
the entry, and with an import back it is a cycle, a note on each route.

**Set without a list.** The entry, the files beside it, and what these reach by imports. Not walked
below the source root: `target`, hidden folders, and `tests` directly in the project folder.

**Not reached.** In a build, a file that no import reaches, that declares a public function or a
public constant which another file declares too, and whose own names no other file writes, is not a
part of the build. It stays in the table with `mo_in_build` = 0 and a note.

**Out.** With an `export` list: the names of the list. Without: each function, struct, constant and
external function. An enum and a type can be named as a type (`mo_out` finds them with their kind)
and never as a value. `pub` is told by `mo_de_pub` and changes nothing here, as in the host.

**Dependency.** Its folder must belong to the user, `Mind.lock` must exist, name it and have the
hash of its files. A key or a file name that two source roots share is an error.

## 6. Who frees what

- The system owns everything that it gives: records, names, sources, trees. A user frees nothing
  and never writes into a record.
- Every number and address stays valid until `mo_reset(mo)`, with one exception: a tree.
- `mo_tree` parses at the first call and then gives the same state. It stays valid until
  `mo_tree_drop` or `mo_reset`. A dropped state is used for the next tree, so its nodes, its names
  and its lists are then those of another file. A user that needs one tree at a time drops each one
  and stays at the memory of one tree.
- The names in a tree (`st_stab(st)`) are not names of the system. `mo_name_in(mo, st, id)` turns
  one into the other.
- Text that a user gives to `mo_open`, `mo_load`, `mo_name` or `mo_set_place` is copied. The text
  for `mo_add` and `mo_set_text` is not copied: it must stay, with 8 bytes that can be read after it.
- A name dies with `mo_reset`. A name that was made before `mo_load` or `mo_begin_set` stays valid.
- Memory goes back to the operating system only at the end of the process.

## 7. Errors

`k` from 0 to `mo_error_count(mo) - 1`. They are sorted by path, then by offset, then by code.
Errors without a path come first.

| Function | Gives |
|---|---|
| `mo_error(mo, k) -> er` | the error |
| `mo_er_level(er)` | 1 error: the command must refuse. 0 note |
| `mo_er_code(er)`, `mo_er_text(er)` | names |
| `mo_er_path(er, k)` | name of the path. `k` 0: the file or folder of the error. `k` 1: the other file, of an error on two files. 0 when there is none. It answers also after the result 2 |
| `mo_er_module(er)`, `mo_er_at(er)` | module or -1, offset |
| `mo_er_line(mo, er)`, `mo_er_column(mo, er)` | from 1. The column counts bytes, as the front does. 0 for an error without a module: a text on `Mind.toml` holds its line and column |

The package never prints and never stops the process.

**Text.** One or more sentences without code and prefix. It holds what the user of a command needs:
the word as it was written, the error of the system, for a lock the names and both hashes. In the
column "Text" below, *host* means the sentence of the host for the same refusal, with full paths.
*host +* begins with that sentence and says more. All others are texts of this package. A text has
one line: where the host breaks a line, it has a blank. A fault that has a place in `Mind.toml` or
`Mind.lock` begins with that place.

**A user that reports the errors of the parser itself** passes over E1001 and E1108: they stand only
for a file with `mo_parsed` not 0, at the first error of the front.

| Code | Level | When | Text |
|---|---|---|---|
| `type_check::E1001` | 1 | a file whose errors count does not parse, or is not UTF-8 (`mo_parsed` 3) | |
| `type_check::E1108` | 1 | the same, nested deeper than the front reads | |
| `type_check::E2002` | 1 | each route: an import that names nothing, used or not; a `std` import in a body | |
| `type_check::E2042` | 1 | routes 0 to 2: the file has a local import and no project holds it | host |
| `import::self` | 1 | a module imports itself | |
| `import::cycle` | 0 | a cycle of two or more modules, once, at the import that closes it | |
| `import::not_an_item` | 0 | a local import in a body | |
| `scope.std_module_not_in_native_seed` | 1 | route 3: shipped, but a native build cannot call it. A built-in module without a source: 0 | |
| `scope.missing_project` | 1 | route 3: as E2042 | host |
| `scope.entry_module_has_no_main` | 1 | route 3: no `main` between the items of the entry | |
| `scope::duplicate_module_path` | 1, route 0: 0 | two files with one key. The text names both paths | host + |
| `scope::imported_file_does_not_parse` | 1 | routes 1 and 3: a file that the entry reaches does not parse. For bytes that are not UTF-8 see `source::unreadable` | host + |
| `build::reserved_root_stem` | 1 | route 2: `lib`, `main` or `mod` beside the entry | |
| `build::duplicate_main` | 1 | route 2: a second `main` in the set | |
| `build::not_reached` | 0 | route 2: a file is not a part of the build | |
| `manifest::invalid` | 1 | `Mind.toml` is not valid, with line and column in the text; a target that is neither a block of the manifest nor a class | |
| `manifest::toolchain` | 1 | the version of `mo_set_version` is not in the window of `[mind]`, or a bound of it is no version. It counts when the project is read, also for one file with a local import. The window of a dependency is not tested: a note `manifest::not_checked` | host |
| `manifest::missing` | 1 | routes 2 and 3 without a path: no `Mind.toml` in the current folder or above | host |
| `manifest::path` | 1 | entry or source: missing, outside the project, absolute, with `..`, or given twice. On route 2 a missing entry has the sentence of the other routes, because it says what is missing | host |
| `manifest::entry_fallback` | 0 | route 2: the entry of the manifest is missing and `src/main.mind` or `src/lib.mind` takes its place | |
| `manifest::untrusted` | 1 | the project or a dependency belongs to another user or others can write it | host |
| `manifest::unused_key` | 0 | a key of the document or of `[build]` that no part of the compiler reads | |
| `manifest::not_checked` | 0 | `[mind]` names a window of compiler versions and nobody called `mo_set_version`: the command must test it. `[workspace]`: its members are not a part of the set | |
| `dependency::path` | 1 | the folder of a dependency cannot be used | host |
| `dependency::lock` | 1 | `Mind.lock` is missing, not valid, or does not match | host |
| `dependency::key_clash` | 1 | one key in two source roots, also when nothing reaches the file | host |
| `dependency::file_name_clash` | 1 | one file name in two source roots | host |
| `dependency::not_used` | 0 | a dependency by version or by git gives no file to the set | |
| `source::unreadable` | 1 | a file of the set, or the named path, cannot be read. A folder that a project walks, and a pipe or a device, is left out with level 0. Routes 1 and 3: also a source that is not UTF-8, reached or not, but the named file has E1001 | host for a source that is not UTF-8 |
| `source::link_outside` | 0 | a link leads out of the project and its own name is not that of a source | |
| `source::other_text` | 1 | `mo_set_text` had another path than `mo_load`: result 2 | |

On route 0 an error of the project itself is a note, and the set is then the files below the folder.

The levels are the same for each user: the package gives no switch. A note never hides a fact that
a build refuses.

## 8. Not here

- Names in bodies: calls, constants, types, patterns, visibility of a bare name, arity.
- Two functions with one name in a linked image, and a local function against an imported one.
- Two constants with one name and two values. `mo_decl` and `mo_tree` give what is needed.
- The members of a workspace and git dependencies: each one is a note, never skipped in silence.
- What a driver tests in `Mind.toml`: the name of the package, names of outputs, which target a back
  end can build, C sources, `[features]`, `[exports]`.
- A source with no item. The MLIR build of the host refuses it (E3001: the module has no output). Here
  it is a module like each other one; `mo_items` gives an empty list for it.
- Printing and exit codes.
- The kind of the output. Route 2 is the build of a program from all files of the set. **A shared
  library** (`emit = "cdylib"`) is the entry and what it reaches, so a driver takes from route 2
  only the modules with `mo_linked` = 1. It passes over `build::duplicate_main`,
  `build::reserved_root_stem` and each error whose module has `mo_linked` = 0. The set is right
  when no other error stands. The result of `mo_load` counts all errors.

## 9. Limits

| Limit | What happens |
|---|---|
| 256 levels of nesting in a source, 200 levels in an expression | E1108, from the front |
| a path of more than 4,095 bytes | `source::unreadable` |
| the search for a project | without a path: up to the home folder, to the root of a file system (a mount point) or to `/`. For a file or a folder: up to the folder of the repository (`.git`); without a repository only its own folder, and the current folder when that one holds it |
| groups: a folder that its group can write is trusted only when `/etc/passwd` and `/etc/group` show that the group is the own one of the user | accounts of a directory service are not seen: `manifest::untrusted` |
| one open tree takes at least 2 MB of address space; a native image has 1 GB | drop trees that are not needed |
| the target of a link to a file is found by its identity among the files of the project | a link that leads out is an error or a note (section 7), and a link to a file with two hard names in the project is `source::unreadable` |
| the memory runs out | the process stops and no result is given (below) |

When the memory runs out, the package cannot answer, because the front has no result for it. A user
sees one of these (measured). Only the second one prints a line:

| Image | Signal | Exit status in a shell |
|---|---|---|
| native, layout `default`: 1 GiB for data | illegal instruction (4) | 132 |
| native, layout `bounded`, the address space has a limit | none. It prints `error: native arena exhausted` | 70 |
| MLIR, the address space has a limit | segmentation fault (11) | 139 |
| each one, killed by the limit of a control group | kill (9) | 137 |

So a driver that starts a tool as a process takes 70 and each status above 128 as "the tool did not
end" and never as a verdict on the program. A tool on this package must not use these numbers. A
driver that has the package in its own image ends with it.

## 10. Example

    let mo: i64 = mo_new();
    let r: i64 = mo_load(mo, 2, 0, 0, 0, 0);
    let mut k: i64 = 0;
    while k < mo_error_count(mo) {
        print_error(mo, mo_error(mo, k));
        k = k + 1;
    }
    if r != 0 {
        return 1;
    }
    let mut m: i64 = 0;
    while m < mo_count(mo) {
        if mo_in_build(mo, m) == 1 {
            compile(mo_tree(mo, m), mo_items(mo, m), mo_key(mo, m));
            mo_tree_drop(mo, m);
        }
        m = m + 1;
    }

The route from the manifest, in a driver:

    let r: i64 = mo_open(mo, path, path_len);
    // 2: print the errors and refuse. 0: read `Mind.toml` in mo_root(mo). 1: no project
    let s: i64 = mo_load(mo, route, path, path_len, target, target_len);

## 11. Questions of the users and the answers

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
| the text of E2042 and of two files with one key | E2042: the sentence of the host. Two files: that sentence, then both paths | 7 |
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
| a named file that is not the entry of the manifest | The file is the entry of the load, all else comes from its project | 2 |
| a folder as path | Route 0 walks it. Routes 1 to 3 refuse | 2 |
| `flags`, `mo_add` before `mo_load`, the key `std.x` | Must be 0; begins a set; allowed | 2 |
| is the text the one of the host? | Where the column says so. The rest holds the same facts in other words | 7 |
| not UTF-8; a target that nobody knows | E1001; `manifest::invalid` | 7 |
| `mo_root` and `mo_source_root` after the result 2 | Valid when known, else 0 | 2 |
| a shared library | Route 2 with `mo_linked`; section 8 says which errors do not count | 8 |
| equal function names | This package has only names with `mo_` | above |
