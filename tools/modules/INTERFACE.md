# The module system in MIND: interface

Version 1.1. `mo_interface()` gives 1. The check command, the type check and the driver build on it.
A later change of a function, of a cell or of a code is version 2: it is named here, and
`mo_interface()` then gives 2.

1.1 changes no function and no cell. It corrects what 1 said:

- An import that names nothing is an error on each route, with the code E2002, used or not.
- A module that imports itself is an error on each route. A longer cycle stays a note.
- Two files with one key: the build refuses, a check gives a note, and the text names both paths.
- "Not reached" looks at public functions and constants. A type does not count.
- The order of a check is by the parts of the paths, not by their bytes.
- Section 9 tells the exit status when the memory runs out.

One package answers these questions for every tool: which files belong to a program, what is the
key of each file, what does each import name, in which order are the files built, and which of
these questions has no answer. It reads `Mind.toml`, `Mind.lock`, folders and sources. It does not
look into function bodies, except to find an `import` that stands in one.

    [dependencies]
    mindc_mind_modules = { path = "../modules" }
    mindc_mind_front = { path = "../front" }

Users: the check command, the type check, the driver. They import `mo_load`, `mo_table`, `mo_find`,
`mo_std` and `mo_error`. All other files of the package are inside parts. Every name of the package
begins with `mo_`, because a native image has one flat space of function names.

## 1. Words

| Word | Meaning |
|---|---|
| system | the record that `mo_new` gives. One load at one time |
| module | a number from 0. **The numbers are the order**: a loop from 0 to `mo_count - 1` that skips the modules with `mo_in_build` = 0 is the build order |
| name | a number of the name table of the system. Two equal texts have one number, so names are compared with `==`. 0 is no name |
| key | the name of a module path: `crate`, `crate.a`, `crate.n.a`, `std.vec` |
| offset | a byte offset in the source of a module, from 0 |
| route | what the user does: 0 check, 1 check of one file, 2 build, 3 native build |

## 2. Load

| Function | Gives |
|---|---|
| `mo_new() -> mo` | an empty system |
| `mo_set_place(mo, home, trust)` | two addresses of texts with a 0 byte at the end, or 0: the home folder (the search for a project stops there) and the one folder that is trusted without the owner rule. The package never reads the environment |
| `mo_set_std(mo, folder)` | the folder with the sources of the standard library, or 0. Only `mo_std_open` needs it |
| `mo_load(mo, route, path, path_len, target, target_len) -> r` | reads the set. `path`: a file, a folder, or length 0 for the current folder. `target`: the target that the command line names, or length 0 |
| `mo_reset(mo)` | forgets the load. The next `mo_load` can start |

`mo_load` gives 0 when no error stands, 1 when the set is read and at least one error stands, and
2 when there is no set (no project, a manifest that is not valid, a source that is missing). With 2
there is at least one error and no module may be asked for.

Two more ways to put a source into a system that is loaded or empty:

| Function | Gives |
|---|---|
| `mo_add(mo, path, key, addr, len, flags) -> module` | adds one text that the caller holds, for a source that is not on the disk. After the last `mo_add` call `mo_link(mo)` |
| `mo_link(mo) -> r` | resolves all imports again and gives the result as `mo_load` does |

### What a route reads

| | 0 check | 1 one file | 2 build | 3 native |
|---|---|---|---|---|
| set | the source set of the project; with no usable project or for a named folder: every `.mind` file below the folder | the project of the file | the project | the project |
| dependencies of `Mind.toml` | only when the set is one file | yes | yes | yes |
| order | the parts of the paths, one after the other: `a/x` before `a.b` | entry, then the keys | the bytes of the full path: `a.b` before `a/x`, or the declared list; then each dependency by its name | entry, then the keys |
| two files with one key | note with both paths; the later one is the module | error | error with both paths | error |
| import that names nothing | error | error | error | error |
| module that imports itself | error | error | error | error |
| ignore file of the repository | read for a walk without a project or of a named folder | no | no | no |

A host that accepts an import that names nothing, a self import or two files with one key in a
build differs here on purpose.

## 3. Questions on a module

`m` is a module number.

| Function | Gives |
|---|---|
| `mo_count(mo)` | count of modules, the standard library not included |
| `mo_entry(mo)` | the module of the entry (route 1: the named file), or -1 |
| `mo_root(mo)`, `mo_source_root(mo)` | names of the project folder and of the folder that the keys start from |
| `mo_path(mo, m)`, `mo_key(mo, m)`, `mo_stem(mo, m)` | names: full path without links, key, file name without its ending |
| `mo_src(mo, m)`, `mo_src_len(mo, m)` | the source. 8 more bytes can be read after it |
| `mo_in_build(mo, m)` | 1, or 0 for a file that is not a part of the build (not reached; section 5) |
| `mo_linked(mo, m)` | 1 when the entry reaches the module by imports |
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
in a `module { }` block are items of the file:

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
| `mo_find_key(mo, key)` | the module with this key, or -1. With two, the later one |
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
joined with `.`, after `crate.`. A last part `main`, `lib` or `mod` is the folder itself. A check
starts from the lowest folder that holds all files of the set.

**Import path to module.** The key as it is, then `crate.` and the path. A path of one word then
names the only file with that stem. A longer path names the longest beginning that is a module.
Two files with the stem: the import names nothing.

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
- Text that a user gives to `mo_load`, `mo_name` or `mo_set_place` is copied. Text for `mo_add` is
  not copied: it must stay, with 8 bytes that can be read after it.
- Memory goes back to the operating system only at the end of the process.

## 7. Errors

`k` from 0 to `mo_error_count(mo) - 1`. They are sorted by path, then by offset, then by code.
Errors without a path come first.

| Function | Gives |
|---|---|
| `mo_error(mo, k) -> er` | the error |
| `mo_er_level(er)` | 1 error: the command must refuse. 0 note |
| `mo_er_code(er)`, `mo_er_text(er)` | names |
| `mo_er_module(er)`, `mo_er_at(er)` | module or -1, offset |
| `mo_er_line(mo, er)`, `mo_er_column(mo, er)` | from 1. The column counts bytes, as the front does |

The package never prints and never stops the process.

| Code | Level | When |
|---|---|---|
| `type_check::E1001` | 1 | a file of the set does not parse (at the first error of the front) |
| `type_check::E1108` | 1 | a file is nested deeper than the front reads |
| `type_check::E2002` | 1 | an import that names nothing, used or not; a `std` import in a body |
| `type_check::E2042` | 1 | routes 0 to 2: the file imports a local module and no project holds it |
| `import::self` | 1 | a module imports itself |
| `import::cycle` | 0 | a cycle of two or more modules, once, at the import that closes it |
| `import::not_an_item` | 0 | a local import in a body |
| `scope.std_module_not_in_native_seed` | 1 | route 3: shipped, but a native build cannot call it |
| `scope.missing_project` | 1 | route 3: as E2042 |
| `scope.entry_module_has_no_main` | 1 | route 3: no `main` between the items of the entry |
| `scope::duplicate_module_path` | 1, route 0: 0 | two files with one key. The text names both paths |
| `scope::imported_file_does_not_parse` | 1 | routes 1 and 3: a file that the entry reaches does not parse |
| `build::reserved_root_stem` | 1 | route 2: `lib`, `main` or `mod` beside the entry |
| `build::duplicate_main` | 1 | route 2: a second `main` in the set |
| `build::not_reached` | 0 | route 2: a file is not a part of the build |
| `manifest::invalid` | 1 | `Mind.toml` is not valid, with line and column in the text |
| `manifest::not_covered` | 1 | a form of TOML that the reader does not know, with its place |
| `manifest::path` | 1 | entry or source: missing, outside the project, absolute, with `..`, or given twice |
| `manifest::untrusted` | 1 | the project or a dependency belongs to another user or others can write it |
| `manifest::unused_key` | 0 | a key of the document or of `[build]` that no part of the compiler reads |
| `manifest::not_checked` | 0 | `[mind]` names a window of compiler versions: the command must test it |
| `dependency::path` | 1 | the folder of a dependency cannot be used |
| `dependency::lock` | 1 | `Mind.lock` is missing, not valid, or does not match |
| `dependency::key_clash` | 1 | one key in two source roots |
| `dependency::file_name_clash` | 1 | one file name in two source roots |
| `source::unreadable` | 1 | a file or folder of the set cannot be read. A folder that a project walks is left out with level 0 |
| `source::link_outside` | 0 | a link leads out of the project and its own name is not that of a source |

The levels are the same for each user: the package gives no switch. A note never hides a fact that
a build refuses.

## 8. Not here

- Names in bodies: calls, constants, types, patterns, visibility of a bare name, arity.
- Two functions with one name in a linked image, and a local function against an imported one.
- Two constants with one name and two values. `mo_decl` and `mo_tree` give what is needed.
- Workspaces, features, git dependencies (each is reported, never skipped), `[exports]`.
- Printing and exit codes.

## 9. Limits

| Limit | What happens |
|---|---|
| 256 levels of nesting in a source, 200 levels in an expression | E1108, from the front |
| a path of more than 4,095 bytes | `source::unreadable` |
| 64 levels of folders above the start in the search for a project | no project |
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
end" and never as a verdict on the program. A tool on this package must not use these numbers. A package that lives in the driver ends with the driver.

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
