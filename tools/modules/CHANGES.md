# The module system in MIND: changes of the interface

The newest ones stand in full at the top of INTERFACE.md. Section numbers are those of INTERFACE.md.

**New in 2.8.** No function and no code is new.

- A path that begins with `std` names the standard library and never a file of the project, with and
  without a declared list. `src/std/vec.mind` is `crate.std.vec`, `src/std.mind` is `crate.std`.
- The word after `as` of a `pub import` is a word of the module for an item too: with
  `pub import b.fb as gg;` in `a`, `import a.gg;` was E2002 and names `a`.
- `import::self` is a note up to version 0.11.0 of the compiler, because compilers took it, and the
  error that it was after that version (section 7).

**New in 2.7.** No function changes. One code is new: `import::old_name`.

- A module has one name, its path from the source root, with and without `sources` in `[targets.*]`:
  `src/core/x.mind` is `core.x`. With a list it was `src.core.x`. The old name is taken up to version
  0.11.0 of the compiler, with a note that has the right one, and is E2002 after it (section 5).
- `mo_source_root` is the folder of the entry with a list too, and `mo_key` follows.
- A list can now have two files with one name: `a.mind` and `src/a.mind` with the entry `src/main.mind`.
  The routes 2 and 3 refuse it with `scope::duplicate_module_path` and both paths, where the host builds
  it. Route 0 has the note. Rename one of the files.

**New in 2.6.** No function changes. Two codes are new: `import::not_checked` and `source::link_limit`.

- An import of a word that a module does not have is E2002 also when that module has a `pub import`:
  the word is searched through all of them (section 5). Each word was right there.
- The project must belong to the effective user, not to the real one. A folder with links that multiply
  ends with an error and not with the memory (section 9).
- A source whose state the system does not tell is `source::unreadable` and not a missing import. The
  hash of a dependency is right for a file name that is not UTF-8.
- Each note comes once on route 3 too. E2042 and `scope.missing_project` name each import once, and
  `dependency::lock` has the sentences of the host, with the place of the fault in a note (section 7).

**New in 2.5.** No function and no code is new.

- Route 0 with a folder: a link to a folder above it is left out. The files came again under longer paths,
  and now and then the system refused such a path, so the result was 2 for a folder without a fault.

**New in 2.4.** No function and no code is new.

- RULES.md is new: the exact rules for the corners. Sentences of this file that said more than the
  package does are corrected: the source root of a build that names a file, a declared list with
  dependencies, links that lead out, "not reached", and the text of `mo_std_kind`.
- Route 2: an entry of `Mind.toml` with the full path of a file of the project is that file, as in the
  host. It was taken as missing.
- Route 0 of a project: the file of the entry has no stem there too, as in a build. `import main;` was
  accepted by a check and refused by the build. Now both give E2002.
- `import a.mod.f;` names `a/mod.mind` when that file declares `f`. It was E2002.
- `mo_owner` gives -3 for two different modules of the standard library too, and `mo_out` answers for
  the modules of `mo_std_open`. Route 2 stopped with a signal for a named file of a project whose name
  is not that of a source.

**New in 2.3.** One code is new.

- `import::not_in_set`: in a check of a named folder, of a folder without a project, or of a set of
  the caller, an import that names nothing is a note, because the file can stand outside of the set.
  It was E2002. In a project it stays E2002, also on route 0 (section 2, 7).
- `source::unreadable` is said once for a path. Route 0 gave it as a note and as an error.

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
| `mo_state` is a file that users import too | the head |
| Codes: `dependency::not_used`, `manifest::entry_fallback`, `source::other_text` are new. `scope.unresolved_import` does not exist: it is E2002 | 7 |

**From 1.1**, which was not a new contract: an import that names nothing and a module that imports
itself are errors on each route, used or not. Two files with one key are an error in a build and a
note in a check, with both paths. A type does not count for "not reached". The order of a check is
by the parts of the paths. Section 9 tells the exit status when the memory runs out.
