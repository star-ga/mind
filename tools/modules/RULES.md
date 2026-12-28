# The module system in MIND: exact rules

INTERFACE.md says what a user needs each day. This file says the rest: what decides when two
sentences of it meet, and what a corner gives. The cases stand in `tools/modules_check`.

## 1. The entry and the source root

- Route 2 with a named file: the source root is the folder of that file and not that of the entry of
  the project. With a declared list it is that of the entry of the project, so that each file keeps its
  name; when the disk does not have that entry, the folder of the named file. The project gives the declared list, the dependencies, the window and the trust.
- Routes 1 and 3 with a named file: the source root is the one of the project. A file outside of it
  has the key `crate.` and its full path, and so has a file that a link in the source root brings in.
  Such a key depends on the place of the project. The stem still names the file.
- On route 2 the entry of `Mind.toml` may be the full path of a file of the project. One that names no
  file gives way, whatever its form is: first to `src/main.mind`, then with `emit = "cdylib"` to
  `src/lib.mind`. An entry that exists, or that nothing replaces, is tested for `..` and for a place
  outside. The other routes test it at once and refuse a full path.
- The file of the entry has no stem, on route 0 of a project too. So `import main;` is E2002 on each
  route, also in `main.mind` itself.
- No target means `cpu`. `target` of `[build]` is one of the class names in small letters. The target
  of a command is a block of `[targets]`, or a class in each spelling. Only `mo_load` with route 2
  reads its `target`; the other routes pass over it and take the list of `cpu`.

## 2. The files of a set

- **With a declared list.** The files of the list in its order, then the entry when the list does not
  name it. An empty list is a list. The keys are those of a project without a list, and a file
  outside of the source root has its path from the project folder. So `lib.mind` in the project folder
  has the key `crate`, as the entry `src/main.mind` has: an error. No dependency is read and `Mind.lock` is not looked at. No file is "not reached".
- **Links.** The walk judges a link by its own name and goes where it leads: a link `n` can lead into a
  folder `target` or into a hidden one, and the key is then the one of the real path. A link with the
  name `target` or with a hidden name is passed over.
- A link to a folder or to a device that leads out of the project is `manifest::path`, whatever its
  name is. A link to a regular file outside is `manifest::path` when its name is that of a source, and
  the note `source::link_outside` when not.
- A check of a named folder follows each link and keeps the path as it is written, so a link to a folder
  beside it brings its files again. A link to a folder above it, or to its own folder, is left out. The
  host goes on there until the system refuses the path. A project has each file once.
- Links to one folder from several places bring its files once for each way, so each level of such links
  can double them. After 10,000 folders and files behind links the check ends with `source::link_limit`
  and the result 2. It names the folder where it ended. A folder without links has no such bound.
- `mo_path` of a named link that no project holds is the path of the link.
- **Ignore files.** `.gitignore` and `.git/info/exclude` of the repository. Without a repository the
  `.gitignore` of the current folder. One in a folder below is not read. `use_ignore_file = false` in
  `[mindcraft.vcs]` of the project around the current folder switches them off, also for a named
  folder; that manifest is read for this alone and gives no error. For the file
  `n/k/b.mind` the patterns `k/`, `/n/k`, `/n/k/`, `n/k/*` and `n/k/b.mind` fit; `n/k`, `n/k/`, `**/k`
  and `k/b.mind` do not, as in the host.
- A `Mind.toml` whose first line says that a build of one file made it is no project.
- **Not reached.** The shared name is a public function of both files, or a constant of both, public or
  not. The errors of a file that is left out do not count.
- On route 0 a source that cannot be read stays a module: `mo_parsed` is 4, the result is 1. In a project
  that is so on each route for a source that an import names, and one that nobody needs is no error.

## 3. Dependencies

- `main`, `lib` and `mod` in the source root of a dependency are not a part of the set and cannot be
  imported.
- `Mind.lock` is read when one dependency has a path. It must then name each dependency by path or by
  git and no other one. A dependency by version has no place in it. `schema_version` is not compared.
- A dependency on the project itself or on a folder above it has no right lock, because `Mind.lock` is
  a part of the hash.
- The hash is made over all files of the folder except `.git` and `.mind_tree_sha256`. It follows links,
  with the bound of section 2. A name counts as text: each part that is not UTF-8 as one U+FFFD, and
  `\` as `/`.
- Two dependencies with one folder, also through a link or another spelling, have one set of files.
- `dependency::key_clash`: one key in two source roots, or one file that lies in two of them, also when
  nothing reaches it. `dependency::file_name_clash`: only when both files are in the set.
- What is tested for the owner: `Mind.toml` and its folder, of the project and of each dependency by
  path, and for a named file or folder also `.git` and its folder. Folders and sources below are not
  tested.

## 4. Imports

- `use a::b;` is an import. Its path is `a.b`. `mo_im_at` is the word `import` or `use`, also after
  `pub`.
- A path of two or more words begins with a key, never with a stem.
- A stem finds the module of its file, with each file that has the key: `import a;` with `src/n/a.mind`
  and `src/n/a/mod.mind` is two files with one key.
- A path that begins with `std` names the standard library, and a module of it only as a whole:
  `import std.vec.vec_new;` is E2002. It never names a file of the project, with and without a declared
  list, so `std/vec.mind` can itself `import std.vec;`. That file is `crate.std.vec`, and `std.mind` is
  `crate.std`. In front of a name `std.vec` is the standard module too.
- No other first word is special but `crate`, which is the entry: `import core.std.x;` names the file
  `core/std/x.mind`.
- An old name (INTERFACE.md, section 5) counts after all that the path can name today. It begins like a
  key: `src.core.x`, `crate.src.core.x`, and with words behind it `src.core.x.f`. The stem is none.
- A path can name another file than before, because a key goes before a stem: with `src/a/mod.mind` and
  `src/a/a.mind` in a declared list, `import a;` was the second one and is the first one now. While old
  names are taken, the note `import::old_name` has both paths.
- A file that does not parse knows each word: `import a.f;` names `a`, and the error of `a` stands alone.
- `mo_owner` knows more words than the host accepts in front of a name: with `import a;` it answers for
  `crate.a` too, and with `import a.mod;` for `a`. The host refuses `crate.a.f` and `a.f` there.
- A `pub import` brings the last word of its path, the word after `as`, and each word that the module
  there knows, also when its path ends in an item: `pub import b.fb;` in `a` brings all words of `b` and
  not only `fb`, as in the host. The name `b` itself comes only with `pub import b;`. Words behind the
  name of a module are asked of that module: with `pub import b;` in `a`, `import a.b.f;` asks `b` for
  `f` and names `a`. A circle of such imports ends.
- A module that imports itself: a note as long as old names are taken, and an error after it.
- The words of a standard module that is brought so are known when `mo_set_std` gave the folder and the
  module has a source there. If not, a word that nothing else has is the note `import::not_checked`.
- A cycle has one note, at the import that closes it on the way from the first module. When more imports
  of that file lead to the same module, it stands at the first. A second way through files that were
  seen already has no note of its own.

## 5. Declarations

- `#[bimap]` on an enum makes three functions, which stand before it in `mo_decl`. In a `module` block it
  makes none. They have `mo_de_pub` 1 and
  `mo_de_node` 0, and the offset of the item. On a constant that holds a table of pairs the functions
  stand in place of the constant.
- `mo_out` with kind 0 gives the first of two declarations with one name.
- A constant that two modules of the build give to others: the host refuses each use, bare or with a
  qualifier, also when the values are equal. An own constant wins, and a double that nobody uses is no
  error. `mo_decl`, `mo_out`, `mo_out_name`, `mo_in_build` and `mo_imports` are enough to apply this.
- `mo_std_kind`: a built-in module has bit 1 too, so `std.math` gives 3. `std.io` is built in and has a
  source: 15.

## 6. Calls

- `mo_open` gives -1 and does nothing on a system that holds a load or a set of the caller.
- `mo_link` gives 2 without an error when there is nothing to link: no set, or open standard modules.
- `mo_std_open` on route 1 loads what the entry imports, and not what a sibling of it imports.
- `mo_alone` is 0 for a set of one file with a key of the caller.
- The folders of a set of the caller are looked up on the disk, so two spellings of one folder give one
  key. A folder that is not there is taken as it is written: write it without `.` and `..`.
- The text for `mo_set_version` and for `mo_set_std` is copied and stays after `mo_reset`. An empty
  version counts as 0. One that is no version is refused as a bound of the project is.

## 7. Which error stands

- Routes 1 and 3: E1001 and E1108 stand only for the named file or the entry. For another file
  `scope::imported_file_does_not_parse` or `source::unreadable` takes their place.
- Two files with one key are an error of the set: on the routes 1 and 3 also when the entry reaches
  neither. The error stands at the later file. An entry without a local import is alone there, and then
  nobody looks at the list.
- Route 2: `lib.mind` beside the entry `main.mind` is `build::reserved_root_stem` alone, and not the
  clash of the keys too.
- `scope.entry_module_has_no_main` asks only an entry that parses. A `main` in a `module` or in a bare
  block does not count, there and for `build::duplicate_main`.
- `build::duplicate_main` stands at the first byte of the second file.
- `manifest::invalid` is also: an unknown key in `[mind]` or `[mindcraft]`, `native-profile` in
  `[build]`, and more than 79 levels or 79 parts of a key. An unknown key in `[package]`,
  `[targets.*]`, `[test]`, `[exports]` or `[profile.*]` is not told.
- `manifest::toolchain`: the lowest version of the window is in it, the highest is not. A version has
  one to three numbers, and what follows `-` or `+` does not count. A bound that is no version is
  refused also when nobody called `mo_set_version`.
