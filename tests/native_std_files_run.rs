// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Files, folders and the clock of std in a native image: system calls and no C library, with the
//! results, the bytes, the modes and the errors of the MLIR build. The compiler part is
//! `examples/mindc_mind/nbx_sys_rows.mind`; its error rows stand in `testdata/native_sys_rows`.

#![cfg(all(
    feature = "std-surface",
    feature = "cross-module-imports",
    feature = "mlir-build",
    target_os = "linux",
    target_arch = "x86_64"
))]

use std::io::Read as _;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

const MINDC: &str = env!("CARGO_BIN_EXE_mindc");

/// Paths and data as addresses: `text` gives the bytes of a literal with a 0 behind them.
const HEAD: &str = "import std.fs;\nimport std.dns;\n\n\
    fn text(a: i64, b: i64) -> i64 {\n    let p: i64 = __mind_alloc(24);\n    \
    __mind_store_i64(p, a);\n    __mind_store_i64(p + 8, b);\n    __mind_store_i64(p + 16, 0);\n    p\n}\n\n";

/// Up to 16 bytes as the call that gives their address.
fn text(s: &str) -> String {
    let mut bytes = s.as_bytes().to_vec();
    assert!(bytes.len() <= 16, "{s}");
    bytes.resize(16, 0);
    let word = |at: usize| i64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    format!("text({}, {})", word(0), word(8))
}

/// Each path below `dir` with its mode and its bytes, in the order of the names.
fn tree(dir: &Path) -> Vec<(String, u32, Vec<u8>)> {
    let mut out = Vec::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(folder) = todo.pop() {
        for entry in std::fs::read_dir(&folder).unwrap() {
            let path = entry.unwrap().path();
            let meta = std::fs::symlink_metadata(&path).unwrap();
            let name = path.strip_prefix(dir).unwrap().display().to_string();
            let bytes = std::fs::read(&path).unwrap_or_default();
            out.push((name, meta.permissions().mode(), bytes));
            if meta.is_dir() {
                todo.push(path);
            }
        }
    }
    out.sort();
    out
}

type Seen = (Option<i32>, String, Vec<(String, u32, Vec<u8>)>);

/// A folder with `program`: `body` as `main`, or as the whole source, built with `backend` and the
/// std of the tree.
fn built(body: &str, backend: &str) -> tempfile::TempDir {
    let std = Path::new(env!("CARGO_MANIFEST_DIR")).join("std");
    built_with(body, backend, &std)
}

fn built_with(body: &str, backend: &str, std: &Path) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let source = if body.starts_with("import ") {
        body.replace("LONG", &long())
    } else {
        format!("{HEAD}fn main() -> i64 {{\n{body}\n}}\n")
    };
    std::fs::write(dir.path().join("main.mind"), source).unwrap();
    let out = Command::new(MINDC)
        .current_dir(dir.path())
        .args([
            "build",
            "main.mind",
            "--backend",
            backend,
            "--out",
            "program",
        ])
        // The two routes ask for the folder by two names.
        .env("MINDC_STD_DIR", std)
        .env("MIND_STDLIB_PATH", std)
        .output()
        .expect("spawn mindc");
    let image = std::fs::read(dir.path().join("program"))
        .unwrap_or_else(|_| panic!("{backend}: {}", String::from_utf8_lossy(&out.stderr)));
    if backend == "native" {
        let loader = image.windows(9).any(|w| w == b"libc.so.6");
        assert!(!loader, "the native image needs the C library");
    }
    dir
}

/// Build `body` and run it in a folder that `prepare` filled; `limit` is the largest file in blocks
/// of 1,024 bytes.
fn seen(body: &str, backend: &str, prepare: &dyn Fn(&Path), limit: Option<u32>) -> Seen {
    let dir = built(body, backend);
    let place = dir.path().join("place");
    std::fs::create_dir(&place).unwrap();
    prepare(&place);
    let limit = limit.map_or("unlimited".to_string(), |blocks| blocks.to_string());
    let ran = Command::new("bash")
        .current_dir(&place)
        .args([
            "-c",
            &format!("umask 022; ulimit -n 32 -f {limit}; exec ../program"),
        ])
        .output()
        .expect("run");
    let stdout = String::from_utf8_lossy(&ran.stdout).into_owned();
    (ran.status.code(), stdout, tree(&place))
}

/// Both back ends give the same, and this is it.
fn both(body: &str, prepare: &dyn Fn(&Path), limit: Option<u32>) -> Seen {
    let native = seen(body, "native", prepare, limit);
    assert_eq!(
        native,
        seen(body, "mlir", prepare, limit),
        "native != MLIR:\n{body}"
    );
    native
}

#[test]
fn a_file_is_created_cut_and_continued() {
    let (new, old, data) = (text("new.txt"), text("old.txt"), text("hello"));
    let body = format!(
        "    let d: i64 = {data};\n    print(write_string({new}, d, 5));\n    \
         print(write_string({old}, d, 2));\n    print(append_string({old}, d + 2, 3));\n    \
         print(append_string({}, d, 1));\n    return 3;",
        text("other.txt")
    );
    let long = |place: &Path| std::fs::write(place.join("old.txt"), "a longer text").unwrap();
    let (status, printed, files) = both(&body, &long, None);
    assert_eq!((status, &printed[..]), (Some(3), "1\n1\n1\n1\n"));
    let file = |name: &str, bytes: &[u8]| (name.to_string(), 0o100644, bytes.to_vec());
    assert_eq!(
        files,
        [
            file("new.txt", b"hello"),
            file("old.txt", b"hello"),
            file("other.txt", b"h")
        ]
    );
}

#[test]
fn a_write_that_the_system_cuts_is_an_error() {
    // 3,000 bytes into a file of at most 2,048: the system takes a part and says so.
    let body = format!(
        "    let b: i64 = __mind_alloc(3000);\n    print(write_string({}, b, 3000));\n    \
         print(write_string({}, b, 2048));\n    return 0;",
        text("cut"),
        text("whole")
    );
    let (status, printed, files) = both(&body, &|_| {}, Some(2));
    assert_eq!((status, &printed[..]), (Some(0), "0\n1\n"));
    assert_eq!(files[0].2.len(), 2048);
}

#[test]
fn folders_are_made_with_their_parents_and_mode() {
    let make = |path: &str, mode: i64| format!("    print(mkdir_p({}, {mode}));\n", text(path));
    let body = [
        make("a/b/c", 0o755),
        make("a/b/c", 0o755),
        make("tail/", 0o700),
        make("a//d", 0o777),
        make("file/x", 0o755),
        make("file", 0o755),
        make("", 0o755),
        format!("    print(fs_mkdir({}, 448));\n", text("no/parent")),
        format!("    print(fs_mkdir({}, 448));\n    return 0;", text("one")),
    ]
    .concat();
    let file = |place: &Path| std::fs::write(place.join("file"), "").unwrap();
    let (status, printed, tree) = both(&body, &file, None);
    assert_eq!(
        (status, &printed[..]),
        (Some(0), "1\n1\n1\n1\n0\n1\n0\n0\n1\n")
    );
    let modes: Vec<(&str, u32)> = tree.iter().map(|(n, m, _)| (&n[..], m & 0o7777)).collect();
    let expected = [
        ("a", 0o755),
        ("a/b", 0o755),
        ("a/b/c", 0o755),
        ("a/d", 0o755),
    ];
    assert_eq!(modes[..4], expected);
    assert_eq!(
        modes[4..],
        [("file", 0o644), ("one", 0o700), ("tail", 0o700)]
    );
}

#[test]
fn a_path_has_the_size_the_kind_and_the_time_of_its_target() {
    let show = |path: &str| {
        let p = text(path);
        format!(
            "    s = fs_stat({p});\n    print(filestat_size(s));\n    print(filestat_mode(s));\n    \
             print(filestat_mtime(s));\n    print(exists({p}) * 4 + is_dir({p}) * 2 + is_file({p}));\n"
        )
    };
    let body = ["    let mut s: i64 = 0;\n".to_string()]
        .into_iter()
        .chain(["file", "folder", "link", "broken", "none"].map(show))
        .collect::<String>()
        + "    return 0;";
    let prepare = |place: &Path| {
        let file = std::fs::File::create(place.join("file")).unwrap();
        file.set_len(5_000_000_000).unwrap();
        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_234_567_890);
        file.set_modified(time).unwrap();
        std::fs::create_dir(place.join("folder")).unwrap();
        let folder = std::fs::File::open(place.join("folder")).unwrap();
        folder.set_modified(time).unwrap();
        std::os::unix::fs::symlink("file", place.join("link")).unwrap();
        std::os::unix::fs::symlink("absent", place.join("broken")).unwrap();
    };
    // The tree is not compared here: reading the file back would take 5 GB.
    let run = |backend: &str| {
        let dir = built(&body, backend);
        prepare(dir.path());
        let ran = Command::new("./program").current_dir(dir.path()).output();
        String::from_utf8(ran.expect("run").stdout).unwrap()
    };
    let native = run("native");
    assert_eq!(native, run("mlir"));
    let lines: Vec<&str> = native.lines().collect();
    let file = ["5000000000", "33188", "1234567890", "5"];
    assert_eq!(lines[..4], file);
    assert_eq!(lines[6..8], ["1234567890", "6"]);
    assert_eq!(lines[8..12], file);
    assert_eq!(lines[12..], ["0"; 8]);
}

/// No function of the shipped std.fs describes a link itself, so `fs_stat` of a copy of std does.
#[test]
fn a_link_is_described_itself_when_a_std_text_asks_for_it() {
    let std = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("std")).unwrap() {
        let path = entry.unwrap().path();
        std::fs::copy(&path, std.path().join(path.file_name().unwrap())).unwrap();
    }
    let module = std.path().join("fs.mind");
    let source = std::fs::read_to_string(&module).unwrap();
    let (target, itself) = (
        "\n    fs_stat_record(path_addr, 1)\n}",
        "\n    fs_stat_record(path_addr, 0)\n}",
    );
    assert_eq!(source.matches(target).count(), 1, "the body of fs_stat");
    std::fs::write(&module, source.replace(target, itself)).unwrap();
    let show = |path: &str| format!("    print(filestat_mode(fs_stat({})));\n", text(path));
    let body = format!("{}{}    return 0;", show("link"), show("file"));
    for backend in ["native", "mlir"] {
        let dir = built_with(&body, backend, std.path());
        std::fs::write(dir.path().join("file"), "x").unwrap();
        std::os::unix::fs::symlink("file", dir.path().join("link")).unwrap();
        let ran = Command::new("./program").current_dir(dir.path()).output();
        let stdout = String::from_utf8(ran.expect("run").stdout).unwrap();
        // 0o120777, the link, and 0o100644, the file behind it.
        assert_eq!(stdout, "41471\n33188\n", "{backend}");
    }
}

#[test]
fn the_clock_runs_and_an_unknown_clock_is_an_error() {
    let body = "    let a: i64 = __mind_alloc(16);\n    let b: i64 = __mind_alloc(16);\n    \
                print(dns_clock_gettime(1, a));\n    print(dns_clock_gettime(1, b));\n    \
                let s: i64 = __mind_load_i64(b) - __mind_load_i64(a);\n    \
                let n: i64 = __mind_load_i64(b + 8) - __mind_load_i64(a + 8);\n    \
                if s * 1000000000 + n < 0 {\n        return 1;\n    }\n    \
                print(dns_clock_gettime(99, a));\n    print(dns_clock_gettime(0, a));\n    \
                if __mind_load_i64(a) < 1700000000 {\n        return 2;\n    }\n    return 0;";
    let (status, printed, _) = both(body, &|_| {}, None);
    assert_eq!((status, &printed[..]), (Some(0), "0\n0\n-1\n0\n"));
}

/// `now_ns` of std.time is a system call here. Its symbol is no name for a program.
#[test]
fn the_nanoseconds_of_std_time_are_those_of_the_system() {
    let time = "import std.time;\nfn main() -> i64 {\n    print(now_ns());\n    return 0;\n}\n";
    let own = "fn main() -> i64 {\n    return __mind_now_ns(0);\n}\n";
    let run = |text: &str| {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("main.mind"), text).unwrap();
        let out = Command::new(MINDC)
            .current_dir(dir.path())
            .args([
                "build",
                "main.mind",
                "--backend",
                "native",
                "--out",
                "program",
            ])
            .output()
            .expect("spawn mindc");
        let ran = Command::new(dir.path().join("program")).output().ok();
        let printed = ran.map(|ran| String::from_utf8_lossy(&ran.stdout).trim().parse::<u128>());
        (printed, String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let nanoseconds = || {
        let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        since.unwrap().as_nanos()
    };
    let before = nanoseconds();
    let (printed, errors) = run(time);
    let now = printed.expect(&errors).expect("a number");
    assert!(before <= now && now <= nanoseconds(), "{before} {now}");
    let (printed, errors) = run(own);
    assert!(
        printed.is_none() && errors.contains("(lane.call.unknown) in fn `main`"),
        "{errors}"
    );
}

/// 300,000 letters that differ by their place: LONG in the programs of `std.fs_text`.
fn long() -> String {
    let mut x: i64 = 7;
    let mut next = || {
        x = (x * 1_103_515_245 + 12345) & 0x7fff_ffff;
        char::from(b'a' + ((x >> 16) % 26) as u8)
    };
    (0..300_000).map(|_| next()).collect()
}

#[test]
fn a_string_names_a_file_and_a_folder() {
    let prepare = |place: &Path| {
        std::fs::write(place.join("old.txt"), "a longer text").unwrap();
        std::fs::create_dir(place.join("folder")).unwrap();
        std::os::unix::fs::symlink("folder", place.join("to_folder")).unwrap();
        std::os::unix::fs::symlink("absent", place.join("to_nothing")).unwrap();
    };
    let source = include_str!("fixtures/std_fs_text.mind");
    let (status, printed, tree) = both(source, &prepare, None);
    assert_eq!(status, Some(0));
    assert_eq!(
        printed.replace('\n', " "),
        "1 1 1 1 99 0 0 0 0 0 1 1 1 1 1 1 1 1 0 0 0 0 0 0 "
    );
    let tree: Vec<String> = tree
        .iter()
        .map(|(name, mode, bytes)| {
            let kind = [("", 0o040755), ("text", 0o100644), ("link", 0o120777)];
            let kind = kind.iter().find(|(_, m)| m == mode).expect(name).0;
            let whole = bytes == long().as_bytes();
            let bytes = String::from_utf8_lossy(&bytes[..bytes.len().min(20)]);
            format!("{name} {kind} {}", if whole { "LONG" } else { &bytes })
        })
        .collect();
    let first = "a  |a/b  |a/b/c  |by_old.txt text LONG|d  |d/e  |empty.txt text |f  |f/g  ";
    let last = "last.txt text x|new.txt text LONG|old.txt text short|to_folder link ";
    let expected = format!("{first}|folder  |{last}|to_nothing link ");
    assert_eq!(tree.join("|"), expected);
}

/// An `assert` of a std module names its place in the file of that module, and one of the program
/// beside it the place in the program.
#[test]
fn a_std_function_that_stops_names_its_own_place() {
    let std = include_str!("../std/string_f64.mind");
    let own = "import std.string_f64;\nfn main() -> i64 {\n    let n = 18;\n    assert n > LIMIT, \"low\";\n    \
               print(string_from_f64_places(1.5, n));\n    return 0;\n}\n";
    let own = |limit: &str| own.replace("LIMIT", limit);
    let line = |text: &str, message: &str| {
        let start = text.find("\n    assert ").unwrap() + 5;
        let end = start + text[start..].find(';').unwrap() + 1;
        format!("mind: assertion failed at source span {start}..{end}: {message}\n")
    };
    let of_std = line(std, "string_from_f64_places takes 0 to 17 places");
    for (source, expected) in [(own("9"), of_std), (own("99"), line(&own("99"), "low"))] {
        for backend in ["native", "mlir"] {
            let dir = built(&source, backend);
            let ran = Command::new(dir.path().join("program")).output();
            let ran = ran.expect("run");
            assert_eq!(ran.status.code(), Some(77), "{backend}");
            assert_eq!(String::from_utf8_lossy(&ran.stderr), expected, "{backend}");
        }
    }
}

/// The text that the LLVM route alone can build, and one that the system takes in two calls.
#[test]
fn a_large_text_is_written_whole() {
    let source = include_str!("fixtures/std_fs_text_large.mind");
    let (status, printed, tree) = seen(source, "mlir", &|_| {}, None);
    assert_eq!(
        (status, &printed[..]),
        (Some(0), "1\n1\n0\n0\n0\n1\n0\n0\n")
    );
    let byte = |i: u32| (i + (i >> 8) + (i >> 16)) as u8;
    let bytes: Vec<u8> = (0..2_764_816).map(byte).collect();
    let file = ("content".to_string(), 0o100644, bytes);
    let last = ("p".to_string(), 0o100644, b"x".to_vec());
    assert!(tree == [file, last], "other files or bytes");
}

/// A stop while a writer waits for room in a pipe ends the system call with the part that it wrote.
/// The old name shows that the part comes; the new one goes on behind it.
#[test]
fn a_short_write_goes_on_behind_its_part() {
    for backend in ["native", "mlir"] {
        let dir = built(include_str!("fixtures/std_fs_text_short.mind"), backend);
        let place = |name: &str| dir.path().join(name);
        let mut program = Command::new("bash");
        let line = "umask 0; trap '' XFSZ; ulimit -f 2; exec ./program > answers";
        program.current_dir(dir.path()).args(["-c", line]);
        let pipes = ["by_new", "by_old"].map(place);
        let made = Command::new("mkfifo").args(&pipes).status();
        assert!(made.unwrap().success());
        let mut program = program.spawn().expect("run");
        let id = program.id().to_string();
        let signal = |name: &str| {
            let sent = Command::new("kill").args([name, &id]).status();
            assert!(sent.unwrap().success());
        };
        let wait = |wanted: &str| loop {
            let stat = std::fs::read_to_string(format!("/proc/{id}/stat")).unwrap();
            let state = &stat.rsplit(") ").next().unwrap()[..1];
            assert_ne!(state, "Z", "the program ended");
            if state == wanted {
                break;
            }
            std::thread::yield_now();
        };
        let read = pipes.map(|pipe| {
            let mut pipe = std::fs::File::open(pipe).unwrap();
            let mut bytes = vec![0];
            pipe.read_exact(&mut bytes).unwrap();
            wait("S");
            signal("-STOP");
            wait("T");
            signal("-CONT");
            // Bounded: a writer that does not close would hold a read to the end for ever.
            pipe.take(299_999).read_to_end(&mut bytes).unwrap();
            bytes
        });
        assert_eq!(program.wait().unwrap().code(), Some(0));
        let file = |name: &str| std::fs::read(place(name)).unwrap();
        assert_eq!(file("answers"), b"1\n0\n0\n1\n", "{backend}");
        let mode = |name: &str| std::fs::metadata(place(name)).unwrap().permissions().mode();
        assert_eq!((mode("own/mode"), mode("cut")), (0o040755, 0o100644));
        assert!(read[0] == long().as_bytes(), "{backend}: other bytes");
        assert!(read[1].len() < 300_000, "{backend}: no short write came");
        assert_eq!(file("cut"), &long().as_bytes()[..2048]);
    }
}
