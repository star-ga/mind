#!/usr/bin/env node
// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
//
// Gate of this package. Run it through scripts/run_gate.py of the repository.
//   --check       every test ran and passed, and dist/ is what `npm run build` makes from src/
//   --self-test   one planted case for each rule: the rule must refuse it

import { spawnSync } from "node:child_process";
import {
  appendFileSync, cpSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const PACKAGE = dirname(dirname(fileURLToPath(import.meta.url)));

/**
 * The number of tests of this package. It is exact: a run with fewer tests lost some, and a run with
 * more leaves room to lose them later. A commit that adds a test raises it.
 */
const TEST_FLOOR = 394;

// ─── Rules ──────────────────────────────────────────────────────────────────

/** Problems of one test run, read from the JSON report of the runner. */
function testProblems(report, floor) {
  const { success, numTotalTests: total, numPassedTests: passed } = report;
  const out = [];
  if (success !== true) out.push("the test runner reports no success");
  if (total !== passed) out.push(`${total} tests are listed and ${passed} passed: a test failed or did NOT RUN`);
  if (!(passed >= floor)) out.push(`${passed} tests passed, the floor is ${floor}`);
  if (passed > floor) out.push(`${passed} tests passed: raise TEST_FLOOR from ${floor} to ${passed}`);
  return out;
}

/** Problems of the committed dist/ against a fresh build, both as `name -> bytes`. */
function distProblems(built, committed) {
  if (built.size === 0) return ["the build made no file, so nothing was compared"];
  const out = [];
  for (const [name, bytes] of built) {
    const have = committed.get(name);
    if (have === undefined) out.push(`dist/${name} is not committed`);
    else if (!bytes.equals(have)) out.push(`dist/${name} is not what the build makes`);
  }
  for (const name of committed.keys()) {
    if (!built.has(name)) out.push(`dist/${name} has no source that makes it`);
  }
  return out;
}

/** Every file below `dir`, as `path -> bytes`. */
function filesOf(dir) {
  const files = readdirSync(dir, { recursive: true, withFileTypes: true }).filter(e => !e.isDirectory());
  return new Map(files.map(e => {
    const path = join(e.parentPath, e.name);
    return [relative(dir, path), readFileSync(path)];
  }));
}

// ─── Check ──────────────────────────────────────────────────────────────────

function npm(args, cwd) {
  const run = spawnSync("npm", args, { cwd, encoding: "utf8" });
  if (run.status !== 0) {
    throw new Error(`npm ${args.join(" ")} ended with ${run.status ?? run.error}\n${run.stdout}${run.stderr}`);
  }
}

function checkTests(scratch, pkg) {
  const file = join(scratch, "report.json");
  npm(["test", "--", "--reporter=json", `--outputFile=${file}`], pkg);
  const report = JSON.parse(readFileSync(file, "utf8"));
  const dir = join(pkg, "test");
  const read = new Set((report.testResults ?? []).map(result => relative(dir, result.name)));
  const unread = [...filesOf(dir).keys()].filter(name => /\.[cm]?[jt]sx?$/.test(name) && !read.has(name));
  const problems = [...testProblems(report, TEST_FLOOR), ...unread.map(name => `the runner did not read test/${name}`)];
  return { problems, note: `${report.numPassedTests} passed` };
}

function checkDist(scratch, pkg) {
  // A copy with the same layout: the source maps hold relative paths, and the tree stays as it is.
  for (const name of ["src", "package.json", "tsconfig.json"]) {
    cpSync(join(pkg, name), join(scratch, name), { recursive: true });
  }
  symlinkSync(join(pkg, "node_modules"), join(scratch, "node_modules"), "dir");
  npm(["run", "build"], scratch);
  const built = filesOf(join(scratch, "dist"));
  return { problems: distProblems(built, filesOf(join(pkg, "dist"))), note: `${built.size} files are equal` };
}

/** The exit status: 0 only when each of the checks ran on `pkg` and found no problem. */
function check(checks, pkg, print) {
  let failed = 0;
  for (const [name, run] of checks) {
    const scratch = mkdtempSync(join(tmpdir(), "mic-map-"));
    let result;
    try {
      result = run(scratch, pkg);
    } catch (error) {
      result = { problems: [error.message], note: "" };
    } finally {
      rmSync(scratch, { recursive: true, force: true });
    }
    failed += result.problems.length;
    for (const problem of result.problems) print(`[FAIL] ${name}: ${problem}`);
    if (result.problems.length === 0) print(`[PASS] ${name}: ${result.note}`);
  }
  return failed === 0 ? 0 : 1;
}

// ─── Self-test ──────────────────────────────────────────────────────────────

/** One planted case: exactly the problem that names `want`, or no problem when `want` is null. */
function planted(name, problems, want) {
  const ok = want === null ? problems.length === 0 : problems.length === 1 && problems[0].includes(want);
  console.log(`[${ok ? "PASS" : "FAIL"}] planted ${name}: ${problems.join("; ") || "no problem"}`);
  return ok;
}

/** A package with no test, with a test file that its runner does not read, and with a dist/ that is not what its build makes. */
function badPackage(dir) {
  for (const sub of ["src", "dist", "test"]) mkdirSync(join(dir, sub), { recursive: true });
  writeFileSync(join(dir, "package.json"), '{"scripts": {"test": "node src/run.mjs", "build": "node src/run.mjs"}}');
  writeFileSync(join(dir, "tsconfig.json"), "{}");
  writeFileSync(join(dir, "dist", "a.js"), "old");
  writeFileSync(join(dir, "test", "new.spec.ts"), "");
  writeFileSync(join(dir, "src", "run.mjs"), `
    import { mkdirSync, writeFileSync } from "node:fs";
    const report = process.argv.find(a => a.startsWith("--outputFile="))?.split("=")[1];
    if (report) writeFileSync(report, '{"success": true, "numTotalTests": 0, "numPassedTests": 0}');
    else { mkdirSync("dist"); writeFileSync("dist/a.js", "new"); }`);
  return dir;
}

function selfTest() {
  const report = (total, passed, success = true) => ({ success, numTotalTests: total, numPassedTests: passed });
  const status = (run, pkg = PACKAGE) => {
    const lines = [];
    const code = check([["x", run]], pkg, line => lines.push(line.split("\n")[0]));
    return [`status ${code}, ${lines.join("; ")}`];
  };
  const clean = { problems: [], note: "" };
  const results = [
    planted("run of all tests", testProblems(report(3, 3), 3), null),
    planted("run of 0 tests", testProblems(report(0, 0), 3), "the floor is 3"),
    planted("run with a lost test", testProblems(report(2, 2), 3), "the floor is 3"),
    planted("run with a test that did not run", testProblems(report(4, 3), 3), "did NOT RUN"),
    planted("run with a file that did not load", testProblems(report(3, 3, false), 3), "no success"),
    planted("run with a test above the floor", testProblems(report(4, 4), 3), "raise TEST_FLOOR"),
    planted("report without counts", testProblems({ success: true }, 3), "the floor is 3"),
    planted("check without a problem", status(() => clean), "status 0, [PASS] x"),
    planted("check with a problem", status(() => ({ ...clean, problems: ["bad"] })), "status 1, [FAIL] x: bad"),
    planted("check with an npm command that fails", status(() => npm(["run", "no-such-script"], PACKAGE) ?? clean), "status 1, [FAIL] x: npm run no-such-script ended with 1"),
  ];

  const scratch = mkdtempSync(join(tmpdir(), "mic-map-"));
  try {
    const tree = (name, change) => {
      const dir = join(scratch, name);
      mkdirSync(join(dir, "sub"), { recursive: true });
      writeFileSync(join(dir, "a.js"), "a\n");
      writeFileSync(join(dir, "sub", "b.js"), "b\n");
      change(dir);
      return filesOf(dir);
    };
    const built = tree("built", () => {});
    const none = tree("none", dir => { rmSync(join(dir, "a.js")); rmSync(join(dir, "sub"), { recursive: true }); });
    results.push(
      planted("equal dist", distProblems(built, tree("equal", () => {})), null),
      planted("changed byte", distProblems(built, tree("byte", d => appendFileSync(join(d, "sub", "b.js"), " "))), "is not what the build makes"),
      planted("missing file", distProblems(built, tree("missing", d => rmSync(join(d, "a.js")))), "is not committed"),
      planted("stale file", distProblems(built, tree("stale", d => writeFileSync(join(d, "old.js"), ""))), "has no source"),
      planted("empty build", distProblems(none, none), "nothing was compared"),
      planted("package with no test", status(checkTests, badPackage(join(scratch, "bad"))), "status 1, [FAIL] x: 0 tests passed, the floor is"),
      planted("package with a test file that is not read", status(checkTests, join(scratch, "bad")), "[FAIL] x: the runner did not read test/new.spec.ts"),
      planted("package with an old dist", status(checkDist, join(scratch, "bad")), "status 1, [FAIL] x: dist/a.js is not what the build makes"),
    );
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
  return results.every(Boolean) ? 0 : 1;
}

const mode = process.argv.slice(2).join(" ");
if (mode === "--check") process.exitCode = check([["tests", checkTests], ["dist", checkDist]], PACKAGE, console.log);
else if (mode === "--self-test") process.exitCode = selfTest();
else {
  console.error("usage: check_package.mjs --check | --self-test");
  process.exitCode = 2;
}
