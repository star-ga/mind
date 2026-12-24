// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
// MIC/MAP TypeScript SDK — STARGA Inc.
//
// One session of the Mind Agent Protocol (MAP), test/fixtures/map_session.txt, with two readers: the
// codec of this package, and the server that MIND_AI_BIN names (the path of a built `mind-ai`).

import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { describe, it, expect } from "vitest";
import { decodeMap, encodeMap, MapDecodeError } from "../src/index.js";

interface Exchange { readonly mark: string; readonly request: string; readonly answer: string | undefined }

const SERVER_SOURCE = new URL("../../../../src/bin/mind-ai.rs", import.meta.url);
const GUARD_SOURCE = new URL("../../../../src/bin/mind-ai/guards.rs", import.meta.url);
/** Codes of the resource budgets: each one needs 1 MiB of input or more to occur. */
const BUDGET_CODES = ["E101", "E102", "E103", "E104", "E105"];

/** The marked lines of the fixture as `[mark, text]`; comments and empty lines are dropped. */
const LINES = readFileSync(new URL("./fixtures/map_session.txt", import.meta.url), "utf8").split("\n")
  .filter(line => line !== "" && !line.startsWith("#"))
  .map((line): [string, string] => {
    const m = /^([<>x])(?: ([^]*))?$/.exec(line);
    if (!m) throw new Error(`map_session.txt: a line without a mark: '${line}'`);
    return [m[1]!, m[2] ?? ""];
  });

/** An `x` line, and a `>` line that begins with `@`, open an exchange: other lines belong to the open one. */
function exchanges(): Exchange[] {
  const out: Array<{ mark: string; request: string[]; answer: string[] }> = [];
  for (const [mark, text] of LINES) {
    if (mark === "<") out.at(-1)!.answer.push(text);
    else if (mark === "x" || text.startsWith("@")) out.push({ mark, request: [text], answer: [] });
    else out.at(-1)!.request.push(text);
  }
  return out.map(e => ({
    mark: e.mark, request: e.request.join("\n"), answer: e.answer.length === 0 ? undefined : e.answer.join("\n"),
  }));
}

/**
 * The commands of the server: each string before a `=>` in its block `match cmd`, whatever the arm does.
 * An arm without a string is refused, but for the last one, `_ =>`. Limit: a command that the server
 * handles outside this block is not seen.
 */
function commandsOf(source: string): string[] {
  const block = /^( +)match cmd \{\n([^]*?)^\1\}/m.exec(source);
  if (!block) throw new Error("the source of the server has no block `match cmd`");
  const arms = block[2]!.split("\n").filter(l => l.startsWith(`${block[1]}    `)).map(l => l.slice(block[1]!.length + 4));
  const odd = arms.filter(l => /^(?!\/\/|_ =>)(?:\| *)?(?:"[^"]*" *\| *)*[^\s"|})\]]/.test(l));
  if (odd.length > 0) throw new Error(`an arm of \`match cmd\` has no string: '${odd[0]}'`);
  return [...block[2]!.matchAll(/"([^"]+)"(?=\s*(?:\|\s*"[^"]+"\s*)*(?:if\b[^{}]*?)?=>)/g)].map(m => m[1]!);
}

const SESSION = exchanges();
const FRAMES = SESSION.filter(e => e.mark === ">");
const REFUSED = SESSION.filter(e => e.mark === "x");

describe("MAP session — the codec", () => {
  it("reads each request and each answer, and writes the same bytes", () => {
    expect(FRAMES.length).toBeGreaterThan(0);
    for (const { request, answer } of FRAMES) {
      const [req, ans] = [decodeMap(request), decodeMap(answer!)];
      expect(encodeMap(req)).toBe(request);
      expect(encodeMap(ans)).toBe(answer);
      expect(ans).toMatchObject({ seq: (req as { seq?: bigint }).seq });
    }
  });

  it("refuses each request line that is no frame, and reads its answer", () => {
    expect(REFUSED.length).toBeGreaterThan(0);
    for (const { request, answer } of REFUSED) {
      expect(() => decodeMap(request), request).toThrow(MapDecodeError);
      if (answer !== undefined) expect(encodeMap(decodeMap(answer))).toBe(answer);
    }
  });

  it("has each command and each error code of the server", () => {
    const source = readFileSync(SERVER_SOURCE, "utf8").split("#[cfg(test)]")[0]!;
    const commands = commandsOf(source);
    const codes = new Set((source + readFileSync(GUARD_SOURCE, "utf8")).match(/\bE\d{3}\b/g));
    expect(commands.length).toBeGreaterThan(0);
    expect(codes.size).toBeGreaterThan(0);

    const requests = FRAMES.map(e => decodeMap(e.request));
    const answers = SESSION.flatMap(e => e.answer === undefined ? [] : [decodeMap(e.answer)]);
    const done = (command: string) => requests.some((r, i) =>
      r.kind === "req" && r.op === command && decodeMap(FRAMES[i]!.answer!).kind === "ok");
    expect(commands.filter(c => !done(c))).toEqual([]);
    const seen = answers.flatMap(a => a.kind === "err" && a.code !== "" ? [a.code] : []);
    expect([...new Set([...seen, ...BUDGET_CODES])].sort()).toEqual([...codes].sort());
  });
});

describe("MAP session — the reader of the command list", () => {
  it("finds a command in each form of an arm", () => {
    const arms = [
      '"a" => self.handle_a(seq),', '"b" | "c" => self.handle_b(seq),', '"d"', '| "e" => Some(format!("={} ok", seq)),',
      '"f" => {', '    self.handle_f(seq)', '}', '"g" if x || args == y => match args {', '    _ => None,', '},', '"h" => None,', '_ => None,',
    ];
    const source = `    match cmd {\n${arms.map(l => `        ${l}\n`).join("")}    }\n    "z" => None,\n`;
    expect(commandsOf(source)).toEqual(["a", "b", "c", "d", "e", "f", "g", "h"]);
  });

  it.each(['HALT => None,', '_ if cmd.starts_with("x.") => None,', '"a"\n        | HALT => None,', '"a" | HALT => None,'])(
    "refuses an arm that it can not read: %j", arm => {
      expect(() => commandsOf(`    match cmd {\n        ${arm}\n        _ => None,\n    }\n`)).toThrow("no string");
    });

  it("refuses a source without the list", () => {
    expect(() => commandsOf('match name {\n    "a" => None,\n}\n')).toThrow("match cmd");
  });
});

const server = process.env["MIND_AI_BIN"];

describe("MAP session — the server", () => {
  it.skipIf(!server)(server ? "gives each answer" : "NOT RUN: MIND_AI_BIN names no server", () => {
    const input = LINES.filter(([mark]) => mark !== "<").map(([, text]) => `${text}\n`).join("");
    const run = spawnSync(server!, [], { input, encoding: "utf8", timeout: 30_000 });
    expect(run.error).toBeUndefined();
    expect(run.status).toBe(0);
    expect(run.stdout.split("\n")).toEqual([...LINES.filter(([mark]) => mark === "<").map(([, text]) => text), ""]);
  });
});

// docs/security.md says that the locked dependencies of this package are audited.
describe("MAP package — its CI job", () => {
  it("audits the locked dependencies", () => {
    const workflow = readFileSync(new URL("../../../../.github/workflows/map-sdk.yml", import.meta.url), "utf8");
    expect(workflow).toMatch(/^ +run: npm audit$/m);
  });
});
