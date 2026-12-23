// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
// MIC/MAP TypeScript SDK — STARGA Inc.
//
// The numbered frames of the Mind Agent Protocol (MAP) server:
//   @<seq> <command> [args]   =<seq> ok ...   =<seq> err ...   !error <text>

import { describe, it, expect } from "vitest";
import { encodeMap, decodeMap, MapDecodeError, MapEncodeError, type MapFrame } from "../src/index.js";

/** Each line form that the server reads, with the frame that it is. */
const REQUESTS: Array<[string, MapFrame]> = [
  ["@1 hello", { kind: "req", seq: 1n, op: "hello", fields: {} }],
  ["@1 hello mic=1 map=1", { kind: "req", seq: 1n, op: "hello", fields: { mic: 1n, map: 1n } }],
  ["@1 hello mic=1 map=1 mode=no_io,no_unsafe,pure_only",
    { kind: "req", seq: 1n, op: "hello", fields: { mic: 1n, map: 1n, mode: "no_io,no_unsafe,pure_only" } }],
  ["@2 load.mic mic@1", { kind: "req", seq: 2n, op: "load.mic", fields: {}, args: "mic@1" }],
  ["@2 load.mic <<EOF\nmic@1\nT0 f32\n\n  N0 const.i64 42 T0\nO N0\nEOF",
    { kind: "req", seq: 2n, op: "load.mic", fields: {}, body: "mic@1\nT0 f32\n\n  N0 const.i64 42 T0\nO N0" }],
  ["@3 dump", { kind: "req", seq: 3n, op: "dump", fields: {} }],
  ["@3 dump format=json", { kind: "req", seq: 3n, op: "dump", fields: { format: "json" } }],
  ["@4 check", { kind: "req", seq: 4n, op: "check", fields: {} }],
  ["@4 verify", { kind: "req", seq: 4n, op: "verify", fields: {} }],
  ["@4 lint", { kind: "req", seq: 4n, op: "lint", fields: {} }],
  ["@5 patch.insert N1 softmax N0 axis=1 T0",
    { kind: "req", seq: 5n, op: "patch.insert", fields: {}, args: "N1 softmax N0 axis=1 T0" }],
  ["@5 patch.insert after=N0 N1 const.i64 7 T0",
    { kind: "req", seq: 5n, op: "patch.insert", fields: { after: "N0" }, args: "N1 const.i64 7 T0" }],
  ["@5 patch.insert after=N0 <<EOF\nN1 const.i64 7 T0\nEOF",
    { kind: "req", seq: 5n, op: "patch.insert", fields: { after: "N0" }, body: "N1 const.i64 7 T0" }],
  ["@6 patch.delete N1", { kind: "req", seq: 6n, op: "patch.delete", fields: {}, args: "N1" }],
  ["@7 patch.replace N0 N0 const.str \"a  b\" T0",
    { kind: "req", seq: 7n, op: "patch.replace", fields: {}, args: "N0 N0 const.str \"a  b\" T0" }],
  ["@8 query.node N5", { kind: "req", seq: 8n, op: "query.node", fields: {}, args: "N5" }],
  ["@9 query.stats", { kind: "req", seq: 9n, op: "query.stats", fields: {} }],
  ["@18446744073709551615 bye", { kind: "req", seq: 18446744073709551615n, op: "bye", fields: {} }],
];

/** Each line form that the server writes, with the frame that it is. */
const ANSWERS: Array<[string, MapFrame]> = [
  ["=1 ok version=0.2.0 mic=1 map=1 features=[patch,check,dump,query]",
    { kind: "ok", seq: 1n, fields: { version: "0.2.0", mic: 1n, map: 1n, features: ["patch", "check", "dump", "query"] } }],
  ["=2 ok nodes=1 types=1 symbols=0", { kind: "ok", seq: 2n, fields: { nodes: 1n, types: 1n, symbols: 0n } }],
  ["=3 ok <<EOF\nmic@1\nT0 f32\nEOF", { kind: "ok", seq: 3n, fields: {}, body: "mic@1\nT0 f32" }],
  ["=3 ok <<EOF\nmic@1\n\nEOF", { kind: "ok", seq: 3n, fields: {}, body: "mic@1\n" }],
  ["=3 ok <<EOF\n\nEOF", { kind: "ok", seq: 3n, fields: {}, body: "" }],
  ["=4 ok diags=0", { kind: "ok", seq: 4n, fields: { diags: 0n } }],
  ["=4 ok diags=2 <<EOF\nE:line 3:undefined reference\nE:line 4:undefined reference\nEOF",
    { kind: "ok", seq: 4n, fields: { diags: 2n }, body: "E:line 3:undefined reference\nE:line 4:undefined reference" }],
  ["=4 ok hints=0", { kind: "ok", seq: 4n, fields: { hints: 0n } }],
  ["=5 ok id=N1", { kind: "ok", seq: 5n, fields: { id: "N1" } }],
  ["=5 ok id=N?", { kind: "ok", seq: 5n, fields: { id: "N?" } }],
  ["=6 ok", { kind: "ok", seq: 6n, fields: {} }],
  ["=8 ok kind=add inputs=[N0,N1] type=T0", { kind: "ok", seq: 8n, fields: { kind: "add", inputs: ["N0", "N1"], type: "T0" } }],
  ["=8 ok kind=const.i64 inputs=[] type=T?", { kind: "ok", seq: 8n, fields: { kind: "const.i64", inputs: [], type: "T?" } }],
  // The server copies the kind out of the module, so it is any word.
  ["=8 ok kind=007 inputs=[N]] type=T0", { kind: "ok", seq: 8n, fields: { kind: "007", inputs: ["N]"], type: "T0" } }],
  ["=8 ok kind=\"x inputs=[] type=T0", { kind: "ok", seq: 8n, fields: { kind: "\"x", inputs: [], type: "T0" } }],
  ["=8 ok kind=0xAB inputs=[] type=T0", { kind: "ok", seq: 8n, fields: { kind: "0xAB", inputs: [], type: "T0" } }],
  ["=1 err msg=\"version mismatch: server supports mic=1 map=1\"",
    { kind: "err", seq: 1n, code: "", fields: { msg: "version mismatch: server supports mic=1 map=1" } }],
  ["=2 err line=1 msg=\"missing version header\"",
    { kind: "err", seq: 2n, code: "", fields: { line: 1n, msg: "missing version header" } }],
  ["=3 err msg=\"format json not implemented\"", { kind: "err", seq: 3n, code: "", fields: { msg: "format json not implemented" } }],
  ["=3 err msg=\"no module loaded\"", { kind: "err", seq: 3n, code: "", fields: { msg: "no module loaded" } }],
  ["=6 err msg=\"N0 has dependents\"", { kind: "err", seq: 6n, code: "", fields: { msg: "N0 has dependents" } }],
  ["=7 err code=E006 msg=\"missing node id\"", { kind: "err", seq: 7n, code: "E006", fields: { msg: "missing node id" } }],
  ["=8 err msg=\"node N5 not found\"", { kind: "err", seq: 8n, code: "", fields: { msg: "node N5 not found" } }],
  ["=9 err msg=\"missing command\"", { kind: "err", seq: 9n, code: "", fields: { msg: "missing command" } }],
  ["=9 err code=E005 msg=\"unknown command: x\"", { kind: "err", seq: 9n, code: "E005", fields: { msg: "unknown command: x" } }],
  // The server copies the command into the message as it is: no escape, and the last quote ends it.
  ["=9 err code=E005 msg=\"unknown command: a\"b\\c\"", { kind: "err", seq: 9n, code: "E005", fields: { msg: "unknown command: a\"b\\c" } }],
  ["=9 err code=E005 msg=\"unknown command: \"", { kind: "err", seq: 9n, code: "E005", fields: { msg: "unknown command: " } }],
  ["=0 err code=E101 msg=\"request line too large: 1048577 bytes (max 1048576)\"",
    { kind: "err", seq: 0n, code: "E101", fields: { msg: "request line too large: 1048577 bytes (max 1048576)" } }],
  ["=2 err code=E102 msg=\"heredoc body too large: exceeds 16777216 bytes\"",
    { kind: "err", seq: 2n, code: "E102", fields: { msg: "heredoc body too large: exceeds 16777216 bytes" } }],
  ["=2 err code=E103 msg=\"module too large: 1000001 nodes (max 1000000)\"",
    { kind: "err", seq: 2n, code: "E103", fields: { msg: "module too large: 1000001 nodes (max 1000000)" } }],
  ["=5 err code=E104 msg=\"patch operation budget exhausted: 100000 (max 100000)\"",
    { kind: "err", seq: 5n, code: "E104", fields: { msg: "patch operation budget exhausted: 100000 (max 100000)" } }],
  ["!error invalid request format", { kind: "event", event: "error", fields: {}, text: "invalid request format" }],
  ["!error missing sequence number", { kind: "event", event: "error", fields: {}, text: "missing sequence number" }],
  ["!error invalid sequence number", { kind: "event", event: "error", fields: {}, text: "invalid sequence number" }],
];

describe("MAP — each line form of the server", () => {
  it.each([...REQUESTS, ...ANSWERS])("reads and writes back %j", (line, frame) => {
    expect(decodeMap(line)).toEqual(frame);
    expect(encodeMap(frame)).toBe(line);
  });

  it("reads a line with its line end, and a body with CRLF line ends", () => {
    expect(decodeMap("@4 check\r\n")).toEqual(decodeMap("@4 check"));
    expect(decodeMap("@2 load.mic <<EOF\r\nmic@1\r\nT0 f32\r\nEOF\r\n")).toEqual(decodeMap("@2 load.mic <<EOF\nmic@1\nT0 f32\nEOF"));
  });

  it("reads a body with no line as the empty body", () => {
    expect(decodeMap("@2 load.mic <<EOF\nEOF")).toEqual({ kind: "req", seq: 2n, op: "load.mic", fields: {}, body: "" });
  });
});

describe("MAP — the form without a number stays", () => {
  it.each([
    ["@load.mic path=x", { kind: "req", op: "load.mic", fields: { path: "x" } }],
    ["=ok status=ready", { kind: "ok", fields: { status: "ready" } }],
    ["=err E001 line=3", { kind: "err", code: "E001", fields: { line: 3n } }],
    ["!error code=5", { kind: "event", event: "error", fields: { code: 5n } }],
  ] as Array<[string, MapFrame]>)("reads and writes back %j", (line, frame) => {
    expect(decodeMap(line)).toEqual(frame);
    expect(encodeMap(frame)).toBe(line);
  });

  it("refuses a field two times", () => {
    expect(() => decodeMap("=ok nodes=1 nodes=2")).toThrow(MapDecodeError);
  });

  it("keeps a field with the name of an object member", () => {
    const frame = decodeMap("=ok __proto__=5 x=1");
    expect(Object.entries(frame.fields)).toEqual([["__proto__", 5n], ["x", 1n]]);
    expect(encodeMap(frame)).toBe("=ok __proto__=5 x=1");
  });

  it("free text belongs to !error only", () => {
    expect(() => decodeMap("!progress half way")).toThrow(MapDecodeError);
  });
});

describe("MAP — numbered lines that are refused", () => {
  it.each([
    ["no command", "@1"],
    ["a number with a letter", "@1x hello"],
    ["a number above 64 bits", "@18446744073709551616 hello"],
    ["two spaces before the command", "@1  hello"],
    ["a plus sign before the number", "@+5"],
    ["white space before the frame", " @1 hello"],
    ["a tab in the command", "@1 say\thello"],
    ["two spaces before the arguments", "@1 patch.replace  N0 x"],
    ["two spaces before the heredoc mark", "@1 x k=1  <<EOF\nb\nEOF"],
    ["two spaces before the heredoc mark of an answer", "=1 ok  <<EOF\nb\nEOF"],
    ["a second line without a heredoc", "@1 hello\n@2 bye"],
    ["a heredoc without its end", "@2 load.mic <<EOF\nmic@1"],
    ["a line after the end of the heredoc", "@2 load.mic <<EOF\nmic@1\nEOF\n@3 check"],
    ["a heredoc mark that does not end the line", "@2 load.mic <<EOF mic@1"],
    ["a heredoc mark in the command", "@2 load.mic<<EOF\nmic@1\nEOF"],
    ["an answer that is not ok or err", "=1 maybe"],
    ["an answer with no word", "=1"],
    ["free text in an ok answer", "=1 ok done now"],
    ["a message without quotes", "=1 err msg=none"],
    ["a message without its last quote", "=1 err msg=\"none"],
    ["a second answer after an error", "=2 err msg=\"no module loaded\"\n=3 err msg=\"no module loaded\""],
    ["a field two times", "@1 hello mic=1 mic=2"],
  ])("%s", (_name, line) => {
    expect(() => decodeMap(line)).toThrow(MapDecodeError);
  });
});

describe("MAP — the depth of a list", () => {
  const list = (depth: number) => "[".repeat(depth) + "]".repeat(depth);

  it.each(["@1 x k=", "=ok k="])("%s: reads 1000 levels, and refuses more with the typed error", start => {
    expect(encodeMap(decodeMap(start + list(1000)))).toBe(start + list(1000));
    expect(() => decodeMap(start + list(1001))).toThrow(MapDecodeError);
    expect(() => decodeMap(start + list(100_000))).toThrow(MapDecodeError);
  });
});

describe("MAP — encode writes no frame that reads back different", () => {
  it("puts the message last, whatever the order of the fields", () => {
    expect(encodeMap({ kind: "err", seq: 1n, code: "E1", fields: { msg: "a", line: 1n } })).toBe('=1 err code=E1 line=1 msg="a"');
  });

  const req = (more: object): MapFrame => ({ kind: "req", seq: 1n, op: "x", fields: {}, ...more }) as MapFrame;

  it.each([
    ["a negative number", req({ seq: -1n })],
    ["a number above 64 bits", req({ seq: 1n << 64n })],
    ["a command with a space", req({ op: "load mic" })],
    ["no command", req({ op: "" })],
    ["a field value with a space", req({ fields: { path: "a b" } })],
    ["a field value that reads as an integer", req({ fields: { mode: "42" } })],
    ["a field key with a dot", req({ fields: { "a.b": 1n } })],
    ["a list item with a comma", req({ fields: { v: ["a,b"] } })],
    ["a list with one empty item", req({ fields: { v: [""] } })],
    ["arguments that read as a field", req({ args: "after=N1 N2" })],
    ["arguments with a line end", req({ args: "N1\nN2" })],
    ["arguments with a space at the end", req({ args: "N1 " })],
    ["arguments that open a heredoc", req({ args: "N1 <<EOF" })],
    ["arguments that hold the heredoc mark", req({ args: "N1 const.str \"<<EOF\" T0" })],
    ["empty arguments", req({ args: "" })],
    ["a body with the end mark", req({ body: "mic@1\nEOF\nT0 f32" })],
    ["a body with the end mark between spaces", req({ body: "mic@1\n EOF\u0085\nT0 f32" })],
    ["a body with a CRLF line end", req({ body: "mic@1\r\nT0 f32" })],
    ["half of a surrogate pair", req({ args: "\ud800" })],
    ["a message that is not a string", { kind: "err", seq: 1n, code: "", fields: { msg: 5n } }],
    ["a message with a line end", { kind: "err", seq: 1n, code: "", fields: { msg: "x\"\n=2 ok done=\"1" } }],
    ["a code with a space", { kind: "err", seq: 1n, code: "E 5", fields: {} }],
    ["a code in the fields", { kind: "err", seq: 1n, code: "", fields: { code: "E005" } }],
    ["a text at an event that is not error", { kind: "event", event: "progress", fields: {}, text: "half way" }],
    ["a text that reads as a field", { kind: "event", event: "error", fields: {}, text: "code=5" }],
    ["an event with a number", { kind: "event", event: "error", fields: {}, text: "t", seq: 5n } as MapFrame],
    ["an event with a body", { kind: "event", event: "error", fields: {}, text: "t", body: "undefined" } as MapFrame],
    ["an ok answer with a text", { kind: "ok", seq: 1n, fields: {}, text: "t" } as MapFrame],
    ["arguments without a number", { kind: "req", op: "query.node", fields: {}, args: "N5" }],
    ["a body without a number", { kind: "ok", fields: {}, body: "mic@1" }],
    ["a command without a number that begins with a digit", { kind: "req", op: "1", fields: {} }],
    ["a command without a number that begins with a plus sign and a digit", { kind: "req", op: "+5", fields: {} }],
    ["an empty code without a number", { kind: "err", code: "", fields: { msg: "x" } }],
    ["an event without a number that holds a space", { kind: "event", event: "error foo", fields: { a: 1n } }],
    ["a command without a number that holds a field", { kind: "req", op: "a b=1", fields: {} }],
    ["half of a surrogate pair without a number", { kind: "ok", fields: { v: "\ud800" } }],
  ] as Array<[string, MapFrame]>)("%s", (_name, frame) => {
    expect(() => encodeMap(frame)).toThrow(MapEncodeError);
  });
});
