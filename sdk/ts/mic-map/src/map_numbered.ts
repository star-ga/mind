// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
// MIC/MAP TypeScript SDK — STARGA Inc.

// Numbered frames of the Mind Agent Protocol (MAP), as the server `mind-ai` reads and writes them:
//
//   @<seq> <command>[ <key>=<word>]...[ <args>][ <<EOF⏎<body>⏎EOF]
//   =<seq> ok[ <key>=<word>]...[ <<EOF⏎<body>⏎EOF]
//   =<seq> err[ code=<word>][ <key>=<word>]...[ msg="<text>"]
//
// A word has no space and no quotes around it. There is no escape: the text of `msg` ends at the
// last quote of the frame.
//
// Refused here, but not by the server: a plus sign before <seq>, white space before the "@", more than
// one space before a field, an argument or `<<EOF`, and a field two times. A line end in the text of `msg` is refused.

import { MapDecodeError } from "./errors.js";
import type { MapFrame, MapValue } from "./map.js";

type Fields = Record<string, MapValue>;

const MAX_SEQ = (1n << 64n) - 1n;
const HEREDOC = "<<EOF";
/** The levels of a list in a list that decode reads: more would end at the call stack, not with MapDecodeError. */
export const MAX_LIST_DEPTH = 1000;

// White space as the server trims it (Unicode White_Space). `\s` differs: it lacks U+0085 and has U+FEFF.
const WS = "\\t-\\r \\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const LEADING_WS = new RegExp(`^[${WS}]`);
const TRAILING_WS = new RegExp(`(?<![${WS}])[${WS}]+$`); // the look-behind keeps a long run of spaces linear
const END_MARK = new RegExp(`^[${WS}]*EOF[${WS}]*$`);
const FIELD = new RegExp(`^([A-Za-z_][A-Za-z0-9_]*)=([^${WS}]*)(?: |$)`);
const CODE = new RegExp(`^(?:code=([^${WS}]+)(?: |$))?([^]*)$`);
const COMMAND = new RegExp(`^[^${WS}]+$`);

// ─── Encoder ────────────────────────────────────────────────────────────────

/** Write a frame that has a sequence number. `encode` of map.ts reads the result back. */
export function writeNumbered(seq: bigint, frame: MapFrame): string {
  switch (frame.kind) {
    case "req": {
      const args = frame.args === undefined ? "" : ` ${frame.args}`;
      return `@${seq} ${frame.op}${writeFields(frame.fields)}${args}${writeBody(frame.body)}`;
    }
    case "ok":
      return `=${seq} ok${writeFields(frame.fields)}${writeBody(frame.body)}`;
    case "err": {
      const { msg, ...rest } = frame.fields;
      const code = frame.code === "" ? "" : ` code=${frame.code}`;
      return `=${seq} err${code}${writeFields(rest)}${msg === undefined ? "" : ` msg="${writeWord(msg)}"`}`;
    }
    case "event":
      return `!${frame.event}`; // an event has no number, so this never happens
  }
}

function writeFields(fields: Fields): string {
  return Object.entries(fields).map(([k, v]) => ` ${k}=${writeWord(v)}`).join("");
}

function writeBody(body: string | undefined): string {
  return body === undefined ? "" : ` ${HEREDOC}\n${body}\nEOF`;
}

function writeWord(v: MapValue): string {
  if (v instanceof Uint8Array) return "0x" + Array.from(v, b => b.toString(16).padStart(2, "0")).join("");
  if (Array.isArray(v)) return `[${v.map(writeWord).join(",")}]`;
  return String(v);
}

// ─── Decoder ────────────────────────────────────────────────────────────────

/** Read a frame that begins with `@<digit>` or `=<digit>`; a plus sign before the digit is refused. */
export function readNumbered(text: string): MapFrame {
  const trimmed = text.replace(TRAILING_WS, "");
  const { head, tail } = splitWord(trimmed);
  const digits = head.slice(1);
  if (!/^\d+$/.test(digits) || BigInt(digits) > MAX_SEQ) {
    throw new MapDecodeError(`invalid sequence number: '${digits}'`);
  }
  const seq = BigInt(digits);
  return trimmed.startsWith("@") ? readRequest(seq, tail) : readAnswer(seq, tail);
}

function readRequest(seq: bigint, rest: string): MapFrame {
  const { line, body } = splitBody(rest);
  if (line.includes(HEREDOC)) throw new MapDecodeError(`${HEREDOC} must end its line, after a space, and needs a body`);
  const { head: op, tail } = splitWord(line);
  if (!COMMAND.test(op)) throw new MapDecodeError(`missing or invalid command: '${op}'`);
  const { fields, rest: args } = readFields(tail);
  if (LEADING_WS.test(args)) throw new MapDecodeError("more than one space before an argument");
  return { kind: "req", seq, op, fields, ...(args && { args }), ...body };
}

function readAnswer(seq: bigint, rest: string): MapFrame {
  if (splitWord(rest).head === "err") return readError(seq, splitWord(rest).tail);
  const { line, body } = splitBody(rest);
  const { head, tail } = splitWord(line);
  if (head !== "ok") throw new MapDecodeError(`expected ok or err in a numbered answer, got: '${head}'`);
  const { fields, rest: extra } = readFields(tail);
  if (extra) throw new MapDecodeError(`expected key=value, got: '${extra}'`);
  return { kind: "ok", seq, fields, ...body };
}

function readError(seq: bigint, tail: string): MapFrame {
  if (tail.includes("\n")) throw new MapDecodeError("a line end in an error answer");
  // A word has no space, so the first ` msg="` is where the message begins.
  const start = /(?:^| )msg="/.exec(tail);
  const msg = start ? tail.slice(start.index + start[0].length) : undefined;
  if (msg !== undefined && !msg.endsWith('"')) throw new MapDecodeError("the message has no last quote");
  const [, code = "", words = ""] = CODE.exec(start ? tail.slice(0, start.index) : tail)!;
  const { fields, rest } = readFields(words);
  if (rest || "msg" in fields) throw new MapDecodeError(`expected key=value and msg="...", got: '${tail}'`);
  return { kind: "err", seq, code, fields: msg === undefined ? fields : { ...fields, msg: msg.slice(0, -1) } };
}

function splitWord(s: string): { head: string; tail: string } {
  const at = s.indexOf(" ");
  return at === -1 ? { head: s, tail: "" } : { head: s.slice(0, at), tail: s.slice(at + 1) };
}

/** Take the heredoc off a frame. The first line that is the end mark ends the body, as in the server. */
function splitBody(text: string): { line: string; body: { body?: string } } {
  const [line = "", ...more] = text.split(/\r?\n/);
  if (more.length === 0) return { line, body: {} };
  if (!line.endsWith(` ${HEREDOC}`)) throw new MapDecodeError("a second line without a heredoc");
  const head = line.slice(0, -HEREDOC.length - 1);
  if (head.endsWith(" ")) throw new MapDecodeError(`more than one space before ${HEREDOC}`);
  const end = more.findIndex(l => END_MARK.test(l));
  if (end !== more.length - 1) throw new MapDecodeError(end === -1 ? "heredoc without its EOF line" : "text after the EOF line");
  return { line: head, body: { body: more.slice(0, end).join("\n") } };
}

/** Read `key=word` pairs from the front of s. `rest` is what does not have this form. */
function readFields(s: string): { fields: Fields; rest: string } {
  const pairs = new Map<string, MapValue>();
  let rest = s;
  for (let m = FIELD.exec(rest); m !== null; m = FIELD.exec(rest)) {
    const key = m[1]!;
    if (pairs.has(key)) throw new MapDecodeError(`field '${key}' occurs two times`);
    pairs.set(key, readWord(m[2]!));
    rest = rest.slice(m[0].length);
  }
  return { fields: Object.fromEntries(pairs), rest };
}

/** The typed value of a word, when it writes the same word again. If not, the word as a string. */
function readWord(w: string, depth = 0): MapValue {
  if (w === "true" || w === "false") return w === "true";
  if (/^(0|-?[1-9]\d*)$/.test(w)) return BigInt(w);
  if (/^0x([0-9a-f]{2})*$/.test(w)) return Uint8Array.from(w.slice(2).match(/../g) ?? [], h => parseInt(h, 16));
  if (w.length > 1 && w.startsWith("[") && w.endsWith("]")) {
    if (depth === MAX_LIST_DEPTH) throw new MapDecodeError(`more than ${MAX_LIST_DEPTH} levels of lists`);
    return w === "[]" ? [] : w.slice(1, -1).split(",").map(item => readWord(item, depth + 1));
  }
  return w;
}
