// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
// MIC/MAP TypeScript SDK — STARGA Inc.

// mic@2 text form of the 9 opcodes with parameters. The expected token lines are
// stated here from the Rust codec: src/ir/compact/v2/emit.rs emit_opcode (line 174),
// src/ir/compact/v2/types.rs Opcode::parse (line 191) and as_token (line 242), and
// src/ir/compact/v2/parse.rs parse_node (line 251).

import { describe, it, expect } from "vitest";
import {
  parse, emit, encodeBinary, modulesEqual, opcodeToken,
  Mic2ParseError,
  type Mic2Module, type Opcode,
} from "../src/index.js";

/** Graph with 2 f32[4] args x, y and ONE node; output = the node (id 2). */
function graph(op: Opcode, inputs: number[]): Mic2Module {
  return {
    symbols: [],
    types: [{ dtype: "f32", shape: ["4"] }],
    values: [
      { kind: "arg", name: "x", typeIdx: 0 },
      { kind: "arg", name: "y", typeIdx: 0 },
      { kind: "node", op, inputs },
    ],
    output: 2,
  };
}

/** Canonical text of graph() with the given node line. */
function text(nodeLine: string): string {
  return `mic@2\nT0 f32 4\na x T0\na y T0\n${nodeLine}\nO 2`;
}

interface TextCase {
  readonly name: string;
  readonly op: Opcode;
  readonly inputs: number[];
  readonly line: string;
}

// Parameters are negative or left out: parse_node sends each non-negative integer
// token to the inputs (parse.rs line 258), so only those forms come back equal.
const ROUND_TRIP: readonly TextCase[] = [
  { name: "softmax axis -2", op: { kind: "softmax", axis: -2n }, inputs: [0], line: "s -2 0" },
  { name: "softmax default axis -1", op: { kind: "softmax", axis: -1n }, inputs: [0], line: "s 0" },
  { name: "transpose perm [-1, -2]", op: { kind: "transpose", perm: [-1n, -2n] }, inputs: [0], line: "t -1 -2 0" },
  { name: "transpose empty perm", op: { kind: "transpose", perm: [] }, inputs: [0], line: "t 0" },
  { name: "sum axes [-1]", op: { kind: "sum", axes: [-1n] }, inputs: [0], line: "sum -1 0" },
  { name: "sum empty axes", op: { kind: "sum", axes: [] }, inputs: [0], line: "sum 0" },
  { name: "mean axes [-2, -3]", op: { kind: "mean", axes: [-2n, -3n] }, inputs: [0], line: "mean -2 -3 0" },
  { name: "max axes [-1]", op: { kind: "max", axes: [-1n] }, inputs: [0], line: "max -1 0" },
  { name: "concat axis -1", op: { kind: "concat", axis: -1n }, inputs: [0, 1], line: "cat -1 0 1" },
  { name: "gather axis -2", op: { kind: "gather", axis: -2n }, inputs: [0, 1], line: "gth -2 0 1" },
];

describe("mic@2 — parameter opcodes: emitted token line", () => {
  for (const c of ROUND_TRIP) {
    it(`${c.name} emits '${c.line}'`, () => {
      expect(emit(graph(c.op, c.inputs))).toBe(text(c.line));
    });
  }

  it("softmax with a non-default positive axis emits the axis before the inputs", () => {
    expect(emit(graph({ kind: "softmax", axis: 1n }, [0]))).toBe(text("s 1 0"));
  });

  it("transpose, sum, mean and max emit each positive parameter", () => {
    expect(emit(graph({ kind: "transpose", perm: [1n, 0n] }, [0]))).toBe(text("t 1 0 0"));
    expect(emit(graph({ kind: "sum", axes: [0n, 2n] }, [0]))).toBe(text("sum 0 2 0"));
    expect(emit(graph({ kind: "mean", axes: [], }, [0]))).toBe(text("mean 0"));
    expect(emit(graph({ kind: "max", axes: [] }, [0]))).toBe(text("max 0"));
  });

  it("concat and gather emit an axis of 0 (no default is left out)", () => {
    expect(emit(graph({ kind: "concat", axis: 0n }, [0, 1]))).toBe(text("cat 0 0 1"));
    expect(emit(graph({ kind: "gather", axis: 0n }, [0, 1]))).toBe(text("gth 0 0 1"));
  });

  it("split emits axis then n then the inputs", () => {
    expect(emit(graph({ kind: "split", axis: -1n, n: 3 }, [0]))).toBe(text("split -1 3 0"));
    expect(emit(graph({ kind: "split", axis: 1n, n: 2 }, [0]))).toBe(text("split 1 2 0"));
  });

  it("custom emits its name as the token, with no parameter", () => {
    const op: Opcode = { kind: "custom", name: "fused_gelu" };
    expect(opcodeToken(op)).toBe("fused_gelu");
    expect(emit(graph(op, [0, 1]))).toBe(text("fused_gelu 0 1"));
  });
});

describe("mic@2 — parameter opcodes: text round trip", () => {
  for (const c of ROUND_TRIP) {
    it(`${c.name} parses back to an equal module`, () => {
      const mod = graph(c.op, c.inputs);
      const parsed = parse(emit(mod));
      expect(modulesEqual(parsed, mod)).toBe(true);
      expect((parsed.values[2] as { op: Opcode }).op).toEqual(c.op);
      expect(Array.from(encodeBinary(parsed))).toEqual(Array.from(encodeBinary(mod)));
    });
  }
});

describe("mic@2 — parameter opcodes: parse of the stated token line", () => {
  it("softmax with no parameter gets axis -1 (types.rs line 200)", () => {
    const node = parse(text("s 0")).values[2]!;
    expect(node).toEqual({ kind: "node", op: { kind: "softmax", axis: -1n }, inputs: [0] });
  });

  it("concat, gather and split with no parameter get their Rust defaults", () => {
    expect(parse(text("cat 0 1")).values[2]).toEqual({ kind: "node", op: { kind: "concat", axis: 0n }, inputs: [0, 1] });
    expect(parse(text("gth 0 1")).values[2]).toEqual({ kind: "node", op: { kind: "gather", axis: 0n }, inputs: [0, 1] });
    expect(parse(text("split 0")).values[2]).toEqual({ kind: "node", op: { kind: "split", axis: 0n, n: 2 }, inputs: [0] });
  });

  it("a non-negative parameter token becomes an input (parse.rs line 258)", () => {
    // "cat 0 0 1" is concat axis 0 on inputs [0, 1] when emitted; parse reads 3 inputs
    const parsed = parse(emit(graph({ kind: "concat", axis: 0n }, [0, 1])));
    expect(parsed.values[2]).toEqual({ kind: "node", op: { kind: "concat", axis: 0n }, inputs: [0, 0, 1] });
    expect(modulesEqual(parsed, graph({ kind: "concat", axis: 0n }, [0, 1]))).toBe(false);
  });

  it("a positive transpose perm is read as inputs and fails the arity of 1", () => {
    expect(() => parse(text("t 1 0 0"))).toThrow(Mic2ParseError);
    expect(() => parse(text("t 1 0 0"))).toThrow("opcode 't' requires 1 inputs, got 3");
  });

  it("split text with n >= 0 does not parse back: n is read as an input id", () => {
    // Same in Rust: parse.rs line 258 puts "3" into the inputs, line 266 rejects it.
    const emitted = emit(graph({ kind: "split", axis: -1n, n: 3 }, [0]));
    expect(() => parse(emitted)).toThrow(Mic2ParseError);
    expect(() => parse(emitted)).toThrow("forward reference: input 3 not yet defined");
  });

  it("custom text does not parse back: Opcode::parse has no custom token", () => {
    // Same in Rust: types.rs line 237 returns None, parse.rs line 277 reports it.
    const emitted = emit(graph({ kind: "custom", name: "fused_gelu" }, [0, 1]));
    expect(() => parse(emitted)).toThrow(Mic2ParseError);
    expect(() => parse(emitted)).toThrow("unknown opcode: fused_gelu");
  });
});

describe("mic@2 — opcodes without parameters: text round trip", () => {
  const LINES: Array<[Opcode, string]> = [
    [{ kind: "matmul" }, "m 0 1"], [{ kind: "add" }, "+ 0 1"], [{ kind: "sub" }, "- 0 1"],
    [{ kind: "mul" }, "* 0 1"], [{ kind: "div" }, "/ 0 1"], [{ kind: "relu" }, "r 0"],
    [{ kind: "sigmoid" }, "sig 0"], [{ kind: "tanh" }, "th 0"], [{ kind: "gelu" }, "gelu 0"],
    [{ kind: "layernorm" }, "ln 0"], [{ kind: "reshape" }, "rshp 0"],
  ];
  for (const [op, line] of LINES) {
    it(`${op.kind} emits '${line}' and parses back`, () => {
      const mod = graph(op, line.split(" ").slice(1).map(Number));
      expect(emit(mod)).toBe(text(line));
      expect(modulesEqual(parse(text(line)), mod)).toBe(true);
    });
  }
});
