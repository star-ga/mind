// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
// MIC/MAP TypeScript SDK — STARGA Inc.

// modulesEqual with its helpers, and valueTag. Rust equality is the derived
// PartialEq of src/ir/compact/v2/types.rs (Opcode, Value); Value::tag is line 340.

import { describe, it, expect } from "vitest";
import {
  modulesEqual, valueTag, encodeBinary, residualBlock,
  type Mic2Module, type Opcode, type GraphValue,
} from "../src/index.js";

function graph(op: Opcode, inputs: number[] = [0]): Mic2Module {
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

interface PairCase {
  readonly name: string;
  readonly a: Opcode;
  readonly b: Opcode;
}

const EQUAL: readonly PairCase[] = [
  { name: "softmax", a: { kind: "softmax", axis: 1n }, b: { kind: "softmax", axis: 1n } },
  { name: "transpose", a: { kind: "transpose", perm: [1n, 0n] }, b: { kind: "transpose", perm: [1n, 0n] } },
  { name: "sum", a: { kind: "sum", axes: [0n, -1n] }, b: { kind: "sum", axes: [0n, -1n] } },
  { name: "mean", a: { kind: "mean", axes: [2n] }, b: { kind: "mean", axes: [2n] } },
  { name: "max", a: { kind: "max", axes: [] }, b: { kind: "max", axes: [] } },
  { name: "concat", a: { kind: "concat", axis: -1n }, b: { kind: "concat", axis: -1n } },
  { name: "split", a: { kind: "split", axis: 0n, n: 3 }, b: { kind: "split", axis: 0n, n: 3 } },
  { name: "gather", a: { kind: "gather", axis: 1n }, b: { kind: "gather", axis: 1n } },
  { name: "custom", a: { kind: "custom", name: "k" }, b: { kind: "custom", name: "k" } },
  { name: "relu (no parameter)", a: { kind: "relu" }, b: { kind: "relu" } },
];

const UNEQUAL: readonly PairCase[] = [
  { name: "softmax axis 1 vs 2", a: { kind: "softmax", axis: 1n }, b: { kind: "softmax", axis: 2n } },
  { name: "transpose perm [1, 0] vs [0, 1]", a: { kind: "transpose", perm: [1n, 0n] }, b: { kind: "transpose", perm: [0n, 1n] } },
  { name: "transpose perm length 2 vs 3", a: { kind: "transpose", perm: [1n, 0n] }, b: { kind: "transpose", perm: [1n, 0n, 2n] } },
  { name: "sum axes [0] vs [1]", a: { kind: "sum", axes: [0n] }, b: { kind: "sum", axes: [1n] } },
  { name: "mean axes [0] vs [0, 1]", a: { kind: "mean", axes: [0n] }, b: { kind: "mean", axes: [0n, 1n] } },
  { name: "max axes [1] vs [2]", a: { kind: "max", axes: [1n] }, b: { kind: "max", axes: [2n] } },
  { name: "sum vs mean with equal axes", a: { kind: "sum", axes: [0n] }, b: { kind: "mean", axes: [0n] } },
  { name: "concat axis 0 vs 1", a: { kind: "concat", axis: 0n }, b: { kind: "concat", axis: 1n } },
  { name: "split n 2 vs 3", a: { kind: "split", axis: 0n, n: 2 }, b: { kind: "split", axis: 0n, n: 3 } },
  { name: "split axis 0 vs 1", a: { kind: "split", axis: 0n, n: 2 }, b: { kind: "split", axis: 1n, n: 2 } },
  { name: "gather axis 0 vs -1", a: { kind: "gather", axis: 0n }, b: { kind: "gather", axis: -1n } },
  { name: "custom name a vs b", a: { kind: "custom", name: "a" }, b: { kind: "custom", name: "b" } },
  { name: "relu vs gelu", a: { kind: "relu" }, b: { kind: "gelu" } },
  { name: "concat vs gather with equal axis", a: { kind: "concat", axis: 0n }, b: { kind: "gather", axis: 0n } },
];

describe("modulesEqual — opcodes with parameters", () => {
  for (const c of EQUAL) {
    it(`${c.name}: equal parameters give true in both orders`, () => {
      expect(modulesEqual(graph(c.a), graph(c.b))).toBe(true);
      expect(modulesEqual(graph(c.b), graph(c.a))).toBe(true);
    });
  }

  for (const c of UNEQUAL) {
    it(`${c.name}: gives false in both orders, and the bytes differ`, () => {
      expect(modulesEqual(graph(c.a), graph(c.b))).toBe(false);
      expect(modulesEqual(graph(c.b), graph(c.a))).toBe(false);
      expect(Array.from(encodeBinary(graph(c.a)))).not.toEqual(Array.from(encodeBinary(graph(c.b))));
    });
  }
});

describe("modulesEqual — module fields", () => {
  const base = residualBlock();

  it("a module is equal to itself and to a fresh copy", () => {
    expect(modulesEqual(base, base)).toBe(true);
    expect(modulesEqual(base, residualBlock())).toBe(true);
  });

  const changed: Array<[string, Mic2Module]> = [
    ["one more symbol", { ...base, symbols: ["B"] }],
    ["one more type", { ...base, types: [...base.types, { dtype: "f32", shape: [] }] }],
    ["dtype of type 0", { ...base, types: [{ dtype: "f32", shape: ["128", "128"] }, base.types[1]!] }],
    ["rank of type 1", { ...base, types: [base.types[0]!, { dtype: "f16", shape: ["128", "1"] }] }],
    ["dim of type 1", { ...base, types: [base.types[0]!, { dtype: "f16", shape: ["64"] }] }],
    ["one value less", { ...base, values: base.values.slice(0, 6), output: 5 }],
    ["output id", { ...base, output: 5 }],
    ["arg name", { ...base, values: [{ kind: "arg", name: "Z", typeIdx: 0 }, ...base.values.slice(1)] }],
    ["param type index", { ...base, values: [base.values[0]!, { kind: "param", name: "W", typeIdx: 1 }, ...base.values.slice(2)] }],
    ["arg vs param kind", { ...base, values: [{ kind: "param", name: "X", typeIdx: 0 }, ...base.values.slice(1)] }],
    ["node input order", { ...base, values: [...base.values.slice(0, 3), { kind: "node", op: { kind: "matmul" }, inputs: [1, 0] }, ...base.values.slice(4)] }],
    ["node input count", { ...base, values: [...base.values.slice(0, 5), { kind: "node", op: { kind: "add" }, inputs: [5] }, base.values[6]!] }],
  ];
  for (const [name, mod] of changed) {
    it(`a change of ${name} gives false in both orders`, () => {
      expect(modulesEqual(base, mod)).toBe(false);
      expect(modulesEqual(mod, base)).toBe(false);
    });
  }

  it("symbols with equal count and other names give false", () => {
    const a = { ...base, symbols: ["B", "seq"] };
    expect(modulesEqual(a, { ...base, symbols: ["B", "seq"] })).toBe(true);
    expect(modulesEqual(a, { ...base, symbols: ["B", "len"] })).toBe(false);
  });

  it("a value of an unknown kind is never equal, also to itself", () => {
    const bogus = { kind: "bogus" } as unknown as GraphValue;
    const a: Mic2Module = { symbols: [], types: [], values: [bogus], output: 0 };
    expect(modulesEqual(a, { ...a, values: [bogus] })).toBe(false);
  });
});

describe("valueTag", () => {
  it("gives 0 for arg, 1 for param and 2 for node", () => {
    expect(valueTag({ kind: "arg", name: "x", typeIdx: 0 })).toBe(0);
    expect(valueTag({ kind: "param", name: "w", typeIdx: 0 })).toBe(1);
    expect(valueTag({ kind: "node", op: { kind: "softmax", axis: 0n }, inputs: [0] })).toBe(2);
  });

  it("is the tag byte that encodeBinary writes for each value", () => {
    const mod: Mic2Module = {
      symbols: [],
      types: [{ dtype: "f32", shape: [] }],
      values: [
        { kind: "arg", name: "x", typeIdx: 0 },
        { kind: "param", name: "w", typeIdx: 0 },
        { kind: "node", op: { kind: "gather", axis: 0n }, inputs: [0, 1] },
      ],
      output: 2,
    };
    const bytes = Array.from(encodeBinary(mod));
    // magic+version 5, strings: count, "x", "w" -> 5; symbols 1; types: count, f32, rank 0 -> 3; value count 1
    const first = 5 + 5 + 1 + 3 + 1;
    expect(bytes[first]).toBe(valueTag(mod.values[0]!));
    expect(bytes[first + 3]).toBe(valueTag(mod.values[1]!));
    expect(bytes[first + 6]).toBe(valueTag(mod.values[2]!));
    expect([bytes[first], bytes[first + 3], bytes[first + 6]]).toEqual([0, 1, 2]);
  });
});
