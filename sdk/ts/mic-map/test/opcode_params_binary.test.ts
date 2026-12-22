// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
// MIC/MAP TypeScript SDK — STARGA Inc.

// MIC-B bytes of the 9 opcodes with parameters. The expected bytes are stated
// here from the Rust codec: src/ir/compact/v2/binary.rs encode_opcode (line 267)
// and decode_opcode (line 765), src/ir/compact/v2/types.rs Opcode::to_byte (line 286).

import { describe, it, expect } from "vitest";
import {
  encodeBinary, decodeBinary, modulesEqual, opcodeToByte,
  MicbError,
  type Mic2Module, type Opcode,
} from "../src/index.js";

const MAGIC_VERSION = [0x4d, 0x49, 0x43, 0x42, 0x02];
const CUSTOM_NAME = "fused_gelu";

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

function asciiString(s: string): number[] {
  return [s.length, ...Array.from(s, c => c.charCodeAt(0))];
}

/** Expected MIC-B bytes of graph(op, inputs): opBytes = opcode byte + parameter bytes. */
function expectedBytes(opBytes: number[], inputs: number[], custom = false): Uint8Array {
  const strings = custom
    ? [0x04, ...asciiString("4"), ...asciiString("x"), ...asciiString("y"), ...asciiString(CUSTOM_NAME)]
    : [0x03, ...asciiString("4"), ...asciiString("x"), ...asciiString("y")];
  return new Uint8Array([
    ...MAGIC_VERSION,
    ...strings,
    0x00, // symbol count
    0x01, 0x01, 0x01, 0x00, // 1 type: f32 (byte 1), rank 1, dim = string 0 ("4")
    0x03, // value count
    0x00, 0x01, 0x00, // arg x: tag 0, name string 1, type 0
    0x00, 0x02, 0x00, // arg y: tag 0, name string 2, type 0
    0x02, ...opBytes, inputs.length, ...inputs, // node: tag 2, opcode, inputs
    0x02, // output id
  ]);
}

interface ByteCase {
  readonly name: string;
  readonly op: Opcode;
  readonly inputs: number[];
  readonly opBytes: number[];
}

// zigzag: 0 -> 0, -1 -> 1, 1 -> 2, -2 -> 3, 2 -> 4, -3 -> 5, 3 -> 6, 64 -> 128 (varint.rs line 154).
const CASES: readonly ByteCase[] = [
  { name: "softmax axis 1", op: { kind: "softmax", axis: 1n }, inputs: [0], opBytes: [0x06, 0x02] },
  { name: "softmax axis -1", op: { kind: "softmax", axis: -1n }, inputs: [0], opBytes: [0x06, 0x01] },
  { name: "softmax axis 64 (2 varint bytes)", op: { kind: "softmax", axis: 64n }, inputs: [0], opBytes: [0x06, 0x80, 0x01] },
  { name: "transpose perm [1, 0]", op: { kind: "transpose", perm: [1n, 0n] }, inputs: [0], opBytes: [0x0b, 0x02, 0x02, 0x00] },
  { name: "transpose empty perm", op: { kind: "transpose", perm: [] }, inputs: [0], opBytes: [0x0b, 0x00] },
  { name: "sum axes [0, -1]", op: { kind: "sum", axes: [0n, -1n] }, inputs: [0], opBytes: [0x0d, 0x02, 0x00, 0x01] },
  { name: "mean axes [2]", op: { kind: "mean", axes: [2n] }, inputs: [0], opBytes: [0x0e, 0x01, 0x04] },
  { name: "max axes [-3, 3]", op: { kind: "max", axes: [-3n, 3n] }, inputs: [0], opBytes: [0x0f, 0x02, 0x05, 0x06] },
  { name: "concat axis 1", op: { kind: "concat", axis: 1n }, inputs: [0, 1], opBytes: [0x10, 0x02] },
  { name: "split axis -1 n 3", op: { kind: "split", axis: -1n, n: 3 }, inputs: [0], opBytes: [0x11, 0x01, 0x03] },
  { name: "split axis 0 n 200 (2 varint bytes)", op: { kind: "split", axis: 0n, n: 200 }, inputs: [0], opBytes: [0x11, 0x00, 0xc8, 0x01] },
  { name: "gather axis 0", op: { kind: "gather", axis: 0n }, inputs: [0, 1], opBytes: [0x12, 0x00] },
  { name: "gather axis -2", op: { kind: "gather", axis: -2n }, inputs: [0, 1], opBytes: [0x12, 0x03] },
];

describe("MIC-B — parameter opcodes: written bytes", () => {
  for (const c of CASES) {
    it(`${c.name} writes opcode byte and parameter bytes`, () => {
      const bytes = encodeBinary(graph(c.op, c.inputs));
      expect(Array.from(bytes)).toEqual(Array.from(expectedBytes(c.opBytes, c.inputs)));
    });
  }

  it("custom writes byte 255 and the string index of its name", () => {
    const bytes = encodeBinary(graph({ kind: "custom", name: CUSTOM_NAME }, [0, 1]));
    expect(Array.from(bytes)).toEqual(Array.from(expectedBytes([0xff, 0x03], [0, 1], true)));
  });

  it("custom name shares one string table entry with an equal value name", () => {
    const mod: Mic2Module = {
      symbols: [],
      types: [{ dtype: "f32", shape: ["4"] }],
      values: [
        { kind: "arg", name: "x", typeIdx: 0 },
        { kind: "node", op: { kind: "custom", name: "x" }, inputs: [0] },
      ],
      output: 1,
    };
    const bytes = Array.from(encodeBinary(mod));
    // strings: "4", "x" (2 entries); the custom node names string 1
    expect(bytes.slice(5, 10)).toEqual([0x02, 0x01, 0x34, 0x01, 0x78]);
    // node: tag 2, opcode 255, name string 1, 1 input, input 0; then output 1
    expect(bytes.slice(-6)).toEqual([0x02, 0xff, 0x01, 0x01, 0x00, 0x01]);
  });
});

describe("MIC-B — parameter opcodes: decoded values", () => {
  for (const c of CASES) {
    it(`${c.name} decodes from the stated bytes`, () => {
      const decoded = decodeBinary(expectedBytes(c.opBytes, c.inputs));
      const node = decoded.values[2]!;
      expect(node.kind).toBe("node");
      if (node.kind !== "node") return;
      expect(node.op).toEqual(c.op);
      expect(node.inputs).toEqual(c.inputs);
      expect(modulesEqual(decoded, graph(c.op, c.inputs))).toBe(true);
    });
  }

  it("custom decodes its name from the string table", () => {
    const decoded = decodeBinary(expectedBytes([0xff, 0x03], [0, 1], true));
    const node = decoded.values[2]!;
    expect(node).toEqual({ kind: "node", op: { kind: "custom", name: CUSTOM_NAME }, inputs: [0, 1] });
  });
});

describe("MIC-B — parameter opcodes: binary round trip", () => {
  const ops: Array<[Opcode, number[]]> = [
    [{ kind: "softmax", axis: -7n }, [0]],
    [{ kind: "transpose", perm: [2n, 0n, 1n] }, [0]],
    [{ kind: "sum", axes: [-1n] }, [0]],
    [{ kind: "mean", axes: [0n, 1n, 2n] }, [0]],
    [{ kind: "max", axes: [-2n, 5n] }, [0]],
    [{ kind: "concat", axis: -1n }, [0, 1]],
    [{ kind: "split", axis: 2n, n: 4 }, [0]],
    [{ kind: "gather", axis: 1n }, [0, 1]],
    [{ kind: "custom", name: CUSTOM_NAME }, [0, 1]],
  ];
  for (const [op, inputs] of ops) {
    it(`${op.kind} round trips through encodeBinary and decodeBinary`, () => {
      const mod = graph(op, inputs);
      const decoded = decodeBinary(encodeBinary(mod));
      expect(modulesEqual(mod, decoded)).toBe(true);
      expect((decoded.values[2] as { op: Opcode }).op).toEqual(op);
    });
  }

  it("i64 extremes of a softmax axis round trip", () => {
    for (const axis of [9223372036854775807n, -9223372036854775808n]) {
      const mod = graph({ kind: "softmax", axis }, [0]);
      const bytes = encodeBinary(mod);
      // 1 opcode byte + 10 varint bytes, then 1 input count, 1 input, 1 output
      expect(bytes[25]).toBe(0x06);
      expect(bytes.length).toBe(25 + 1 + 10 + 3);
      expect(modulesEqual(decodeBinary(bytes), mod)).toBe(true);
    }
  });
});

describe("MIC-B — all 20 opcodes in one module", () => {
  const ALL: Array<[Opcode, number]> = [
    [{ kind: "matmul" }, 0], [{ kind: "add" }, 1], [{ kind: "sub" }, 2], [{ kind: "mul" }, 3],
    [{ kind: "div" }, 4], [{ kind: "relu" }, 5], [{ kind: "softmax", axis: 0n }, 6],
    [{ kind: "sigmoid" }, 7], [{ kind: "tanh" }, 8], [{ kind: "gelu" }, 9],
    [{ kind: "layernorm" }, 10], [{ kind: "transpose", perm: [0n] }, 11], [{ kind: "reshape" }, 12],
    [{ kind: "sum", axes: [0n] }, 13], [{ kind: "mean", axes: [0n] }, 14], [{ kind: "max", axes: [0n] }, 15],
    [{ kind: "concat", axis: 0n }, 16], [{ kind: "split", axis: 0n, n: 2 }, 17],
    [{ kind: "gather", axis: 0n }, 18], [{ kind: "custom", name: "k" }, 255],
  ];

  it("opcodeToByte gives the Rust Opcode::to_byte value of each opcode", () => {
    expect(ALL.map(([op]) => opcodeToByte(op))).toEqual(ALL.map(([, b]) => b));
  });

  it("each opcode decodes to the same opcode", () => {
    const mod: Mic2Module = {
      symbols: [],
      types: [{ dtype: "f32", shape: ["4"] }],
      values: [
        { kind: "arg", name: "x", typeIdx: 0 },
        ...ALL.map(([op]) => ({ kind: "node" as const, op, inputs: [0] })),
      ],
      output: ALL.length,
    };
    const decoded = decodeBinary(encodeBinary(mod));
    expect(modulesEqual(mod, decoded)).toBe(true);
    expect(decoded.values.slice(1).map(v => (v.kind === "node" ? v.op : undefined))).toEqual(ALL.map(([op]) => op));
  });
});

describe("MIC-B — opcode reader errors", () => {
  const OP_POS = 25; // index of the opcode byte in expectedBytes()

  it("rejects an unknown opcode byte", () => {
    for (const b of [19, 100, 254]) {
      const bytes = expectedBytes([0x05], [0]); // relu
      expect(bytes[OP_POS]).toBe(0x05);
      bytes[OP_POS] = b;
      expect(() => decodeBinary(bytes)).toThrow(MicbError);
      expect(() => decodeBinary(bytes)).toThrow(`unknown opcode byte: ${b}`);
    }
  });

  it("rejects a custom name index that is out of bounds", () => {
    const bytes = expectedBytes([0xff, 0x03], [0, 1], true);
    const idxPos = OP_POS + asciiString(CUSTOM_NAME).length + 1;
    expect(bytes[idxPos - 1]).toBe(0xff);
    expect(bytes[idxPos]).toBe(0x03);
    bytes[idxPos] = 0x04; // 4 strings: index 4 is the first one out of bounds
    expect(() => decodeBinary(bytes)).toThrow(MicbError);
    expect(() => decodeBinary(bytes)).toThrow("custom opcode name index 4 out of bounds");
  });

  it("rejects a buffer that ends inside a parameter varint", () => {
    const bytes = expectedBytes([0x06, 0x80, 0x01], [0]); // softmax axis 64
    expect(() => decodeBinary(bytes.slice(0, OP_POS + 2))).toThrow("ULEB128: unexpected end of buffer");
  });

  it("rejects a buffer that ends at the opcode byte", () => {
    const bytes = expectedBytes([0x05], [0]);
    expect(() => decodeBinary(bytes.slice(0, OP_POS))).toThrow("truncated opcode");
  });
});
