// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
// MIC/MAP TypeScript SDK — STARGA Inc.

// The signed varint and the ULEB128 limits. The expected values are stated here
// from the Rust codec src/ir/compact/v2/varint.rs: uleb128_read (line 54, overflow
// at line 70, too long at line 85), zigzag_encode (line 154), zigzag_decode (line 160),
// sleb128_write (line 165), sleb128_read (line 170), uleb128_size (line 176).

import { describe, it, expect } from "vitest";
import {
  uleb128Write, uleb128Read, sleb128Write, sleb128Read,
  zigzagEncode, zigzagDecode,
} from "../src/index.js";
import { uleb128Size } from "../src/varint.js";

const I64_MAX = 9223372036854775807n;
const I64_MIN = -9223372036854775808n;
const U64_MAX = 18446744073709551615n;

function sleb(value: bigint): number[] {
  const out: number[] = [];
  sleb128Write(out, value);
  return out;
}

describe("sleb128Write — written bytes", () => {
  const CASES: Array<[bigint, number[]]> = [
    [0n, [0x00]],
    [-1n, [0x01]],
    [1n, [0x02]],
    [-2n, [0x03]],
    [63n, [0x7e]],
    [-64n, [0x7f]],
    [64n, [0x80, 0x01]],
    [-65n, [0x81, 0x01]],
    [8191n, [0xfe, 0x7f]],
    [-8192n, [0xff, 0x7f]],
    [8192n, [0x80, 0x80, 0x01]],
    [I64_MAX, [0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]],
    [I64_MIN, [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]],
  ];
  for (const [value, bytes] of CASES) {
    it(`${value} writes [${bytes.map(b => "0x" + b.toString(16)).join(", ")}]`, () => {
      expect(sleb(value)).toEqual(bytes);
    });
  }

  it("appends to the bytes already in the output", () => {
    const out: number[] = [0xaa];
    sleb128Write(out, -3n);
    sleb128Write(out, 3n);
    expect(out).toEqual([0xaa, 0x05, 0x06]);
  });
});

describe("sleb128Read — decoded values and positions", () => {
  it("reads each value of a packed buffer and returns the next position", () => {
    const buf = new Uint8Array([0x03, 0x80, 0x01, 0x81, 0x01, 0x00]);
    expect(sleb128Read(buf, 0)).toEqual([-2n, 1]);
    expect(sleb128Read(buf, 1)).toEqual([64n, 3]);
    expect(sleb128Read(buf, 3)).toEqual([-65n, 5]);
    expect(sleb128Read(buf, 5)).toEqual([0n, 6]);
  });

  it("reads the i64 extremes", () => {
    expect(sleb128Read(new Uint8Array(sleb(I64_MAX)), 0)).toEqual([I64_MAX, 10]);
    expect(sleb128Read(new Uint8Array(sleb(I64_MIN)), 0)).toEqual([I64_MIN, 10]);
  });

  it("round trips the values from -70000 to 70000 in steps of 7", () => {
    for (let i = -70000; i <= 70000; i += 7) {
      const v = BigInt(i);
      const bytes = sleb(v);
      const [decoded, pos] = sleb128Read(new Uint8Array(bytes), 0);
      expect(decoded).toBe(v);
      expect(pos).toBe(bytes.length);
    }
  }, 60_000); // 20,001 round trips: more than the default limit on a loaded machine

  it("passes on the ULEB128 errors", () => {
    expect(() => sleb128Read(new Uint8Array([0x80]), 0)).toThrow("ULEB128: unexpected end of buffer");
    expect(() => sleb128Read(new Uint8Array([...Array(9).fill(0xff), 0x02]), 0)).toThrow("ULEB128 overflow");
  });
});

describe("zigzag — i64 extremes", () => {
  it("maps the i64 extremes to the top of u64", () => {
    expect(zigzagEncode(I64_MAX)).toBe(U64_MAX - 1n);
    expect(zigzagEncode(I64_MIN)).toBe(U64_MAX);
    expect(zigzagDecode(U64_MAX - 1n)).toBe(I64_MAX);
    expect(zigzagDecode(U64_MAX)).toBe(I64_MIN);
  });

  it("maps 64 to 128 and -65 to 129", () => {
    expect(zigzagEncode(64n)).toBe(128n);
    expect(zigzagEncode(-65n)).toBe(129n);
    expect(zigzagDecode(128n)).toBe(64n);
    expect(zigzagDecode(129n)).toBe(-65n);
  });
});

describe("uleb128Read — limits", () => {
  it("reads u64 max from 10 bytes", () => {
    const buf = new Uint8Array([...Array(9).fill(0xff), 0x01]);
    expect(uleb128Read(buf, 0)).toEqual([U64_MAX, 10]);
  });

  it("rejects a tenth byte with more than 1 value bit (overflow)", () => {
    for (const last of [0x02, 0x7f]) {
      const buf = new Uint8Array([...Array(9).fill(0xff), last]);
      expect(() => uleb128Read(buf, 0)).toThrow("ULEB128 overflow");
    }
  });

  it("rejects 10 bytes that all have the continuation bit (too long)", () => {
    const buf = new Uint8Array(Array(10).fill(0x80));
    expect(() => uleb128Read(buf, 0)).toThrow("ULEB128 too long (> 10 bytes)");
  });

  it("rejects a value that ends after the end of the buffer", () => {
    expect(() => uleb128Read(new Uint8Array([0xff, 0xff]), 0)).toThrow("ULEB128: unexpected end of buffer");
    expect(() => uleb128Read(new Uint8Array([0x01]), 1)).toThrow("ULEB128: unexpected end of buffer");
  });

  it("writes a negative value as 0 (the unsigned guard)", () => {
    const out: number[] = [];
    uleb128Write(out, -5n);
    expect(out).toEqual([0x00]);
  });
});

describe("uleb128Size", () => {
  const CASES: Array<[bigint, number]> = [
    [0n, 1], [1n, 1], [127n, 1], [128n, 2], [16383n, 2], [16384n, 3],
    [2097151n, 3], [2097152n, 4], [U64_MAX - 1n, 10], [U64_MAX, 10],
  ];
  for (const [value, size] of CASES) {
    it(`${value} needs ${size} bytes`, () => {
      expect(uleb128Size(value)).toBe(size);
    });
  }

  it("is the length that uleb128Write writes", () => {
    for (const v of [0n, 127n, 128n, 300n, 1n << 35n, 1n << 56n, U64_MAX]) {
      const out: number[] = [];
      uleb128Write(out, v);
      expect(out.length).toBe(uleb128Size(v));
    }
  });
});
