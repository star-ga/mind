// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
// MIC/MAP TypeScript SDK — STARGA Inc.
import { Mic2ParseError } from "./errors.js";
import { parseDType, opcodeArity, } from "./types.js";
export const MIC2_HEADER = "mic@2";
const MAX_INPUT_SIZE = 10 * 1024 * 1024;
const MAX_LINE_COUNT = 1_000_000;
const MAX_VALUE_COUNT = 100_000;
const MAX_SHAPE_DIMS = 32;
/**
 * Parse mic@2 text format into a Mic2Module.
 * Follows Rust parse_mic2(), and refuses a number that is not written as a number.
 */
export function parse(text) {
    if (text.length > MAX_INPUT_SIZE) {
        throw new Mic2ParseError(0, `input too large: ${text.length} bytes (max ${MAX_INPUT_SIZE})`);
    }
    const lines = text.split("\n");
    if (lines.length > MAX_LINE_COUNT) {
        throw new Mic2ParseError(0, `too many lines: ${lines.length} (max ${MAX_LINE_COUNT})`);
    }
    return new Mic2Parser(lines).parse();
}
/** An index: digits, with an optional plus sign, as Rust reads a usize. */
function readIndex(tok) {
    if (!/^\+?\d+$/.test(tok))
        return undefined;
    const n = Number(tok);
    return Number.isSafeInteger(n) ? n : undefined;
}
class Mic2Parser {
    lines;
    lineNum = 0;
    symbols = [];
    types = [];
    values = [];
    output = 0;
    hasOutput = false;
    constructor(lines) {
        this.lines = lines;
    }
    err(msg) {
        return new Mic2ParseError(this.lineNum, msg);
    }
    parse() {
        this.parseHeader();
        while (this.lineNum < this.lines.length) {
            const line = (this.lines[this.lineNum] ?? "").trim();
            this.lineNum++;
            if (line === "" || line.startsWith("#"))
                continue;
            const tokens = line.split(/\s+/).filter(t => t.length > 0);
            if (tokens.length === 0)
                continue;
            const first = tokens[0];
            if (first === "S")
                this.parseSymbol(tokens);
            else if (first === "O")
                this.parseOutput(tokens);
            else if (first === "a")
                this.parseArg(tokens);
            else if (first === "p")
                this.parseParam(tokens);
            else if (first.startsWith("T") && first.length > 1 && /^\d+$/.test(first.slice(1))) {
                this.parseType(first, tokens.slice(1));
            }
            else {
                this.parseNode(first, tokens.slice(1));
            }
        }
        if (!this.hasOutput && this.values.length > 0) {
            throw this.err("missing output line");
        }
        if (this.values.length > 0)
            this.validate();
        return {
            symbols: this.symbols,
            types: this.types,
            values: this.values,
            output: this.output,
        };
    }
    parseHeader() {
        while (this.lineNum < this.lines.length) {
            const line = (this.lines[this.lineNum] ?? "").trim();
            this.lineNum++;
            if (line === "" || line.startsWith("#"))
                continue;
            if (line === MIC2_HEADER)
                return;
            if (line.startsWith("mic@")) {
                throw this.err(`unsupported version '${line}', expected '${MIC2_HEADER}'`);
            }
            throw this.err(`expected '${MIC2_HEADER}' header, got '${line}'`);
        }
        throw this.err("empty input or missing header");
    }
    parseSymbol(tokens) {
        if (tokens.length !== 2)
            throw this.err("invalid symbol: expected 'S <name>'");
        this.symbols.push(tokens[1]);
    }
    parseType(first, rest) {
        const idxStr = first.slice(1);
        const idx = readIndex(idxStr);
        if (idx === undefined)
            throw this.err(`invalid type index: ${idxStr}`);
        if (idx !== this.types.length) {
            throw this.err(`type indices must be sequential: expected T${this.types.length}, got T${idx}`);
        }
        if (rest.length === 0)
            throw this.err("type requires dtype");
        const dtype = parseDType(rest[0]);
        if (!dtype)
            throw this.err(`unknown dtype: ${rest[0]}`);
        const shapeDims = rest.slice(1);
        if (shapeDims.length > MAX_SHAPE_DIMS) {
            throw this.err(`too many shape dimensions: ${shapeDims.length} (max ${MAX_SHAPE_DIMS})`);
        }
        this.types.push({ dtype, shape: shapeDims });
    }
    parseArg(tokens) {
        if (tokens.length !== 3)
            throw this.err("invalid arg: expected 'a <name> T<typeidx>'");
        const typeIdx = this.parseTypeRef(tokens[2]);
        this.addValue({ kind: "arg", name: tokens[1], typeIdx });
    }
    parseParam(tokens) {
        if (tokens.length !== 3)
            throw this.err("invalid param: expected 'p <name> T<typeidx>'");
        const typeIdx = this.parseTypeRef(tokens[2]);
        this.addValue({ kind: "param", name: tokens[1], typeIdx });
    }
    parseNode(opcodeTok, rest) {
        const inputs = [];
        const params = [];
        // Mirrors Rust: only usize parses go to inputs; the rest goes to params
        // (used as opcode parameters).
        for (const tok of rest) {
            const n = readIndex(tok);
            if (n !== undefined) {
                inputs.push(n);
            }
            else {
                params.push(tok);
            }
        }
        for (const inp of inputs) {
            if (inp >= this.values.length) {
                throw this.err(`forward reference: input ${inp} not yet defined (current max: ${this.values.length - 1})`);
            }
        }
        const bad = params.find(p => !/^[+-]?\d+$/.test(p));
        const op = parseOpcode(opcodeTok, bad === undefined ? params : []);
        if (!op)
            throw this.err(`unknown opcode: ${opcodeTok}`);
        if (bad !== undefined)
            throw this.err(`not a number: '${bad}'`);
        if (op.kind === "split" && params[1] !== undefined && readIndex(params[1]) === undefined) {
            throw this.err(`invalid split count: '${params[1]}'`);
        }
        const arity = opcodeArity(op);
        if (arity !== undefined && inputs.length !== arity) {
            throw this.err(`opcode '${opcodeTok}' requires ${arity} inputs, got ${inputs.length}`);
        }
        this.addValue({ kind: "node", op, inputs });
    }
    parseOutput(tokens) {
        if (tokens.length !== 2)
            throw this.err("invalid output: expected 'O <value_id>'");
        const id = readIndex(tokens[1]);
        if (id === undefined)
            throw this.err(`invalid output id: ${tokens[1]}`);
        if (id >= this.values.length) {
            throw this.err(`output references undefined value ${id} (max: ${this.values.length - 1})`);
        }
        this.output = id;
        this.hasOutput = true;
    }
    parseTypeRef(tok) {
        if (!tok.startsWith("T"))
            throw this.err(`expected type ref T<idx>, got '${tok}'`);
        const idx = readIndex(tok.slice(1));
        if (idx === undefined)
            throw this.err(`invalid type ref: ${tok}`);
        if (idx >= this.types.length) {
            throw this.err(`type T${idx} not defined (max: T${this.types.length - 1})`);
        }
        return idx;
    }
    addValue(v) {
        if (this.values.length >= MAX_VALUE_COUNT) {
            throw this.err(`too many values: ${this.values.length} (max ${MAX_VALUE_COUNT})`);
        }
        this.values.push(v);
    }
    validate() {
        for (let vid = 0; vid < this.values.length; vid++) {
            const v = this.values[vid];
            if (v.kind === "arg" || v.kind === "param") {
                if (v.typeIdx >= this.types.length) {
                    throw this.err(`Value ${vid} references invalid type ${v.typeIdx}`);
                }
            }
            else if (v.kind === "node") {
                for (const inp of v.inputs) {
                    if (inp >= vid) {
                        throw this.err(`Value ${vid} has forward reference to ${inp}`);
                    }
                }
            }
        }
        if (this.output >= this.values.length) {
            throw this.err(`Output ${this.output} references invalid value`);
        }
    }
}
/** Parse opcode from mic@2 text token. Mirrors Rust Opcode::parse(). */
function parseOpcode(tok, params) {
    // Each param is a signed decimal number: the caller refuses any other text.
    const firstParam = params[0];
    const parseBigInt = (s, def) => (s === undefined ? def : BigInt(s));
    const parseBigIntArr = (ps) => ps.map(p => BigInt(p));
    switch (tok) {
        case "m": return { kind: "matmul" };
        case "+": return { kind: "add" };
        case "-": return { kind: "sub" };
        case "*": return { kind: "mul" };
        case "/": return { kind: "div" };
        case "r": return { kind: "relu" };
        case "s": return { kind: "softmax", axis: parseBigInt(firstParam, -1n) };
        case "sig": return { kind: "sigmoid" };
        case "th": return { kind: "tanh" };
        case "gelu": return { kind: "gelu" };
        case "ln": return { kind: "layernorm" };
        case "t": return { kind: "transpose", perm: parseBigIntArr(params) };
        case "rshp": return { kind: "reshape" };
        case "sum": return { kind: "sum", axes: parseBigIntArr(params) };
        case "mean": return { kind: "mean", axes: parseBigIntArr(params) };
        case "max": return { kind: "max", axes: parseBigIntArr(params) };
        case "cat": return { kind: "concat", axis: parseBigInt(firstParam, 0n) };
        case "split": {
            const axis = parseBigInt(firstParam, 0n);
            const n = params[1] !== undefined ? Number(params[1]) : 2;
            return { kind: "split", axis, n };
        }
        case "gth": return { kind: "gather", axis: parseBigInt(firstParam, 0n) };
        default:
            return undefined; // unknown — mirrors Rust Opcode::parse returning None
    }
}
//# sourceMappingURL=mic2_parse.js.map