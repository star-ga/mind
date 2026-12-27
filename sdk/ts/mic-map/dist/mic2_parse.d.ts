import { type Mic2Module } from "./types.js";
export declare const MIC2_HEADER = "mic@2";
/**
 * Parse mic@2 text format into a Mic2Module.
 * Follows Rust parse_mic2(), and refuses a number that is not written as a number.
 */
export declare function parse(text: string): Mic2Module;
//# sourceMappingURL=mic2_parse.d.ts.map