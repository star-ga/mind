import type { MapFrame } from "./map.js";
/** The levels of a list in a list that decode reads: more would end at the call stack, not with MapDecodeError. */
export declare const MAX_LIST_DEPTH = 1000;
/** Write a frame that has a sequence number. `encode` of map.ts reads the result back. */
export declare function writeNumbered(seq: bigint, frame: MapFrame): string;
/** Read a frame that begins with `@<digit>` or `=<digit>`; a plus sign before the digit is refused. */
export declare function readNumbered(text: string): MapFrame;
//# sourceMappingURL=map_numbered.d.ts.map