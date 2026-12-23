/**
 * MAP field value type. Discriminated by runtime shape:
 * - bigint → integer
 * - Uint8Array → bytes (hex in wire)
 * - boolean → true/false
 * - string → quoted or bareword
 * - array → list
 */
export type MapValue = string | bigint | Uint8Array | boolean | MapValue[];
/**
 * Frame of the Mind Agent Protocol (MAP). Four kinds mirror the four prefix chars:
 * - req   → @<op> <field>=<value> ...
 * - ok    → =ok <field>=<value> ...
 * - err   → =err <code> <field>=<value> ...
 * - event → !<event> <field>=<value> ...
 *
 * With `seq` the frame has the numbered form that the server `mind-ai` reads and writes (see
 * map_numbered.ts). A command never begins with a digit, or with a plus sign and a digit, so a line has
 * one form only.
 * - `args` (req)        the text after the fields, as in `@8 query.node N5`
 * - `body` (req, ok)    the lines of a heredoc, joined by "\n"
 * - `code` (err)        is "" when a numbered answer gives no code
 * - `text` (event)      the free text of `!error <text>`; this event has no number
 */
export type MapFrame = {
    readonly kind: "req";
    readonly seq?: bigint;
    readonly op: string;
    readonly fields: Record<string, MapValue>;
    readonly args?: string;
    readonly body?: string;
} | {
    readonly kind: "ok";
    readonly seq?: bigint;
    readonly fields: Record<string, MapValue>;
    readonly body?: string;
} | {
    readonly kind: "err";
    readonly seq?: bigint;
    readonly code: string;
    readonly fields: Record<string, MapValue>;
} | {
    readonly kind: "event";
    readonly event: string;
    readonly fields: Record<string, MapValue>;
    readonly text?: string;
};
/**
 * Encode a MapFrame to its wire text (no trailing newline): one line, and the lines of `body`.
 * Grammar:
 *   req   → @<op> <k>=<v>...            @<seq> <op> <k>=<v>... <args>
 *   ok    → =ok <k>=<v>...              =<seq> ok <k>=<v>...
 *   err   → =err <code> <k>=<v>...      =<seq> err code=<code> <k>=<v>... msg="<text>"
 *   event → !<event> <k>=<v>...         !error <text>
 * Throws MapEncodeError when a numbered frame, `args`, `body`, `text` or an empty `code` does not read
 * back the same.
 */
export declare function encode(frame: MapFrame): string;
/**
 * Decode a single MAP frame: one line, and the heredoc lines after it when the line ends with `<<EOF`.
 * Throws MapDecodeError on malformed input.
 */
export declare function decode(line: string): MapFrame;
//# sourceMappingURL=map.d.ts.map