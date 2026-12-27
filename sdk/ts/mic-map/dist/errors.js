// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
// MIC/MAP TypeScript SDK — STARGA Inc.
/** Typed error for MIC v2 parse failures. */
export class Mic2ParseError extends Error {
    line;
    constructor(line, message) {
        super(`mic@2:${line}: error: ${message}`);
        this.name = "Mic2ParseError";
        this.line = line;
    }
}
/** Typed error for a module that can not be written as mic@2 text with the same meaning. */
export class Mic2EmitError extends Error {
    constructor(message) {
        super(`mic@2 emit error: ${message}`);
        this.name = "Mic2EmitError";
    }
}
/** Typed error for MIC-B binary codec failures. */
export class MicbError extends Error {
    constructor(message) {
        super(`MICB error: ${message}`);
        this.name = "MicbError";
    }
}
/** Typed error for MAP frame codec failures. */
export class MapDecodeError extends Error {
    constructor(message) {
        super(`MAP decode error: ${message}`);
        this.name = "MapDecodeError";
    }
}
/** Typed error for a MAP frame that can not be written as a line with the same meaning. */
export class MapEncodeError extends Error {
    constructor(message) {
        super(`MAP encode error: ${message}`);
        this.name = "MapEncodeError";
    }
}
/** Typed error for length-prefixed framing failures. */
export class FrameTooLarge extends Error {
    size;
    maxSize;
    constructor(size, maxSize) {
        super(`Frame too large: ${size} bytes exceeds limit of ${maxSize} bytes`);
        this.name = "FrameTooLarge";
        this.size = size;
        this.maxSize = maxSize;
    }
}
/** Typed error for invalid frame format. */
export class FrameDecodeError extends Error {
    constructor(message) {
        super(`Frame decode error: ${message}`);
        this.name = "FrameDecodeError";
    }
}
//# sourceMappingURL=errors.js.map