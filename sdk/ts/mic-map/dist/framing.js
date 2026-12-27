// Copyright 2026 STARGA Inc.
// Licensed under the STARGA MIC/MAP License, Version 1.0 (see LICENSE).
// MIC/MAP TypeScript SDK — STARGA Inc.
import { FrameTooLarge, FrameDecodeError } from "./errors.js";
/** Maximum frame payload size: 16 MiB. */
export const MAX_FRAME_SIZE = 16 * 1024 * 1024;
const HEADER_SIZE = 4; // 4-byte BE u32 length prefix
/**
 * Wrap a payload with a 4-byte big-endian u32 length prefix.
 * Throws FrameTooLarge if payload exceeds MAX_FRAME_SIZE.
 */
export function framePayload(payload) {
    const bytes = typeof payload === "string"
        ? new TextEncoder().encode(payload)
        : payload;
    if (bytes.length > MAX_FRAME_SIZE) {
        throw new FrameTooLarge(bytes.length, MAX_FRAME_SIZE);
    }
    const frame = new Uint8Array(HEADER_SIZE + bytes.length);
    const view = new DataView(frame.buffer);
    view.setUint32(0, bytes.length, false); // big-endian
    frame.set(bytes, HEADER_SIZE);
    return frame;
}
/**
 * Async generator that reads length-prefixed frames from a ReadableStream<Uint8Array>.
 * Each yielded Uint8Array is one frame payload (no length prefix).
 *
 * Throws FrameTooLarge if a frame length header exceeds MAX_FRAME_SIZE.
 * Throws FrameDecodeError if the stream ends mid-frame or with a zero-length prefix.
 */
export async function* readFrames(stream) {
    const reader = stream.getReader();
    // The bytes that are not read yet are buf[start, end). The buffer doubles when it grows, so each
    // byte of the input is copied a small number of times, whatever the sizes of the chunks are.
    let buf = new Uint8Array(0);
    let start = 0;
    let end = 0;
    /** Read until `need` bytes are there. False when the stream ends first. */
    async function fill(need) {
        while (end - start < need) {
            const { done, value } = await reader.read();
            if (done)
                return false;
            if (end + value.length > buf.length) {
                const next = new Uint8Array(2 * (end - start + value.length));
                next.set(buf.subarray(start, end));
                buf = next;
                end -= start;
                start = 0;
            }
            buf.set(value, end);
            end += value.length;
        }
        return true;
    }
    try {
        while (true) {
            if (!(await fill(HEADER_SIZE))) {
                if (end === start)
                    return; // clean end
                throw new FrameDecodeError("stream ended mid-header");
            }
            // Parse length from 4-byte BE u32
            const frameLen = new DataView(buf.buffer, start, HEADER_SIZE).getUint32(0, false);
            if (frameLen === 0)
                throw new FrameDecodeError("zero-length frame");
            if (frameLen > MAX_FRAME_SIZE)
                throw new FrameTooLarge(frameLen, MAX_FRAME_SIZE);
            const total = HEADER_SIZE + frameLen;
            if (!(await fill(total)))
                throw new FrameDecodeError("stream ended mid-frame");
            const frame = buf.slice(start + HEADER_SIZE, start + total);
            start += total;
            yield frame;
        }
    }
    finally {
        reader.releaseLock();
    }
}
//# sourceMappingURL=framing.js.map