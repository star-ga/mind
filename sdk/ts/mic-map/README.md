# @mind/mic-map

TypeScript SDK for MIC v2, MIC-B, and the Mind Agent Protocol (MAP).

This package is not published to a registry. Install it from a source checkout:

```sh
git clone https://github.com/star-ga/mind
npm install ./mind/sdk/ts/mic-map
```

```ts
import { parse, emit, encodeBinary, decodeBinary, encodeMap, decodeMap, framePayload } from "@mind/mic-map";

// MIC v2 text
const mod = parse("mic@2\nT0 f32 4\na x T0\nO 0");
const text = emit(mod);

// MIC-B binary
const bytes = encodeBinary(mod);
const decoded = decodeBinary(bytes);

// MAP frames
const line = encodeMap({ kind: "req", op: "compile", fields: { path: "/tmp/m.mic2" } });
const frame = decodeMap(line);

// MAP frames with a sequence number, as the server `mind-ai` reads and writes them
encodeMap({ kind: "req", seq: 8n, op: "query.node", fields: {}, args: "N5" }); // @8 query.node N5
decodeMap("=8 ok kind=add inputs=[N0,N1] type=T0"); // { kind: "ok", seq: 8n, fields: { kind: "add", ... } }

// Length-prefixed framing for stdio
const framed = framePayload(line);
```

## Tests

`npm test` runs the tests. One of them needs the MAP server: build it in the repository with
`cargo build --locked --no-default-features --bin mind-ai` and give its absolute path in `MIND_AI_BIN`.
Without it that test is reported as NOT RUN.

## MIC/MAP License

MIC/MAP releases from mic-map-v0.2.0 on are under the STARGA MIC/MAP License (see [LICENSE](./LICENSE)). No patent rights are given. Companies with yearly gross income above USD 262,380 (or the current USPTO micro-entity limit) must have a written license from STARGA, Inc. before any use: ceo@star.ga. Earlier releases stay under Apache 2.0 (see [LICENSE-APACHE-2.0](./LICENSE-APACHE-2.0)).
