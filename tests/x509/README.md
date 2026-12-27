# X.509 chain and trust-anchor tests

All committed certificates are public test certificates. Most were generated
offline with openssl under temporary keys that were never committed; the `kp_*`
fixtures are derived from fixed inputs (below). No network or system trust
store is used, and every case runs at the fixed clock in `testdata/now.txt`.

### The `kp_*` key-policy fixtures (deterministic)

`kp_root`, `kp_leaf`, `kp_leaf_badkey` and `kp_rsa3072_leaf` come from fixed
inputs, so regenerating them gives the same bytes. Each RSA prime is the first
probable prime `p >= c` with `p mod 65537 != 1`, stepping `c` by 2, where `c`
is the first `bits/2` bits of the stream SHA-256(L || be32(0)) ||
SHA-256(L || be32(1)) || ... for the ASCII label L =
`mind-x509-kp/<key>/<p|q>`, with the top two bits and the low bit set;
primality is Miller-Rabin with the first 64 primes as bases; e = 65537. The
keys are `root` and `leaf` (RSA-2048) and `leaf3072` (RSA-3072). Every
certificate is X.509 v3, sha256WithRSAEncryption (PKCS#1 v1.5, so the
signature is deterministic) by `root`, valid 2026-01-01T00:00:00Z to
2036-01-01T00:00:00Z. The extensions below come in the order listed, then
subjectKeyIdentifier and authorityKeyIdentifier (keyIdentifier only), both the
SHA-1 of the subjectPublicKey bits (RFC 5280 method 1):

- `kp_root`: CN `MindTest Key Policy Root`, self-issued, serial
  0x6b70000000000001, basicConstraints cA (critical), keyUsage keyCertSign and
  cRLSign (critical).
- `kp_leaf` (serial 0x6b70000000000002, CN `kp leaf`, key `leaf`) and
  `kp_rsa3072_leaf` (serial 0x6b70000000000003, CN `kp rsa3072 leaf`, key
  `leaf3072`): basicConstraints not cA (critical), keyUsage digitalSignature
  and keyEncipherment (critical), EKU serverAuth (critical), SAN dNSName
  `www.kp-test.example.com`.
- `kp_leaf_badkey`: the tbsCertificate of `kp_leaf` with its RSAPublicKey
  re-encoded as SEQUENCE { n, e, INTEGER 1 } (every enclosing length
  re-encoded, nothing else changed), signed again by `root`.

The chain verifier refuses `kp_leaf_badkey` with -14 while `kp_leaf` under
the same root verifies (0); the TLS client refuses `kp_rsa3072_leaf` at
Certificate with E_OVF while its chain verifies (0). SHA-256 of the DER:

| file | bytes | SHA-256 |
|------|-------|---------|
| `kp_root.der` | 815 | `0788adfce95e19e33667687e505b56d4f81b10b4a4b6274a68294ebe653efc59` |
| `kp_leaf.der` | 857 | `e72e6424289644b0e3f2d4b47796d517a5eced53b45eca76fe08fbb0e65fa45d` |
| `kp_leaf_badkey.der` | 860 | `50788c77ed839e40ff1f32bf98717236cb4fa81ab002e7f95e9a8786bfde5d01` |
| `kp_rsa3072_leaf.der` | 993 | `9de35e42fb7d10b4b1c82e11b7043c5571ddb2a4644d33ed6b011a4f9d0dde73` |

## API and supported policy

`x509_verify_server_chain(chain, anchors, expected_dns, now_unix)` (in
`std/x509_path.mind`; `import std.x509;` loads it) returns zero on success and
a negative verdict on failure. Both blobs contain an i64 count, then count
pairs of i64 offset/length, followed by DER bytes. The first chain
certificate is the leaf; the remaining certificates are unordered candidates.
The caller must provide valid blob storage and offsets: this pointer-only ABI
has no total buffer-length argument. The DNS/IP argument is NUL-terminated.

Path search is bounded to eight supplied certificates and x509_max_anchors()
(1024) anchors, of which only those whose subject issues a supplied
certificate enter the search; it retries
alternative issuers, and enforces signatures, validity, CA/pathLen, KU, EKU,
and SAN identity. A leaf must carry an EKU that lists serverAuth (-11), an IP
literal host matches only an iPAddress SAN (-8), and a certificate whose
tbsCertificate signature AlgorithmIdentifier differs from its outer
signatureAlgorithm does not parse (-1). Supported signatures: RSA PKCS#1
SHA-256, RSA-PSS with explicit SHA-256/MGF1-SHA-256, ECDSA P-256
SHA-256/SHA-384, ECDSA P-384 SHA-384. SHA-1 is refused, including implicit PSS
hash/MGF defaults. Name constraints support DNS subtrees and IPv4/IPv6
address/mask subtrees; other constraint name forms and nonzero subtree bounds
fail closed. Issuer/subject matching uses exact DER names.
Revocation and certificate-policy processing are outside this implementation.

Trust-anchor policy (RFC 5280 §6.1.1(d)): anchors are trusted public-key
bindings. Their self-signature is never verified and their validity period is
not evaluated, so an unrecognised signature algorithm on an anchor is
tolerated. Each anchor must still parse as a certificate: malformed DER, or
RSASSA-PSS parameters on its own signature other than SHA-256, make the parse
fail and that anchor is skipped (a chain that needs it fails -7; pinned in
`x509_trust_anchor_policy` in `tests/x509_chain_smoke.rs`, with a control anchor that verifies). An anchor
that issues a path link must be a CA (basicConstraints cA, else -9), carry
keyCertSign if it has keyUsage (else -11), list serverAuth if it has an EKU
(else -11), and its pathLen (-10) and name constraints (-17) apply to the path
below it. Every non-anchor certificate in the path is checked for signature,
validity, CA/pathLen, key usage and name constraints. A leaf under an expired
anchor therefore verifies (return 0); a leaf under a valid anchor via an
expired intermediate fails closed with -6. A chain, anchor or hostname pointer
<= 0 is refused with -1.

The leaf must parse. A certificate of the bag that does not parse, breaks an
encoding rule or has an unsupported algorithm is never used or trusted and does
not stop the search (RFC 8446 §4.4.2); its refusal is returned only when no
good path is left (`tests/x509_bag_rules.mind`).

A DNS wildcard is legal only as the complete left-most label `*.` followed by
two or more non-empty labels (RFC 6125 §6.4.3 and RFC 9525 §6.3 give the
left-most-label rule; the two-label minimum is the policy of this library).
`*.example.com` matches `a.example.com`, not `example.com` and not
`a.b.example.com`. `*.test`, `*..example.com` and `*.example.com.` match
nothing. No public-suffix list is consulted.

Encoding rules of RFC 5280 that the parser keeps (`tests/x509_rfc_rules.mind`,
`tests/x509_cert_rules.mind`):
a time names a date and time of day that exist, with seconds 00..59
(§4.1.2.5; a leap second is refused by this library); no extension appears twice (§4.2); a BOOLEAN is 0x00 or 0xFF and a
known extension value is one element with nothing after it (DER);
basicConstraints is `cA` then `pathLenConstraint`, the latter non-negative,
minimal and only with `cA` TRUE (§4.2.1.9); keyUsage has 0..7 zero unused
bits. A certificate is version 1, 2 or 3, version 1
by absence, with unique identifiers only from version 2 and extensions only in
version 3; Validity holds two times; after the key nothing but [1], [2], [3],
each once (§4.1); lengths are in the shortest form. A dNSName with an empty
label or a dot at an end matches no host and fails name constraints (-17).
Issuer and subject are sequences of RDNs, each a non-empty SET of
(type OID, value) pairs (§4.1.2.4); the serial number is a DER INTEGER, the
extended key usage a list of OIDs, a unique identifier a DER BIT STRING. An EC
key has two fields in its algorithm and in SubjectPublicKeyInfo, in whole
octets (-14, RFC 5480 §2.2). A dNSName constraint base, permitted or excluded,
is at most 253 bytes of labels of 1..63 letters, digits, `-` or `_`, or such a
name after one dot; another base refuses the certificate (-1, §4.2.1.10).
A certificate has at most 1000 extensions (-18).
A breach does not parse (-1). A leaf keyUsage must assert
digitalSignature, and keyCertSign only with `cA` TRUE (§4.2.1.3, -11); an
issuer needs `cA` (-9) and keyCertSign (-11). A usage with no bit set does not
parse (-1).

`x509_load_anchors(bytes, length)` decodes an in-memory concatenated DER or PEM
bundle to an owned blob (positive address), or returns a negative error. It
checks encoding/envelope structure; the chain verifier parses anchor certificates
and applies policy. The caller owns the returned blob. No implicit trust store.
The loader accepts at most x509_max_anchors() (1024) anchors in at most
x509_max_bundle_len() (4 MiB), and blank lines and '#' comment lines between
PEM blocks. The crypto/parser implementation uses
heap scratch allocations and is not yet qualified for long-running connection
loads; these tests establish functional correctness, not an allocation bound.

### Known fail-closed PEM limits

The PEM loader is strict: anything that is not a clean run of
`-----BEGIN CERTIFICATE-----` … `-----END CERTIFICATE-----` blocks is refused
with -1. Two shapes that appear in real-world bundles are therefore rejected
rather than skipped:

1. **Bundle comment lines** — e.g. Mozilla `cacert.pem` `##` header comments
   outside the PEM blocks. Refused with -1.
2. **`openssl x509 -text` dumps** — human-readable certificate text between or
   before PEM blocks. Refused with -1.

These are deliberate fail-closed policies (a parser that silently skips unknown
bytes is a substitution hazard). Strip comments/text before loading, or feed
DER. `testdata/bundle_bad.pem` is the malformed-PEM rejection case.

## Gates

```sh
cargo test --release --no-default-features \
  --features 'mlir-build std-surface cross-module-imports' \
  --test x509_chain_smoke --test std_tls_x509_import
```

`tests/x509_chain_smoke.rs` compiles the validator's module set with
`mindc --emit-shared` and replays `testdata/cases_native.bin` (every case of the
matrix: positive EC / RSA-PKCS1 / RSA-PSS / P-384 chains through intermediates,
DER and PEM anchor bundles, and each refusal class), then the regression cases
for the fixes carried with the validator: RSA-3072/4096 and RSA-PSS 4096
issuers, an anchor's own signature algorithm not poisoning verification, the
last-certificate-to-anchor signature check, leaf expiry and leaf not-yet-valid
on their own, the wildcard rules, and the trust-anchor policy above. They read `testdata/` and
`testdata/adv/` (RSA-3072/4096 chains, a SHA-1 self-signed root, mixed DER/PEM
anchor bundles, a cross-signed anchor pair, and RSASSA-PSS/SHA-384 versus
sha384WithRSAEncryption self-signed anchors).

`tests/x509_pss_salt.rs` covers the RSA-PSS salt-length bound (RFC 8017 §9.1.2,
`n_len - 34` for SHA-256) with `adv/pss3072_long_*` and `adv/pss4096_long_*`:
a root and a leaf per key size, openssl-generated under temporary keys that
were not kept, the leaf signed with the largest salt the root key allows (350
and 478). `pss3072_long_leaf_salt351` is `pss3072_long_leaf` with saltLength 351
patched into both AlgorithmIdentifier copies (the signature no longer matches,
so a refusal as a bad signature (-3) would also be a failure of the bound check,
which must answer -2 first).

`tests/std_tls_x509_import.rs` runs the verifier through `import std.x509;`
under `mindc test` and in a `mindc build` executable, each with a mutated copy
that must fail. Both engines also run the short DNS names, the IPv4 and IPv6
literal parsers and the DER and PEM anchor loader. Three rules have their own
fixtures under `eku_root`: `eku_client_leaf` (EKU clientAuth only, -11),
`dns_ip_leaf` (a dNSName `127.0.0.1`, -8 for host `127.0.0.1`) and the valid
control `eku_server_leaf`; the test derives an `ec_leaf` whose outer
signatureAlgorithm says SHA-384 while its tbsCertificate says SHA-256 (-1). `scripts/run_crypto_vectors.sh` builds the same module set for
the field-level `tests/x509_vectors_driver.py`.

## Offline tools and driver modes

`scripts/run_crypto_vectors.sh` and `tests/x509_vectors_driver.py` carry the
fixture tools and the manual chain modes as entry points (no extra tracked
harness files). With `CARGO_TARGET_DIR` and `CARGO_BUILD_JOBS=2` set:

```sh
timeout 3600 nice -n 15 bash scripts/run_crypto_vectors.sh x509-build-shared /tmp/x509.so "$CARGO_TARGET_DIR/release/mindc"
timeout 600 nice -n 15 python3 tests/x509_vectors_driver.py /tmp/x509.so
timeout 600 nice -n 15 python3 tests/x509_vectors_driver.py chain /tmp/x509.so
for t in b1 b2 b3 b4 b5 b6; do timeout 300 nice -n 15 python3 tests/x509_vectors_driver.py "$t" /tmp/x509.so; done
timeout 3600 nice -n 15 bash scripts/run_crypto_vectors.sh x509-build-native "$CARGO_TARGET_DIR/release/mindc"
```

`x509-build-shared` concatenates the same import-stripped module set as
X509_SET. The `chain` mode replays `testdata/cases_native.bin` (written by the
`gen-manifest` mode) through that library; `b1`-`b6` are the regression cases
that `tests/x509_chain_smoke.rs` also runs (`tests/_x509_vectors_modes.py`
holds their bodies and the `gen-path` / `gen-malformed` generators).
`scripts/run_crypto_vectors.sh x509-gen-fixtures` regenerates the openssl
fixtures with temporary keys outside the repository and removes them on exit;
the gen-path mode keeps keys only in process memory. Run the generators with a
timeout and low scheduling priority. None of these modes is part of the CI
gate; the Rust tests above are.

## `--backend native`

The native backend compiles only the std modules of its frozen seed, and these
modules are not seed rows, so `mindc build --backend native` refuses
`import std.x509;` at the import. The `mindc build` (MLIR) executable is what
the tests above run.

`scripts/run_crypto_vectors.sh x509-build-native` is the native twin of the
matrix: it concatenates the module set after `import std.sha256;` (the seed
provides SHA-256), embeds the fixture pack as hex string literals between
`native_head.mind` and `native_body.mind`, and builds with
`mindc build --backend native --no-cache`; `--backend native` is mandatory,
since selecting a CPU target alone still uses MLIR. The native build currently
exits 3 and writes no artifact. Under native-lane-v1 the refusal is
`lane.type.named` in `nat_unhex`; under the frozen profile it is:

```text
error[backend-native]: `main` calls `__mind_alloc`, which has no definition in the closure (closure.unresolved_edge)
```

The same refusal occurs with this minimal project entry:

```mind
fn main() -> i64 {
    let p: i64 = __mind_alloc(8);
    __mind_store_i64(p, 42);
    __mind_load_i64(p)
}
```

This needs compiler admission work outside the X.509 modules. Native
acceptance is **unverified** until the harness passes; a successful MLIR
matrix is not evidence of native parity.
