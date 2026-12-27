# std.https

Authenticated HTTPS GET and POST over TLS 1.3, written in MIND
(`std/https.mind`). The client checks the certificate chain, the dates, the
host name and the server's signature. It has no switch that turns a check off.

## What a server needs

- TLS 1.3 with AES-128-GCM or ChaCha20-Poly1305.
- A key exchange over X25519MLKEM768, X25519 or secp256r1 (P-256). The client
  offers them in this order and sends a key share for the first two. A server
  that wants secp256r1 asks for it with a HelloRetryRequest.
- A leaf certificate with an RSA-2048 key that signs with
  rsa_pss_rsae_sha256.
- A chain to an anchor of the CA bundle. Revocation (CRL, OCSP) is not checked.

The secp256r1 key is made only when a server asks for that group. Its code
(`std/p256_field.mind`, `std/p256_ecdh.mind`) takes no branch and no index that
depends on the secret.

## Errors

`https_error(r)` is 0 or one of the codes below. `https_error_name(code)` gives
the name and `https_error_text(code)` the sentence with its hint.
`https_error_class(r)` says whether the server can have seen the request: 1
(no byte of it was written, safe to retry) or 2 (it was being written; do not
count the failure as a result).

| code | name | meaning | hint |
|---|---|---|---|
| 0 | https_ok | No error. | Read the status and the body. |
| -1 | https_err_url | Not an https URL this client accepts. | Use `https://name[:port][/path]` with a DNS name. |
| -2 | https_err_ca_bundle | The CA bundle file could not be read or is not a bundle. | Pass a PEM bundle path. |
| -3 | https_err_connect | The host did not resolve or accepted no connection. | Check the name, the port and the network. |
| -4 | https_err_entropy | The kernel entropy source failed. | Fix the system; nothing was sent. |
| -5 | https_err_tls | A TLS handshake or record failure (alert, malformed message, no common group or cipher). | The server may need a feature this client does not have. |
| -6 | https_err_hostname | Wrong host name: the certificate does not name the host. | Check the URL. |
| -7 | https_err_cert_validity | A certificate of the path is expired or not yet valid. | Check the clock and the certificate. |
| -8 | https_err_unknown_anchor | Unknown issuer: no path to an anchor of the bundle. | Add the issuer to your bundle if you trust it. |
| -9 | https_err_chain | The chain is refused (CA flag, key usage, EKU, length, name constraint, signature). | The server certificate must be for server use. |
| -10 | https_err_cert_verify | The server's proof of its private key does not verify. | The peer may not be the server. |
| -11 | https_err_unsupported_key | Unsupported leaf key: only RSA-2048 is verified. | The server needs an RSA-2048 certificate. |
| -12 | https_err_truncated | The connection ended before the record or the response was complete. | Do not count the request. |
| -13 | https_err_body_too_large | The response body is larger than `https_max_body()`. | Ask for a smaller range. |
| -14 | https_err_response | Malformed response or a framing the client refuses. | The server must send Content-Length, chunked or a clean close. |
| -15 | https_err_io | A socket read or write failed. | Check the network. |
| -16 | https_err_timeout | The request passed `https_deadline_s()` seconds. | Check the server. |
| -17 | https_err_request | The request body or content type is refused. | See `https_max_request_body()`. |
| -18 | https_err_header_too_large | The response header block is over `https_max_header_bytes()`. | The server sends too much header data. |
| -19 | https_err_request_headers | The request header block is refused. | `name: value` CRLF lines, without the headers the client writes. |
| -20 | https_err_no_tls13 | The first answer shows no TLS 1.3 (not authenticated). | Enable TLS 1.3 on the server. |

-20 says one thing: the first answer shows no TLS 1.3. The answer is the
protocol_version alert or a ServerHello of TLS 1.2 or older, with none of
these signs:

- a random that ends in the downgrade mark of RFC 8446 4.1.3;
- a cipher suite of TLS 1.3 (0x1301 to 0x1305);
- an extension of TLS 1.3 (supported_versions, key_share, pre_shared_key,
  cookie and the others of RFC 8446 4.2);
- a HelloRetryRequest before it, or a part of a ServerHello;
- a record of type 23 behind it, among the bytes that have been read.

With a sign the request fails with -5, as it does for another alert, for
example handshake_failure.

-20 is not authenticated: anybody on the path can cause it. It is never a
reason to use an older TLS or http.

## The TLS client below

`std.tls13_client` (sans-IO) takes flags: 1 offers X25519MLKEM768, 4 lists
secp256r1, 8 sends no key share (the server answers with a HelloRetryRequest),
16 with 1 puts the hybrid group first. `std.https` uses 1, 4 and 16.
`tls13c_entropy_need(flags)` gives the number of random bytes.
