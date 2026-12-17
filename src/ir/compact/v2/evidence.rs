// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! RFC 0016 Phase A — compile-time evidence-chain emission.
//!
//! Populates the `evidence_chain.*` reserved namespace in the mic@2.1 MAP
//! section of a [`Graph`].  Phase A is schema + emit, inert, unsigned: no
//! signing, no default-path behavior change.
//!
//! # Usage
//!
//! ```rust,ignore
//! use mind::ir::compact::v2::evidence::{attach_evidence_chain, Determinism};
//!
//! attach_evidence_chain(
//!     &mut graph,
//!     "x86_avx2",
//!     None,            // no parent (root link)
//!     Determinism::Deterministic,
//!     env!("CARGO_PKG_VERSION"),
//! );
//! ```
//!
//! The builder is **opt-in**: it is never called from [`emit_mic2`](super::emit::emit_mic2) or
//! [`emit_micb`] — a graph without evidence attached emits byte-identically
//! to pre-RFC-0016 output (the MAP epilogue is omitted when empty).

use super::binary::emit_micb;
use super::types::{Graph, Map, MapValue};

/// Thin, swappable seam over the bootstrap compiler's FIPS-180-4 SHA-256
/// (`crate::deps::mini_sha256`). Per RFC 0016 §5.4, `trace_hash` is SHA-256 of
/// the canonical mic@2.1 binary BYTES — so the bootstrap's Rust hash and the
/// pure-MIND `std.sha256` (which runs the same FIPS algorithm over the same
/// bytes) are bit-identical. This one-line seam is the swap point for the
/// self-host endpoint (Phase A.5). One Rust SHA-256 is reused — no duplicate.
fn trace_sha256(bytes: &[u8]) -> [u8; 32] {
    crate::deps::mini_sha256(bytes)
}

/// Determinism declaration for an evidence-chain link (RFC 0016 §3).
///
/// `Deterministic` is the default per §5.1.  `Nondeterministic` emits a
/// refusal-to-attest-identity marker rather than silently omitting evidence.
///
/// # TODO(#289)
///
/// Source the value from the type-checker determinism attribute once the
/// default-flip lands (#289 / RFC 0012 Phase D).  For Phase A it is always
/// supplied by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Determinism {
    /// Graph is deterministic (default).
    #[default]
    Deterministic,
    /// Graph explicitly opts out of determinism (`#[nondeterministic]`).
    Nondeterministic,
}

impl Determinism {
    fn as_str(self) -> &'static str {
        match self {
            Self::Deterministic => "deterministic",
            Self::Nondeterministic => "nondeterministic",
        }
    }
}

/// Attach an `evidence_chain.*` block to `graph.map` (RFC 0016 Phase A).
///
/// Populates the following keys per §3:
///
/// | Key | Type | Notes |
/// |-----|------|-------|
/// | `evidence_chain.substrate`    | string  | RFC 0014 canonical tier id |
/// | `evidence_chain.determinism`  | string  | `"deterministic"` or `"nondeterministic"` |
/// | `evidence_chain.toolchain`    | string  | `mindc` version string |
/// | `evidence_chain.parent`       | bytes32 | only when `parent` is `Some` |
/// | `evidence_chain.trace_hash`   | bytes32 | §3.2 self-reference hash (last) |
///
/// ## §3.2 self-reference rule
///
/// `trace_hash` = SHA-256 of the canonical MIC-B binary of the graph whose MAP
/// contains `substrate`, `parent` (if any), `determinism`, and `toolchain`,
/// but **excludes** both `signature.*` and `evidence_chain.trace_hash` itself.
///
/// Algorithm:
/// 1. Insert substrate / parent / determinism / toolchain into `graph.map`.
/// 2. Build a temporary graph with a stripped MAP (remove `signature.*` and
///    `evidence_chain.trace_hash`).
/// 3. Emit MIC-B of the stripped graph.
/// 4. SHA-256 the bytes → 32-byte hash.
/// 5. Insert `evidence_chain.trace_hash = bytes(hash)` into the real map.
///
/// A verifier recomputes steps 2-4 and compares; a single flipped byte fails.
///
/// ## Opt-in guarantee
///
/// This function is **never called** from [`emit_mic2`](super::emit::emit_mic2) or [`emit_micb`].
/// Default emit paths are unmodified; an unannotated graph emits byte-identically
/// to pre-Phase-A output.
///
/// ## Panics
///
/// Panics if `graph.map` already contains any `evidence_chain.*` key (would
/// indicate a double-call; use [`remove_evidence_chain`] first if re-attaching).
// Internal v2 evidence path: still computes the legacy MIC-B trace_hash pending
// the mind-model@2 demote (RFC 0021 step 5). The `#[deprecated]` mark is for
// external callers; this in-crate use is intentional until the demote lands.
#[allow(deprecated)]
pub fn attach_evidence_chain(
    graph: &mut Graph,
    substrate: &str,
    parent: Option<[u8; 32]>,
    determinism: Determinism,
    toolchain: &str,
) {
    // Guard against double-attach.
    assert!(
        !graph
            .map
            .iter()
            .any(|(k, _)| k.starts_with("evidence_chain.")),
        "evidence_chain.* keys already present; call remove_evidence_chain first"
    );

    // Step 1: insert all keys except trace_hash.
    graph.map.insert(
        "evidence_chain.substrate",
        MapValue::String(substrate.to_owned()),
    );
    if let Some(p) = parent {
        graph
            .map
            .insert("evidence_chain.parent", MapValue::Bytes(p.to_vec()));
    }
    graph.map.insert(
        "evidence_chain.determinism",
        MapValue::String(determinism.as_str().to_owned()),
    );
    graph.map.insert(
        "evidence_chain.toolchain",
        MapValue::String(toolchain.to_owned()),
    );

    // Step 2-4: compute trace_hash via §3.2.
    let hash = compute_trace_hash(graph);

    // Step 5: insert trace_hash.
    graph
        .map
        .insert("evidence_chain.trace_hash", MapValue::Bytes(hash.to_vec()));
}

/// Remove all `evidence_chain.*` keys from `graph.map`.
///
/// Useful before re-attaching evidence (e.g., after a transformation step that
/// changes the graph).
pub fn remove_evidence_chain(graph: &mut Graph) {
    graph.map = strip_prefixes(&graph.map, &["evidence_chain.", "signature."]);
}

// ---------------------------------------------------------------------------
// §3.2 implementation detail
// ---------------------------------------------------------------------------

/// Compute the §3.2 `trace_hash`: SHA-256 of the MIC-B encoding of `graph`
/// with a MAP stripped of `signature.*` and `evidence_chain.trace_hash`.
///
/// The graph must already have all other `evidence_chain.*` keys populated.
///
/// # Legacy anchor — no `TraceHashKind` variant names it
///
/// This is the **v2 / MIC-B** `trace_hash`, anchored on the MIC-B serialization
/// of a [`Graph`]. It is NOT the canonical anchor: the shipped `trace_hash`
/// (RFC 0021, `ir::ir_trace_hash`) is `mini_sha256(&emit_mic3(ir))` over the
/// canonical mic@3 bytes. The [`TraceHashKind`] enum deliberately has only
/// [`TraceHashKind::Mic3Bytes`] and [`TraceHashKind::Mic1Text`] variants — there
/// is **no variant that labels this MIC-B hash**, so a value it produces cannot
/// be described by the verifier's kind vocabulary. Retained only for the v2
/// evidence path pending the `mind-model@2` demote (RFC 0021 step 5).
///
/// # Panics
///
/// Panics if MIC-B serialization fails. Serialization here writes into an
/// in-memory `Vec<u8>`, which is infallible, so this cannot fire on a valid
/// graph — but the panic is documented because this is a `pub` entry point.
#[deprecated(
    note = "legacy v2/MIC-B trace_hash — no TraceHashKind variant names it; the \
            canonical anchor is ir::ir_trace_hash over emit_mic3 bytes (RFC 0021). \
            Retained for the v2 evidence path pending the mind-model@2 demote."
)]
pub fn compute_trace_hash(graph: &Graph) -> [u8; 32] {
    let stripped_map = strip_keys_for_hash(&graph.map);
    let temp_graph = Graph {
        symbols: graph.symbols.clone(),
        types: graph.types.clone(),
        values: graph.values.clone(),
        output: graph.output,
        map: stripped_map,
    };
    let mut bytes: Vec<u8> = Vec::new();
    emit_micb(&temp_graph, &mut bytes).expect("emit_micb failed during trace_hash computation");
    trace_sha256(&bytes)
}

/// Build the MAP used for hashing: current MAP minus `signature.*` and
/// minus `evidence_chain.trace_hash`.  All other `evidence_chain.*` keys
/// (substrate, parent, determinism, toolchain) are retained — they are part
/// of what is attested.
fn strip_keys_for_hash(map: &Map) -> Map {
    let mut out = Map::new();
    for (k, v) in map.iter() {
        if k.starts_with("signature.") || k == "evidence_chain.trace_hash" {
            continue;
        }
        out.insert(k, v.clone());
    }
    out
}

/// Build a new MAP retaining only keys that do NOT start with any of `prefixes`.
fn strip_prefixes(map: &Map, prefixes: &[&str]) -> Map {
    let mut out = Map::new();
    for (k, v) in map.iter() {
        if prefixes.iter().any(|p| k.starts_with(p)) {
            continue;
        }
        out.insert(k, v.clone());
    }
    out
}

// ---------------------------------------------------------------------------
// §3.2 / §4 verification (Phase B core)
// ---------------------------------------------------------------------------

/// Which canonical serialization the stored `trace_hash` was computed over.
///
/// Recorded **in-band** in the MAP epilogue (`evidence_chain.trace_hash_kind`)
/// so an evidence artifact is self-describing about its anchor — an old artifact
/// read by a new verifier no longer has to guess. The mic@3 reader requires the
/// key; [`TraceHashKind::default`] serves only the mic@2.1 graph path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceHashKind {
    /// `trace_hash = SHA-256(canonical mic@3 bytes)` — the current anchor
    /// (`ir_trace_hash`), in use for every artifact emitted since 2026-05-31.
    Mic3Bytes,
    /// `trace_hash = SHA-256(canonical mic@1 text)` — the legacy anchor in use
    /// before 2026-05-31. Retained so a verifier can recognise (and report) a
    /// legacy artifact that explicitly tags itself as mic@1-text-anchored.
    Mic1Text,
}

impl TraceHashKind {
    /// Wire string carried in `evidence_chain.trace_hash_kind`.
    pub fn as_str(self) -> &'static str {
        match self {
            TraceHashKind::Mic3Bytes => "mic3-bytes",
            TraceHashKind::Mic1Text => "mic1-text",
        }
    }

    /// Parse the wire string, or `None` if unrecognised.
    // Intentionally fallible-as-`Option` (not the `FromStr` trait, which would
    // force a `Result` + `Err` type for a closed two-variant wire enum).
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "mic3-bytes" => Some(TraceHashKind::Mic3Bytes),
            "mic1-text" => Some(TraceHashKind::Mic1Text),
            _ => None,
        }
    }
}

impl Default for TraceHashKind {
    /// Kind reported by the mic@2.1 graph path, which never carried the key.
    ///
    /// The anchor was re-pointed from mic@1 text to mic@3 bytes on 2026-05-31,
    /// and every artifact emitted since then uses mic@3. The mic@3 reader does
    /// NOT apply this default: it refuses an evidence artifact without the key
    /// (`EvidenceError::MissingKey`). Every release since v0.8.0 writes it, and
    /// the only earlier evidence emitter (v0.7.1) wrote wire 0x01, which the
    /// canonical-form gate of `mindc verify` already refuses.
    fn default() -> Self {
        TraceHashKind::Mic3Bytes
    }
}

/// The decoded, validated contents of an artifact's `evidence_chain` block —
/// the reusable core a `mindc verify --evidence` CLI (RFC 0016 Phase B) wraps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvidenceReport {
    /// RFC 0014 substrate tier id (`evidence_chain.substrate`).
    pub substrate: String,
    /// Declared determinism (`evidence_chain.determinism`).
    pub determinism: Determinism,
    /// Toolchain version string (`evidence_chain.toolchain`).
    pub toolchain: String,
    /// Predecessor `trace_hash`, or `None` for a root artifact (§4).
    pub parent: Option<[u8; 32]>,
    /// The stored `trace_hash` exactly as carried in the MAP.
    pub trace_hash: [u8; 32],
    /// Which serialization the `trace_hash` anchors on, read from the in-band
    /// `evidence_chain.trace_hash_kind` key (required on the mic@3 reader; the
    /// mic@2.1 graph path, which never wrote it, uses [`TraceHashKind::default`]).
    pub trace_hash_kind: TraceHashKind,
    /// `true` iff a §3.2 recomputation reproduces `trace_hash` (i.e. the
    /// artifact has not been tampered with). The whole point of the chain.
    pub trace_hash_valid: bool,
    /// Strict-FP contract mode, re-derived from the re-parsed body next to
    /// `trace_hash_valid` (so it is bound to the same bytes the hash attests).
    /// `Unknown` on a MAP-only decode path that never re-parsed the body — we
    /// never claim strict without scanning. See [`crate::ir::FpMode`].
    pub fp_mode: crate::ir::FpMode,
}

impl EvidenceReport {
    /// A root artifact has no parent (§4).
    pub fn is_root(&self) -> bool {
        self.parent.is_none()
    }
}

/// Why an `evidence_chain` block failed to decode for verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvidenceError {
    /// No `evidence_chain.*` keys are present — the artifact is unattested.
    Missing,
    /// A required key is absent (substrate / determinism / toolchain / trace_hash;
    /// on the mic@3 reader also schema / trace_hash_kind).
    MissingKey(&'static str),
    /// A key has the wrong MAP value type, or a bytes field is not 32 bytes.
    Malformed(&'static str),
    /// `determinism` is neither `"deterministic"` nor `"nondeterministic"`.
    UnknownDeterminism(String),
    /// `trace_hash_kind` names an anchor this verifier does not recompute
    /// (`mic1-text`): recognised and reported by name, never trusted.
    UnverifiableAnchor(TraceHashKind),
    /// An application entry of an evidence artifact that no emitter writes
    /// (empty, undotted or reserved key, or a non-string value).
    BadApplicationKey(String),
}

fn map_get<'a>(map: &'a Map, key: &str) -> Option<&'a MapValue> {
    map.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
}

/// Verify the §3.2 self-reference of `graph`'s `evidence_chain` block and
/// decode it into an [`EvidenceReport`]. Recomputes `trace_hash` over the
/// canonical MIC-B bytes (MAP minus `signature.*` and the stored `trace_hash`)
/// and records whether it matches — a single flipped byte anywhere in the
/// attested graph flips `trace_hash_valid` to `false`.
///
/// This is the verifier core. Signature checks (§6) are layered on top by the
/// CLI. The chain *walk* (resolving each `parent` back-link against an artifact
/// store and re-verifying it) is NOT yet implemented: `parent` is decoded and
/// printed but is currently unauthenticated and unenforced — a forged or absent
/// `parent` does not affect `trace_hash_valid` or the exit code.
// deferred: cross-artifact lineage verification — would resolve each `parent`
// hash against an artifact store and re-verify the ancestor, rejecting a
// broken/forged back-link. Stubbed because single-artifact `verify` has no
// ancestor store to resolve against. upgrade path: a `mindc verify --chain
// <dir>` mode that walks `parent` links across the store.
#[allow(deprecated)] // in-crate v2 evidence path; see attach_evidence_chain.
pub fn verify_evidence_chain(graph: &Graph) -> Result<EvidenceReport, EvidenceError> {
    // An artifact with no evidence_chain.* keys is unattested, not invalid.
    let has_any = graph
        .map
        .iter()
        .any(|(k, _)| k.starts_with("evidence_chain."));
    if !has_any {
        return Err(EvidenceError::Missing);
    }

    let substrate = match map_get(&graph.map, "evidence_chain.substrate") {
        Some(MapValue::String(s)) => s.clone(),
        Some(_) => return Err(EvidenceError::Malformed("evidence_chain.substrate")),
        None => return Err(EvidenceError::MissingKey("evidence_chain.substrate")),
    };

    let toolchain = match map_get(&graph.map, "evidence_chain.toolchain") {
        Some(MapValue::String(s)) => s.clone(),
        Some(_) => return Err(EvidenceError::Malformed("evidence_chain.toolchain")),
        None => return Err(EvidenceError::MissingKey("evidence_chain.toolchain")),
    };

    let determinism = match map_get(&graph.map, "evidence_chain.determinism") {
        Some(MapValue::String(s)) => match s.as_str() {
            "deterministic" => Determinism::Deterministic,
            "nondeterministic" => Determinism::Nondeterministic,
            other => return Err(EvidenceError::UnknownDeterminism(other.to_owned())),
        },
        Some(_) => return Err(EvidenceError::Malformed("evidence_chain.determinism")),
        None => return Err(EvidenceError::MissingKey("evidence_chain.determinism")),
    };

    // parent is optional (root has none).
    let parent = match map_get(&graph.map, "evidence_chain.parent") {
        Some(MapValue::Bytes(b)) => {
            let arr: [u8; 32] = b
                .clone()
                .try_into()
                .map_err(|_| EvidenceError::Malformed("evidence_chain.parent"))?;
            Some(arr)
        }
        Some(_) => return Err(EvidenceError::Malformed("evidence_chain.parent")),
        None => None,
    };

    let trace_hash: [u8; 32] = match map_get(&graph.map, "evidence_chain.trace_hash") {
        Some(MapValue::Bytes(b)) => b
            .clone()
            .try_into()
            .map_err(|_| EvidenceError::Malformed("evidence_chain.trace_hash"))?,
        Some(_) => return Err(EvidenceError::Malformed("evidence_chain.trace_hash")),
        None => return Err(EvidenceError::MissingKey("evidence_chain.trace_hash")),
    };

    // §3.2: recompute over the MAP-stripped canonical bytes and compare.
    let recomputed = compute_trace_hash(graph);
    let trace_hash_valid = recomputed == trace_hash;

    // The mic@2.1 MAP verifier recomputes over MIC-B bytes; it has never carried
    // a `trace_hash_kind` key, so it reports the back-compat default.
    let trace_hash_kind = match map_get(&graph.map, "evidence_chain.trace_hash_kind") {
        Some(MapValue::String(s)) => TraceHashKind::from_str(s)
            .ok_or(EvidenceError::Malformed("evidence_chain.trace_hash_kind"))?,
        Some(_) => return Err(EvidenceError::Malformed("evidence_chain.trace_hash_kind")),
        None => TraceHashKind::default(),
    };

    Ok(EvidenceReport {
        substrate,
        determinism,
        toolchain,
        parent,
        trace_hash,
        trace_hash_kind,
        trace_hash_valid,
        // MAP-only decode: no re-parsed IRModule here, so the strict-FP property
        // cannot be checked. Report Unknown (fail-closed) rather than assume it.
        fp_mode: crate::ir::FpMode::Unknown,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(deprecated)] // tests exercise the legacy v2 compute_trace_hash directly.
#[path = "evidence_tests.rs"]
mod tests;
