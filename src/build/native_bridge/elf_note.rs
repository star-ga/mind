// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The MIND notes of a native ELF, for `mindc inspect` and for the bridge's trace-note compare.

/// The MIND notes of a native ELF: PT_NOTE entries named `MIND` with a 32-byte descriptor, as
/// `(type, descriptor)` in image order (type 1: sha256 of the seeded mic@3 module; type 2: the
/// source note). `Err` names the first broken rule: a truncated header, a wrong size, a repeated
/// type, or no MIND note. Every offset is checked, so a crafted header never panics.
pub fn mind_notes_of_elf(elf: &[u8]) -> Result<Vec<(u32, [u8; 32])>, String> {
    let mut found: Vec<(u32, [u8; 32])> = Vec::new();
    for (name, kind, desc) in notes_of_elf(elf)? {
        if name != b"MIND\0" {
            continue;
        }
        let digest = <[u8; 32]>::try_from(desc).ok();
        let new = digest.filter(|_| !found.iter().any(|(t, _)| *t == kind));
        found.push((
            kind,
            new.ok_or_else(|| {
                let size = desc.len();
                format!("malformed MIND note (type {kind}, descsz {size}, or a repeated type)")
            })?,
        ));
    }
    if found.is_empty() {
        return Err("no MIND note in any PT_NOTE segment".to_string());
    }
    Ok(found)
}

/// The name of the note of the std modules that joined a build (`std_parts::evidence`).
pub const STD_NOTE: &[u8] = b"MIND.std\0";

/// The text of that note, a line for the program and one for each module. `None` when there is none.
pub fn std_note_of_elf(elf: &[u8]) -> Option<&str> {
    let mut notes = notes_of_elf(elf).ok()?.into_iter();
    let (_, _, text) = notes.find(|(name, kind, _)| *name == STD_NOTE && *kind == 1)?;
    std::str::from_utf8(text).ok()
}

/// The name, the type and the descriptor of a note.
type Note<'e> = (&'e [u8], u32, &'e [u8]);

/// Each note of the PT_NOTE segments, in image order.
fn notes_of_elf(elf: &[u8]) -> Result<Vec<Note<'_>>, String> {
    let bad = || "program header table runs past the image".to_string();
    let int = |at: usize, n: usize| {
        let b = elf.get(at..at.checked_add(n)?)?;
        Some(b.iter().rev().fold(0u64, |v, x| v << 8 | u64::from(*x)) as usize)
    };
    if elf.get(4..6) != Some(&[2, 1]) {
        return Err("not a little-endian ELF64 image".to_string());
    }
    let (phoff, phentsize) = (int(0x20, 8).ok_or_else(bad)?, int(0x36, 2).ok_or_else(bad)?);
    let mut found = Vec::new();
    // Segments that do not overlap hold at most `len / 12` note entries. More is
    // refused: 65,535 headers on one segment read that segment 65,535 times.
    let mut budget = elf.len() / 12;
    for i in 0..int(0x38, 2).ok_or_else(bad)? {
        let ph = i
            .checked_mul(phentsize)
            .and_then(|o| phoff.checked_add(o))
            .ok_or_else(bad)?;
        if int(ph, 4).ok_or_else(bad)? != 4 {
            continue;
        }
        let field = |k: usize| ph.checked_add(k).and_then(|at| int(at, 8)).ok_or_else(bad);
        let (off, size) = (field(8)?, field(32)?);
        let seg = off.checked_add(size).and_then(|end| elf.get(off..end));
        let mut rest = seg.ok_or("a PT_NOTE segment runs past the image")?;
        while rest.len() >= 12 {
            budget = budget.checked_sub(1).ok_or("PT_NOTE segments overlap")?;
            let word = |k: usize| u32::from_le_bytes(rest[k..k + 4].try_into().unwrap());
            let (namesz, descsz, kind) = (word(0) as usize, word(4) as usize, word(8));
            let desc_at = namesz
                .checked_next_multiple_of(4)
                .and_then(|n| n.checked_add(12));
            let next = desc_at.and_then(|d| d.checked_add(descsz.checked_next_multiple_of(4)?));
            let Some((desc_at, next)) = desc_at.zip(next).filter(|(_, n)| *n <= rest.len()) else {
                return Err("a note entry runs past its PT_NOTE segment".to_string());
            };
            found.push((
                &rest[12..12 + namesz],
                kind,
                &rest[desc_at..desc_at + descsz],
            ));
            rest = &rest[next..];
        }
    }
    Ok(found)
}

/// The provenance note of `elf`: the first MIND note of type 1 (the trace hash) or type 2 (the
/// source sha256, when the compiler could not compute the trace hash). `None` when there is none.
pub fn provenance_note_of_elf(elf: &[u8]) -> Option<(u32, [u8; 32])> {
    let notes = mind_notes_of_elf(elf).ok()?;
    notes.into_iter().find(|(kind, _)| matches!(kind, 1 | 2))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A minimal ELF64-LE image with one PT_NOTE segment holding `notes`.
    pub(in crate::build::native_bridge) fn elf_with_notes(
        notes: &[(u32, &[u8], &[u8])],
    ) -> Vec<u8> {
        let mut seg = Vec::new();
        for (kind, name, desc) in notes {
            seg.extend((name.len() as u32).to_le_bytes());
            seg.extend((desc.len() as u32).to_le_bytes());
            seg.extend(kind.to_le_bytes());
            seg.extend(*name);
            seg.resize(seg.len().next_multiple_of(4), 0);
            seg.extend(*desc);
            seg.resize(seg.len().next_multiple_of(4), 0);
        }
        let mut elf = vec![0u8; 64 + 56];
        elf[..4].copy_from_slice(b"\x7fELF");
        elf[4..6].copy_from_slice(&[2, 1]);
        elf[0x20..0x28].copy_from_slice(&64u64.to_le_bytes());
        elf[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        elf[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes());
        elf[64..68].copy_from_slice(&4u32.to_le_bytes());
        elf[72..80].copy_from_slice(&120u64.to_le_bytes());
        elf[96..104].copy_from_slice(&(seg.len() as u64).to_le_bytes());
        elf.extend(seg);
        elf
    }

    #[test]
    fn reads_the_trace_and_source_notes() {
        let elf = elf_with_notes(&[(1, b"MIND\0", &[7; 32]), (2, b"MIND\0", &[9; 32])]);
        let notes = mind_notes_of_elf(&elf).expect("two notes");
        assert_eq!(notes, vec![(1, [7; 32]), (2, [9; 32])]);
        assert_eq!(provenance_note_of_elf(&elf), Some((1, [7; 32])));
        let elf = elf_with_notes(&[(2, b"MIND\0", &[9; 32])]);
        assert_eq!(provenance_note_of_elf(&elf), Some((2, [9; 32])));
    }

    #[test]
    fn a_repeated_or_short_note_is_refused() {
        let elf = elf_with_notes(&[(1, b"MIND\0", &[7; 32]), (1, b"MIND\0", &[8; 32])]);
        assert!(mind_notes_of_elf(&elf).is_err());
        let elf = elf_with_notes(&[(1, b"MIND\0", &[7; 16])]);
        assert!(mind_notes_of_elf(&elf).is_err());
        assert_eq!(provenance_note_of_elf(&elf), None);
    }

    #[test]
    fn crafted_sizes_give_an_error_not_a_panic() {
        let mut elf = elf_with_notes(&[(1, b"MIND\0", &[7; 32])]);
        // namesz = u32::MAX: the name end overflows a 32-bit sum on a wrapped index.
        elf[120..124].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(mind_notes_of_elf(&elf).is_err());
        let mut elf = elf_with_notes(&[(1, b"MIND\0", &[7; 32])]);
        elf[0x20..0x28].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(mind_notes_of_elf(&elf).is_err());
        let mut elf = elf_with_notes(&[(1, b"MIND\0", &[7; 32])]);
        elf[72..80].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(mind_notes_of_elf(&elf).is_err());
    }

    #[test]
    fn a_drain_anchor_has_no_trace_note() {
        let mut anchor = b"\x7fELF".to_vec();
        anchor.resize(397, 0);
        assert_eq!(provenance_note_of_elf(&anchor), None);
    }
}
