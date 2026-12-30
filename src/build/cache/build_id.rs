// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");

//! The build ID of the running program: the hash of its content that the linker wrote into it (the
//! note `NT_GNU_BUILD_ID`; `build.rs` asks for it). It is read from the memory of this process, so
//! what stands at the place of the program now does not matter, and no file is opened.

/// The build ID as hex, or `None` for a program with none.
#[cfg(target_os = "linux")]
pub(super) fn own() -> Option<String> {
    use std::ffi::{c_int, c_void};
    use std::slice::from_raw_parts;

    /// The first object that the loader names is the program itself: the walk ends there.
    unsafe extern "C" fn first(of: *mut libc::dl_phdr_info, _: usize, id: *mut c_void) -> c_int {
        // SAFETY: the loader gives a valid object, and `id` is the `Option` of `own`.
        let (of, id) = unsafe { (&*of, &mut *id.cast::<Option<String>>()) };
        // SAFETY: the loader maps the headers that it names.
        let headers = unsafe { from_raw_parts(of.dlpi_phdr, usize::from(of.dlpi_phnum)) };
        *id = headers
            .iter()
            .filter(|header| header.p_type == libc::PT_NOTE)
            .find_map(|header| {
                let at = (of.dlpi_addr + header.p_vaddr) as *const u8;
                // SAFETY: a segment with notes is a part of a segment that is loaded to be read.
                let notes = unsafe { from_raw_parts(at, header.p_memsz as usize) };
                in_notes(notes, header.p_align as usize)
            });
        1
    }

    let mut id: Option<String> = None;
    // SAFETY: `first` takes the pointer for what it is, and the call ends before `id` does.
    unsafe { libc::dl_iterate_phdr(Some(first), std::ptr::from_mut(&mut id).cast()) };
    id
}

#[cfg(not(target_os = "linux"))]
pub(super) fn own() -> Option<String> {
    None
}

/// The build ID in a segment of notes. Each note has the sizes of its name and of its content, its
/// kind, the name and the content; the last two start at a multiple of `align`.
#[cfg(any(target_os = "linux", test))]
fn in_notes(mut notes: &[u8], align: usize) -> Option<String> {
    const HEAD: usize = 12;
    const BUILD_ID: usize = 3;
    let align = align.max(4);
    loop {
        let word = |at: usize| {
            let bytes = notes.get(at..at + 4)?.try_into().ok()?;
            usize::try_from(u32::from_ne_bytes(bytes)).ok()
        };
        let (name_size, size, kind) = (word(0)?, word(4)?, word(8)?);
        let name = notes.get(HEAD..HEAD.checked_add(name_size)?)?;
        let start = (HEAD + name_size).checked_next_multiple_of(align)?;
        let end = start.checked_add(size)?;
        let content = notes.get(start..end)?;
        if kind == BUILD_ID && name == b"GNU\0" && !content.is_empty() {
            return Some(super::sha::hex(content));
        }
        notes = notes.get(end.checked_next_multiple_of(align)?..)?;
    }
}

#[cfg(test)]
mod tests {
    use super::in_notes;

    fn note(name: &[u8], kind: u32, content: &[u8], align: usize) -> Vec<u8> {
        let sizes = [name.len(), content.len()].map(|n| u32::try_from(n).unwrap().to_ne_bytes());
        let mut bytes = [sizes.concat(), kind.to_ne_bytes().to_vec(), name.to_vec()].concat();
        bytes.resize(bytes.len().next_multiple_of(align), 0);
        bytes.extend(content);
        bytes.resize(bytes.len().next_multiple_of(align), 0);
        bytes
    }

    #[test]
    fn the_id_is_found_behind_other_notes() {
        for align in [4, 8] {
            let id = note(b"GNU\0", 3, &[0xab, 0x01, 0xff], align);
            let others = [
                note(b"GNU\0", 1, &[0; 16], align),
                note(b"Other\0", 3, &[7; 5], align),
            ];
            let all = [others.concat(), id].concat();
            assert_eq!(in_notes(&all, align).as_deref(), Some("ab01ff"), "{align}");
            assert_eq!(in_notes(&others.concat(), align), None, "{align}: no id");
        }
    }

    #[test]
    fn a_note_that_is_cut_or_empty_gives_none() {
        let id = note(b"GNU\0", 3, &[1; 20], 4);
        assert!(in_notes(&id, 4).is_some(), "the control");
        for end in 0..id.len() {
            assert_eq!(in_notes(&id[..end], 4), None, "{end}");
        }
        assert_eq!(in_notes(&note(b"GNU\0", 3, &[], 4), 4), None);
        assert_eq!(in_notes(&[0xff; 64], 4), None, "sizes past the end");
    }
}
