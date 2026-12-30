// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Entry-point checks on the frozen compiler's emitted x86-64 executable: the
//! no-`main` library stub is refused, and `fn main(argc, argv)` is admitted only
//! when the entry binds both parameters to the process arguments (W4b).
//!
//! Both checks inspect the PROGRAM entry. In front of it a compiler places the
//! start, which reserves the heap and the stack, and may place its allocator
//! runtime (an explicit layout or the default layout), which records the allocator
//! entry points and jumps to the program entry. The checks step over exactly these
//! two recognised pieces (`program_entry_va`).

use crate::build::native_image::{ARENA_ADDR, NativeLayout};

/// The frozen compiler's synthesized no-`main` entry:
/// `xor edi,edi ; mov eax,60 ; syscall` (`main.mind::nb_synth_entry`).
pub(super) const NO_MAIN_ENTRY_STUB: [u8; 9] =
    [0x31, 0xFF, 0xB8, 0x3C, 0x00, 0x00, 0x00, 0x0F, 0x05];

/// Refuse an x86-64 executable whose entry point is the no-`main` stub, or whose
/// entry cannot be located in a loaded segment.
///
/// Scoped to `EM_X86_64` images because that is the only machine the frozen
/// compiler emits; the host-native transport fixture used on other CI hosts
/// writes a fixed `\x7fELF` + zeros anchor (machine 0) that carries no code.
pub(super) fn check_entry_is_not_no_main_stub(
    elf: &[u8],
    layout: Option<&NativeLayout>,
) -> Result<(), String> {
    match entry_code(elf, NO_MAIN_ENTRY_STUB.len(), layout)? {
        Some(code) if code == NO_MAIN_ENTRY_STUB => Err(
            "the frozen compiler emitted its no-`main` library entry stub \
                    (`exit(0)`), so it did not see the admitted `main`"
                .to_string(),
        ),
        _ => Ok(()),
    }
}

/// W4b: the entry prologue that binds `fn main(argc, argv)` to the process
/// arguments (`main.mind::nb_emit_main_params`): `mov rdi,[rsp] ; lea
/// rsi,[rsp+8]`, emitted before the entry switches to its own stack.
const MAIN_PARAMS_BINDING: [u8; 9] = [0x48, 0x8B, 0x3C, 0x24, 0x48, 0x8D, 0x74, 0x24, 0x08];

/// The 34-byte argc/argv capture (`main.mind::nb_emit_argv_capture`) that an
/// entry whose program calls `__mind_argc`/`__mind_argv` carries ahead of the
/// binding; it starts `mov rax,[rsp] ; movabs rcx,..`.
const ARGV_CAPTURE_PREFIX: [u8; 6] = [0x48, 0x8B, 0x04, 0x24, 0x48, 0xB9];
const ARGV_CAPTURE_LEN: usize = 34;

/// Refuse an artifact for `fn main(argc: i64, argv: i64)` whose entry does not
/// bind the parameters to the process arguments. A compiler seed that predates
/// W4b emits no binding, and its artifact would run `main` with argc = argv = 0;
/// this check turns that into a refusal, so the shape is admitted exactly when
/// the compiler in use binds it.
pub(super) fn check_entry_binds_main_params(
    elf: &[u8],
    layout: Option<&NativeLayout>,
) -> Result<(), String> {
    let want = ARGV_CAPTURE_LEN + MAIN_PARAMS_BINDING.len();
    let Some(code) = entry_code(elf, MAIN_PARAMS_BINDING.len(), layout)? else {
        return Ok(());
    };
    if code == MAIN_PARAMS_BINDING {
        return Ok(());
    }
    if code.starts_with(&ARGV_CAPTURE_PREFIX)
        && entry_code(elf, want, layout)?
            .is_some_and(|after| after[ARGV_CAPTURE_LEN..] == MAIN_PARAMS_BINDING)
    {
        return Ok(());
    }
    Err(
        "the native compiler in use does not bind `main`'s parameters to the process \
         arguments (its entry lacks the argc/argv binding), so the program would run with \
         argc = argv = 0"
            .to_string(),
    )
}

/// The allocator runtime prefix that a compiler emits in front of the program of an
/// image that carries the runtime (`main.mind::nb_rt_blob_p1`, `nb_alloc_cap.mind`,
/// assembly `testdata/native_alloc_bounded/rt/alloc_rt.s`, label `prefix`), as shapes
/// like [`START`]:
///
/// ```text
/// mov edi,ST+536 | movabs rdi,ST ; add rdi,536
/// lea rax,[rip+d] ; stosq ; add rax,n ; stosq ; add rax,n ; stosq
/// lea rax,[rip+d] ; mov [rdi+n],rax    (each entry more that the form has)
/// jmp rt_end
/// ```
///
/// It writes the addresses of the entries behind the layout's state page (ST) and
/// touches no stack; `rt_end` is the program entry.
const RT_OPEN: [&str; 2] = ["bf........", "48bf................ 4881c718020000"];
const RT_ENTRY: [&str; 5] = [
    "488d05........",
    "48ab",
    "4883c0..",
    "4805........",
    "488947..",
];
const RT_JUMP: &str = "e9........";
const RT_SLOTS: u64 = 536;

/// The start (`main.mind::nb_rt_prefix`, part `nb_start.mind`, assembly
/// `testdata/native_alloc_bounded/rt/start_rt.s`) in hex, `..` for an operand. It
/// falls into the code behind it and leaves rsp as the system gave it.
const START: &str = "bf00000001 48be................ 31d2 4531c9 41ba22401000 6a0958 0f05 4839f8 75.. \
     bf........ 48be................ b203 6a0a58 0f05 85c0 75.. 4881ee........ b210 b01c 0f05 \
     bf00000001 be00100000 b203 6a0a58 0f05 85c0 75..";
/// Behind it: the state page is opened (the free-list runtime), or one or two words
/// of the bump allocator are written.
const START_MORE: [&str; 2] = [
    "bf........ b00a 0f05 85c0 75..",
    "488d05........ 48a3................",
];

/// The length of `shape` when `code` begins with it.
fn begins_with(code: &[u8], shape: &str) -> Option<usize> {
    let hex: Vec<u8> = shape.bytes().filter(|b| *b != b' ').collect();
    let fits = |(want, got): (&[u8], &u8)| want == b".." || want == format!("{got:02x}").as_bytes();
    let len = hex.len() / 2;
    (code.len() >= len && hex.chunks(2).zip(code).all(fits)).then_some(len)
}

/// The x86-64 executable's ELF entry address and its loaded segments.
struct Image<'a> {
    elf: &'a [u8],
    entry: u64,
    /// `(file offset, vaddr, filesz)` of every PT_LOAD, in header order.
    loads: Vec<(u64, u64, u64)>,
}

impl<'a> Image<'a> {
    /// `None` for any machine but x86-64 (see `entry_code`).
    fn parse(elf: &'a [u8]) -> Result<Option<Image<'a>>, String> {
        const EM_X86_64: u16 = 62;
        const PT_LOAD: u32 = 1;
        let u16_at = |o: usize| elf.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
        let u32_at = |o: usize| {
            elf.get(o..o + 4)
                .map(|b| u32::from_le_bytes(b.try_into().expect("4-byte slice")))
        };
        let u64_at = |o: usize| {
            elf.get(o..o + 8)
                .map(|b| u64::from_le_bytes(b.try_into().expect("8-byte slice")))
        };
        if u16_at(18) != Some(EM_X86_64) {
            return Ok(None);
        }
        let entry = u64_at(24).ok_or_else(malformed)?;
        let phoff = u64_at(32).ok_or_else(malformed)? as usize;
        let phentsize = u16_at(54).ok_or_else(malformed)? as usize;
        let phnum = u16_at(56).ok_or_else(malformed)? as usize;
        let mut loads = Vec::new();
        for i in 0..phnum {
            let ph = phoff.saturating_add(i.saturating_mul(phentsize));
            if u32_at(ph) != Some(PT_LOAD) {
                continue;
            }
            let (Some(off), Some(vaddr), Some(filesz)) =
                (u64_at(ph + 8), u64_at(ph + 16), u64_at(ph + 32))
            else {
                return Err(malformed());
            };
            loads.push((off, vaddr, filesz));
        }
        Ok(Some(Image { elf, entry, loads }))
    }

    /// `len` file-backed bytes at `va`, all inside the FIRST loaded segment
    /// that contains `va` (the historical lookup order).
    fn code_at(&self, va: u64, len: usize) -> Result<&'a [u8], String> {
        for &(off, vaddr, filesz) in &self.loads {
            if va < vaddr || va - vaddr >= filesz {
                continue;
            }
            let at = off.saturating_add(va - vaddr) as usize;
            return self.elf.get(at..at + len).ok_or_else(malformed);
        }
        Err(malformed())
    }

    /// The bytes from `va` to the end of its segment, none outside of every segment.
    fn rest(&self, va: u64) -> &'a [u8] {
        let load = self.loads.iter().find(|l| va >= l.1 && va - l.1 < l.2);
        load.and_then(|&(off, vaddr, size)| {
            self.elf
                .get((off + va - vaddr) as usize..(off + size) as usize)
        })
        .unwrap_or_default()
    }

    /// The address behind the start; the ELF entry when no start stands there.
    fn behind_start(&self) -> u64 {
        let Some(len) = begins_with(self.rest(self.entry), START) else {
            return self.entry;
        };
        let mut va = self.entry + len as u64;
        let more = |va| {
            START_MORE
                .iter()
                .find_map(|m| begins_with(self.rest(va), m))
        };
        while let Some(len) = more(va) {
            va += len as u64;
        }
        va
    }

    /// The address the program's own entry code starts at. Behind the start (if any),
    /// the allocator runtime prefix for THIS layout's state page (`None` is the
    /// default layout) is followed through its final `jmp`; any other entry is
    /// checked as is, so a seed that predates the runtime, or a prefix built
    /// for a different state page, is never skipped over.
    fn program_entry_va(&self, layout: Option<&NativeLayout>) -> Result<u64, String> {
        let entry = self.behind_start();
        let code = self.rest(entry);
        // The default layout's arena is 1 GiB (`main.mind::nb_arena_bytes_default`).
        let arena = layout.map_or(1 << 30, |l| l.arena_bytes);
        let slots = ARENA_ADDR + arena - 4096 + RT_SLOTS;
        let (names, mut len) = if let Some(len) = begins_with(code, RT_OPEN[0]) {
            let word = code[1..5].try_into().expect("4-byte slice");
            (u64::from(u32::from_le_bytes(word)), len)
        } else if let Some(len) = begins_with(code, RT_OPEN[1]) {
            let word = code[2..10].try_into().expect("8-byte slice");
            (u64::from_le_bytes(word).saturating_add(RT_SLOTS), len)
        } else {
            return Ok(entry);
        };
        let entries = |at: usize| RT_ENTRY.iter().find_map(|e| begins_with(&code[at..], e));
        while let Some(more) = entries(len) {
            len += more;
        }
        if names != slots || begins_with(&code[len..], RT_JUMP).is_none() {
            return Ok(entry);
        }
        let rel = i32::from_le_bytes(code[len + 1..len + 5].try_into().expect("4-byte slice"));
        let next = entry + len as u64 + 5;
        // The runtime jumps FORWARD over itself; anything else is not the
        // recognised prefix and is refused rather than followed.
        if rel < 0 {
            return Err("the runtime prefix does not jump forward to the \
                        program entry"
                .to_string());
        }
        Ok(next + rel as u64)
    }
}

fn malformed() -> String {
    "the emitted ELF's entry point lies in no loaded segment".to_string()
}

/// The first `len` code bytes at an x86-64 executable's PROGRAM entry. `None`
/// for any other machine: the frozen compiler emits only `EM_X86_64`, and the
/// host-native transport fixture used on other CI hosts writes a fixed
/// `\x7fELF` + zeros anchor (machine 0) that carries no code.
fn entry_code<'a>(
    elf: &'a [u8],
    len: usize,
    layout: Option<&NativeLayout>,
) -> Result<Option<&'a [u8]>, String> {
    let Some(image) = Image::parse(elf)? else {
        return Ok(None);
    };
    let va = image.program_entry_va(layout)?;
    image.code_at(va, len).map(Some)
}

#[cfg(test)]
mod entry_stub_tests {
    use super::{
        MAIN_PARAMS_BINDING, NO_MAIN_ENTRY_STUB, START, START_MORE, check_entry_binds_main_params,
        check_entry_is_not_no_main_stub,
    };

    /// A minimal ELF64 x86-64 image: one PT_LOAD at file 0 / vaddr 0x400000,
    /// entry 0x400078 (file offset 120, right after the header and one phdr).
    fn elf_with_entry_code(machine: u16, code: &[u8]) -> Vec<u8> {
        let mut b = vec![0u8; 120];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[18..20].copy_from_slice(&machine.to_le_bytes());
        b[24..32].copy_from_slice(&0x400078u64.to_le_bytes());
        b[32..40].copy_from_slice(&64u64.to_le_bytes());
        b[54..56].copy_from_slice(&56u16.to_le_bytes());
        b[56..58].copy_from_slice(&1u16.to_le_bytes());
        b[64..68].copy_from_slice(&1u32.to_le_bytes());
        b[64 + 16..64 + 24].copy_from_slice(&0x400000u64.to_le_bytes());
        b.extend_from_slice(code);
        b.resize(400, 0);
        let len = b.len() as u64;
        b[64 + 32..64 + 40].copy_from_slice(&len.to_le_bytes());
        b
    }

    #[test]
    fn the_no_main_stub_at_the_entry_is_refused() {
        let elf = elf_with_entry_code(62, &NO_MAIN_ENTRY_STUB);
        assert!(check_entry_is_not_no_main_stub(&elf, None).is_err());
    }

    #[test]
    fn a_real_main_prologue_at_the_entry_is_admitted() {
        // movabs rsp, STACK_TOP -- the first bytes of every frozen `main`.
        let elf = elf_with_entry_code(62, &[0x48, 0xBC, 0xF8, 0x0F, 0x00, 0x41, 0x01, 0, 0]);
        assert_eq!(check_entry_is_not_no_main_stub(&elf, None), Ok(()));
    }

    #[test]
    fn an_entry_outside_every_segment_is_refused() {
        let mut elf = elf_with_entry_code(62, &NO_MAIN_ENTRY_STUB);
        elf[24..32].copy_from_slice(&0x900000u64.to_le_bytes());
        assert!(check_entry_is_not_no_main_stub(&elf, None).is_err());
    }

    #[test]
    fn a_non_x86_64_transport_anchor_is_not_inspected() {
        let mut anchor = b"\x7fELF".to_vec();
        anchor.resize(397, 0);
        assert_eq!(check_entry_is_not_no_main_stub(&anchor, None), Ok(()));
        assert_eq!(check_entry_binds_main_params(&anchor, None), Ok(()));
    }

    /// `movabs rsp, STACK_TOP-8` -- what follows the prefix of every entry.
    const STACK_SWITCH: [u8; 10] = [0x48, 0xBC, 0xF8, 0x0F, 0x00, 0x41, 0x01, 0, 0, 0];

    #[test]
    fn an_entry_that_binds_argc_argv_is_admitted() {
        let mut code = MAIN_PARAMS_BINDING.to_vec();
        code.extend_from_slice(&STACK_SWITCH);
        assert_eq!(
            check_entry_binds_main_params(&elf_with_entry_code(62, &code), None),
            Ok(())
        );
    }

    #[test]
    fn an_entry_with_the_argv_capture_then_the_binding_is_admitted() {
        // nb_emit_argv_capture (34 bytes) ahead of the binding.
        let mut code = vec![0x48, 0x8B, 0x04, 0x24, 0x48, 0xB9];
        code.extend_from_slice(&[0x00, 0x00, 0x00, 0x40, 0, 0, 0, 0]);
        code.extend_from_slice(&[0x48, 0x89, 0x41, 0x08, 0x48, 0x8D, 0x44, 0x24, 0x08]);
        code.extend_from_slice(&[0x48, 0x89, 0x41, 0x10, 0x48, 0xC7, 0x01, 0x10, 0, 0, 0]);
        assert_eq!(code.len(), 34);
        code.extend_from_slice(&MAIN_PARAMS_BINDING);
        code.extend_from_slice(&STACK_SWITCH);
        assert_eq!(
            check_entry_binds_main_params(&elf_with_entry_code(62, &code), None),
            Ok(())
        );
    }

    #[test]
    fn an_entry_without_the_binding_is_refused() {
        // A pre-W4b seed: the stack switch comes first, nothing loads rdi/rsi.
        assert!(
            check_entry_binds_main_params(&elf_with_entry_code(62, &STACK_SWITCH), None).is_err()
        );
        // The argv capture alone does not bind the parameters either.
        let mut code = vec![0x48, 0x8B, 0x04, 0x24, 0x48, 0xB9];
        code.resize(34, 0);
        code.extend_from_slice(&STACK_SWITCH);
        assert!(check_entry_binds_main_params(&elf_with_entry_code(62, &code), None).is_err());
    }

    /// The bounded layout whose state page the runtime prefix names.
    fn bounded() -> crate::build::native_image::NativeLayout {
        crate::build::native_image::NativeLayout::BOUNDED
    }

    /// The allocator runtime prefix exactly as `nb_rt_blob_p1` emits it for
    /// `state_page`, its `jmp` skipping `skip` bytes of runtime body.
    fn rt_prefix(state_page: u64, skip: i32) -> Vec<u8> {
        let mut p = if state_page == DEFAULT_STATE_PAGE {
            let mut p = vec![0xBF];
            p.extend_from_slice(&(state_page as u32 + 536).to_le_bytes());
            p
        } else {
            let mut p = vec![0x48, 0xBF];
            p.extend_from_slice(&state_page.to_le_bytes());
            p.extend_from_slice(&[0x48, 0x81, 0xC7, 0x18, 0x02, 0x00, 0x00]);
            p
        };
        p.extend_from_slice(&[0x48, 0x8D, 0x05, 0x11, 0, 0, 0, 0x48, 0xAB]);
        p.extend_from_slice(&[0x48, 0x83, 0xC0, 0x16, 0x48, 0xAB]);
        p.extend_from_slice(&[0x48, 0x83, 0xC0, 0x18, 0x48, 0xAB, 0xE9]);
        p.extend_from_slice(&skip.to_le_bytes());
        p
    }

    /// The prefix with its first `stosq` as another instruction.
    fn other_prefix(state_page: u64) -> Vec<u8> {
        let mut p = rt_prefix(state_page, 0);
        let at = p.windows(2).position(|w| w == [0x48, 0xAB]).unwrap();
        p[at + 1] = 0xAA;
        p
    }

    fn state_page() -> u64 {
        crate::build::native_image::ARENA_ADDR + bounded().arena_bytes - 4096
    }

    /// An explicit-layout image: runtime prefix at the ELF entry, `skip` bytes
    /// of (fake) runtime body, then `program` -- the program's own entry code.
    fn bounded_image(state_page: u64, program: &[u8]) -> Vec<u8> {
        let body = [0x90u8; 40];
        let mut code = rt_prefix(state_page, body.len() as i32);
        code.extend_from_slice(&body);
        code.extend_from_slice(program);
        elf_with_entry_code(62, &code)
    }

    #[test]
    fn a_bounded_runtime_prefix_is_followed_to_the_program_entry() {
        let layout = bounded();
        let mut bound = MAIN_PARAMS_BINDING.to_vec();
        bound.extend_from_slice(&STACK_SWITCH);
        let elf = bounded_image(state_page(), &bound);
        assert_eq!(check_entry_binds_main_params(&elf, Some(&layout)), Ok(()));
        assert_eq!(check_entry_is_not_no_main_stub(&elf, Some(&layout)), Ok(()));
        // The prefix names the bounded state page, not the default layout's:
        // on the default layout the ELF entry itself is checked, and binds nothing.
        assert!(check_entry_binds_main_params(&elf, None).is_err());
    }

    #[test]
    fn a_bounded_program_entry_without_the_binding_is_refused() {
        let layout = bounded();
        let elf = bounded_image(state_page(), &STACK_SWITCH);
        assert!(check_entry_binds_main_params(&elf, Some(&layout)).is_err());
    }

    #[test]
    fn a_no_main_stub_behind_the_runtime_prefix_is_refused() {
        // Before following the prefix this backstop read the runtime's first
        // bytes and could never fire for an explicit-layout image.
        let layout = bounded();
        let elf = bounded_image(state_page(), &NO_MAIN_ENTRY_STUB);
        assert!(check_entry_is_not_no_main_stub(&elf, Some(&layout)).is_err());
    }

    #[test]
    fn a_prefix_for_another_state_page_is_not_followed() {
        let layout = bounded();
        let mut bound = MAIN_PARAMS_BINDING.to_vec();
        bound.extend_from_slice(&STACK_SWITCH);
        let elf = bounded_image(state_page() + 4096, &bound);
        assert!(check_entry_binds_main_params(&elf, Some(&layout)).is_err());
        // An altered instruction in the prefix is not the recognised prefix.
        let mut code = other_prefix(state_page());
        code.extend_from_slice(&MAIN_PARAMS_BINDING);
        let elf = elf_with_entry_code(62, &code);
        assert!(check_entry_binds_main_params(&elf, Some(&layout)).is_err());
    }

    #[test]
    fn a_backward_runtime_jump_is_refused() {
        let layout = bounded();
        let mut code = rt_prefix(state_page(), -62);
        code.extend_from_slice(&MAIN_PARAMS_BINDING);
        let elf = elf_with_entry_code(62, &code);
        assert!(check_entry_binds_main_params(&elf, Some(&layout)).is_err());
        assert!(check_entry_is_not_no_main_stub(&elf, Some(&layout)).is_err());
    }

    /// The bytes of a start or of what may stand behind it, each operand 0.
    fn emitted(shape: &str) -> Vec<u8> {
        let hex: Vec<u8> = shape.bytes().filter(|b| *b != b' ').collect();
        let byte = |two: &[u8]| std::str::from_utf8(two).unwrap().replace("..", "00");
        let read = |two: &[u8]| u8::from_str_radix(&byte(two), 16).unwrap();
        hex.chunks(2).map(read).collect()
    }

    #[test]
    fn the_start_is_stepped_over_to_the_program_entry() {
        let mut bound = MAIN_PARAMS_BINDING.to_vec();
        bound.extend_from_slice(&STACK_SWITCH);
        let mut runtime = rt_prefix(DEFAULT_STATE_PAGE, 0);
        runtime.extend_from_slice(&bound);
        let words = emitted(START_MORE[1]);
        let behind = [
            [words.clone(), bound.clone()].concat(),
            [words.clone(), words, bound].concat(),
            [emitted(START_MORE[0]), runtime].concat(),
        ];
        for code in behind {
            let good = [emitted(START), code].concat();
            let check =
                |code: &[u8]| check_entry_binds_main_params(&elf_with_entry_code(62, code), None);
            assert_eq!(check(&good), Ok(()));
            // An altered instruction of the start is not stepped over.
            let mut bad = good.clone();
            bad[30] ^= 1;
            assert!(check(&bad).is_err());
        }
        let stub = [emitted(START), NO_MAIN_ENTRY_STUB.to_vec()].concat();
        assert!(check_entry_is_not_no_main_stub(&elf_with_entry_code(62, &stub), None).is_err());
    }

    /// The default layout's state page: arena base 16 MiB + 1 GiB - 4 KiB.
    const DEFAULT_STATE_PAGE: u64 = 0x40FF_F000;

    #[test]
    fn a_runtime_prefix_with_one_entry_more_is_followed_too() {
        let mut code = rt_prefix(DEFAULT_STATE_PAGE, 0);
        let jump = code.len() - 5;
        // lea rax,[rip+9] ; mov [rdi+72],rax: the entry that keeps bytes (KEEP)
        let more = [0x48, 0x8D, 0x05, 9, 0, 0, 0, 0x48, 0x89, 0x47, 0x48];
        code.splice(jump..jump, more);
        code.extend_from_slice(&MAIN_PARAMS_BINDING);
        assert!(check_entry_binds_main_params(&elf_with_entry_code(62, &code), None).is_ok());
    }

    #[test]
    fn a_default_layout_runtime_prefix_is_followed_to_the_program_entry() {
        let mut bound = MAIN_PARAMS_BINDING.to_vec();
        bound.extend_from_slice(&STACK_SWITCH);
        let elf = bounded_image(DEFAULT_STATE_PAGE, &bound);
        assert_eq!(check_entry_binds_main_params(&elf, None), Ok(()));
        assert_eq!(check_entry_is_not_no_main_stub(&elf, None), Ok(()));
        // Behind the prefix the program entry is still checked: no binding.
        let elf = bounded_image(DEFAULT_STATE_PAGE, &STACK_SWITCH);
        assert!(check_entry_binds_main_params(&elf, None).is_err());
    }

    #[test]
    fn a_no_main_stub_behind_the_default_layout_prefix_is_refused() {
        let elf = bounded_image(DEFAULT_STATE_PAGE, &NO_MAIN_ENTRY_STUB);
        assert!(check_entry_is_not_no_main_stub(&elf, None).is_err());
        // The explicit layout's own state page is not the default one.
        let elf = bounded_image(state_page(), &NO_MAIN_ENTRY_STUB);
        assert!(check_entry_is_not_no_main_stub(&elf, Some(&bounded())).is_err());
        assert_eq!(check_entry_is_not_no_main_stub(&elf, None), Ok(()));
    }

    #[test]
    fn a_forged_default_layout_prefix_is_not_followed() {
        let mut bound = MAIN_PARAMS_BINDING.to_vec();
        bound.extend_from_slice(&STACK_SWITCH);
        // A wrong state page: the bounded layout's, and one page past the default's.
        for page in [state_page(), DEFAULT_STATE_PAGE + 4096] {
            let elf = bounded_image(page, &bound);
            assert!(check_entry_binds_main_params(&elf, None).is_err());
        }
        // An altered instruction in the prefix is not the recognised prefix.
        let mut code = other_prefix(DEFAULT_STATE_PAGE);
        code.extend_from_slice(&MAIN_PARAMS_BINDING);
        assert!(check_entry_binds_main_params(&elf_with_entry_code(62, &code), None).is_err());
        // The recognised prefix jumping backwards is refused, not followed.
        let mut code = rt_prefix(DEFAULT_STATE_PAGE, -62);
        code.extend_from_slice(&MAIN_PARAMS_BINDING);
        let elf = elf_with_entry_code(62, &code);
        assert!(check_entry_binds_main_params(&elf, None).is_err());
        assert!(check_entry_is_not_no_main_stub(&elf, None).is_err());
    }

    #[test]
    fn a_default_layout_image_without_the_prefix_is_checked_as_before() {
        // The binding at the ELF entry is admitted, a stack switch alone and
        // the no-main stub are refused: nothing is followed.
        let mut bound = MAIN_PARAMS_BINDING.to_vec();
        bound.extend_from_slice(&STACK_SWITCH);
        let elf = elf_with_entry_code(62, &bound);
        assert_eq!(check_entry_binds_main_params(&elf, None), Ok(()));
        assert_eq!(check_entry_is_not_no_main_stub(&elf, None), Ok(()));
        let elf = elf_with_entry_code(62, &STACK_SWITCH);
        assert!(check_entry_binds_main_params(&elf, None).is_err());
        let elf = elf_with_entry_code(62, &NO_MAIN_ENTRY_STUB);
        assert!(check_entry_is_not_no_main_stub(&elf, None).is_err());
    }
}
