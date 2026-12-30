.intel_syntax noprefix
.text
# The allocator runtime of a native image: one blob behind the start (start_rt.s) of each image that uses it.
# Forms, by --defsym:
#   CAP=1   an image of the default layout. Its heap stands at A, ARENA bytes long (--defsym), and has no overflow
#           region, so its addresses stand in the code as numbers of 32 bits. A request without room ends in oom.
#           Without CAP the layout is patched into the blob, 8 bytes each: 0x1111111111111101 A, ..03 ST (the state page, the
#           last 4096 bytes of the heap), ..04 OB, the start of the overflow region (stack top + guard).
#   NORE=1  (with CAP) the program calls no realloc: that entry is the one of free.
#   RET0=1  the program has calls that return 0 for a request that does not fit: u_alloc and u_realloc ([ST+576], [ST+584])
#           put the stack pointer into [ST+UNW], where oom goes back to; rt_alloc and rt_realloc (calls of the library and
#           of the compiler) clear that word and keep the stop. A map that is refused returns before a word changes.
#   KEEP=1  one more entry, rt_alloc_keep ([ST+632]): rsi = n, rdi = k: the block of rt_alloc(n) whose bytes [0, k) stay as
#           they are, k rounded down to 8; all behind them reads zero. k < 0 or k > n: the whole block is cleared
#           (nb_opt_clear.mind shows that the program writes each of the k bytes before it reads one).
#   STEPS=1 counts for the harness: [ST+600/608] requests below / from 1024 bytes on, [ST+616/624] free blocks looked at.
# Memory. [A] is the cursor, an offset from A+8. A block is a header (size | 1 free | 2 the block in front is free) and
# size bytes behind it, a multiple of 8, at least 24. A free block holds next, prev and, in its last word, its size. Free
# neighbours are always joined and no free block ends at the cursor, so the block in front of a free one is in use.
# Free lists: the head of list i is [ST+8i]: i = 80 + size/8 below 1024 bytes (one size in each list), from there eight
# lists for each highest bit k: i = 8k + 120 + the four highest bits of the size. A request from 1024 bytes on is rounded up
# to the lower bound of its list (at most 1/8 more), so each block of a list and of every higher one fits it.
# The state page: [ST] bit w: word w of the map is not 0; [ST+8 .. ST+63] the map, bit i of the bit string at ST for
# list i; the words below; the entries [ST+536] alloc, [ST+544] free, [ST+552] realloc; the lists from [ST+664] on.
.set HW, 64                     # the high water of the primary region: from there on no byte was handed out, all is zero
.set HWO, 72                    # the same of the overflow region
.set OEND, 80                   # the mapped end of the overflow region, 0 = never used
.set REQ, 88                    # the request being served, rounded to 8 bytes only
.set UNW, 96                    # RET0: where oom returns to, 0 = it stops the program
.set OPEN, 528                  # the open end of the primary region, counted as the cursor (nbgo_open_word of nb_start.mind)
.ifdef CAP
.ifndef A
.set A, 0x1000000
.endif
.set STATE, A + ARENA - 4096
.set CUR, A - STATE             # the cursor, from the state page
.set LAST, STATE - A - 8        # the largest cursor
# A register for a number that is checked already: a size, a cursor or an address of the heap. All of them are below 2^31
# in the default layout, so 32 bits hold them. What the program could have written over stands in 64 bits.
.set nax, eax
.set ncx, ecx
.set nsi, esi
.set ndi, edi
.else
.set nax, rax
.set ncx, rcx
.set nsi, rsi
.set ndi, rdi
.endif

# rbx = ST, and without CAP r10 = A. Everything but rax is kept.
.macro enter
    push rcx
    push rdx
    push rsi
    push rdi
    push rbx
.ifdef CAP
    mov ebx, STATE
.else
    push r8
    push r10
    movabs rbx, 0x1111111111111103
    movabs r10, 0x1111111111111101
.endif
.endm
.macro cur op, a                # op a, [cursor]
.ifdef CAP
    \op \a, [rbx + CUR]
.else
    \op \a, [r10]
.endif
.endm
.macro put op, a                # op [cursor], a
.ifdef CAP
    \op [rbx + CUR], \a
.else
    \op [r10], \a
.endif
.endm
.macro count to, from:vararg    # to = the address `from`, counted as the cursor
.ifdef CAP
    lea \to, [\from - A - 8]
.else
    lea \to, [\from - 8]
    sub \to, r10
.endif
.endm
.macro tick at
.ifdef STEPS
    push rcx
    cmp rsi, 1024
    sbb rcx, rcx
    inc qword ptr [rbx + rcx*8 + \at + 8]
    pop rcx
.endif
.endm

prefix:                         # the host follows this shape to the program (RT_OPEN, RT_ENTRY of native_bridge/entry.rs)
.ifdef CAP
    mov edi, STATE + 536
.else
    movabs rdi, 0x1111111111111103
    add rdi, 536
.endif
    lea rax, [rip + rt_alloc]
    stosq
    add rax, offset rt_free - rt_alloc
    stosq
.ifndef NORE
    add rax, offset rt_realloc - rt_free
.endif
    stosq
.ifdef RET0
    lea rax, [rip + u_alloc]
    mov [rdi + 16], rax
    lea rax, [rip + u_realloc]
    mov [rdi + 24], rax
.endif
.ifdef KEEP
    lea rax, [rip + rt_alloc_keep]
    mov [rdi + 72], rax
.endif
    jmp rt_end

# ---- the entries ----
.ifdef RET0
u_alloc:                        # rsi = n
    enter
    mov [rbx + UNW], rsp
    jmp ab_body
.endif
.ifdef KEEP
rt_alloc_keep:                  # rsi = n, rdi = k
    enter
    cmp rdi, rsi
    ja ab_body                  # k < 0 or k > n: nothing stays
    and rdi, -8
    jmp ak_body
.endif
rt_alloc:                       # rsi = n
    enter
.ifdef RET0
    and qword ptr [rbx + UNW], 0 # a call of the library stops the program when the heap is full
.endif
ab_body:
.ifdef KEEP
    xor edi, edi
ak_body:
.endif
    test rsi, rsi
    jle out0                    # n <= 0: 0
ab_go:
    call do_alloc_n
    jmp out

rt_free:                        # rdi = p
.ifdef NORE
rt_realloc:
.endif
    enter
fr_body:
    call do_free
out0:
    xor eax, eax
out:
.ifndef CAP
    pop r10
    pop r8
.endif
    pop rbx
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret

.ifndef NORE
.ifdef RET0
u_realloc:                      # rdi = p, rsi = n; when it gives 0, p stays live
    enter
    mov [rbx + UNW], rsp
    jmp rb_body
.endif
rt_realloc:                     # rdi = p, rsi = n
    enter
.ifdef RET0
    and qword ptr [rbx + UNW], 0
rb_body:
.endif
    test rsi, rsi
    js out0                     # n < 0: 0, p stays live
    test rdi, rdi
    jz ab_go                    # realloc(0, n) = alloc(n), a smallest block for n = 0 (rdi = 0: KEEP keeps nothing)
    test rsi, rsi
    jz fr_body                  # n == 0: free(p), 0
    call round
    call valid                  # rdx = the size of p, rcx = its end, counted as the cursor
    jb ra_foreign
    cmp rdx, [rbx + REQ]
    jb ra_grow
ra_fits:
    mov rcx, rdx                # it holds r already
    sub rcx, rsi                # below 0: r fits, r' does not
    cmp rcx, 32
    jl ra_same
    and qword ptr [rdi - 8], 2  # its header: r' and the bit of the block in front
    or [rdi - 8], rsi
    push rdi
    lea rdi, [rdi + rsi + 8]    # the rest: a block in use, which is freed
    lea rdx, [rcx - 8]
    mov [rdi - 8], rdx
    call do_free
    pop rdi
ra_same:
    mov rax, rdi
    jmp out
ra_grow:
    cur cmp, rcx
    jne ra_next
ra_top:                         # p ends at the cursor: move it
    lea rax, [rcx + rsi]
    sub rax, rdx                # the new cursor
    cmp rax, [rbx + OPEN]
    jbe ra_put
.ifdef CAP
    cmp rax, LAST
    ja ra_less
.else
    cmp rdi, rbx
    ja ra_top_o
    lea r8, [rdi + rsi]
    cmp r8, rbx
    ja ra_less
.endif
    call open
    jmp ra_put
ra_less:                        # no room for r': r
    cmp rsi, [rbx + REQ]
    mov rsi, [rbx + REQ]
    jne ra_top
    jmp ra_move
.ifndef CAP
ra_top_o:
    push rdx
    lea rdx, [rdi + rsi]
    cmp rdx, [rbx + OEND]
    jbe ra_mapped
    call map_to
ra_mapped:
    pop rdx
.endif
ra_put:
    put mov, rax
    mov rcx, rsi
    jmp ra_own
ra_next:                        # the block behind p: free and large enough?
.ifndef CAP
    lea rcx, [rdi + rdx]
    cmp rcx, rbx
    je ra_move
.endif
    mov rcx, [rdi + rdx]
    test cl, 1
    jz ra_move
    and cl, -8
    lea rcx, [rcx + rdx + 8]    # both blocks as one
    cmp rcx, [rbx + REQ]
    jb ra_move
    push rsi
    push rcx
    lea rax, [rdi + rdx + 8]
    call unlink
    pop rcx
    pop rsi
.ifndef CAP
    lea rax, [rdi + rcx]
    cmp rax, rbx
    je ra_own
.endif
    and byte ptr [rdi + rcx], -3 # the block behind: the one in front of it is in use
ra_own:                         # p has rcx bytes now, and those from rdx on are new: they read zero. All of them, or as far
                                # as r' when ra_fits gives back what stands behind it (32 bytes or more)
    and qword ptr [rdi - 8], 2
    or [rdi - 8], rcx
    push rcx
    lea rax, [rsi + 31]
    cmp rcx, rax
    cmova rcx, rsi
    mov rax, rdi
    add rcx, rdi
    add rdi, rdx
    call zero_mark
    mov rdi, rax
    pop rdx
    jmp ra_fits                 # what p does not need goes back
ra_move:
    push rdi
    push rdx
    mov rsi, [rbx + REQ]
.ifdef KEEP
    xor edi, edi
.endif
    call do_alloc_n             # r' again: ra_less went on with r
    pop rdx
    pop rsi
    push rax
    push rsi
    mov rdi, rax
    mov rcx, rdx
    shr rcx, 3
    rep movsq
    pop rdi
    call do_free
    pop rax
    jmp ra_out
ra_foreign:                     # p is no live block of this heap: a new block with min([p - 8], r) bytes from p on
    push rdi
.ifdef KEEP
    xor edi, edi
.endif
    call do_alloc
    pop rsi
    mov rdi, rax
    mov rdx, [rbx + REQ]
    lea rcx, [rbx + 4104]       # behind the heap: the word in front of p too
    cmp rsi, rcx
    jae ra_f0
    count rcx, rsi
    neg rcx
    add rcx, [rbx + OPEN]       # the bytes from p to the open end: behind it all is zero, as the
    jle ra_out                  # new block is already, and the state page holds no block
    cmp rdx, rcx
    cmovg rdx, rcx
ra_f0:
    mov rcx, [rsi - 8]
    cmp rcx, rdx
    cmovg rcx, rdx
    add rcx, 7
    sar rcx, 3
    test rcx, rcx               # a shift by 3 leaves the overflow flag open
    jle ra_out
    rep movsq
ra_out:
    jmp out
.endif

# ---- the parts ----
round:                          # rsi = n -> [REQ] = r = n rounded up to 8, at least 24; rsi = r' = r, from 1024 bytes on
    add rsi, 7                  # rounded up to the bound of a list; clobbers rcx
    and rsi, -8
    cmp rsi, 24
    jae rn_ok
    push 24
    pop rsi
rn_ok:
    mov [rbx + REQ], rsi
    cmp rsi, 1024
    jbe rn_out
    dec rsi
    mov rcx, rsi
.ifdef CAP
    shr rcx, 30                 # more than the heap holds
.else
    shr rcx, 46
.endif
    jnz oom
    bsr ncx, nsi
    sub ecx, 3
    shr nsi, cl
    inc nsi
    shl nsi, cl
rn_out:
    ret

valid:                          # rdi = p -> no carry: a live block, rdx = its size, rcx = its end, counted as the cursor,
    test dil, 7                 # and the flags of "cursor - end"; carry: no live block
    jnz v_no
    count rcx, rdi - 8
    cur cmp, rcx
    jae v_no                    # in front of the heap or behind the cursor
.ifndef CAP
    mov r8, rbx
    cmp rdi, rbx
    jb v_low
    movabs r8, 0x1111111111111104
    cmp rdi, r8
    jbe v_no                    # between the two regions
    or r8, -1
v_low:
.endif
    mov rdx, [rdi - 8]
    test dl, 1
    jnz v_no
    and rdx, -8
    jz v_no
.ifndef CAP
    sub r8, rdi
    cmp r8, rdx
    jb v_no                     # it ends behind its region
.endif
    lea rcx, [rcx + rdx + 8]
    put cmp, rcx
    ret
v_no:
    stc
    ret

unlink:                         # rax = a free block, out of its list; clobbers rax rcx rsi
    mov rsi, [rax]
    mov rcx, [rax + 8]
    test rsi, rsi
    jz ul_last
    mov [rsi + 8], rcx
ul_last:
    test rcx, rcx
    jz ul_head
    mov [rcx], rsi
ul_out:
    ret
ul_head:
    mov rcx, [rax - 8]
    call index
    mov [rbx + rcx*8], rsi
    test rsi, rsi
    jnz ul_out
    btr [rbx], rcx              # the list is empty
    shr ecx, 6
    cmp [rbx + rcx*8], rsi
    jne ul_out
    btr [rbx], ecx              # the word of the map too
    ret

do_free:                        # rdi = p: a live block goes back, each other address is ignored; clobbers all but rbx
    call valid
    jb pl_out
    je df_front                 # it ends at the cursor
.ifndef CAP
    lea rcx, [rdi + rdx]
    cmp rcx, rbx
    je df_front
.endif
    mov rcx, [rdi + rdx]
    test cl, 1
    jz df_front
    and cl, -8                 # join with the block behind it
    lea rax, [rdi + rdx + 8]
    lea rdx, [rdx + rcx + 8]
    call unlink
df_front:
    test byte ptr [rdi - 8], 2
    jz df_place
    mov rax, [rdi - 16]         # and with the one in front of it
    lea rdx, [rdx + rax + 8]
    sub rdi, rax
    sub rdi, 8
    mov rax, rdi
    call unlink
df_place:
    count rcx, rdi + rdx
    cur cmp, rcx
    je df_top
.ifndef CAP
    lea rcx, [rdi + rdx]
    cmp rcx, rbx
    je place
.endif
    or byte ptr [rdi + rdx], 2
place:                          # rdi = a block, rdx = its size: free, into its list; clobbers rax rcx rsi
    lea rcx, [rdx + 1]
    mov [rdi - 8], rcx
    mov [rdi + rdx - 8], rdx
    call index
    mov rsi, [rbx + rcx*8]
    mov [rdi], rsi
    and qword ptr [rdi + 8], 0
    mov [rbx + rcx*8], rdi
    test rsi, rsi
    jz pl_first
    mov [rsi + 8], rdi
pl_out:
    ret
pl_first:
    bts [rbx], rcx
    shr ecx, 6
    bts [rbx], ecx
    ret
df_top:                         # the cursor goes back to its header
    count rcx, rdi - 8
    put mov, rcx
.ifndef CAP
    lea r8, [rbx + HW]
    cmp rdi, rbx
    jb df_low
    add r8, HWO - HW
df_low:
    mov rsi, [r8]
.else
    mov rsi, [rbx + HW]
.endif
    add ndi, 4087               # whole pages from there to the high water, 1 MiB or more, go back to the system
    and ndi, -4096
    sub nsi, ndi
    cmp nsi, 0x100000
    jl df_out
    push r11
    push 4
    pop rdx
    push 28
    pop rax
    syscall                     # madvise(MADV_DONTNEED)
    pop r11
    test eax, eax
    jnz df_out
.ifdef CAP
    mov [rbx + HW], rdi         # they read zero again
.else
    mov [r8], rdi
.endif
df_out:
    ret

index:                          # rcx = a size (its low 3 bits do not count) -> rcx = its list; clobbers rax
    shr rcx, 3
    cmp rcx, 127
    jbe ix_exact
    mov rax, rcx
    bsr rcx, rcx                # the highest bit of the size, less 3
    sub ecx, 3
    shr rax, cl                 # 8..15: the highest bit and the three below it
    lea ecx, [rax + rcx*8 + 88]
ix_exact:
    add ecx, 80
    ret

do_alloc_n:                     # rsi = n
    call round
do_alloc:                       # rsi = r', [REQ] = r -> rax = a block, all zero (KEEP: but for its first rdi bytes)
.ifdef KEEP
    push rdi
.endif
    tick 600
    cmp dword ptr [rbx], 0
    je da_bump                  # no free block at all
    mov rcx, rsi
    call index                  # the first list from there on that is not empty: every block in it fits
    mov edx, ecx
    shr edx, 6
    mov rax, [rbx + rdx*8]
    shr rax, cl
    bsf rax, rax
    jnz da_found
    mov eax, [rbx]              # not in this word of the map: the next one that is not 0
    mov ecx, edx
    shr eax, cl
    and eax, -2
    bsf eax, eax
    jz da_bump
    add ecx, eax
    bsf rax, [rbx + rcx*8]
    shl ecx, 6
da_found:
    add ecx, eax
    mov rax, [rbx + rcx*8]
da_take:                        # rax = a free block
    mov rdx, [rax - 8]
    and dl, -8
    push rax
    push rsi
    call unlink
    pop rsi
    pop rax
    sub rdx, rsi
    cmp rdx, 32
    jb da_whole
    mov [rax - 8], rsi
    lea rdi, [rax + rsi + 8]    # the rest stays free, and the block behind it knows
    sub rdx, 8
    push rax
    call place
    pop rax
    jmp da_zero
da_whole:
    and byte ptr [rax - 8], -2
    add rdx, rsi
.ifndef CAP
    lea rcx, [rax + rdx]
    cmp rcx, rbx
    je da_zero
.endif
    and byte ptr [rax + rdx], -3 # the block behind: the one in front of it is in use
da_zero:
    mov rcx, [rax - 8]
    and cl, -8
    add rcx, rax
.ifdef KEEP
    pop rdi
    add rdi, rax
.else
    mov rdi, rax
.endif
zero_mark:                      # zero [rdi, rcx) below the high water of the region of the block rax, then raise it to
.ifdef CAP                      # rcx; clobbers rcx rdx rdi
    mov rdx, [rbx + HW]
    cmp rcx, rdx
    jbe zm_c
    mov [rbx + HW], rcx
.else
    lea r8, [rbx + HW]
    cmp rax, rbx
    jb zm_low
    add r8, HWO - HW
zm_low:
    mov rdx, [r8]
    cmp rcx, rdx
    jbe zm_c
    mov [r8], rcx
.endif
    mov rcx, rdx
zm_c:
    sub rcx, rdi
    jbe zm_out
    shr rcx, 3
    push rax
    xor eax, eax
    rep stosq
    pop rax
zm_out:
    ret

da_bump:
    cur mov, rcx
da_at:
    lea rax, [rcx + rsi + 8]    # the new cursor
    cmp rax, [rbx + OPEN]
    ja da_more
da_put:
    put mov, rax
.ifdef CAP
    lea rax, [rbx + rcx + CUR + 16]
.else
    lea rax, [r10 + rcx + 16]
.endif
    mov [rax - 8], rsi
    jmp da_zero
da_more:
.ifdef CAP
    cmp rax, LAST
    ja da_less
.else
    lea rdi, [r10 + rcx + 8]
    cmp rdi, rbx
    ja da_in_o
    lea rdi, [rdi + rsi + 8]
    cmp rdi, rbx
    ja da_less
.endif
    call open
    jmp da_bump
da_less:                        # no room for r': r itself at the cursor, or a block of the list below, the only one that
    cmp rsi, [rbx + REQ]        # can still hold it
    mov rsi, [rbx + REQ]
    jne da_at
    mov rcx, rsi
    call index
    mov rax, [rbx + rcx*8]
da_last:
    test rax, rax
.ifdef CAP
    jz oom
.else
    jz da_leave
.endif
    tick 616
    cmp [rax - 8], rsi          # its size + 1
    jae da_take
    mov rax, [rax]
    jmp da_last

.ifndef CAP
da_leave:                       # the cursor leaves the primary region: first the map, a refused one changes nothing
    movabs rdx, 0x1111111111111104
    lea rdx, [rdx + rsi + 8]
    cmp rdx, [rbx + OEND]
    jbe da_tail
    call map_to
da_tail:                        # the tail becomes a block: all of it is open
    lea rax, [rbx - 8]
    sub rax, r10
    cmp rax, [rbx + OPEN]
    jbe da_opened
    call open
da_opened:
    mov [rbx + HW], rbx         # its header dirties it
    cur mov, rcx
    lea rdi, [r10 + rcx + 16]
    mov rdx, rbx
    sub rdx, rdi
    js da_to_o                  # no byte is left
    cmp rdx, 24
    jb da_dummy
    push rsi
    call place
    pop rsi
    jmp da_to_o
da_dummy:
    mov [rdi - 8], rdx
da_to_o:
    movabs rcx, 0x1111111111111104
    sub rcx, r10
    sub rcx, 8
    put mov, rcx
    jmp da_at
da_in_o:
    lea rdx, [rdi + rsi + 8]
    cmp rdx, [rbx + OEND]
    jbe da_put
    call map_to
    jmp da_bump
.endif

open:                           # rights for the primary region up to the cursor rax and 4 KiB more, in whole steps; clobbers rcx
    push rax
    push rdx
    push rsi
    push rdi
    push r11
    mov ncx, nax                # the step is 2^n, n = the highest bit of cursor/8 and at least 21
    shr ncx, 3
    or ecx, 0x200000
    bsr ncx, ncx
    neg ecx
.ifdef CAP
    mov esi, LAST
.else
    lea rsi, [rbx - 8]
    sub rsi, r10
.endif
    sub nsi, nax
    shl nsi, cl                 # the rest of the region modulo the step
    shr nsi, cl
    add nsi, nax                # the new open end
    push rsi
    add nsi, 4104
.ifdef CAP
    mov edi, A
.else
    mov rdi, r10
.endif
    push 3
    pop rdx
    push 10
    pop rax
    syscall                     # mprotect
    test eax, eax
    pop rcx
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rax
    jnz oom                     # the system refused: nothing has changed
    mov [rbx + OPEN], rcx
    ret

.ifndef CAP
map_to:                         # the overflow region is mapped up to rdx and more, in steps of 1 MiB; clobbers rcx r8
    push rax
    push rdx
    push rsi
    push rdi
    push r9
    push r10
    push r11
    mov rdi, [rbx + OEND]
    test rdi, rdi
    jnz mt_have
    movabs rdi, 0x1111111111111104
mt_have:
    lea rsi, [rdx + 0xfffff]
    and rsi, -0x100000
    push rsi
    sub rsi, rdi
    push 3
    pop rdx
    mov r10d, 0x100022
    or r8, -1
    xor r9d, r9d
    push 9
    pop rax
    syscall                     # mmap(MAP_FIXED_NOREPLACE)
    cmp rax, rdi
    pop rcx
    pop r11
    pop r10
    pop r9
    pop rdi
    pop rsi
    pop rdx
    pop rax
    jne oom
    mov [rbx + OEND], rcx
    ret
.endif

oom:
.ifdef RET0
    mov rcx, [rbx + UNW]
    test rcx, rcx
    jz oom_stop
    mov rsp, rcx                # back to the frame of u_alloc / u_realloc; the word stays set, each entry writes it
    jmp out0
oom_stop:
.endif
    lea rsi, [rip + full_line]
    push 30
    pop rdx
    push 2
    pop rdi
    push 1
    pop rax
    syscall                     # write(2, line)
    push 70
    pop rdi
    mov eax, 231
    syscall                     # exit_group(70)
full_line:
    .ascii "error: native arena exhausted\n"
rt_end:
