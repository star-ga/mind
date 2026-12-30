.intel_syntax noprefix
.text
# Assembled with --defsym STEPS=1 the code counts for the harness: [ST+600/608]
# requests below / from 1024 bytes on, [ST+616/624] blocks that their scans looked at.
.macro tick at
.ifdef STEPS
    cmp rsi, 1024
    sbb r10, r10
    inc qword ptr [r9 + r10*8 + \at + 8]
.endif
.endm
# Bounded-profile (explicit layout) allocator runtime, emitted ONCE at code
# offset 0 of every explicit-layout image. Placeholders (patched per image):
#   0x1111111111111101 A    arena base
#   0x1111111111111102 A8   A + 8 (header address of cursor offset 0; the code takes it from A)
#   0x1111111111111103 ST   state page (last 4096 bytes of the arena)
#   0x1111111111111104 OB   overflow base (stack top + guard); a default-layout image patches OB = A,
#                            so the overflow mapping is refused and a full arena exits 70
#   0x1111111111111105 A16  A + 16
#   0x1111111111111106 OB8  OB + 8
# Assembled with --defsym RET0=1 this is the RETURN-0 blob of an image that
# holds an allocation call in USER code: two more entries u_alloc / u_realloc
# ([ST+576] / [ST+584]) make a request that does not fit return 0 ([ST+592] is
# their unwind point), and the transition out of the primary region maps the
# overflow region before it changes any word. rt_alloc / rt_realloc (library
# and literal sites) clear [ST+592] at entry and keep the stop; u_alloc /
# u_realloc set it and jump into their bodies, so a user call costs two
# instructions more than a library call.
# Assembled with --defsym CAP=1 it is the runtime of a default-layout image: that
# layout has no overflow region, so TOP is the end of every region, no free block ends
# there, and a request without room ends in oom. NORE=1 (with CAP): the form
# of an image without a call of realloc; its realloc entry is the one of free.
# Assembled with --defsym KEEP=1 this is the blob of an image with a block whose first bytes the program
# itself writes, each of them before any read (nb_opt_clear.mind shows it): one more entry, rt_alloc_keep
# ([ST+632]), rsi = n, rdi = k: the block of rt_alloc(n), but the bytes [0, k) stay as they are, k rounded
# down to 8. All behind them reads zero. k < 0 or k > n: the whole block is cleared. No word of the state
# page says that a clear is left out: k goes from register to register, so no other request sees it.
# Free lists: index i = 80 + size/8 for a size below 1024 (one size in each
# list), from 1024 on eight lists for each highest bit k: i = 8k + 120 + the
# three bits below the highest one. A request of 1024 bytes or more is rounded up
# to the lower bound of its list (at most 1/8 more), so each block of a list and
# of every higher one fits it: a request walks over nothing.
# State page words: [ST] the request being served, rounded to 8 only;
# [ST+8i] head of list i (83 <= i < 512); [ST+8..ST+63] map of the non-empty
# lists, bit i of the bit string at ST; [ST+512] overflow mapped end;
# [ST+528] the open end of the primary region, counted as the cursor (start_rt.s maps
# the region without rights, `open` gives them in growing steps);
# [ST+536/544/552] alloc/free/realloc entry; [ST+560] P-region high water;
# [ST+568] O-region high water; [ST+632] the entry of KEEP.
# Block: header word h = size | 1 (free) | 2 (previous block free); data at h+8.
# Free block (size >= 24): [d] next, [d+8] prev, [d+size-8] size (footer).
prefix:
    movabs r9, 0x1111111111111103
    lea rax, [rip + rt_alloc]
    mov [r9 + 536], rax
    lea rax, [rip + rt_free]
    mov [r9 + 544], rax
    lea rax, [rip + rt_realloc]
    mov [r9 + 552], rax
.ifdef RET0
    lea rax, [rip + u_alloc]
    mov [r9 + 576], rax
    lea rax, [rip + u_realloc]
    mov [r9 + 584], rax
.endif
.ifdef KEEP
    lea rax, [rip + rt_alloc_keep]
    mov [r9 + 632], rax
.endif
    xor eax, eax
    xor r9d, r9d
    jmp rt_end

# ---- public entries: everything but rax (result) is preserved ----
rt_alloc:                       # rsi = n
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    movabs r9, 0x1111111111111103
.ifdef RET0
    mov qword ptr [r9 + 592], 0 # a library call stops on out of memory
ab_body:
.endif
    test rsi, rsi
    jle free_out                # n <= 0: 0
ab_go:
    call round_n
    call do_alloc
    jmp pub_out

.ifdef KEEP
rt_alloc_keep:                  # rsi = n, rdi = k
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    movabs r9, 0x1111111111111103
    test rsi, rsi
    jle free_out                # n <= 0: 0
    cmp rdi, rsi
    jbe ak_k
    xor edi, edi                # k < 0 or k > n: nothing stays
ak_k:
    and rdi, -8
    push rdi
    call round_n
    call do_place
    pop rdi
    add rdi, rax                # clear [p + k, end of the block)
    lea rcx, [rax + rdx]
    call zero_mark
    jmp pub_out
.endif

rt_free:                        # rdi = p
.ifdef NORE
rt_realloc:
.endif
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    movabs r9, 0x1111111111111103
fr_body:
    call valid
    test rax, rax
    jz free_out
    call do_free
free_out:
    xor eax, eax
    jmp pub_out

.ifndef NORE
rt_realloc:                     # rdi = p, rsi = n
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    movabs r9, 0x1111111111111103
.ifdef RET0
    mov qword ptr [r9 + 592], 0
rb_body:
.endif
    test rsi, rsi
    js free_out                 # n < 0: 0, p stays live
    test rdi, rdi
    jz ab_go                    # realloc(NULL, n) = alloc(n); n == 0: a minimum block
    test rsi, rsi
    jz fr_body                  # n == 0: free(p), 0
    call round_n                # [ST] = r
    call ceil                   # rsi = r', the bound of its list
    call valid                  # rax = p (rdx = s, r8 = lim) or 0
    test rax, rax
    jz ra_foreign
    cmp rdx, [r9]
    jb ra_grow
    mov rcx, rdx                # shrink / same size
    sub rcx, rsi                # below 0: r fits, r' does not
    cmp rcx, 32
    jl pub_out
    push rax
    and qword ptr [rax - 8], 2
    or [rax - 8], rsi           # header = r | P
    lea rdi, [rax + rsi]        # remainder header
    lea rdx, [rcx - 8]
    mov [rdi], rdx              # in-use remainder of size leftover-8
    lea rax, [rdi + 8]
    call do_free                # merge forward / return to the bump pointer
    pop rax
    jmp pub_out
ra_grow:
    lea rcx, [rax + rdx]        # next header
.ifdef CAP
    cmp rcx, r8                 # TOP
.else
    movabs r10, 0x1111111111111101
    mov r11, [r10]
    lea r11, [r11 + r10 + 8]    # TOP
    cmp rcx, r11
.endif
    jne ra_nbr
    lea rcx, [rax + rsi]        # new TOP = d + r
.ifndef CAP
    lea rdi, [rax - 8]
    cmp rdi, r9
    jae ra_top_o
.endif
    cmp rcx, r9
    jbe ra_open
    mov rsi, [r9]               # r' does not fit the primary region: r
    lea rcx, [rax + rsi]
    cmp rcx, r9
    ja ra_move
ra_open:
    push rdx
    mov rdx, rcx
    call open
    mov rcx, rdx
    pop rdx
.ifndef CAP
    jmp ra_top_commit
ra_top_o:
    mov rdi, [r9 + 512]
    cmp rcx, rdi
    jbe ra_top_commit
    push rdx
    mov rdx, rcx
    call map_to
    mov rcx, rdx
    pop rdx
.endif
ra_top_commit:
    movabs r10, 0x1111111111111101
    lea r11, [rcx - 8]
    sub r11, r10
    mov [r10], r11              # cursor
    and qword ptr [rax - 8], 2
    or [rax - 8], rsi           # header = r | P
    jmp ra_nzero                # zero [d+s, d+r)
ra_nbr:
.ifndef CAP
    cmp rcx, r8
    jae ra_move
.endif
    mov r10, [rcx]
    test r10b, 1
    jz ra_move
    and r10, -8
    lea r11, [rdx + r10 + 8]    # combined size
    cmp r11, [r9]
    jb ra_move
    push rax
    push rdx
    push r11
    lea rax, [rcx + 8]
    call unlink
    pop r11
    pop rdx
    pop rax
    mov rcx, r11
    sub rcx, rsi
    cmp rcx, 32
    jl ra_absorb_all
    and qword ptr [rax - 8], 2
    or [rax - 8], rsi           # header = r | P
    lea rdi, [rax + rsi]        # remainder header (free; its successor keeps P)
    sub rcx, 8
    lea r10, [rcx + 1]
    mov [rdi], r10
    mov [rdi + rcx], rcx
    push rax
    push rdx
    lea rax, [rdi + 8]
    call insert
    pop rdx
    pop rax
    lea rcx, [rax + rsi]
    jmp ra_nzero
ra_absorb_all:
    and qword ptr [rax - 8], 2
    or [rax - 8], r11           # header = combined | P
    lea rcx, [rax + r11]
.ifndef CAP
    cmp rcx, r8
    jae ra_nzero
.endif
    and qword ptr [rcx], -3     # successor: previous block now in use
ra_nzero:                       # rcx = end of the block
    lea rdi, [rax + rdx]
    call zero_mark
    jmp pub_out
ra_move:
    push rax
    push rdx
    call do_alloc               # rax = q (zeroed)
    pop rcx                     # s
    pop rsi                     # p
    push rax
    mov rdi, rax
    push rsi
    push rcx
    shr rcx, 3
    rep movsq
    pop rdx
    pop rax
    call do_free
    pop rax
    jmp pub_out
ra_foreign:                     # p is not a live block of this heap
    push rdi
    call do_alloc
    mov r8, [r9]
    pop rsi
    lea rcx, [r9 + 4104]        # behind the heap: the word in front of p too
    cmp rsi, rcx
    jae ra_f0
    movabs rcx, 0x1111111111111102
    sub rcx, rsi
    add rcx, [r9 + 528]         # the bytes from p to the open end: behind it all is zero,
    jle pub_out                 # as the new block is already, and the state page holds no block
    cmp rcx, r8
    jge ra_f0
    mov r8, rcx
ra_f0:
    mov rcx, [rsi - 8]
    cmp rcx, r8
    jle ra_f1
    mov rcx, r8
ra_f1:
    test rcx, rcx
    jle pub_out
    add rcx, 7
    shr rcx, 3
    mov rdi, rax
    rep movsq
.endif
pub_out:
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret

# ---- internal routines (r9 = ST) ----
round_n:                        # rsi = n -> [ST] = max(round8(n), 24); n > 2^46 -> oom
    movabs rax, 0x400000000000
    cmp rsi, rax
    ja oom
    add rsi, 7
    and rsi, -8
    cmp rsi, 24
    jae rn_ok
    mov esi, 24
rn_ok:
    mov [r9], rsi
    ret

ceil:                           # rsi = [ST], from 1024 on rounded up to the bound of a
    mov rsi, [r9]               # list; clobbers rcx
    cmp rsi, 1024
    jbe ce_out
    dec rsi
    bsr rcx, rsi
    sub ecx, 3
    shr rsi, cl
    inc rsi
    shl rsi, cl
ce_out:
    ret

valid:                          # rdi = p -> rax = p, rdx = size, r8 = lim | rax = 0
    xor eax, eax                # a null pointer is below the arena
    test dil, 7
    jnz v_no
    movabs rcx, 0x1111111111111105
    cmp rdi, rcx
    jb v_no
.ifdef CAP
    cmp rdi, r9
    jae v_no
    sub rcx, rdi                # as below
    add rcx, [r9 + 528]
    js v_no
.else
    cmp rdi, r9
    jae v_high
    sub rcx, rdi                # behind the open end there is no block, and no
    add rcx, [r9 + 528]         # memory that can be read
    jns v_rng
    ret
v_high:
    movabs rcx, 0x1111111111111106
    cmp rdi, rcx
    jb v_no
    cmp rdi, [r9 + 512]
    jae v_no
.endif
v_rng:
    mov rdx, [rdi - 8]
    test dl, 1
    jnz v_no
    and rdx, -8
    mov rax, rdi
    call lim
    lea rcx, [rax + rdx]
    cmp rcx, r8
    jbe v_ok
    xor eax, eax
v_ok:
v_no:
    ret

lim:                            # rax = d -> r8 = end of the block's live region; clobbers r10
    movabs r10, 0x1111111111111101
    mov r8, [r10]
    lea r8, [r8 + r10 + 8]      # TOP
.ifdef CAP
    ret
.else
    lea r10, [rax - 8]
    cmp r10, r9
    jae lim_o
    cmp r8, r9
    jbe lim_r
    mov r8, r9                  # primary block, cursor in overflow: region end
lim_r:
    ret
lim_o:
    movabs r10, 0x1111111111111104
    cmp r8, r10
    jae lim_r
    mov r8, r10                 # overflow block, cursor in primary: empty
    ret
.endif

unlink:                         # rax = d; clobbers rcx r10 r11
    mov r10, [rax]
    mov r11, [rax + 8]
    test r11, r11
    jz ul_head
    mov [r11], r10
    jmp ul_nx
ul_head:
    call index_d
    xor r11d, r11d
    mov [r9 + rcx*8], r10
    test r10, r10
    jnz ul_nx
    btr qword ptr [r9], rcx
ul_nx:
    test r10, r10
    jz ul_out
    mov [r10 + 8], r11
ul_out:
    ret

insert:                         # rax = d (header written); clobbers rcx r10 r11
    call index_d
    mov r10, [r9 + rcx*8]
    mov [rax], r10
    and qword ptr [rax + 8], 0
    test r10, r10
    jz in_h
    mov [r10 + 8], rax
in_h:
    mov [r9 + rcx*8], rax
    bts qword ptr [r9], rcx
    ret

index_d:                        # rax = d -> rcx = list index of the block
    mov rcx, [rax - 8]
index:                          # rcx = size (its low 3 bits do not count) -> rcx = list
    shr rcx, 3                  # index; clobbers r11
    cmp rcx, 127
    jbe ix_exact
    mov r11, rcx
    bsr rcx, rcx                # highest bit of the size, less 3
    sub ecx, 3
    shr r11, cl                 # 8..15: the highest bit and the three below it
    lea ecx, [r11 + rcx*8 + 88]
ix_exact:
    add ecx, 80
    ret

zero_mark:                      # zero [rdi, rcx) below the region high water,
.ifdef CAP
    mov r11, [r9 + 560]         # then raise it to rcx; keeps rax rdx rsi r8
    cmp rcx, r11
    jbe zm_c
    mov [r9 + 560], rcx
    mov rcx, r11
.else
    lea r10, [r9 + 560]         # then raise it to rcx; keeps rax rdx rsi r8
.ifdef KEEP
    cmp rax, r9                 # the region is that of the block rax: rdi = ST when all bytes of the last block stay
.else
    cmp rdi, r9
.endif
    jb zm_r
    lea r10, [r9 + 568]
zm_r:
    mov r11, [r10]
    cmp rcx, r11
    jbe zm_c
    mov [r10], rcx
    mov rcx, r11
.endif
zm_c:
    cmp rdi, rcx
    jae zm_out
    sub rcx, rdi
    shr rcx, 3
    push rax
    xor eax, eax
    rep stosq
    pop rax
zm_out:
    ret

open:                           # rights for the primary region up to rdx <= ST and 4 KiB
    movabs r10, 0x1111111111111101 # more, in whole steps; keeps rax rdx rsi, r10 = A
    lea rcx, [rdx - 8]
    sub rcx, r10
    cmp rcx, [r9 + 528]
    jbe op_out
    mov r8, r9
    sub r8, rdx
    mov r11, rcx
    shr rcx, 3                  # the step is 2^n, n = the highest bit of cursor/8 and at least 21
    or rcx, 0x200000
    bsr rcx, rcx
    neg ecx
    shl r8, cl                  # the rest of the region modulo the step
    shr r8, cl
    add r8, r11                 # the new open end
    push rax
    push rdx
    push rsi
    mov rdi, r10
    lea rsi, [r8 + 4104]
    mov edx, 3
    mov eax, 10
    syscall
    test eax, eax
    pop rsi
    pop rdx
    pop rax
    jnz oom                     # the system refused: nothing has changed
    mov [r9 + 528], r8
op_out:
    ret

.ifndef CAP
map_to:                         # extend the overflow mapping from rdi (= mapped end)
    mov r8, rdx                 # to cover rdx; keeps rax rdx rsi
    add r8, 0xfffff
    and r8, -0x100000
    push rax
    push rdx
    push rsi
    push r9
    push r8
    mov rsi, r8
    sub rsi, rdi
    mov edx, 3
    mov r10d, 0x100022
    mov r8, -1
    xor r9d, r9d
    mov eax, 9
    syscall
    pop r8
    pop r9
    pop rsi
    pop rdx
    cmp rax, rdi
    pop rax
    jne oom
    mov [r9 + 512], r8
    ret
.endif

do_alloc:                       # [ST] = r -> rax = zeroed block, rsi = its request
.ifdef KEEP
    call do_place
    mov rdi, rax
    lea rcx, [rax + rdx]
    jmp zero_mark
do_place:                       # the same, nothing cleared yet; rdx = the bytes of the block
.endif
    call ceil
    tick 600
    mov rcx, rsi
    call index
da_find:                        # the first non-empty list from index rcx on: every
    mov edx, ecx                # block in it fits
    shr edx, 6
    mov rdx, [r9 + rdx*8]
    shr rdx, cl
    bsf rdx, rdx
    jnz da_found
    or ecx, 63
    inc ecx                     # the next word of the map
    test ch, 2
    jz da_find                  # up to index 511
    jmp da_bump
da_found:
    add ecx, edx
    mov rax, [r9 + rcx*8]
    mov rdx, [rax - 8]
    and rdx, -8
da_take:
    call unlink
    mov r8, rdx
    sub r8, rsi
    cmp r8, 32
    jb da_all
    and qword ptr [rax - 8], 2
    or [rax - 8], rsi
    lea rdi, [rax + rsi]
    sub r8, 8
    lea r10, [r8 + 1]
    mov [rdi], r10
    mov [rdi + r8], r8
    push rax
    lea rax, [rdi + 8]
    call insert
    pop rax
    mov rdx, rsi
    jmp da_zero
da_all:
    and qword ptr [rax - 8], -2
    lea rdi, [rax + rdx]
.ifndef CAP
    call lim
    cmp rdi, r8
    jae da_zero
.endif
    and qword ptr [rdi], -3
da_zero:
.ifdef KEEP
    ret
.else
    mov rdi, rax
    lea rcx, [rax + rdx]
    jmp zero_mark
.endif
da_bump:
    movabs r10, 0x1111111111111101
    mov rcx, [r10]
    lea rax, [r10 + rcx + 8]    # TOP
    lea rdx, [rax + rsi + 8]
.ifndef CAP
    cmp rax, r9
    ja da_in_o
.endif
    cmp rdx, r9
    jbe da_open
    mov rsi, [r9]               # no room for r': r itself at the cursor, or a block of
    lea rdx, [rax + rsi + 8]    # the list below, the only one that can still hold r
    cmp rdx, r9
    jbe da_open
.ifndef CAP
    mov r8, rax
.endif
    mov rcx, rsi
    call index
    mov rax, [r9 + rcx*8]
da_last:
    test rax, rax
.ifdef CAP
    jz oom
.else
    jz da_leave
.endif
    tick 616
    mov rdx, [rax - 8]
    and rdx, -8
    cmp rdx, rsi
    jae da_take
    mov rax, [rax]
    jmp da_last
.ifndef CAP
da_leave:
    mov rax, r8
.ifdef RET0
    call da_premap              # a refused map returns before the tail changes
.endif
    mov rdx, r9
    call open                   # the tail becomes a block: all of it is open
    mov rdi, r9                 # leaving the primary region: tile its tail
    sub rdi, rax
    jz da_to_o
    mov [r9 + 560], r9          # the tail's metadata dirties it: high water = ST
    sub rdi, 8
    cmp rdi, 24
    jb da_dummy
    lea r10, [rdi + 1]
    mov [rax], r10
    mov [rax + rdi], rdi
    add rax, 8
    call insert
    jmp da_to_o
da_dummy:
    mov [rax], rdi
da_to_o:
    movabs rax, 0x1111111111111104
    cmp qword ptr [r9 + 512], 0
    jne da_o1
    mov [r9 + 512], rax
da_o1:
    lea rdx, [rax + rsi + 8]
da_in_o:
    mov rdi, [r9 + 512]
    cmp rdx, rdi
    jbe da_commit
    call map_to
.endif
da_commit:
.ifndef CAP
    movabs r10, 0x1111111111111101
.endif
    lea rcx, [rdx - 8]
    sub rcx, r10
    mov [r10], rcx
    mov [rax], rsi
    add rax, 8
    mov rdx, rsi
    jmp da_zero
da_open:
    call open
    jmp da_commit

do_free:                        # rax = d, rdx = size of a validated live block
    lea rdi, [rax - 8]          # h
    call lim
    mov rsi, [rdi]
    and rsi, 2
    lea rax, [rdi + rdx + 8]    # next header
.ifdef CAP
    cmp rax, r8                 # TOP
    je df_bwd
.else
    cmp rax, r8
    jae df_bwd
.endif
    mov rcx, [rax]
    test cl, 1
    jz df_bwd
    and rcx, -8
    lea rdx, [rdx + rcx + 8]
    add rax, 8
    call unlink
df_bwd:
    test rsi, rsi
    jz df_place
    mov rcx, [rdi - 8]          # previous block's footer
    lea rax, [rdi - 8]
    sub rax, rcx
    mov rsi, [rax]
    and rsi, 2
    lea rdx, [rdx + rcx + 8]
    mov rdi, rax
    add rax, 8
    call unlink
    jmp df_bwd
df_place:
    lea rax, [rdi + rdx + 8]    # next header
.ifdef CAP
    cmp rax, r8                 # TOP
.else
    movabs r10, 0x1111111111111101
    mov rcx, [r10]
    lea rcx, [rcx + r10 + 8]    # TOP
    cmp rax, rcx
.endif
    je df_retreat
    lea rcx, [rdx + 1]
    mov [rdi], rcx
    mov [rdi + rdx], rdx
.ifndef CAP
    cmp rax, r8
    jae df_ins
.endif
    or qword ptr [rax], 2
df_ins:
    lea rax, [rdi + 8]
    jmp insert
df_retreat:
.ifdef CAP
    movabs r10, 0x1111111111111101
.endif
    lea rcx, [rdi - 8]
    sub rcx, r10
    mov [r10], rcx              # cursor = h
    lea r10, [r9 + 560]
.ifndef CAP
    cmp rdi, r9
    jb df_r1
    lea r10, [r9 + 568]
.endif
df_r1:
    mov r11, [r10]
    lea rax, [rdi + 4095]
    and rax, -4096
    mov rcx, r11
    sub rcx, rax
    cmp rcx, 0x100000
    jl df_out
    mov rdi, rax
    mov rsi, rcx
    mov edx, 4
    mov eax, 28
    syscall                     # keeps every register but rax, rcx and r11
    test rax, rax
    jnz df_out
    mov [r10], rdi              # pages above the new top read zero again
df_out:
    ret

oom:
.ifdef RET0
    movabs r9, 0x1111111111111103
    mov rcx, [r9 + 592]
    test rcx, rcx
    jz oom_stop
    mov rsp, rcx                # back to the frame of u_alloc / u_realloc
    xor eax, eax
    jmp pub_out                 # the word stays set: every library entry clears it
oom_stop:
.endif
    movabs rax, 11426315137909
    push rax
    movabs rax, 7018992394987204197
    push rax
    movabs rax, 8241904413215126625
    push rax
    movabs rax, 7935406806597268069
    push rax
    mov eax, 1
    mov edi, 2
    mov rsi, rsp
    mov edx, 30
    syscall
    mov eax, 231
    mov edi, 70
    syscall
    ud2
.ifdef RET0
# ---- USER entries: as rt_alloc / rt_realloc, but out of memory returns 0 ----
u_alloc:                        # rsi = n
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    movabs r9, 0x1111111111111103
    mov [r9 + 592], rsp         # the unwind point of oom
    jmp ab_body                 # the body of rt_alloc, past its pushes

u_realloc:                      # rdi = p, rsi = n; on 0, p stays live
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    movabs r9, 0x1111111111111103
    mov [r9 + 592], rsp
    jmp rb_body

.ifndef CAP
da_premap:                      # rsi = r: map the overflow region for a block at OB; keeps rax rdx rsi
    push rax
    push rdx
    movabs rax, 0x1111111111111104
    mov rdi, [r9 + 512]
    test rdi, rdi
    jnz dp_have
    mov rdi, rax                # first use: nothing mapped yet
dp_have:
    lea rdx, [rax + rsi + 8]
    cmp rdx, rdi
    jbe dp_out
    call map_to
dp_out:
    pop rdx
    pop rax
    ret
.endif
.endif
rt_end:
