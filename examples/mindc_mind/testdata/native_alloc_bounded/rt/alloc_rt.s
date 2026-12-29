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
#   0x1111111111111102 A8   A + 8 (header address of cursor offset 0)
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
# instructions more than a library call. Without RET0 the bytes are today's.
# Free lists: index i = 320 + size/8 for a size below 1024 (exact: one size in
# each list), i = 438 + k for a size of 1024 or more with highest set bit k.
# State page words: [ST+8i] head of list i (320 <= i < 512); [ST+40/48/56] map
# of the non-empty lists, bit i of the bit string at ST; [ST+512] overflow
# mapped end; [ST+536/544/552] alloc/free/realloc entry; [ST+560] P-region high
# water; [ST+568] O-region high water; [ST+1024+8k] = [ST+8i-2480] size bound of
# the list of highest bit k: no block in it is larger (insert raises it, a
# fruitless scan of the list lowers it to the largest size it saw).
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
    xor eax, eax
    test rsi, rsi
    jle pub_out
    call round_n
    call do_alloc
    jmp pub_out

rt_free:                        # rdi = p
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    movabs r9, 0x1111111111111103
    call valid
    test rax, rax
    jz free_out
    call do_free
free_out:
    xor eax, eax
    jmp pub_out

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
    test rdi, rdi
    jnz ra_have_p
    xor eax, eax
    test rsi, rsi
    js pub_out                  # realloc(NULL, n<0) = NULL
    jz ra_min                   # realloc(NULL, 0) = malloc(0): a minimum block
    call round_n
    call do_alloc
    jmp pub_out
ra_min:
    mov esi, 24
    call do_alloc
    jmp pub_out
ra_have_p:
    test rsi, rsi
    jg ra_resize
    jl ra_ret0                  # n<0: fails, p stays live
    call valid                  # n==0: free(p), NULL
    test rax, rax
    jz ra_ret0
    call do_free
ra_ret0:
    xor eax, eax
    jmp pub_out
ra_resize:
    call round_n                # rsi = r
    call valid                  # rax = p (rdx = s, r8 = lim) or 0
    test rax, rax
    jz ra_foreign
    cmp rsi, rdx
    ja ra_grow
    mov rcx, rdx                # shrink / same size
    sub rcx, rsi
    cmp rcx, 32
    jb pub_out
    push rax
    mov r10, [rax - 8]
    and r10, 2
    or r10, rsi
    mov [rax - 8], r10          # header = r | P
    lea rdi, [rax + rsi]        # remainder header
    lea rdx, [rcx - 8]
    mov [rdi], rdx              # in-use remainder of size leftover-8
    lea rax, [rdi + 8]
    call do_free                # merge forward / return to the bump pointer
    pop rax
    jmp pub_out
ra_grow:
    lea rcx, [rax + rdx]        # next header
    movabs r10, 0x1111111111111101
    mov r11, [r10]
    movabs r10, 0x1111111111111102
    add r11, r10                # TOP
    cmp rcx, r11
    jne ra_nbr
    lea rcx, [rax + rsi]        # new TOP = d + r
    lea rdi, [rax - 8]
    cmp rdi, r9
    jae ra_top_o
    cmp rcx, r9
    ja ra_move                  # does not fit the primary region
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
ra_top_commit:
    movabs r10, 0x1111111111111102
    mov r11, rcx
    sub r11, r10
    movabs r10, 0x1111111111111101
    mov [r10], r11              # cursor
    mov r10, [rax - 8]
    and r10, 2
    or r10, rsi
    mov [rax - 8], r10          # header = r | P
    lea rdi, [rax + rdx]        # zero [d+s, d+r)
    call zero_mark
    jmp pub_out
ra_nbr:
    cmp rcx, r8
    jae ra_move
    mov r10, [rcx]
    test r10b, 1
    jz ra_move
    and r10, -8
    lea r11, [rdx + r10 + 8]    # combined size
    cmp r11, rsi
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
    jb ra_absorb_all
    mov r10, [rax - 8]
    and r10, 2
    or r10, rsi
    mov [rax - 8], r10          # header = r | P
    lea rdi, [rax + rsi]        # remainder header (free; its successor keeps P)
    sub rcx, 8
    lea r10, [rcx + 1]
    mov [rdi], r10
    mov [rdi + rcx], rcx
    push rax
    push rdx
    lea rax, [rdi + 8]
    mov rdx, rcx
    call insert
    pop rdx
    pop rax
    lea rcx, [rax + rsi]
    jmp ra_nzero
ra_absorb_all:
    mov r10, [rax - 8]
    and r10, 2
    or r10, r11
    mov [rax - 8], r10          # header = combined | P
    lea rcx, [rax + r11]
    cmp rcx, r8
    jae ra_az
    and qword ptr [rcx], -3     # successor: previous block now in use
ra_az:
    lea rcx, [rax + r11]
ra_nzero:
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
    mov r8, rsi
    pop rsi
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
round_n:                        # rsi = max(round8(n), 24); n > 2^46 -> oom
    movabs rax, 0x400000000000
    cmp rsi, rax
    ja oom
    add rsi, 7
    and rsi, -8
    cmp rsi, 24
    jae rn_ok
    mov esi, 24
rn_ok:
    ret

valid:                          # rdi = p -> rax = p, rdx = size, r8 = lim | rax = 0
    xor eax, eax
    test rdi, rdi
    jz v_no
    test dil, 7
    jnz v_no
    movabs rcx, 0x1111111111111105
    cmp rdi, rcx
    jb v_no
    cmp rdi, r9
    jb v_rng
    movabs rcx, 0x1111111111111106
    cmp rdi, rcx
    jb v_no
    cmp rdi, [r9 + 512]
    jae v_no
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
    movabs r10, 0x1111111111111102
    add r8, r10                 # TOP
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

unlink:                         # rax = d; clobbers rcx r10 r11
    mov r10, [rax]
    mov r11, [rax + 8]
    test r11, r11
    jz ul_head
    mov [r11], r10
    jmp ul_nx
ul_head:
    call index_d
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

insert:                         # rax = d (header written), rdx = size; clobbers rcx r10
    call index_d
    jbe in_exact                # one size in the list: no bound
    cmp rdx, [r9 + rcx*8 - 2480]
    jbe in_exact
    mov [r9 + rcx*8 - 2480], rdx
in_exact:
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
    shr rcx, 3                  # index; "be" holds after it for an exact list only
    cmp rcx, 127
    jbe ix_exact
    bsr rcx, rcx                # highest bit of the size, less 3
    add ecx, 121
ix_exact:
    lea ecx, [rcx + 320]
    ret

zero_mark:                      # zero [rdi, rcx) below the region high water,
    lea r10, [r9 + 560]         # then raise it to rcx; keeps rax rdx rsi r8
    cmp rdi, r9
    jb zm_r
    lea r10, [r9 + 568]
zm_r:
    mov r11, [r10]
    cmp rcx, r11
    jbe zm_c
    mov [r10], rcx
    mov rcx, r11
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

do_alloc:                       # rsi = r (rounded) -> rax = zeroed block; keeps rsi
    tick 600
    mov rcx, rsi
    call index
    jbe da_find                 # below 1024: the first non-empty list fits, no scan
    cmp rsi, [r9 + rcx*8 - 2480]
    ja da_higher                # nothing in list rcx is that large: skip the scan
    mov rax, [r9 + rcx*8]
    xor r8d, r8d                # largest size the scan saw
da_scan:
    test rax, rax
    jz da_miss
    tick 616
    mov rdx, [rax - 8]
    and rdx, -8
    cmp rdx, rsi
    jae da_take
    cmp rdx, r8
    jbe da_next
    mov r8, rdx
da_next:
    mov rax, [rax]
    jmp da_scan
da_miss:
    mov [r9 + rcx*8 - 2480], r8 # whole list scanned: its exact largest size
da_higher:
    inc ecx
da_find:                        # the first non-empty list from index rcx on: every
    mov edx, ecx                # block in it fits
    shr edx, 6
    mov rdx, [r9 + rdx*8]
    shr rdx, cl
    bsf rdx, rdx
    jnz da_found
    or cl, 63
    inc cl                      # the next word of the map; 0 behind index 511
    jnz da_find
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
    mov r10, [rax - 8]
    and r10, 2
    or r10, rsi
    mov [rax - 8], r10
    lea rdi, [rax + rsi]
    sub r8, 8
    lea r10, [r8 + 1]
    mov [rdi], r10
    mov [rdi + r8], r8
    push rax
    lea rax, [rdi + 8]
    mov rdx, r8
    call insert
    pop rax
    mov rdx, rsi
    jmp da_zero
da_all:
    and qword ptr [rax - 8], -2
    lea rdi, [rax + rdx]
    call lim
    cmp rdi, r8
    jae da_zero
    and qword ptr [rdi], -3
da_zero:
    mov rdi, rax
    lea rcx, [rax + rdx]
    jmp zero_mark
da_bump:
    movabs r10, 0x1111111111111101
    mov rcx, [r10]
    movabs r10, 0x1111111111111102
    lea rax, [r10 + rcx]        # TOP
    lea rdx, [rax + rsi + 8]
    cmp rax, r9
    ja da_in_o
    cmp rdx, r9
    jbe da_commit
.ifdef RET0
    call da_premap              # a refused map returns before the tail changes
.endif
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
    mov rdx, rdi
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
da_commit:
    movabs r10, 0x1111111111111102
    mov rcx, rdx
    sub rcx, r10
    movabs r10, 0x1111111111111101
    mov [r10], rcx
    mov [rax], rsi
    add rax, 8
    mov rdx, rsi
    jmp da_zero

do_free:                        # rax = d, rdx = size of a validated live block
    lea rdi, [rax - 8]          # h
    call lim
    mov rsi, [rdi]
    and rsi, 2
    lea rax, [rdi + rdx + 8]    # next header
    cmp rax, r8
    jae df_bwd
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
    movabs r10, 0x1111111111111101
    mov rcx, [r10]
    movabs r11, 0x1111111111111102
    add rcx, r11
    cmp rax, rcx
    je df_retreat
    lea rcx, [rdx + 1]
    mov [rdi], rcx
    mov [rdi + rdx], rdx
    cmp rax, r8
    jae df_ins
    or qword ptr [rax], 2
df_ins:
    lea rax, [rdi + 8]
    jmp insert
df_retreat:
    mov rcx, rdi
    sub rcx, r11
    mov [r10], rcx              # cursor = h
    lea r10, [r9 + 560]
    cmp rdi, r9
    jb df_r1
    lea r10, [r9 + 568]
df_r1:
    mov r11, [r10]
    lea rax, [rdi + 4095]
    and rax, -4096
    mov rcx, r11
    sub rcx, rax
    cmp rcx, 0x100000
    jl df_out
    push rdi
    push rsi
    push rdx
    push r10
    push rax
    mov rdi, rax
    mov rsi, rcx
    mov edx, 4
    mov eax, 28
    syscall
    mov rcx, rax
    pop rax
    pop r10
    pop rdx
    pop rsi
    pop rdi
    test rcx, rcx
    jnz df_out
    mov [r10], rax              # pages above the new top read zero again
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
rt_end:
