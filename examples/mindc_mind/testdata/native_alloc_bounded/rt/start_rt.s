.intel_syntax noprefix
.text
# The start of a native image (nb_start.mind emits these bytes; the allocator smoke assembles this file and compares).
# The header of an image names file parts only. This code reserves the heap, the gap and the stack at their fixed addresses
# with one mapping WITHOUT rights (the system counts no page of it), gives the stack its rights (MAP_NORESERVE: not counted in
# the normal mode of the system) and opens the first page of the heap. The words of the allocator: with the free-list
# runtime the state page is the last page of the heap, [ST+528] the open end. The bump allocator hands out the heap to its
# last byte, so its words stand in one page more, behind the top of the stack: [S] the open end, [S+8] grow, [S+16] try. The rest of the heap is opened in
# steps, when the cursor passes the open end: 2 MiB, and from 32 MiB on an eighth of the cursor or less. The ELF entry is `start`; the program's own entry follows its last byte.
# --defsym: ARENA (bytes of the heap), STACK (first byte of the stack), SLEN (its bytes), one of BUMP=1, RET0=1 (BUMP with a
# second entry that returns the carry flag), neither (the free-list runtime follows and opens its pages itself), and
# TEXT = address of the second line, when it stands in front of the literals and not here.
.set A, 0x1000000
.set STATE, A + ARENA - 4096
.set S, STACK + SLEN
.ifdef BUMP
full_line:
    .ascii "error: native arena exhausted\n"
.endif
.ifndef TEXT
no_line:
    .incbin "line.txt"
.endif
.ifdef BUMP
# rdi = A, rcx = S, rdx = the new cursor above the open end: open whole steps to at least 4 KiB behind it, or to the end of
# the heap. [S] stays 4 KiB in front of the open end. Keeps all registers but r11.
grow:
    push rax
    push rcx
    push rsi
    push rdx
    mov eax, ARENA - 8          # the largest cursor
    cmp rdx, rax
    ja 1f
    lea rsi, [rdx + 4096]
    cmp rsi, rax
    cmova rsi, rax              # so far it has to be open
    sub rax, rsi
    mov ecx, esi                # the step is 2^n, n = the highest bit of that/8 and at least 21
    shr ecx, 3
    or ecx, 0x200000
    bsr ecx, ecx
    neg ecx
    shl rax, cl                 # the rest of the heap modulo the step
    shr rax, cl
    add rsi, rax                # the new open end, counted as the cursor
    push rsi
    add rsi, 8
    push 3
    pop rdx
    push 10
    pop rax                     # mprotect(A, open end, read + write)
    syscall
    test eax, eax
    pop rax
    jnz 1f
    sub rax, 4096
    pop rdx
    pop rsi
    pop rcx
    mov [rcx], rax
    pop rax
    ret
1:
.ifdef RET0
    pop rdx
    pop rsi
    pop rcx
    pop rax
    stc
    ret
grow_or_stop:
    call grow
    jb full
    ret
.endif
full:
    lea rsi, [rip + full_line]
    push 30
    pop rdx
    jmp say
.endif
refuse:
.ifdef TEXT
    mov esi, TEXT
.else
    lea rsi, [rip + no_line]
.endif
    push LINE
    pop rdx
say:
    push 2
    pop rdi
    push 1
    pop rax                     # write(2, line)
    syscall
    push 70
    pop rdi
    mov eax, 231                # exit_group(70)
    syscall
start:
.ifdef BUMP
.set MORE, 4096
.else
.set MORE, 0
.endif
    mov edi, A
    movabs rsi, STACK + SLEN + MORE - A
    xor edx, edx
    xor r9d, r9d
    mov r10d, 0x104022          # MAP_PRIVATE | ANONYMOUS | NORESERVE | FIXED_NOREPLACE
    push 9
    pop rax                     # mmap; a system that does not know the last flag may answer with another address
    syscall
    cmp rax, rdi
2:  jne refuse
    mov edi, STACK
    movabs rsi, SLEN + MORE
    mov dl, 3
    push 10
    pop rax
    syscall
    test eax, eax
3:  jnz 2b
    sub rsi, 0x4000000 + MORE          # a core file holds the 64 MiB at the top of the stack; an old system says no, which is no fault
    mov dl, 16
    mov al, 28                  # madvise(MADV_DONTDUMP)
    syscall
    mov edi, A
    mov esi, 4096
    mov dl, 3
    push 10
    pop rax
    syscall
    test eax, eax
4:  jnz 3b
.ifndef BUMP
    mov edi, STATE
    mov al, 10
    syscall
    test eax, eax
    jnz 4b
.else
.ifdef RET0
    lea rax, [rip + grow_or_stop]
.else
    lea rax, [rip + grow]
.endif
    movabs [S + 8], rax
.ifdef RET0
    lea rax, [rip + grow]
    movabs [S + 16], rax
.endif
.endif
