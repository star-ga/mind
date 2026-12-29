# The kernels `%cols` (kstart to kend) and `%cola` (astart to aend) of nb_opt_cols_kernel.mind. Its words are the bytes that
# `as --64` makes of these two parts, filled up to 8 bytes with nop. Each is a function here for a test with a C program:
# cols(block, first address, bytes of a row, columns). The row `cols_kernels` compares the emitter with the bytes.
.intel_syntax noprefix
.text
.globl cols
cols:
mov r11,rcx
mov rcx,rdx
mov rdx,rsi
.globl kstart
kstart:
mov [rdi+512],rdx
mov [rdi+520],rcx
mov [rdi+528],r11
mov qword ptr [rdi+552],1
cmp r11,16
jne lanes
mov r8,[rdi+256]
mov r9,[rdi+384]
mov eax,15
ends:
mov r10,[rdi+256+rax*8]
cmp r10,r8
cmovg r8,r10
mov r10,[rdi+384+rax*8]
cmp r10,r9
cmovl r9,r10
dec eax
jnz ends
mov [rdi+536],r8
mov [rdi+544],r9
sub r9,r8
cmp r9,4
jl lanes
mov qword ptr [rdi+552],0
lanes:
xor esi,esi
cmp rsi,[rdi+528]
jge laned
lane:
mov r8,[rdi+256+rsi*8]
mov r11,[rdi+384+rsi*8]
cmp qword ptr [rdi+552],0
cmove r11,[rdi+536]
mov r9,r11
sub r11,r8
jle next
mov [rdi+256+rsi*8],r9
mov rcx,[rdi+520]
imul r8,rcx
add r8,[rdi+512]
lea rdx,[rsi+rsi*2]
add rdx,r8
imul r10,rsi,288
lea r10,[rdi+r10+576]
movsd xmm0,[rdi+rsi*8]
movsd xmm1,[rdi+128+rsi*8]
row:
cvttsd2si eax,xmm0
addsd xmm0,xmm1
and eax,63
mov eax,[r10+rax*4]
mov [rdx],ax
shr eax,16
mov [rdx+2],al
add rdx,rcx
dec r11
jnz row
movsd [rdi+rsi*8],xmm0
next:
inc rsi
cmp rsi,[rdi+528]
jl lane
laned:
cmp qword ptr [rdi+552],0
jne done
mov qword ptr [rdi+552],1
mov rcx,[rdi+520]
mov rdx,[rdi+536]
mov r9,[rdi+544]
mov r11,r9
sub r11,rdx
imul rdx,rcx
add rdx,[rdi+512]
mov eax,15
all:
mov [rdi+256+rax*8],r9
dec eax
jns all
movabs r8,0x3F0000003F
movupd xmm0,[rdi+0]
movupd xmm1,[rdi+16]
movupd xmm2,[rdi+32]
movupd xmm3,[rdi+48]
movupd xmm4,[rdi+64]
movupd xmm5,[rdi+80]
movupd xmm6,[rdi+96]
movupd xmm7,[rdi+112]
both:
cvttpd2dq xmm8,xmm0
addpd xmm0,[rdi+128]
movq rax,xmm8
and rax,r8
mov esi,eax
shr rax,32
mov r9d,[rdi+rsi*4+576]
mov r10d,[rdi+rax*4+864]
mov [rdx+0],r9d
mov [rdx+3],r10d
cvttpd2dq xmm8,xmm1
addpd xmm1,[rdi+144]
movq rax,xmm8
and rax,r8
mov esi,eax
shr rax,32
mov r9d,[rdi+rsi*4+1152]
mov r10d,[rdi+rax*4+1440]
mov [rdx+6],r9d
mov [rdx+9],r10d
cvttpd2dq xmm8,xmm2
addpd xmm2,[rdi+160]
movq rax,xmm8
and rax,r8
mov esi,eax
shr rax,32
mov r9d,[rdi+rsi*4+1728]
mov r10d,[rdi+rax*4+2016]
mov [rdx+12],r9d
mov [rdx+15],r10d
cvttpd2dq xmm8,xmm3
addpd xmm3,[rdi+176]
movq rax,xmm8
and rax,r8
mov esi,eax
shr rax,32
mov r9d,[rdi+rsi*4+2304]
mov r10d,[rdi+rax*4+2592]
mov [rdx+18],r9d
mov [rdx+21],r10d
cvttpd2dq xmm8,xmm4
addpd xmm4,[rdi+192]
movq rax,xmm8
and rax,r8
mov esi,eax
shr rax,32
mov r9d,[rdi+rsi*4+2880]
mov r10d,[rdi+rax*4+3168]
mov [rdx+24],r9d
mov [rdx+27],r10d
cvttpd2dq xmm8,xmm5
addpd xmm5,[rdi+208]
movq rax,xmm8
and rax,r8
mov esi,eax
shr rax,32
mov r9d,[rdi+rsi*4+3456]
mov r10d,[rdi+rax*4+3744]
mov [rdx+30],r9d
mov [rdx+33],r10d
cvttpd2dq xmm8,xmm6
addpd xmm6,[rdi+224]
movq rax,xmm8
and rax,r8
mov esi,eax
shr rax,32
mov r9d,[rdi+rsi*4+4032]
mov r10d,[rdi+rax*4+4320]
mov [rdx+36],r9d
mov [rdx+39],r10d
cvttpd2dq xmm8,xmm7
addpd xmm7,[rdi+240]
movq rax,xmm8
and rax,r8
mov esi,eax
shr rax,32
mov r9d,[rdi+rsi*4+4608]
mov r10d,[rdi+rax*4+4896]
mov [rdx+42],r9d
mov [rdx+45],r10w
shr r10d,16
mov [rdx+47],r10b
add rdx,rcx
dec r11
jnz both
movupd [rdi+0],xmm0
movupd [rdi+16],xmm1
movupd [rdi+32],xmm2
movupd [rdi+48],xmm3
movupd [rdi+64],xmm4
movupd [rdi+80],xmm5
movupd [rdi+96],xmm6
movupd [rdi+112],xmm7
jmp lanes
done:
.globl kend
kend:
ret
.globl cola
cola:
mov r11,rcx
mov rcx,rdx
mov rdx,rsi
.globl astart
astart:
mov [rdi+512],rdx
mov [rdi+528],r11
xor esi,esi
lane2:
mov r8,[rdi+256+rsi*8]
mov r11,[rdi+384+rsi*8]
sub r11,r8
jle next2
imul r8,rcx
add r8,[rdi+512]
lea rdx,[rsi+rsi*2]
add rdx,r8
imul r10,rsi,288
lea r10,[rdi+r10+576]
movsd xmm0,[rdi+rsi*8]
row2:
cvttsd2si eax,xmm0
addsd xmm0,[rdi+128+rsi*8]
and eax,63
mov eax,[r10+rax*4]
mov [rdx],ax
shr eax,16
mov [rdx+2],al
add rdx,rcx
dec r11
jnz row2
next2:
inc rsi
cmp rsi,[rdi+528]
jl lane2
.globl aend
aend:
ret
.section .note.GNU-stack,"",@progbits
