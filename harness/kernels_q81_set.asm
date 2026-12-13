; The SASS harness/q81_bench.asm times, and nothing else. The whole upstream set
; takes nasm 1.4 s to assemble; this one a fraction of that, which is what a
; candidate search pays for every genome:
;
;     make -C harness KERNELS_ASM=$PWD/harness/kernels_q81_set.asm SSE2=1
;
; It is also the shape of a candidate file: sass_kernels_start and
; sass_kernels_end bracket what the harness uploads, and the two matvec kernels
; must sit in it. The instruction macros and the kernel sources are llm.asm's
; own, reached through the Makefile's include paths. The constants and the pad
; macro below are copies of what the dp4a file takes from kernels_sm86.asm and
; kernels_q4k_sm86.asm, which are not included here; test_kernels_set.py fails
; if a copy stops matching the full set.
;
; S_Q4K_PAD_256 measures its padding from sass_q4k_kernels_start. The full set
; puts that label on its first Q4_K kernel; here the first kernel of all is one.

bits 64
default rel

%include "sass_sm86.inc"
%include "q4k/sass_q4k_ext.inc"

%define F32_ZERO                0x00000000
%define F32_ONE                 0x3f800000
%define F32_NEG_LOG2E           0xbfb8aa3b  ; -1.44269504f
%define F32_NEG_80              0xc2a00000  ; -80.0f
%define F32_POS_80              0x42a00000  ; +80.0f
%define F32_127                 0x42fe0000  ; 127.0f
%define F32_INV_127             0x3c010204  ; 1.0f / 127.0f
%define F32_MAGIC_B0            0x4b000000
%define F32_NEG_MAGIC_B0        0xcb000000
%define F32_MAGIC_B1            0x47000000
%define F32_NEG_MAGIC_B1        0xc7000000

; Pad current position up to next 256-byte boundary with valid SM86 NOPs
%macro S_Q4K_PAD_256 0
    %rep 16
        %if (($ - sass_q4k_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

section .rodata

align 256
global sass_kernels_start
global sass_kernels_end
sass_kernels_start:
sass_q4k_kernels_start:

%include "q4k/kernels_q4k_dp4a_sm86.asm"

sass_kernels_end:
