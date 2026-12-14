; Standalone Stage B parity, repeatability, ABBA benchmark, and stress harness
; for k_matvec_q4_k_q8_1 and k_matvec_q4_k_q8_1_4w (160 B/blk planar Q4_K).
; Host code uses integer and SSE2 instructions only (no AVX/VEX/FMA).

bits 64
default rel

%include "nvrm_consts.inc"

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16
%define GPU_ALLOC_CACHED    32

%define Q4K_PLANAR_BLK      160
%define CANARY_WORDS        64
%define CANARY_BYTES        256
%define CANARY_MAGIC        0xdeadbeef

%define CTRL_BYTES          0x40000
%define CTRL_SEM_OFF        0x00100
%define CTRL_PB_OFF         0x00200
%define CTRL_CBUF0_OFF      0x00400
%define CBUF0_SLOTS         16
%define CBUF0_SLOT_STRIDE   1024
%define CTRL_CHAIN_OFF      0x04800
%define CTRL_CHAIN5_OFF     0x10000

%define VRAM_W_BYTES        (256 << 20)
%define VRAM_XQ_BYTES       (1 << 20)
%define VRAM_XDS_BYTES      (1 << 20)
%define VRAM_Y_BYTES        (4 << 20)
%define STAGE_BYTES         (32 << 20)

%define HOST_W_BYTES        (80 << 20)
%define HOST_X_BYTES        (1 << 20)
%define HOST_Y_BYTES        (1 << 20)
; check_shape bounds x and y by the host buffers; the VRAM ones must not be smaller.
%if (VRAM_XQ_BYTES < HOST_X_BYTES) || (VRAM_XDS_BYTES < HOST_X_BYTES / 4) || (VRAM_Y_BYTES < HOST_Y_BYTES)
%error "check_shape: a VRAM x or y buffer is smaller than its host buffer"
%endif

extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
%ifdef SASS_SM120
extern gpu_qmd_to_v5
%endif
extern gpu_dma_copy
extern g_gpu

extern sys_mmap_anon
extern sys_write_all
extern sys_clock_ns
extern sys_exit_group
extern str_eq
extern parse_u64
extern write_cstr
extern write_u64
extern sys_print_hex64

extern sass_kernels_start
extern sass_kernels_end
extern k_matvec_q4_k_q8_1
extern k_matvec_q4_k_q8_1_4w

section .rodata
align 16
d_abs_mask:     dq 0x7fffffffffffffff, 0
d_tol_strict:   dq 0.00001
d_tol_floor:    dq 0.00001
d_ten:          dq 10.0
d_half_f16_0:   dd 0x3c00       ; 1.0 (unused placeholder)
d_scale_dx:     dq 0x3c80, 0x3d00, 0x3c00, 0x3900 ; 1/64, 1/32, 1/128, 1/1024
d_tenth_f64:    dq 0.1
d_eighth_f32:   dd 0.125
align 16
d_eight_pd:      dq 8.0, 8.0
d_word_0f:      times 8 dw 0x000f
align 16
d_f32_abs:      times 4 dd 0x7fffffff
h_digits:       db "0123456789abcdef"
; The twelve shapes of the plain Q4_K matvecs in the three files of the first model set,
; as artifacts/e2e_t_ef/plain_launches.txt reads them from the files: M and K
pair_shapes:    dd 1024, 2048, 3072, 1024, 4096, 1024, 1024, 3072
                dd 2048, 2048, 3072, 2048, 4096, 2048, 2048, 6144
                dd 2560, 4096, 5120, 2560, 6144, 2560, 2560, 9728

arg_gpu:        db "--gpu", 0
arg_test_only:  db "--test-only", 0
arg_bench_only: db "--bench-only", 0
arg_l2_mb:      db "--l2-mb", 0
arg_iters:      db "--iters", 0
arg_rounds:     db "--rounds", 0
arg_stress:     db "--stress", 0
arg_seed:       db "--seed", 0
arg_shape:      db "--shape", 0
arg_regs:       db "--regs", 0
arg_pair:       db "--pair-bitwise", 0

str_v_1w:       db "1w", 0
str_v_4w:       db "4w", 0
str_s_a1:       db "A1", 0
str_s_b1:       db "B1", 0
str_s_b2:       db "B2", 0
str_s_a2:       db "A2", 0

str_t_zeros_4w: db "k_matvec_q4_k_q8_1_4w_zeros", 0
str_t_zeros_1w: db "k_matvec_q4_k_q8_1_zeros", 0
str_t_rand_4w:  db "k_matvec_q4_k_q8_1_4w_512", 0
str_t_rand_1w:  db "k_matvec_q4_k_q8_1_512", 0
str_t_add_4w:   db "k_matvec_q4_k_q8_1_4w_addres", 0
str_t_add_1w:   db "k_matvec_q4_k_q8_1_addres", 0
str_t_rep_4w:   db "k_matvec_q4_k_q8_1_4w_repeat", 0
str_t_rep_1w:   db "k_matvec_q4_k_q8_1_repeat", 0
; At the scale the benchmark times; the cases above stop at M = 5, K = 1024.
str_t_b4w:      db "k_matvec_q4_k_q8_1_4w_M128_K12288", 0
str_t_b1w:      db "k_matvec_q4_k_q8_1_M128_K12288", 0
str_t_f4w:      db "k_matvec_q4_k_q8_1_4w_M5120_K17408", 0
str_t_f1w:      db "k_matvec_q4_k_q8_1_M5120_K17408", 0
; The shape this run is going to time; the line carries its M and K.
str_t_sh_4w:     db "k_matvec_q4_k_q8_1_4w_shape", 0
str_t_sh_1w:     db "k_matvec_q4_k_q8_1_shape", 0

j_init_1:       db '{"kind":"init","gpu":', 0
j_init_2:       db ',"sm120":', 0
j_init_3:       db ',"sass_bytes":', 0
j_init_4:       db ',"l2_mb":', 0
j_init_5:       db ',"seed":', 0
j_init_6:       db ',"regs":', 0
j_end_obj:      db '}', 10, 0

j_par_1:        db '{"kind":"parity","name":"', 0
j_par_2:        db '","M":', 0
j_par_3:        db ',"K":', 0
j_par_4:        db ',"add_res":', 0
j_par_5:        db ',"pass":', 0
j_par_6:        db ',"canary_ok":', 0
j_par_7:        db ',"max_abs":', 0
j_par_8:        db ',"rel_l2":', 0
j_par_9:        db ',"reason":"', 0
j_par_10:       db '"}', 10, 0

; What check_parity_strict stopped on.
str_r_ok:       db 'ok', 0
str_r_canary:   db 'canary', 0
str_r_nan:      db 'nan_inf', 0
str_r_nonzero:  db 'nonzero', 0
str_r_tol:      db 'tolerance', 0

j_rep_1:        db '{"kind":"repeat","name":"', 0
j_rep_2:        db '","runs":', 0
j_rep_3:        db ',"bit_exact":', 0
j_rep_4:        db ',"canary_ok":', 0

j_pair_1:       db '{"kind":"pair_bitwise","M":', 0
j_pair_2:       db ',"K":', 0
j_pair_3:       db ',"add_res":', 0
j_pair_4:       db ',"words":', 0
j_pair_5:       db ',"diff_words":', 0
j_pair_6:       db ',"max_abs":', 0
j_pair_7:       db ',"canary_ok":', 0
j_pair_8:       db ',"digest_4w":"', 0
j_pair_9:       db '","digest_1w":"', 0
j_pair_10:      db '"}', 10, 0

j_bch_1:        db '{"kind":"bench","shape":"', 0
j_bch_2:        db 'x', 0
j_bch_3:        db '","variant":"', 0
j_bch_4:        db '","round":', 0
j_bch_5:        db ',"slot":"', 0
j_bch_6:        db '","iters":', 0
j_bch_7:        db ',"n_rot":', 0
j_bch_8:        db ',"bytes_160":', 0
j_bch_9:        db ',"elapsed_ns":', 0

j_str_1:        db '{"kind":"stress","variant":"', 0
j_str_2:        db '","launches":', 0
j_str_3:        db ',"pass":', 0
j_str_4:        db ',"elapsed_ns":', 0

j_fail_init:    db '{"kind":"error","stage":"gpu_init","code":', 0
j_fail_alloc:   db '{"kind":"error","stage":"alloc"}', 10, 0
j_fail_shape:   db '{"kind":"error","stage":"shape"}', 10, 0
j_fail_args:    db '{"kind":"error","stage":"args"}', 10, 0
j_true:         db 'true', 0
j_false:        db 'false', 0
str_e_neg:      db 'e-', 0

; 9 benchmark shapes: (M, K) pairs
align 8
bench_shapes:
    dq 4096,  4096
    dq 12288, 4096
    dq 4096,  12288
    dq 5120,  5120
    dq 17408, 5120
    dq 5120,  17408
    dq 5120,  25600
    dq 1024,  3072
    dq 2048,  2048
%define NUM_BENCH_SHAPES 9

section .data
g_gpu_idx:      dq 0
g_run_tests:    dq 1
g_run_bench:    dq 1
g_l2_mb:        dq 3
g_regs:         dq 48                 ; registers per thread the launch asks for, as the engine does
g_iters:        dq 32
g_rounds:       dq 6
g_stress_n:     dq 0
g_pair_only:    dq 0                 ; --pair-bitwise: the pair mode alone, then exit
g_rng_state:    dq 0x9e3779b97f4a7c15

section .bss
g_code_va:      resq 1
g_ctrl_va:      resq 1
g_stage_va:     resq 1
g_vram_w:       resq 1
g_vram_xq:      resq 1
g_vram_xds:     resq 1
g_vram_y:       resq 1

g_host_w:       resq 1
g_host_xq_pair: resq 1
g_host_xq_raw:  resq 1
g_host_xds:     resq 1
g_host_y_init:  resq 1
g_host_y_buf:   resq 1
g_host_y_ref:   resq 1
g_host_y_rep0:  resq 1

g_fail_cnt:     resq 1
g_last_canary:  resq 1
g_last_max_abs: resq 1
g_last_rel_l2:  resq 1
g_last_reason:  resq 1
; --shape M K: the one shape the benchmark times; 0 in M runs the table.
g_shape_m:      resq 1
g_shape_k:      resq 1

section .text
global _start
; For harness/q81_checker_test.asm, which calls the checker on the CPU.
global check_parity_strict
global init_canaries
global g_last_reason
global g_last_rel_l2

out_cstr:
    mov     rsi, rdi
    mov     edi, 1
    jmp     write_cstr

out_u64:
    mov     rsi, rdi
    mov     edi, 1
    jmp     write_u64

out_bool:
    test    rdi, rdi
    jz      .f
    lea     rdi, [rel j_true]
    jmp     out_cstr
.f:
    lea     rdi, [rel j_false]
    jmp     out_cstr

; out_hex64(rdi): the number as sixteen lowercase hexadecimal digits
out_hex64:
    sub     rsp, 40
    mov     [rsp], rdi
    lea     r8, [rel h_digits]
    mov     ecx, 60                 ; the shift of the next nibble, from the top
    lea     r9, [rsp + 8]
.lp:
    mov     rax, [rsp]
    mov     rdx, rax
    shr     rdx, cl
    and     edx, 15
    mov     al, [r8 + rdx]
    mov     [r9], al
    inc     r9
    sub     ecx, 4
    jns     .lp
    mov     edi, 1
    lea     rsi, [rsp + 8]
    mov     edx, 16
    call    sys_write_all
    add     rsp, 40
    ret

; digest64(rdi = words, esi = their number): FNV-1a over the 4 * esi bytes of the words as
; they lie in memory; in rax. Two binaries cannot share a buffer, so what they print of an
; output is compared: the same digest is the same bits, bar a collision.
digest64:
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    mov     ecx, esi
    shl     ecx, 2
    jecxz   .done
.lp:
    movzx   edx, byte [rdi]
    xor     rax, rdx
    imul    rax, r8
    inc     rdi
    dec     ecx
    jnz     .lp
.done:
    ret

; SSE2 scalar f64 scientific-like fixed-exponent print: "0" or "N.NNNNNNe-K"
out_f64:
    push    rbx
    push    r12
    sub     rsp, 32
    xorpd   xmm1, xmm1
    ucomisd xmm0, xmm1
    jp      .is_zero
    ja      .pos
    mov     byte [rsp], '0'
    mov     edi, 1
    lea     rsi, [rsp]
    mov     edx, 1
    call    sys_write_all
    jmp     .done
.is_zero:
    mov     byte [rsp], '0'
    mov     edi, 1
    lea     rsi, [rsp]
    mov     edx, 1
    call    sys_write_all
    jmp     .done
.pos:
    xor     ebx, ebx            ; negative exp count
.scale_up:
    movsd   xmm2, [rel d_ten]
    movsd   xmm1, xmm0
    mov     rax, 0x3ff0000000000000 ; 1.0
    movq    xmm3, rax
    ucomisd xmm0, xmm3
    jae     .scaled
    mulsd   xmm0, xmm2
    inc     ebx
    cmp     ebx, 20
    jb      .scale_up
.scaled:
    mov     rax, 1000000
    cvtsi2sd xmm1, rax
    mulsd   xmm0, xmm1
    cvttsd2si r12, xmm0         ; 7 digits
    xor     edx, edx
    mov     rax, r12
    mov     rcx, 1000000
    div     rcx
    push    rdx
    mov     rdi, rax
    call    out_u64
    mov     byte [rsp + 8], '.'
    mov     edi, 1
    lea     rsi, [rsp + 8]
    mov     edx, 1
    call    sys_write_all
    pop     rax
    lea     rcx, [rsp + 16]
    mov     edx, 6
.dig_lp:
    xor     r8d, r8d
    xchg    rdx, r8
    xor     edx, edx
    mov     r9, 10
    div     r9
    add     dl, '0'
    dec     r8d
    mov     [rcx + r8], dl
    test    r8d, r8d
    mov     rdx, r8
    jnz     .dig_lp
    mov     edi, 1
    mov     rsi, rcx
    mov     edx, 6
    call    sys_write_all
    lea     rdi, [rel str_e_neg]
    call    out_cstr
    mov     edi, ebx
    call    out_u64
.done:
    add     rsp, 32
    pop     r12
    pop     rbx
    ret

rng_u64:
    mov     rax, [rel g_rng_state]
    mov     rcx, rax
    shl     rcx, 13
    xor     rax, rcx
    mov     rcx, rax
    shr     rcx, 7
    xor     rax, rcx
    mov     rcx, rax
    shl     rcx, 17
    xor     rax, rcx
    mov     [rel g_rng_state], rax
    ret

; f16_to_f32(edi = uint16) -> xmm0 (float32) using scalar SSE2
f16_to_f32:
    mov     eax, edi
    mov     edx, eax
    and     edx, 0x8000
    shl     edx, 16
    mov     ecx, eax
    shr     ecx, 10
    and     ecx, 0x1f
    and     eax, 0x3ff
    test    ecx, ecx
    jz      .zero
    cmp     ecx, 31
    je      .zero
    add     ecx, 112
    shl     ecx, 23
    shl     eax, 13
    or      eax, ecx
    or      eax, edx
    movd    xmm0, eax
    ret
.zero:
    movd    xmm0, edx
    ret

; gen_q4k_planar(rdi = dst, rsi = M, rdx = K, rcx = zero_mode)
gen_q4k_planar:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32
    mov     r12, rdi
    mov     [rsp + 0], rsi      ; M
    mov     [rsp + 8], rdx      ; K
    mov     [rsp + 16], rcx     ; zero_mode
    mov     r14, rdx
    shr     r14, 8              ; nb = K / 256
    mov     rax, rdx
    shr     rax, 1              ; K / 2
    mov     [rsp + 24], rax
    xor     ebx, ebx            ; row
.row_lp:
    cmp     rbx, [rsp + 0]
    jae     .done
    mov     rax, r14
    imul    rax, Q4K_PLANAR_BLK
    imul    rax, rbx
    lea     r13, [r12 + rax]    ; row_base
    ; Fill qs[nb * 128]
    mov     rbp, r14
    shl     rbp, 5              ; dwords = nb * 32
    xor     r15d, r15d
.qs_lp:
    cmp     r15, rbp
    jae     .qs_done
    xor     eax, eax
    cmp     qword [rsp + 16], 0
    jne     .qs_st
    call    rng_u64
.qs_st:
    mov     [r13 + r15*4], eax
    inc     r15
    jmp     .qs_lp
.qs_done:
    add     r13, [rsp + 24]     ; header base = row_base + K/2
    xor     ebp, ebp            ; blk
.hdr_lp:
    cmp     rbp, r14
    jae     .next_row
    cmp     qword [rsp + 16], 0
    jne     .hdr_zero
    ; d in ~[0.0078..0.0312] f16, dmin in ~[0.00097..0.0078] f16
    mov     ax, 0x2000          ; 0.0078125
    mov     dx, 0x1800          ; 0.00390625
    jmp     .grp_lp_init
.hdr_zero:
    xor     eax, eax
    xor     edx, edx
.grp_lp_init:
    xor     r15d, r15d          ; group c = 0..3
.grp_lp:
    cmp     r15d, 4
    jae     .next_hdr
    mov     [r13 + 0], ax
    mov     [r13 + 2], dx
    cmp     qword [rsp + 16], 0
    jne     .grp_z
    push    rax
    push    rdx
    call    rng_u64
    and     eax, 0x3f3f3f3f
    mov     [r13 + 4], eax
    pop     rdx
    pop     rax
    jmp     .grp_n
.grp_z:
    mov     dword [r13 + 4], 0
.grp_n:
    add     r13, 8
    inc     r15d
    jmp     .grp_lp
.next_hdr:
    inc     rbp
    jmp     .hdr_lp
.next_row:
    inc     rbx
    jmp     .row_lp
.done:
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gen_q8_1_paired(rdi = xq_pair, rsi = xds, rdx = xq_raw, rcx = K, r8 = zero_mode)
gen_q8_1_paired:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx            ; K
    mov     rbx, r8             ; zero_mode
    xor     ebp, ebp            ; idx
.x_lp:
    cmp     rbp, r15
    jae     .x_done
    xor     eax, eax
    test    rbx, rbx
    jnz     .x_st
    call    rng_u64
    and     eax, 0x7f
    sub     eax, 64
.x_st:
    mov     [r14 + rbp], al
    ; p = (idx & ~0x3c) | ((idx >> 3) & 4) + ((idx & 0x1c) * 2)
    mov     rcx, rbp
    and     rcx, -0x3d
    mov     rdx, rbp
    shr     rdx, 3
    and     rdx, 4
    or      rcx, rdx
    mov     rdx, rbp
    and     rdx, 0x1c
    shl     rdx, 1
    add     rcx, rdx
    mov     [r12 + rcx], al
    inc     rbp
    jmp     .x_lp
.x_done:
    mov     rbp, r15
    shr     rbp, 5              ; n_q8 = K / 32
    xor     ecx, ecx            ; blk b
.b_lp:
    cmp     rcx, rbp
    jae     .done
    test    rbx, rbx
    jnz     .b_z
    mov     r9, rcx
    shl     r9, 5
    add     r9, r14
    xor     r10d, r10d          ; sum_xq
    xor     r11d, r11d
.s_lp:
    movsx   eax, byte [r9 + r11]
    add     r10d, eax
    inc     r11d
    cmp     r11d, 32
    jb      .s_lp
    push    rcx
    mov     edi, 0x2400         ; 0.015625
    call    f16_to_f32
    pop     rcx
    movss   [r13 + rcx*8 + 0], xmm0
    cvtsi2ss xmm1, r10d
    mulss   xmm1, xmm0
    mulss   xmm1, [rel d_eighth_f32]
    movss   [r13 + rcx*8 + 4], xmm1
    jmp     .b_n
.b_z:
    mov     qword [r13 + rcx*8], 0
.b_n:
    inc     rcx
    jmp     .b_lp
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; x words for one piece of a chunk: xmm9, xmm10 are elements %1..%1+15 of the
; chunk and xmm11, xmm12 the same elements 32 further on, where the high nibbles
; point. rdi = the chunk's x. xmm0 is a scratch.
%macro X_PREP 1
    movdqa  xmm9, [rdi + %1]
    movdqa  xmm0, xmm7
    pcmpgtb xmm0, xmm9
    movdqa  xmm10, xmm9
    punpcklbw xmm9, xmm0
    punpckhbw xmm10, xmm0
    movdqa  xmm11, [rdi + %1 + 32]
    movdqa  xmm0, xmm7
    pcmpgtb xmm0, xmm11
    movdqa  xmm12, xmm11
    punpcklbw xmm11, xmm0
    punpckhbw xmm12, xmm0
%endmacro

; One row, one piece of a chunk, 16 bytes at rsi + %1: the low nibbles of bytes
; 0..7 and 8..15 go with xmm9 and xmm10, the high nibbles with xmm11 and xmm12.
; The pair sums of pmaddwd land in %2 and %3, the two dots.
%macro DOT_PIECE 3
    movdqa  xmm0, [rsi + %1]
    movdqa  xmm1, xmm0
    punpcklbw xmm0, xmm7
    punpckhbw xmm1, xmm7
    movdqa  xmm5, xmm0
    pand    xmm5, xmm8
    pmaddwd xmm5, xmm9
    paddd   %2, xmm5
    psrlw   xmm0, 4
    pand    xmm0, xmm8
    pmaddwd xmm0, xmm11
    paddd   %3, xmm0
    movdqa  xmm5, xmm1
    pand    xmm5, xmm8
    pmaddwd xmm5, xmm10
    paddd   %2, xmm5
    psrlw   xmm1, 4
    pand    xmm1, xmm8
    pmaddwd xmm1, xmm12
    paddd   %3, xmm1
%endmacro

; The four dwords of %1 summed exactly into %2.
%macro REDUCE 2
    pshufd  xmm0, %1, 0xEE
    paddd   %1, xmm0
    pshufd  xmm0, %1, 0x55
    paddd   %1, xmm0
    movd    %2, %1
%endmacro

; ref_q4k_q8_1_fp64(rdi = out_f32, rsi = w_planar, rdx = xq_raw, rcx = xds,
;                   r8 = y_init_or_0, r9 = M, [rsp+8] = K, [rsp+16] = add_res)
; Two rows at a time, one per packed double lane, each row summed in the order it
; always was: the output is what a row at a time gives, bit for bit. The integer
; dots go through pmaddwd; their sums are exact in any order.
;
; Frame: 0 out, 8 w_planar, 16 xq_raw, 24 xds, 32 y_init, 40 M, 48 K, 56 nb,
; 64 row stride. xmm2 acc, xmm3 d, xmm4 dmin, xmm7 zero, xmm8 word mask.
; r12, r13 rows' quants, r14, r15 rows' headers, r8, r9 block headers.
ref_q4k_q8_1_fp64:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 88
    ; stack args at [rsp + 88 + 48 + 8] = [rsp+144] (K), [rsp+152] (add_res)
    mov     [rsp + 0], rdi      ; out_f32
    mov     [rsp + 8], rsi      ; w_planar
    mov     [rsp + 16], rdx     ; xq_raw
    mov     [rsp + 24], rcx     ; xds
    mov     [rsp + 32], r8      ; y_init
    mov     [rsp + 40], r9      ; M
    mov     rax, [rsp + 144]
    mov     [rsp + 48], rax     ; K
    shr     rax, 8
    mov     [rsp + 56], rax     ; nb = K / 256
    imul    rax, Q4K_PLANAR_BLK
    mov     [rsp + 64], rax     ; row stride
    pxor    xmm7, xmm7
    movdqa  xmm8, [rel d_word_0f]
    xor     ebx, ebx            ; rows 2*rbx and 2*rbx + 1
.pair_lp:
    mov     rax, rbx
    add     rax, rax
    cmp     rax, [rsp + 40]
    jae     .done
    lea     rcx, [rax + 1]
    cmp     rcx, [rsp + 40]
    jb      .two
    mov     rcx, rax            ; M is odd: the last row goes through both lanes
.two:
    imul    rax, [rsp + 64]
    add     rax, [rsp + 8]
    mov     r12, rax            ; quants of row a
    imul    rcx, [rsp + 64]
    add     rcx, [rsp + 8]
    mov     r13, rcx            ; quants of row b
    mov     rcx, [rsp + 48]
    shr     rcx, 1
    lea     r14, [r12 + rcx]    ; headers of row a
    lea     r15, [r13 + rcx]    ; headers of row b
    xorpd   xmm2, xmm2          ; acc
    xor     ebp, ebp            ; blk
.blk_lp:
    cmp     rbp, [rsp + 56]
    jae     .row_done
    mov     rax, rbp
    shl     rax, 5
    lea     r8, [r14 + rax]     ; block header, row a
    lea     r9, [r15 + rax]     ; block header, row b
    movzx   edi, word [r8 + 0]
    call    f16_to_f32
    cvtss2sd xmm3, xmm0
    movzx   edi, word [r9 + 0]
    call    f16_to_f32
    cvtss2sd xmm0, xmm0
    unpcklpd xmm3, xmm0         ; d
    movzx   edi, word [r8 + 2]
    call    f16_to_f32
    cvtss2sd xmm4, xmm0
    movzx   edi, word [r9 + 2]
    call    f16_to_f32
    cvtss2sd xmm0, xmm0
    unpcklpd xmm4, xmm0         ; dmin

    mov     r10, rbp
    shl     r10, 7
    mov     rdx, [rsp + 24]
    mov     rax, rbp
    shl     rax, 6
    add     rdx, rax            ; xds + blk * 64
    mov     r11, [rsp + 16]
    mov     rax, rbp
    shl     rax, 8
    add     r11, rax            ; xq_raw + blk * 256
    xor     ecx, ecx            ; chunk * 8
.chunk_lp:
    pxor    xmm6, xmm6          ; dot0, row a
    pxor    xmm13, xmm13        ; dot1, row a
    pxor    xmm14, xmm14        ; dot0, row b
    pxor    xmm15, xmm15        ; dot1, row b
    lea     rax, [r10 + rcx*4]   ; the block's quants + chunk * 32
    lea     rdi, [r11 + rcx*8]   ; the block's x + chunk * 64
    X_PREP 0
    lea     rsi, [r12 + rax]
    DOT_PIECE 0, xmm6, xmm13
    lea     rsi, [r13 + rax]
    DOT_PIECE 0, xmm14, xmm15
    X_PREP 16
    lea     rsi, [r12 + rax]
    DOT_PIECE 16, xmm6, xmm13
    lea     rsi, [r13 + rax]
    DOT_PIECE 16, xmm14, xmm15
    REDUCE xmm6, esi
    REDUCE xmm14, edi
    cvtsi2sd xmm5, esi
    cvtsi2sd xmm0, edi
    unpcklpd xmm5, xmm0         ; dot0
    REDUCE xmm13, esi
    REDUCE xmm15, edi
    cvtsi2sd xmm6, esi
    cvtsi2sd xmm0, edi
    unpcklpd xmm6, xmm0         ; dot1

    ; acc += d * sc0 * dx0 * dot0
    movzx   eax, byte [r8 + rcx + 4]
    cvtsi2sd xmm0, eax
    movzx   eax, byte [r9 + rcx + 4]
    cvtsi2sd xmm1, eax
    unpcklpd xmm0, xmm1
    mulpd   xmm0, xmm3
    cvtss2sd xmm1, [rdx + rcx*2]
    unpcklpd xmm1, xmm1
    mulpd   xmm0, xmm1
    mulpd   xmm0, xmm5
    addpd   xmm2, xmm0

    ; acc += d * sc1 * dx1 * dot1
    movzx   eax, byte [r8 + rcx + 5]
    cvtsi2sd xmm0, eax
    movzx   eax, byte [r9 + rcx + 5]
    cvtsi2sd xmm1, eax
    unpcklpd xmm0, xmm1
    mulpd   xmm0, xmm3
    cvtss2sd xmm1, [rdx + rcx*2 + 8]
    unpcklpd xmm1, xmm1
    mulpd   xmm0, xmm1
    mulpd   xmm0, xmm6
    addpd   xmm2, xmm0

    ; acc -= dmin * (m0 * 8 * sx0 + m1 * 8 * sx1)
    movzx   eax, byte [r8 + rcx + 6]
    cvtsi2sd xmm0, eax
    movzx   eax, byte [r9 + rcx + 6]
    cvtsi2sd xmm1, eax
    unpcklpd xmm0, xmm1
    cvtss2sd xmm1, [rdx + rcx*2 + 4]
    unpcklpd xmm1, xmm1
    mulpd   xmm0, xmm1
    movzx   eax, byte [r8 + rcx + 7]
    cvtsi2sd xmm1, eax
    movzx   eax, byte [r9 + rcx + 7]
    cvtsi2sd xmm5, eax
    unpcklpd xmm1, xmm5
    cvtss2sd xmm5, [rdx + rcx*2 + 12]
    unpcklpd xmm5, xmm5
    mulpd   xmm1, xmm5
    addpd   xmm0, xmm1
    mulpd   xmm0, [rel d_eight_pd]
    mulpd   xmm0, xmm4
    subpd   xmm2, xmm0

    add     rcx, 8
    cmp     rcx, 32
    jb      .chunk_lp
    inc     rbp
    jmp     .blk_lp
.row_done:
    cmp     qword [rsp + 152], 0
    je      .store
    mov     rax, [rsp + 32]
    test    rax, rax
    jz      .store
    mov     rcx, rbx
    add     rcx, rcx
    cvtss2sd xmm0, [rax + rcx*4]
    lea     rdx, [rcx + 1]
    cmp     rdx, [rsp + 40]
    jb      .init_b
    mov     rdx, rcx
.init_b:
    cvtss2sd xmm1, [rax + rdx*4]
    unpcklpd xmm0, xmm1
    addpd   xmm2, xmm0
.store:
    mov     rax, [rsp + 0]
    mov     rcx, rbx
    add     rcx, rcx
    cvtsd2ss xmm0, xmm2
    movss   [rax + rcx*4], xmm0
    inc     rcx
    cmp     rcx, [rsp + 40]
    jae     .next_pair
    unpckhpd xmm2, xmm2
    cvtsd2ss xmm0, xmm2
    movss   [rax + rcx*4], xmm0
.next_pair:
    inc     rbx
    jmp     .pair_lp
.done:
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; init_canaries(rdi = y_buf_base, rsi = M)
init_canaries:
    xor     ecx, ecx
    mov     eax, CANARY_MAGIC
    mov     rdx, rsi
    shl     rdx, 2
    lea     rdx, [rdi + rdx + CANARY_BYTES]
.lp:
    mov     [rdi + rcx*4], eax
    mov     [rdx + rcx*4], eax
    inc     ecx
    cmp     ecx, CANARY_WORDS
    jb      .lp
    ret

; check_canaries(rdi = y_buf_base, rsi = M) -> eax = 1 ok, 0 fail
check_canaries:
    xor     ecx, ecx
    mov     rdx, rsi
    shl     rdx, 2
    lea     rdx, [rdi + rdx + CANARY_BYTES]
.lp:
    cmp     dword [rdi + rcx*4], CANARY_MAGIC
    jne     .bad
    cmp     dword [rdx + rcx*4], CANARY_MAGIC
    jne     .bad
    inc     ecx
    cmp     ecx, CANARY_WORDS
    jb      .lp
    mov     eax, 1
    ret
.bad:
    xor     eax, eax
    ret

gpu_upload:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbx, [rel g_stage_va]
.lp:
    test    r14, r14
    jz      .done
    mov     rax, r14
    cmp     rax, STAGE_BYTES
    jbe     .ok
    mov     rax, STAGE_BYTES
.ok:
    push    rax
    mov     rdi, rbx
    mov     rsi, r13
    mov     rcx, rax
    shr     rcx, 3
    rep     movsq
    mov     rcx, rax
    and     rcx, 7
    rep     movsb
    sfence
    pop     rdx
    push    rdx
    mov     rdi, r12
    mov     rsi, rbx
    call    gpu_dma_copy
    pop     rax
    add     r12, rax
    add     r13, rax
    sub     r14, rax
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

gpu_download:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbx, [rel g_stage_va]
.lp:
    test    r14, r14
    jz      .done
    mov     rax, r14
    cmp     rax, STAGE_BYTES
    jbe     .ok
    mov     rax, STAGE_BYTES
.ok:
    push    rax
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, rax
    call    gpu_dma_copy
    lfence
    pop     rax
    push    rax
    mov     rdi, r12
    mov     rsi, rbx
    mov     rcx, rax
    shr     rcx, 3
    rep     movsq
    mov     rcx, rax
    and     rcx, 7
    rep     movsb
    pop     rax
    add     r12, rax
    add     r13, rax
    sub     r14, rax
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

get_k_va:
    lea     rcx, [rel sass_kernels_start]
    sub     rdi, rcx
    add     rdi, [rel g_code_va]
    mov     rax, rdi
    ret

; setup_cbuf_slots(esi = M, edx = K, ecx = w_slot_stride, r8d = add_res, r9d = n_rot)
setup_cbuf_slots:
    push    rbx
    push    r12
    push    r13
    mov     r10, [rel g_ctrl_va]
    add     r10, CTRL_CBUF0_OFF
    mov     eax, edx
    shr     eax, 8
    imul    eax, Q4K_PLANAR_BLK ; W_row_stride
    mov     r11d, eax
    mov     rbx, [rel g_vram_y]
    add     rbx, CANARY_BYTES
    mov     r12, [rel g_vram_w]
    xor     r13d, r13d          ; slot i
.lp:
    cmp     r13d, r9d
    jae     .done
    mov     [r10 + 0x160], rbx  ; y_va
    mov     rax, rcx
    imul    rax, r13
    add     rax, r12
    mov     [r10 + 0x168], rax  ; w_va[i]
    mov     rax, [rel g_vram_xq]
    mov     [r10 + 0x170], rax
    mov     [r10 + 0x178], esi  ; M
    mov     [r10 + 0x17c], edx  ; K
    mov     [r10 + 0x180], r11d ; row_stride
    mov     [r10 + 0x184], r8d  ; add_res
    mov     rax, [rel g_vram_xds]
    mov     [r10 + 0x188], rax
    add     r10, CBUF0_SLOT_STRIDE
    inc     r13d
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; gpu_launch_chain_rot(rdi = kernel_sym, esi = grid_x, edx = n_chain, ecx = n_rot) -> rax = elapsed_ns
gpu_launch_chain_rot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     [rsp + 0], esi      ; grid_x
    mov     [rsp + 4], edx      ; n_chain
    mov     [rsp + 8], ecx      ; n_rot
    call    get_k_va
    mov     [rsp + 16], rax     ; prog_va
    mov     r13, [rel g_ctrl_va]
    lea     r14, [r13 + CTRL_CHAIN_OFF]
    xor     ebx, ebx            ; i = 0..n_chain-1
.build_lp:
    cmp     ebx, [rsp + 4]
    jae     .build_done
    mov     eax, ebx
    xor     edx, edx
    mov     ecx, [rsp + 8]
    div     ecx                 ; edx = i % n_rot
    imul    rdx, CBUF0_SLOT_STRIDE
    lea     rcx, [r13 + CTRL_CBUF0_OFF]
    add     rcx, rdx            ; cbuf0_va[i % n_rot]
    mov     rax, rbx
    shl     rax, 8
    lea     rbp, [r14 + rax]    ; qmd[i]
    mov     rdi, rbp
    mov     rsi, [rsp + 16]
    mov     rdx, 0x2000
    mov     r8d, [rel g_regs]    ; regs
    mov     r9d, 0x400          ; shmem
    call    gpu_fill_qmd_base
    mov     eax, [rsp + 0]
    mov     [rbp + 12*4], eax   ; grid_x
    mov     eax, (128 << 16) | 0x30
    mov     [rbp + 18*4], eax   ; block_x = 128
    mov     eax, ebx
    inc     eax
    cmp     eax, [rsp + 4]
    jae     .last_qmd
    lea     rax, [rbp + QMD_SIZE]
    shr     rax, 8
    mov     [rbp + QMD_DEP0_PTR_OFF], eax
    and     dword [rbp + QMD_DEP0_CTRL_OFF], ~QMD_DEP0_MASK
    or      dword [rbp + QMD_DEP0_CTRL_OFF], QMD_DEP0_LINK
    jmp     .next_qmd
.last_qmd:
    and     dword [rbp + QMD_DEP0_CTRL_OFF], ~QMD_DEP0_MASK
    lea     r8, [r13 + CTRL_SEM_OFF]
    mov     qword [r8], 0
    mov     [rbp + 24*4], r8d
    mov     rax, r8
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_FLAGS_64B
    mov     [rbp + 25*4], eax
    mov     qword [rbp + 26*4], 1
.next_qmd:
    inc     ebx
    jmp     .build_lp
.build_done:
    mov     r12, r14            ; submit VA
%ifdef SASS_SM120
    mov     ebx, [rsp + 4]
    mov     rbp, r14
    lea     r15, [r13 + CTRL_CHAIN5_OFF]
.v5_lp:
    mov     rdi, rbp
    mov     rsi, r15
    lea     rdx, [r15 + QMD_SIZE]
    sub     rdx, rbp
    call    gpu_qmd_to_v5
    add     rbp, QMD_SIZE
    add     r15, 2*QMD_SIZE
    dec     ebx
    jnz     .v5_lp
    lea     r12, [r13 + CTRL_CHAIN5_OFF]
%endif
    lea     r9, [r13 + CTRL_PB_OFF]
    xor     ecx, ecx
    mov     dword [r9 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r9 + rcx*4], NVC7C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r9 + rcx*4], NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r9 + rcx*4], 0
    inc     ecx
    mov     dword [r9 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, r12
    shr     rax, 8
    mov     [r9 + rcx*4], eax
    inc     ecx
    mov     dword [r9 + rcx*4], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    inc     ecx
    mov     dword [r9 + rcx*4], NVC7C0_PCAS_PREFETCH_SCHEDULE
    inc     ecx
    sfence
    push    rcx
    lea     rax, [r13 + CTRL_SEM_OFF]
    push    rax
    push    r9
    call    sys_clock_ns
    mov     [rsp + 48], rax
    pop     rdi
    pop     r15
    pop     rsi
    call    gpu_submit_compute
    mov     rdi, r15
    mov     esi, 1
    call    gpu_wait_u64
    call    sys_clock_ns
    sub     rax, [rsp + 24]
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; check_parity_strict(rdi=y_buf, rsi=ref_f32, edx=M, ecx=zero_mode) -> eax=1 pass, 0 fail
; g_last_reason names the check that failed ("ok" on a pass). The two metrics
; start at 0 and are written once every row was compared: on an earlier exit
; they are still 0, so read the reason first.
check_parity_strict:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     ebx, edx
    lea     rax, [rel str_r_ok]
    mov     [rel g_last_reason], rax
    mov     qword [rel g_last_max_abs], 0
    mov     qword [rel g_last_rel_l2], 0
    mov     esi, ebx
    push    rcx                 ; zero_mode: check_canaries returns ecx = CANARY_WORDS
    call    check_canaries
    pop     rcx
    mov     [rel g_last_canary], rax
    test    eax, eax
    jz      .bad_canary
    lea     r12, [r12 + CANARY_BYTES]
    xorpd   xmm2, xmm2          ; max_abs
    xorpd   xmm3, xmm3          ; sum_diff_sq
    xorpd   xmm4, xmm4          ; sum_ref_sq
    movsd   xmm5, [rel d_abs_mask]
    xor     r8d, r8d
.lp:
    cmp     r8d, ebx
    jae     .done_lp
    mov     eax, [r12 + r8*4]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .bad_nan
    cvtss2sd xmm0, [r12 + r8*4]
    cvtss2sd xmm1, [r13 + r8*4]
    test    ecx, ecx
    jz      .norm
    cmp     dword [r12 + r8*4], 0
    jne     .bad_nonzero
.norm:
    subsd   xmm0, xmm1
    andpd   xmm0, xmm5
    maxsd   xmm2, xmm0
    mulsd   xmm0, xmm0
    addsd   xmm3, xmm0
    mulsd   xmm1, xmm1
    addsd   xmm4, xmm1
    inc     r8d
    jmp     .lp
.done_lp:
    sqrtsd  xmm3, xmm3
    sqrtsd  xmm4, xmm4
    maxsd   xmm4, [rel d_tol_floor]
    divsd   xmm3, xmm4
    movsd   [rel g_last_max_abs], xmm2
    movsd   [rel g_last_rel_l2], xmm3
    ucomisd xmm3, [rel d_tol_strict]
    jp      .bad_tol
    ja      .bad_tol
    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret
.bad_canary:
    lea     rax, [rel str_r_canary]
    jmp     .bad
.bad_nan:
    lea     rax, [rel str_r_nan]
    jmp     .bad
.bad_nonzero:
    lea     rax, [rel str_r_nonzero]
    jmp     .bad
.bad_tol:
    lea     rax, [rel str_r_tol]
.bad:
    mov     [rel g_last_reason], rax
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; run_parity_case(rdi=name, rsi=kernel_sym, edx=grid_x, ecx=M, r8d=K, r9d=add_res, [rsp+8]=zero_mode)
run_parity_case:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; zero_mode at [rsp + 40 + 48 + 8] = [rsp+96]
    mov     [rsp + 0], rdi      ; name
    mov     [rsp + 8], rsi      ; kernel_sym
    mov     [rsp + 16], edx     ; grid_x
    mov     [rsp + 20], ecx     ; M
    mov     [rsp + 24], r8d     ; K
    mov     [rsp + 28], r9d     ; add_res

    mov     rdi, [rel g_host_w]
    mov     esi, [rsp + 20]
    mov     edx, [rsp + 24]
    mov     rcx, [rsp + 96]
    call    gen_q4k_planar

    mov     rdi, [rel g_host_xq_pair]
    mov     rsi, [rel g_host_xds]
    mov     rdx, [rel g_host_xq_raw]
    mov     ecx, [rsp + 24]
    mov     r8, [rsp + 96]
    call    gen_q8_1_paired

    mov     rdi, [rel g_host_y_buf]
    mov     esi, [rsp + 20]
    call    init_canaries
    ; copy y_init if add_res != 0
    mov     ecx, [rsp + 20]
    mov     rax, [rel g_host_y_buf]
    add     rax, CANARY_BYTES
    mov     rdx, [rel g_host_y_init]
    xor     r8d, r8d
.y_lp:
    cmp     r8d, ecx
    jae     .y_done
    mov     r9d, r8d
    and     r9d, 7
    add     r9d, 1
    cvtsi2ss xmm0, r9d
    movss   [rdx + r8*4], xmm0
    cmp     dword [rsp + 28], 0
    jne     .y_copy
    xor     r9d, r9d
    mov     [rax + r8*4], r9d
    jmp     .y_next
.y_copy:
    movss   [rax + r8*4], xmm0
.y_next:
    inc     r8d
    jmp     .y_lp
.y_done:
    mov     rdi, [rel g_vram_w]
    mov     rsi, [rel g_host_w]
    mov     eax, [rsp + 24]
    shr     eax, 8
    imul    eax, Q4K_PLANAR_BLK
    imul    eax, [rsp + 20]
    mov     edx, eax
    call    gpu_upload

    mov     rdi, [rel g_vram_xq]
    mov     rsi, [rel g_host_xq_pair]
    mov     edx, [rsp + 24]
    call    gpu_upload

    mov     rdi, [rel g_vram_xds]
    mov     rsi, [rel g_host_xds]
    mov     edx, [rsp + 24]
    shr     edx, 5
    shl     edx, 3
    call    gpu_upload

    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_buf]
    mov     edx, [rsp + 20]
    shl     edx, 2
    add     edx, 2 * CANARY_BYTES
    call    gpu_upload

    mov     esi, [rsp + 20]
    mov     edx, [rsp + 24]
    xor     ecx, ecx
    mov     r8d, [rsp + 28]
    mov     r9d, 1
    call    setup_cbuf_slots

    mov     rdi, [rsp + 8]
    mov     esi, [rsp + 16]
    mov     edx, 1
    mov     ecx, 1
    call    gpu_launch_chain_rot

    mov     rdi, [rel g_host_y_buf]
    mov     rsi, [rel g_vram_y]
    mov     edx, [rsp + 20]
    shl     edx, 2
    add     edx, 2 * CANARY_BYTES
    call    gpu_download

    ; FP64 oracle strictly outside timed GPU call
    mov     rdi, [rel g_host_y_ref]
    mov     rsi, [rel g_host_w]
    mov     rdx, [rel g_host_xq_raw]
    mov     rcx, [rel g_host_xds]
    mov     r8, [rel g_host_y_init]
    mov     r9d, [rsp + 20]
    sub     rsp, 16
    mov     eax, [rsp + 16 + 24]
    mov     [rsp + 0], rax
    mov     eax, [rsp + 16 + 28]
    mov     [rsp + 8], rax
    call    ref_q4k_q8_1_fp64
    add     rsp, 16

    mov     rdi, [rel g_host_y_buf]
    mov     rsi, [rel g_host_y_ref]
    mov     edx, [rsp + 20]
    mov     rcx, [rsp + 96]
    call    check_parity_strict
    mov     ebx, eax
    test    ebx, ebx
    jnz     .ok_p
    inc     qword [rel g_fail_cnt]
.ok_p:
    lea     rdi, [rel j_par_1]
    call    out_cstr
    mov     rdi, [rsp + 0]
    call    out_cstr
    lea     rdi, [rel j_par_2]
    call    out_cstr
    mov     edi, [rsp + 20]
    call    out_u64
    lea     rdi, [rel j_par_3]
    call    out_cstr
    mov     edi, [rsp + 24]
    call    out_u64
    lea     rdi, [rel j_par_4]
    call    out_cstr
    mov     edi, [rsp + 28]
    call    out_u64
    lea     rdi, [rel j_par_5]
    call    out_cstr
    mov     edi, ebx
    call    out_bool
    lea     rdi, [rel j_par_6]
    call    out_cstr
    mov     rdi, [rel g_last_canary]
    call    out_bool
    lea     rdi, [rel j_par_7]
    call    out_cstr
    movsd   xmm0, [rel g_last_max_abs]
    call    out_f64
    lea     rdi, [rel j_par_8]
    call    out_cstr
    movsd   xmm0, [rel g_last_rel_l2]
    call    out_f64
    lea     rdi, [rel j_par_9]
    call    out_cstr
    mov     rdi, [rel g_last_reason]
    call    out_cstr
    lea     rdi, [rel j_par_10]
    call    out_cstr

    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; run_pair_case(edi = M, esi = K, edx = add_res): one shape, the four-warp and the one-warp
; kernel on the same weights, the same activations and the same initial y, their outputs
; compared word for word. It is no test with a verdict: it says how many output words differ
; and by how much the worst pair does. A canary touched counts as a failure. Each output also
; goes into the record as a digest, so that two packs of kernels, each in its own binary, can be
; compared with each other through their records.
; Written for the rule of the search, which moves shapes from one kernel to the other: whether
; the two sum to the same bits is what decides if such a move may change what the engine prints.
run_pair_case:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     [rsp + 0], edi                ; M
    mov     [rsp + 4], esi                ; K
    mov     [rsp + 8], edx                ; add_res
    mov     dword [rsp + 24], 0           ; words that differ

    ; the inputs, once for both kernels
    mov     rdi, [rel g_host_w]
    mov     esi, [rsp + 0]
    mov     edx, [rsp + 4]
    xor     ecx, ecx
    call    gen_q4k_planar
    mov     rdi, [rel g_host_xq_pair]
    mov     rsi, [rel g_host_xds]
    mov     rdx, [rel g_host_xq_raw]
    mov     ecx, [rsp + 4]
    xor     r8d, r8d
    call    gen_q8_1_paired

    mov     rdi, [rel g_vram_w]
    mov     rsi, [rel g_host_w]
    mov     eax, [rsp + 4]
    shr     eax, 8
    imul    eax, Q4K_PLANAR_BLK
    imul    eax, [rsp + 0]
    mov     edx, eax
    call    gpu_upload
    mov     rdi, [rel g_vram_xq]
    mov     rsi, [rel g_host_xq_pair]
    mov     edx, [rsp + 4]
    call    gpu_upload
    mov     rdi, [rel g_vram_xds]
    mov     rsi, [rel g_host_xds]
    mov     edx, [rsp + 4]
    shr     edx, 5
    shl     edx, 3
    call    gpu_upload

    ; the initial y, as run_parity_case makes it: (m & 7) + 1 when a result is added to it, zero otherwise
    mov     rax, [rel g_host_y_init]
    xor     ecx, ecx
.y_lp:
    cmp     ecx, [rsp + 0]
    jae     .y_done
    mov     r9d, ecx
    and     r9d, 7
    inc     r9d
    cvtsi2ss xmm0, r9d
    movss   [rax + rcx*4], xmm0
    cmp     dword [rsp + 8], 0
    jne     .y_next
    xorps   xmm0, xmm0
    movss   [rax + rcx*4], xmm0
.y_next:
    inc     ecx
    jmp     .y_lp
.y_done:

    xor     r13d, r13d             ; 0: the four-warp kernel, then 1: the one-warp kernel
    mov     ebp, 1                 ; canary_ok
.lp:
    cmp     r13d, 2
    jae     .done
    mov     rdi, [rel g_host_y_buf]
    mov     esi, [rsp + 0]
    call    init_canaries
    mov     rdi, [rel g_host_y_buf]
    add     rdi, CANARY_BYTES      ; the data words start as the initial y, for both kernels alike
    mov     rsi, [rel g_host_y_init]
    mov     ecx, [rsp + 0]
    shl     ecx, 2
    rep     movsb
    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_buf]
    mov     edx, [rsp + 0]
    shl     edx, 2
    add     edx, 2 * CANARY_BYTES
    call    gpu_upload

    mov     esi, [rsp + 0]
    mov     edx, [rsp + 4]
    xor     ecx, ecx
    mov     r8d, [rsp + 8]
    mov     r9d, 1
    call    setup_cbuf_slots

    lea     rdi, [rel k_matvec_q4_k_q8_1_4w]
    mov     esi, [rsp + 0]         ; grid_x = M
    test    r13d, r13d
    jz      .have_kernel
    lea     rdi, [rel k_matvec_q4_k_q8_1]
    lea     esi, [rsi + 3]
    shr     esi, 2                 ; grid_x = (M + 3) / 4
.have_kernel:
    mov     edx, 1
    mov     ecx, 1
    call    gpu_launch_chain_rot

    mov     rdi, [rel g_host_y_buf]
    mov     rsi, [rel g_vram_y]
    mov     edx, [rsp + 0]
    shl     edx, 2
    add     edx, 2 * CANARY_BYTES
    call    gpu_download
    mov     rdi, [rel g_host_y_buf]
    mov     esi, [rsp + 0]
    call    check_canaries
    and     ebp, eax
    mov     rsi, [rel g_host_y_buf]
    add     rsi, CANARY_BYTES
    test    r13d, r13d
    jnz     .compare
    mov     rdi, [rel g_host_y_rep0]   ; the first kernel's output, kept
    mov     ecx, [rsp + 0]
    shl     ecx, 2
    rep     movsb
    mov     rdi, [rel g_host_y_rep0]
    mov     esi, [rsp + 0]
    call    digest64
    mov     [rsp + 32], rax
    jmp     .next
.compare:
    ; word for word against the first kernel's output
    xor     r12d, r12d
    xorps   xmm4, xmm4             ; the greatest absolute difference
    mov     rdi, [rel g_host_y_rep0]
    mov     ecx, [rsp + 0]
.cmp_lp:
    mov     eax, [rdi]
    cmp     eax, [rsi]
    je      .same
    inc     r12d
.same:
    movss   xmm0, [rdi]
    subss   xmm0, [rsi]
    andps   xmm0, [rel d_f32_abs]
    maxss   xmm4, xmm0
    add     rdi, 4
    add     rsi, 4
    dec     ecx
    jnz     .cmp_lp
    mov     [rsp + 24], r12d
    cvtss2sd xmm5, xmm4
    movsd   [rsp + 16], xmm5
    mov     rdi, [rel g_host_y_buf]
    add     rdi, CANARY_BYTES
    mov     esi, [rsp + 0]
    call    digest64
    mov     [rsp + 40], rax
.next:
    inc     r13d
    jmp     .lp
.done:
    test    ebp, ebp
    jnz     .ok_pair
    inc     qword [rel g_fail_cnt]
.ok_pair:
    lea     rdi, [rel j_pair_1]
    call    out_cstr
    mov     edi, [rsp + 0]
    call    out_u64
    lea     rdi, [rel j_pair_2]
    call    out_cstr
    mov     edi, [rsp + 4]
    call    out_u64
    lea     rdi, [rel j_pair_3]
    call    out_cstr
    mov     edi, [rsp + 8]
    call    out_u64
    lea     rdi, [rel j_pair_4]
    call    out_cstr
    mov     edi, [rsp + 0]
    call    out_u64
    lea     rdi, [rel j_pair_5]
    call    out_cstr
    mov     edi, [rsp + 24]
    call    out_u64
    lea     rdi, [rel j_pair_6]
    call    out_cstr
    movsd   xmm0, [rsp + 16]
    call    out_f64
    lea     rdi, [rel j_pair_7]
    call    out_cstr
    mov     edi, ebp
    call    out_bool
    lea     rdi, [rel j_pair_8]
    call    out_cstr
    mov     rdi, [rsp + 32]
    call    out_hex64
    lea     rdi, [rel j_pair_9]
    call    out_cstr
    mov     rdi, [rsp + 40]
    call    out_hex64
    lea     rdi, [rel j_pair_10]
    call    out_cstr
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; run_pair_suite(): the twelve shapes of pair_shapes, each with add_res 0 and 1; or, with
; --shape M K, that one shape with both
run_pair_suite:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel pair_shapes]
    cmp     qword [rel g_shape_m], 0
    je      .table
    mov     edi, [rel g_shape_m]
    mov     esi, [rel g_shape_k]
    xor     edx, edx
    call    run_pair_case
    mov     edi, [rel g_shape_m]
    mov     esi, [rel g_shape_k]
    mov     edx, 1
    call    run_pair_case
    jmp     .done
.table:
    xor     r12d, r12d
.lp:
    cmp     r12d, 12
    jae     .done
    mov     rax, r12
    shl     rax, 3
    mov     edi, [rbx + rax]
    mov     esi, [rbx + rax + 4]
    xor     edx, edx
    call    run_pair_case
    mov     rax, r12
    shl     rax, 3
    mov     edi, [rbx + rax]
    mov     esi, [rbx + rax + 4]
    mov     edx, 1
    call    run_pair_case
    inc     r12d
    jmp     .lp
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; run_repeat_10(rdi=name, rsi=kernel_sym, edx=grid_x, ecx=M, r8d=K)
run_repeat_10:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx
    mov     [rsp + 20], ecx
    mov     [rsp + 24], r8d

    mov     rdi, [rel g_host_w]
    mov     esi, ecx
    mov     edx, r8d
    xor     ecx, ecx
    call    gen_q4k_planar

    mov     rdi, [rel g_host_xq_pair]
    mov     rsi, [rel g_host_xds]
    mov     rdx, [rel g_host_xq_raw]
    mov     ecx, [rsp + 24]
    xor     r8d, r8d
    call    gen_q8_1_paired

    mov     rdi, [rel g_vram_w]
    mov     rsi, [rel g_host_w]
    mov     eax, [rsp + 24]
    shr     eax, 8
    imul    eax, Q4K_PLANAR_BLK
    imul    eax, [rsp + 20]
    mov     edx, eax
    call    gpu_upload
    mov     rdi, [rel g_vram_xq]
    mov     rsi, [rel g_host_xq_pair]
    mov     edx, [rsp + 24]
    call    gpu_upload
    mov     rdi, [rel g_vram_xds]
    mov     rsi, [rel g_host_xds]
    mov     edx, [rsp + 24]
    shr     edx, 5
    shl     edx, 3
    call    gpu_upload

    mov     esi, [rsp + 20]
    mov     edx, [rsp + 24]
    xor     ecx, ecx
    xor     r8d, r8d
    mov     r9d, 1
    call    setup_cbuf_slots

    mov     ebx, 1              ; exact flag
    mov     ebp, 1              ; canary_ok
    xor     r12d, r12d          ; run = 0..9
.lp:
    cmp     r12d, 10
    jae     .done
    mov     rdi, [rel g_host_y_buf]
    mov     esi, [rsp + 20]
    call    init_canaries
    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_buf]
    mov     edx, [rsp + 20]
    shl     edx, 2
    add     edx, 2 * CANARY_BYTES
    call    gpu_upload

    mov     rdi, [rsp + 8]
    mov     esi, [rsp + 16]
    mov     edx, 1
    mov     ecx, 1
    call    gpu_launch_chain_rot

    mov     rdi, [rel g_host_y_buf]
    mov     rsi, [rel g_vram_y]
    mov     edx, [rsp + 20]
    shl     edx, 2
    add     edx, 2 * CANARY_BYTES
    call    gpu_download

    mov     rdi, [rel g_host_y_buf]
    mov     esi, [rsp + 20]
    call    check_canaries
    and     ebp, eax
    mov     ecx, [rsp + 20]
    shl     ecx, 2
    mov     rsi, [rel g_host_y_buf]
    add     rsi, CANARY_BYTES
    mov     rdi, [rel g_host_y_rep0]
    test    r12d, r12d
    jnz     .cmp_0
    rep     movsb
    jmp     .next
.cmp_0:
    repe    cmpsb
    je      .next
    xor     ebx, ebx
.next:
    inc     r12d
    jmp     .lp
.done:
    mov     eax, ebx
    and     eax, ebp
    test    eax, eax
    jnz     .ok_r
    inc     qword [rel g_fail_cnt]
.ok_r:
    lea     rdi, [rel j_rep_1]
    call    out_cstr
    mov     rdi, [rsp + 0]
    call    out_cstr
    lea     rdi, [rel j_rep_2]
    call    out_cstr
    mov     edi, 10
    call    out_u64
    lea     rdi, [rel j_rep_3]
    call    out_cstr
    mov     edi, ebx
    call    out_bool
    lea     rdi, [rel j_rep_4]
    call    out_cstr
    mov     edi, ebp
    call    out_bool
    lea     rdi, [rel j_end_obj]
    call    out_cstr
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; bench_slot(rdi=M, rsi=K, rdx=variant_str, rcx=slot_str, r8=round_idx, r9=is_4w, [rsp+8]=n_rot, [rsp+16]=bytes_160)
bench_slot:
    push    rbx
    push    r12
    sub     rsp, 40
    ; stack args at [rsp + 40 + 16 + 8] = [rsp+64] (n_rot), [rsp+72] (bytes_160)
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx
    mov     [rsp + 32], r8
    mov     rbx, r9             ; is_4w
    test    rbx, rbx
    jnz     .sel4
    lea     rdi, [rel k_matvec_q4_k_q8_1]
    mov     esi, [rsp + 0]
    add     esi, 3
    shr     esi, 2
    jmp     .go
.sel4:
    lea     rdi, [rel k_matvec_q4_k_q8_1_4w]
    mov     esi, [rsp + 0]
.go:
    mov     rdx, [rel g_iters]
    mov     rcx, [rsp + 64]
    call    gpu_launch_chain_rot
    mov     r12, rax            ; elapsed_ns

    lea     rdi, [rel j_bch_1]
    call    out_cstr
    mov     rdi, [rsp + 0]
    call    out_u64
    lea     rdi, [rel j_bch_2]
    call    out_cstr
    mov     rdi, [rsp + 8]
    call    out_u64
    lea     rdi, [rel j_bch_3]
    call    out_cstr
    mov     rdi, [rsp + 16]
    call    out_cstr
    lea     rdi, [rel j_bch_4]
    call    out_cstr
    mov     rdi, [rsp + 32]
    call    out_u64
    lea     rdi, [rel j_bch_5]
    call    out_cstr
    mov     rdi, [rsp + 24]
    call    out_cstr
    lea     rdi, [rel j_bch_6]
    call    out_cstr
    mov     rdi, [rel g_iters]
    call    out_u64
    lea     rdi, [rel j_bch_7]
    call    out_cstr
    mov     rdi, [rsp + 64]
    call    out_u64
    lea     rdi, [rel j_bch_8]
    call    out_cstr
    mov     rdi, [rsp + 72]
    call    out_u64
    lea     rdi, [rel j_bch_9]
    call    out_cstr
    mov     rdi, r12
    call    out_u64
    lea     rdi, [rel j_end_obj]
    call    out_cstr

    add     rsp, 40
    pop     r12
    pop     rbx
    ret

run_bench_suite:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    xor     ebx, ebx            ; shape_idx = 0..NUM_BENCH_SHAPES-1
.sh_lp:
    cmp     rbx, NUM_BENCH_SHAPES
    jae     .done
    lea     rax, [rel bench_shapes]
    mov     rcx, rbx
    shl     rcx, 4
    mov     r12, [rax + rcx]        ; M
    mov     r13, [rax + rcx + 8]    ; K
    cmp     qword [rel g_shape_m], 0
    je      .shape_set
    mov     r12, [rel g_shape_m]    ; --shape: this is the only shape
    mov     r13, [rel g_shape_k]
    mov     rbx, NUM_BENCH_SHAPES - 1
.shape_set:
    mov     rax, r13
    shr     rax, 8
    imul    rax, Q4K_PLANAR_BLK
    imul    rax, r12                ; w_bytes
    mov     [rsp + 0], rax
    ; bytes_160 = w_bytes + K + (K/32)*8 + M*4
    mov     rcx, r13
    shr     rcx, 5
    shl     rcx, 3
    add     rcx, r13
    lea     rdx, [r12 * 4]
    add     rcx, rdx
    add     rcx, rax
    mov     [rsp + 8], rcx          ; bytes_160
    ; n_rot = clamp(ceil(2 * l2_bytes / w_bytes), 1, min(CBUF0_SLOTS, VRAM_W_BYTES / w_bytes))
    mov     rbp, [rel g_l2_mb]
    shl     rbp, 21                 ; 2 * l2_bytes
    mov     rax, rbp
    add     rax, [rsp + 0]
    dec     rax
    xor     edx, edx
    div     qword [rsp + 0]
    test    rax, rax
    jnz     .nr_nz
    mov     eax, 1
.nr_nz:
    mov     r14, rax
    mov     rax, VRAM_W_BYTES
    xor     edx, edx
    div     qword [rsp + 0]
    cmp     rax, CBUF0_SLOTS
    jbe     .nr_cap
    mov     rax, CBUF0_SLOTS
.nr_cap:
    cmp     r14, rax
    jbe     .nr_ok
    mov     r14, rax
.nr_ok:
    mov     [rsp + 16], r14         ; n_rot

    ; Prepare small weight buffer (up to HOST_W_BYTES) and upload to all n_rot VRAM slots
    mov     rdi, [rel g_host_w]
    mov     esi, r12d
    mov     edx, r13d
    xor     ecx, ecx
    call    gen_q4k_planar
    mov     rdi, [rel g_host_xq_pair]
    mov     rsi, [rel g_host_xds]
    mov     rdx, [rel g_host_xq_raw]
    mov     ecx, r13d
    xor     r8d, r8d
    call    gen_q8_1_paired

    xor     r15d, r15d
.up_lp:
    cmp     r15, r14
    jae     .up_done
    mov     rdi, [rsp + 0]
    imul    rdi, r15
    add     rdi, [rel g_vram_w]
    mov     rsi, [rel g_host_w]
    mov     rdx, [rsp + 0]
    call    gpu_upload
    inc     r15
    jmp     .up_lp
.up_done:
    mov     rdi, [rel g_vram_xq]
    mov     rsi, [rel g_host_xq_pair]
    mov     rdx, r13
    call    gpu_upload
    mov     rdi, [rel g_vram_xds]
    mov     rsi, [rel g_host_xds]
    mov     rdx, r13
    shr     rdx, 5
    shl     rdx, 3
    call    gpu_upload

    mov     esi, r12d
    mov     edx, r13d
    mov     rcx, [rsp + 0]
    xor     r8d, r8d
    mov     r9d, r14d
    call    setup_cbuf_slots

    ; Warmup both variants outside timed rounds
    lea     rdi, [rel k_matvec_q4_k_q8_1]
    mov     esi, r12d
    add     esi, 3
    shr     esi, 2
    mov     edx, 4
    mov     ecx, r14d
    call    gpu_launch_chain_rot
    lea     rdi, [rel k_matvec_q4_k_q8_1_4w]
    mov     esi, r12d
    mov     edx, 4
    mov     ecx, r14d
    call    gpu_launch_chain_rot

    xor     r15d, r15d              ; round
.rnd_lp:
    cmp     r15, [rel g_rounds]
    jae     .next_sh
    sub     rsp, 16
    mov     rax, [rsp + 16 + 16]
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16 + 8]
    mov     [rsp + 8], rax
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel str_v_1w]
    lea     rcx, [rel str_s_a1]
    mov     r8, r15
    xor     r9d, r9d
    call    bench_slot

    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel str_v_4w]
    lea     rcx, [rel str_s_b1]
    mov     r8, r15
    mov     r9d, 1
    call    bench_slot

    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel str_v_4w]
    lea     rcx, [rel str_s_b2]
    mov     r8, r15
    mov     r9d, 1
    call    bench_slot

    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel str_v_1w]
    lea     rcx, [rel str_s_a2]
    mov     r8, r15
    xor     r9d, r9d
    call    bench_slot
    add     rsp, 16

    inc     r15
    jmp     .rnd_lp
.next_sh:
    inc     rbx
    jmp     .sh_lp
.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; run_stress_variant(rdi=name, rsi=kernel_sym, edx=grid_x, rcx=total_launches)
run_stress_variant:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx
    mov     [rsp + 24], rcx     ; remaining
    mov     qword [rsp + 32], 0 ; total_ns

    mov     rdi, [rel g_host_w]
    mov     esi, 4096
    mov     edx, 4096
    xor     ecx, ecx
    call    gen_q4k_planar
    mov     rdi, [rel g_host_xq_pair]
    mov     rsi, [rel g_host_xds]
    mov     rdx, [rel g_host_xq_raw]
    mov     ecx, 4096
    xor     r8d, r8d
    call    gen_q8_1_paired

    mov     rdi, [rel g_vram_w]
    mov     rsi, [rel g_host_w]
    mov     edx, 10485760       ; 4096 * (4096/256) * 160
    call    gpu_upload
    mov     rdi, [rel g_vram_xq]
    mov     rsi, [rel g_host_xq_pair]
    mov     edx, 4096
    call    gpu_upload
    mov     rdi, [rel g_vram_xds]
    mov     rsi, [rel g_host_xds]
    mov     edx, 1024
    call    gpu_upload

    mov     esi, 4096
    mov     edx, 4096
    xor     ecx, ecx
    xor     r8d, r8d
    mov     r9d, 1
    call    setup_cbuf_slots

    mov     r12, 1              ; pass_all
    xor     r13d, r13d          ; batch_idx
    mov     r14, [rsp + 24]
.lp:
    test    r14, r14
    jz      .done
    mov     ebx, 64
    cmp     r14, 64
    jae     .cnt_ok
    mov     ebx, r14d
.cnt_ok:
    mov     rdi, [rel g_host_y_buf]
    mov     esi, 4096
    call    init_canaries
    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_buf]
    mov     edx, 4096 * 4 + 2 * CANARY_BYTES
    call    gpu_upload

    mov     rdi, [rsp + 8]
    mov     esi, [rsp + 16]
    mov     edx, ebx
    mov     ecx, 1
    call    gpu_launch_chain_rot
    add     [rsp + 32], rax

    mov     rdi, [rel g_host_y_buf]
    mov     rsi, [rel g_vram_y]
    mov     edx, 4096 * 4 + 2 * CANARY_BYTES
    call    gpu_download

    mov     rdi, [rel g_host_y_buf]
    mov     esi, 4096
    call    check_canaries
    and     r12d, eax

    mov     ecx, 4096 * 4
    mov     rsi, [rel g_host_y_buf]
    add     rsi, CANARY_BYTES
    mov     rdi, [rel g_host_y_rep0]
    test    r13d, r13d
    jnz     .cmp0
    rep     movsb
    jmp     .next
.cmp0:
    repe    cmpsb
    je      .next
    xor     r12d, r12d
.next:
    inc     r13d
    sub     r14, rbx
    jmp     .lp
.done:
    test    r12d, r12d
    jnz     .ok_s
    inc     qword [rel g_fail_cnt]
.ok_s:
    lea     rdi, [rel j_str_1]
    call    out_cstr
    mov     rdi, [rsp + 0]
    call    out_cstr
    lea     rdi, [rel j_str_2]
    call    out_cstr
    mov     rdi, [rsp + 24]
    call    out_u64
    lea     rdi, [rel j_str_3]
    call    out_cstr
    mov     edi, r12d
    call    out_bool
    lea     rdi, [rel j_str_4]
    call    out_cstr
    mov     rdi, [rsp + 32]
    call    out_u64
    lea     rdi, [rel j_end_obj]
    call    out_cstr
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

shape_bad:
    lea     rdi, [rel j_fail_shape]
    call    out_cstr
    mov     edi, 2
    call    sys_exit_group

; args_bad: a stray argument, or an option without its value. Ignored, either
; would hide a mistyped option behind a run that looks complete.
args_bad:
    lea     rdi, [rel j_fail_args]
    call    out_cstr
    mov     edi, 2
    call    sys_exit_group

; check_shape: --shape M K must give the benchmark buffers room: 1 <= M,
; K a multiple of 256, K bytes of xq, M floats of y between the canaries, and
; the weights inside both the host and the VRAM buffer. Anything else exits 2.
check_shape:
    mov     rax, [rel g_shape_m]
    test    rax, rax
    jz      shape_bad
    cmp     rax, (HOST_Y_BYTES - 2 * CANARY_BYTES) / 4   ; rows of y between the canaries
    ja      shape_bad
    mov     rcx, [rel g_shape_k]
    cmp     rcx, 256
    jb      shape_bad
    cmp     rcx, HOST_X_BYTES
    ja      shape_bad
    test    cl, 0xff
    jnz     shape_bad
    shr     rcx, 8               ; K / 256
    imul    rax, rcx
    imul    rax, Q4K_PLANAR_BLK
    cmp     rax, HOST_W_BYTES
    ja      shape_bad
    cmp     rax, VRAM_W_BYTES
    ja      shape_bad
    ret

; shape_parity_pair(edi = M, esi = K): one shape, both kernels, add_res = 0 as the
; benchmark sets it
shape_parity_pair:
    push    rbx
    push    r12
    sub     rsp, 24
    mov     ebx, edi                ; M
    mov     r12d, esi               ; K
    mov     qword [rsp + 0], 0      ; zero_mode, the stack argument of run_parity_case
    lea     rdi, [rel str_t_sh_4w]
    lea     rsi, [rel k_matvec_q4_k_q8_1_4w]
    mov     edx, ebx                ; grid_x = M
    mov     ecx, ebx
    mov     r8d, r12d
    xor     r9d, r9d
    call    run_parity_case
    lea     rdi, [rel str_t_sh_1w]
    lea     rsi, [rel k_matvec_q4_k_q8_1]
    lea     edx, [rbx + 3]
    shr     edx, 2                  ; grid_x = (M + 3) / 4
    mov     ecx, ebx
    mov     r8d, r12d
    xor     r9d, r9d
    call    run_parity_case
    add     rsp, 24
    pop     r12
    pop     rbx
    ret

_start:
    mov     r12, [rsp]          ; argc
    lea     r13, [rsp + 8]      ; argv
    mov     r14, 1
.arg_lp:
    cmp     r14, r12
    jae     .args_done
    mov     rbx, [r13 + r14*8]

    mov     rdi, rbx
    lea     rsi, [rel arg_gpu]
    call    str_eq
    test    eax, eax
    jz      .chk_to
    inc     r14
    cmp     r14, r12
    jae     args_bad             ; the value is missing
    mov     rdi, [r13 + r14*8]
    call    parse_u64
    mov     [rel g_gpu_idx], rax
    jmp     .arg_nxt
.chk_to:
    mov     rdi, rbx
    lea     rsi, [rel arg_test_only]
    call    str_eq
    test    eax, eax
    jz      .chk_bo
    mov     qword [rel g_run_bench], 0
    jmp     .arg_nxt
.chk_bo:
    mov     rdi, rbx
    lea     rsi, [rel arg_bench_only]
    call    str_eq
    test    eax, eax
    jz      .chk_l2
    mov     qword [rel g_run_tests], 0
    jmp     .arg_nxt
.chk_l2:
    mov     rdi, rbx
    lea     rsi, [rel arg_l2_mb]
    call    str_eq
    test    eax, eax
    jz      .chk_it
    inc     r14
    cmp     r14, r12
    jae     args_bad             ; the value is missing
    mov     rdi, [r13 + r14*8]
    call    parse_u64
    test    rax, rax
    jz      .arg_nxt
    mov     [rel g_l2_mb], rax
    jmp     .arg_nxt
.chk_it:
    mov     rdi, rbx
    lea     rsi, [rel arg_iters]
    call    str_eq
    test    eax, eax
    jz      .chk_rd
    inc     r14
    cmp     r14, r12
    jae     args_bad             ; the value is missing
    mov     rdi, [r13 + r14*8]
    call    parse_u64
    cmp     rax, 1
    jae     .it_lo
    mov     eax, 1
.it_lo:
    cmp     rax, 64
    jbe     .it_ok
    mov     eax, 64
.it_ok:
    mov     [rel g_iters], rax
    jmp     .arg_nxt
.chk_rd:
    mov     rdi, rbx
    lea     rsi, [rel arg_rounds]
    call    str_eq
    test    eax, eax
    jz      .chk_st
    inc     r14
    cmp     r14, r12
    jae     args_bad             ; the value is missing
    mov     rdi, [r13 + r14*8]
    call    parse_u64
    mov     [rel g_rounds], rax
    jmp     .arg_nxt
.chk_st:
    mov     rdi, rbx
    lea     rsi, [rel arg_stress]
    call    str_eq
    test    eax, eax
    jz      .chk_seed
    inc     r14
    cmp     r14, r12
    jae     args_bad             ; the value is missing
    mov     rdi, [r13 + r14*8]
    call    parse_u64
    mov     [rel g_stress_n], rax
    jmp     .arg_nxt
.chk_seed:
    mov     rdi, rbx
    lea     rsi, [rel arg_seed]
    call    str_eq
    test    eax, eax
    jz      .chk_regs
    inc     r14
    cmp     r14, r12
    jae     args_bad             ; the value is missing
    mov     rdi, [r13 + r14*8]
    call    parse_u64
    test    rax, rax
    jz      .arg_nxt             ; 0 would leave the generator at 0: keep the default
    mov     [rel g_rng_state], rax
    jmp     .arg_nxt
.chk_regs:
    mov     rdi, rbx
    lea     rsi, [rel arg_regs]
    call    str_eq
    test    eax, eax
    jz      .chk_pair
    inc     r14
    cmp     r14, r12
    jae     args_bad             ; the value is missing
    mov     rdi, [r13 + r14*8]
    call    parse_u64
    test    rax, rax
    jz      args_bad
    cmp     rax, 255
    ja      args_bad
    mov     [rel g_regs], rax
    jmp     .arg_nxt
.chk_pair:
    mov     rdi, rbx
    lea     rsi, [rel arg_pair]
    call    str_eq
    test    eax, eax
    jz      .chk_shape
    mov     qword [rel g_pair_only], 1
    jmp     .arg_nxt
.chk_shape:
    mov     rdi, rbx
    lea     rsi, [rel arg_shape]
    call    str_eq
    test    eax, eax
    jz      args_bad             ; no option left: a stray argument stops the run
    add     r14, 2               ; K is the second value, M the one before it
    cmp     r14, r12
    jae     shape_bad
    mov     rdi, [r13 + r14*8 - 8]
    call    parse_u64
    mov     [rel g_shape_m], rax
    mov     rdi, [r13 + r14*8]
    call    parse_u64
    mov     [rel g_shape_k], rax
    call    check_shape
.arg_nxt:
    inc     r14
    jmp     .arg_lp

.args_done:
    mov     rdi, [rel g_gpu_idx]
    call    gpu_init
    test    rax, rax
    jns     .gpu_ok
    neg     rax
    push    rax
    lea     rdi, [rel j_fail_init]
    call    out_cstr
    pop     rdi
    call    out_u64
    lea     rdi, [rel j_end_obj]
    call    out_cstr
    mov     edi, 1
    call    sys_exit_group

.gpu_ok:
    lea     r12, [rel sass_kernels_end]
    lea     r13, [rel sass_kernels_start]
    sub     r12, r13
    lea     rdi, [r12 + 0xffff]
    and     rdi, -0x10000
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_code_va], rax
    mov     rdi, rax
    mov     rsi, r13
    mov     rcx, r12
    rep     movsb
    sfence

    mov     rdi, CTRL_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_ctrl_va], rax

    ; Cached, as the engine's own staging buffer is: uncached, the copy of the
    ; weights into it runs at 274 MB/s on the RTX 3060 and owns three quarters of
    ; the time of a parity case at bench scale; cached, at 6.5 GB/s.
    mov     rdi, STAGE_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_stage_va], rax

    mov     rdi, VRAM_W_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_vram_w], rax

    mov     rdi, VRAM_XQ_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_vram_xq], rax

    mov     rdi, VRAM_XDS_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_vram_xds], rax

    mov     rdi, VRAM_Y_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_vram_y], rax

    mov     rdi, HOST_W_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_w], rax
    mov     rdi, HOST_X_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_xq_pair], rax
    mov     rdi, HOST_X_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_xq_raw], rax
    mov     rdi, HOST_X_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_xds], rax
    mov     rdi, HOST_Y_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_y_init], rax
    mov     rdi, HOST_Y_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_y_buf], rax
    mov     rdi, HOST_Y_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_y_ref], rax
    mov     rdi, HOST_Y_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_y_rep0], rax

    lea     rdi, [rel j_init_1]
    call    out_cstr
    mov     rdi, [rel g_gpu_idx]
    call    out_u64
    lea     rdi, [rel j_init_2]
    call    out_cstr
%ifdef SASS_SM120
    mov     edi, 1
%else
    xor     edi, edi
%endif
    call    out_bool
    lea     rdi, [rel j_init_3]
    call    out_cstr
    mov     rdi, r12
    call    out_u64
    lea     rdi, [rel j_init_4]
    call    out_cstr
    mov     rdi, [rel g_l2_mb]
    call    out_u64
    lea     rdi, [rel j_init_5]
    call    out_cstr
    mov     rdi, [rel g_rng_state]
    call    out_u64
    cmp     qword [rel g_regs], 48 ; the engine's count needs no line of its own
    je      .init_done
    lea     rdi, [rel j_init_6]
    call    out_cstr
    mov     rdi, [rel g_regs]
    call    out_u64
.init_done:
    lea     rdi, [rel j_end_obj]
    call    out_cstr

    cmp     qword [rel g_pair_only], 0
    je      .not_pair
    call    run_pair_suite
    jmp     .finish
.not_pair:
    cmp     qword [rel g_run_tests], 0
    je      .skip_tests

    sub     rsp, 16
    mov     qword [rsp + 0], 1
    lea     rdi, [rel str_t_zeros_4w]
    lea     rsi, [rel k_matvec_q4_k_q8_1_4w]
    mov     edx, 4
    mov     ecx, 4
    mov     r8d, 256
    xor     r9d, r9d
    call    run_parity_case

    lea     rdi, [rel str_t_zeros_1w]
    lea     rsi, [rel k_matvec_q4_k_q8_1]
    mov     edx, 1
    mov     ecx, 4
    mov     r8d, 256
    xor     r9d, r9d
    call    run_parity_case

    mov     qword [rsp + 0], 0
    lea     rdi, [rel str_t_rand_4w]
    lea     rsi, [rel k_matvec_q4_k_q8_1_4w]
    mov     edx, 3
    mov     ecx, 3
    mov     r8d, 512
    xor     r9d, r9d
    call    run_parity_case

    lea     rdi, [rel str_t_rand_1w]
    lea     rsi, [rel k_matvec_q4_k_q8_1]
    mov     edx, 1
    mov     ecx, 3
    mov     r8d, 512
    xor     r9d, r9d
    call    run_parity_case

    lea     rdi, [rel str_t_add_4w]
    lea     rsi, [rel k_matvec_q4_k_q8_1_4w]
    mov     edx, 5
    mov     ecx, 5
    mov     r8d, 1024
    mov     r9d, 1
    call    run_parity_case

    lea     rdi, [rel str_t_add_1w]
    lea     rsi, [rel k_matvec_q4_k_q8_1]
    mov     edx, 2
    mov     ecx, 5
    mov     r8d, 1024
    mov     r9d, 1
    call    run_parity_case

    lea     rdi, [rel str_t_b4w]
    lea     rsi, [rel k_matvec_q4_k_q8_1_4w]
    mov     edx, 128            ; grid_x = M
    mov     ecx, 128
    mov     r8d, 12288
    xor     r9d, r9d
    call    run_parity_case

    lea     rdi, [rel str_t_b1w]
    lea     rsi, [rel k_matvec_q4_k_q8_1]
    mov     edx, 32             ; grid_x = (M + 3) / 4
    mov     ecx, 128
    mov     r8d, 12288
    xor     r9d, r9d
    call    run_parity_case

    lea     rdi, [rel str_t_f4w]
    lea     rsi, [rel k_matvec_q4_k_q8_1_4w]
    mov     edx, 5120
    mov     ecx, 5120
    mov     r8d, 17408
    mov     r9d, 1
    call    run_parity_case

    lea     rdi, [rel str_t_f1w]
    lea     rsi, [rel k_matvec_q4_k_q8_1]
    mov     edx, 1280
    mov     ecx, 5120
    mov     r8d, 17408
    mov     r9d, 1
    call    run_parity_case

    ; A shape this run is going to time gets a case of its own, both kernels: what
    ; passes the cases above can still be wrong at another shape. --shape names one;
    ; --test-only has none to vouch for unless --shape is given. [rsp + 0] is still
    ; zero, the random-weights mode.
    xor     ebx, ebx                ; shape index into bench_shapes
.shp_lp:
    cmp     qword [rel g_shape_m], 0
    je      .shp_table
    mov     edi, [rel g_shape_m]
    mov     esi, [rel g_shape_k]
    call    shape_parity_pair
    jmp     .shp_done
.shp_table:
    cmp     qword [rel g_run_bench], 0
    je      .shp_done
    lea     rax, [rel bench_shapes]
    mov     rcx, rbx
    shl     rcx, 4
    mov     edi, [rax + rcx]
    mov     esi, [rax + rcx + 8]
    call    shape_parity_pair
    inc     rbx
    cmp     rbx, NUM_BENCH_SHAPES
    jb      .shp_lp
.shp_done:
    add     rsp, 16

    lea     rdi, [rel str_t_rep_4w]
    lea     rsi, [rel k_matvec_q4_k_q8_1_4w]
    mov     edx, 4
    mov     ecx, 4
    mov     r8d, 512
    call    run_repeat_10

    lea     rdi, [rel str_t_rep_1w]
    lea     rsi, [rel k_matvec_q4_k_q8_1]
    mov     edx, 1
    mov     ecx, 4
    mov     r8d, 512
    call    run_repeat_10

.skip_tests:
    cmp     qword [rel g_fail_cnt], 0
    jne     .finish             ; what failed a test gets no timing
    cmp     qword [rel g_run_bench], 0
    je      .skip_bench
    call    run_bench_suite

.skip_bench:
    mov     rcx, [rel g_stress_n]
    test    rcx, rcx
    jz      .finish
    lea     rdi, [rel str_v_4w]
    lea     rsi, [rel k_matvec_q4_k_q8_1_4w]
    mov     edx, 4096
    call    run_stress_variant

    lea     rdi, [rel str_v_1w]
    lea     rsi, [rel k_matvec_q4_k_q8_1]
    mov     edx, 1024
    mov     rcx, [rel g_stress_n]
    call    run_stress_variant

.finish:
    mov     rdi, [rel g_fail_cnt]
    test    rdi, rdi
    jz      .exit_0
    mov     edi, 1
.exit_0:
    call    sys_exit_group

.alloc_err:
    lea     rdi, [rel j_fail_alloc]
    call    out_cstr
    mov     edi, 2
    call    sys_exit_group
