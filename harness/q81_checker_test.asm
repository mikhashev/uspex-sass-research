; Host-only driver for check_parity_strict: runs the parity checker of
; q81_bench.asm on the CPU, with no GPU and no NVRM call. scripts/test_bench_checker.py
; links it with the five harness objects and enters at _checker_test (ld -e);
; the harness's own _start is linked but never run.
;
; Exit code 0: every case gave the expected verdict and reason.
; Exit code n: case n did not.
;   1  non-zero y equal to the reference, zero_mode = 0   -> pass, "ok"
;   2  all-zero y and reference, zero_mode = 1            -> pass, "ok"
;   3  y = 2 * reference, zero_mode = 0                   -> fail, "tolerance", rel_l2 = 1
;   4  zero_mode = 1 with one non-zero y                  -> fail, "nonzero", rel_l2 = 0
;   5  a NaN in y                                         -> fail, "nan_inf", rel_l2 = 0
;   6  a +Inf in y                                        -> fail, "nan_inf", rel_l2 = 0
;   7  a broken canary word                               -> fail, "canary", rel_l2 = 0
; Case 3 runs before the early exits on purpose: it leaves rel_l2 = 1, so the
; zeros the later cases see are what the checker wrote at entry, not leftovers.
; SSE2 only, like the harness: this runs on hosts without AVX.

bits 64
default rel

%define CANARY_BYTES        256
%define ROWS                8

extern check_parity_strict
extern init_canaries
extern g_last_reason
extern g_last_rel_l2
extern str_eq
extern sys_exit_group

section .rodata
r_ok:           db 'ok', 0
r_canary:       db 'canary', 0
r_nan:          db 'nan_inf', 0
r_nonzero:      db 'nonzero', 0
r_tol:          db 'tolerance', 0
f_one:          dd 1.0
f_two:          dd 2.0
f_nan:          dd 0x7fc00000
f_inf:          dd 0x7f800000
d_one:          dq 1.0

section .bss
align 16
y_buf:          resb 2 * CANARY_BYTES + 4 * ROWS
y_ref:          resd ROWS

section .text
global _checker_test
_checker_test:
    ; rbx holds the case number across every call below.

    ; 1: non-zero y equal to the reference, zero_mode = 0 -> pass
    mov     ebx, 1
    call    reset
    mov     eax, [rel f_one]
    call    fill_y_ref
    call    run_plain
    cmp     eax, 1
    jne     .fail
    lea     rdi, [rel r_ok]
    call    reason_is
    cmp     eax, 1
    jne     .fail

    ; 2: all zeros, zero_mode = 1 -> pass
    mov     ebx, 2
    call    reset
    call    run_zero_mode
    cmp     eax, 1
    jne     .fail
    lea     rdi, [rel r_ok]
    call    reason_is
    cmp     eax, 1
    jne     .fail

    ; 3: y = 2 * reference -> fail "tolerance", with the metrics of this case
    mov     ebx, 3
    call    reset
    mov     eax, [rel f_one]
    call    fill_ref
    mov     eax, [rel f_two]
    call    fill_y
    call    run_plain
    cmp     eax, 1
    je      .fail
    lea     rdi, [rel r_tol]
    call    reason_is
    cmp     eax, 1
    jne     .fail
    movsd   xmm0, [rel g_last_rel_l2]
    ucomisd xmm0, [rel d_one]
    jp      .fail
    jne     .fail

    ; 4: zero_mode = 1, y[3] != 0 -> fail "nonzero" before any metric is taken
    mov     ebx, 4
    call    reset
    mov     eax, [rel f_one]
    mov     [rel y_buf + CANARY_BYTES + 3*4], eax
    call    run_zero_mode
    cmp     eax, 1
    je      .fail
    lea     rdi, [rel r_nonzero]
    call    reason_is
    cmp     eax, 1
    jne     .fail
    cmp     qword [rel g_last_rel_l2], 0
    jne     .fail

    ; 5: NaN -> fail "nan_inf"
    mov     ebx, 5
    call    reset
    mov     eax, [rel f_one]
    call    fill_y_ref
    mov     eax, [rel f_nan]
    mov     [rel y_buf + CANARY_BYTES + 5*4], eax
    call    run_plain
    cmp     eax, 1
    je      .fail
    lea     rdi, [rel r_nan]
    call    reason_is
    cmp     eax, 1
    jne     .fail
    cmp     qword [rel g_last_rel_l2], 0
    jne     .fail

    ; 6: +Inf -> fail "nan_inf"
    mov     ebx, 6
    call    reset
    mov     eax, [rel f_one]
    call    fill_y_ref
    mov     eax, [rel f_inf]
    mov     [rel y_buf + CANARY_BYTES + 7*4], eax
    call    run_plain
    cmp     eax, 1
    je      .fail
    lea     rdi, [rel r_nan]
    call    reason_is
    cmp     eax, 1
    jne     .fail
    cmp     qword [rel g_last_rel_l2], 0
    jne     .fail

    ; 7: a broken canary word -> fail "canary"
    mov     ebx, 7
    call    reset
    inc     dword [rel y_buf + 4*17]
    call    run_plain
    cmp     eax, 1
    je      .fail
    lea     rdi, [rel r_canary]
    call    reason_is
    cmp     eax, 1
    jne     .fail
    cmp     qword [rel g_last_rel_l2], 0
    jne     .fail

    xor     edi, edi
    jmp     sys_exit_group
.fail:
    mov     edi, ebx
    jmp     sys_exit_group

; reset: zero both buffers, then write the canaries around the rows
reset:
    xor     eax, eax
    mov     ecx, (2 * CANARY_BYTES + 4 * ROWS) / 8
    lea     rdi, [rel y_buf]
    rep     stosq
    mov     ecx, ROWS
    lea     rdi, [rel y_ref]
    rep     stosd
    lea     rdi, [rel y_buf]
    mov     esi, ROWS
    call    init_canaries
    ret

; fill_y(eax = f32 bits): every row of y
fill_y:
    mov     ecx, ROWS
    lea     rdi, [rel y_buf + CANARY_BYTES]
.lp:
    mov     [rdi], eax
    add     rdi, 4
    dec     ecx
    jnz     .lp
    ret

; fill_ref(eax = f32 bits): every row of the reference
fill_ref:
    mov     ecx, ROWS
    lea     rdi, [rel y_ref]
.lp:
    mov     [rdi], eax
    add     rdi, 4
    dec     ecx
    jnz     .lp
    ret

fill_y_ref:
    call    fill_y
    call    fill_ref
    ret

; run_plain / run_zero_mode: the checker on the two buffers; eax = 1 on a pass.
; Tail calls: check_parity_strict returns straight to the case above.
run_plain:
    lea     rdi, [rel y_buf]
    lea     rsi, [rel y_ref]
    mov     edx, ROWS
    xor     ecx, ecx
    jmp     check_parity_strict

run_zero_mode:
    lea     rdi, [rel y_buf]
    lea     rsi, [rel y_ref]
    mov     edx, ROWS
    mov     ecx, 1
    jmp     check_parity_strict

; reason_is(rdi = expected) -> eax = 1 when g_last_reason is that string
reason_is:
    mov     rsi, [rel g_last_reason]
    jmp     str_eq
