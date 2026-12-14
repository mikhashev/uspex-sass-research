bits 64
default rel

%include "sass_sm86.inc"
%include "q4k/sass_q4k_ext.inc"

%define F32_ZERO                0x00000000
%define F32_MAGIC_B0            0x4b000000
%define F32_NEG_MAGIC_B0        0xcb000000
%define F32_MAGIC_B1            0x47000000
%define F32_NEG_MAGIC_B1        0xc7000000
%define SASS_CTRL_REUSE(st, yld, wr, rd, wt, ru) (SASS_CTRL(st, yld, wr, rd, wt) | (((ru) & 15) << 58))

%macro S_LDG_HINT 5-6 PRED_PT
    dq (0x0981 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq ((%4) | (%5))
%endmacro

section .rodata

global sass_kernels_start
global sass_kernels_end
global k_matvec_q4_k_q8_1
global k_matvec_q4_k_q8_1_4w

%macro S_Q4K_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

align 256
sass_kernels_start:

align 256
k_matvec_q4_k_q8_1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)
    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)
    S_SHF_R_U32_I       R5, R3, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(6)
    S_IMAD_I            R5, R18, 8, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R5, 1, R6, CTRL_ALU(6)
    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)
    S_SHL_I R14, R0, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R5, 16, R12, CTRL_ALU(2)
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)
    S_LDG_HINT      R16, R6, 0, 0x0c0e1b30, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_HINT      R20, R10, 0, 0x0c0e1930, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_HINT      R30, R8, 0, 0x0c2e1b00, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_HINT      R32, R12, 0, 0x0c2e1d00, CTRL_WR_RD_WAIT(3, 0, 0, 2)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
.q4d1_lp:
    S_LDG_HINT      R14, R6, 32, 0x0c0e1b30, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_HINT      R28, R10, 128, 0x0c0e1930, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_HINT      R18, R8, 256, 0x0c2e1b00, CTRL_WR_RD_WAIT(4, 0, 0, 1), PRED_P1
    S_LDG_HINT      R24, R12, 64, 0x0c2e1d00, CTRL_WR_RD_WAIT(4, 0, 0, 2), PRED_P1
    S_SHF_R_U32_I   R37, R20, 4, CTRL_WAIT(2, 1)
    S_LOP3_I        R36, R20, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I        R40, R17, 0xff, LOP3_AND, CTRL_ALU(1)
    S_PRMT_I        R42, R17, 0x4441, RZ, CTRL_ALU(2)
    S_LOP3_I        R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8      R36, R36, R30, RZ, CTRL_WAIT(8, 1)
    S_PRMT_I        R41, R17, 0x7652, R4, CTRL_ALU(1)
    S_PRMT_I        R43, R17, 0x7634, R5, CTRL_ALU(3)
    S_IDP4A_S8      R37, R37, R31, RZ, CTRL_ALU(1)
    S_IMAD_R        R36, R36, R40, R2, CTRL_ALU(1)
    S_F16_TO_F32_H0 R38, R16, CTRL_ALU(1)
    S_F16_TO_F32_H1 R39, R16, CTRL_ALU(1)
    S_FADD_I        R41, R41, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I        R43, R43, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_IMAD_R        R37, R37, R42, R2, CTRL_ALU(1)
    S_FADD_I        R36, R36, 0xcb400000, CTRL_ALU(5)
    S_FADD_I        R37, R37, 0xcb400000, CTRL_ALU(1)
    S_FMUL_R        R36, R36, R32, CTRL_ALU(1)
    S_FMUL_R        R41, R41, R33, CTRL_ALU(1)
    S_FMUL_R        R43, R43, R35, CTRL_ALU(6)
    S_FADD_R        R41, R41, R43, CTRL_ALU(5)
    S_FFMA_R        R36, R37, R34, R36, CTRL_ALU(6)
    S_FFMA_R        R29, R38, R36, R29, CTRL_ALU(6)
    S_FFMA_NEGA_R   R29, R39, R41, R29, CTRL_ALU(6)
    S_BRA .q4d1_done, PRED_NP1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R21, 64, R6, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R21, 256, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R21, 512, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R21, 128, R12, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_LDG_HINT      R16, R6, 0, 0x0c0e1b30, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_HINT      R20, R10, 0, 0x0c0e1930, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_HINT      R30, R8, 0, 0x0c2e1b00, CTRL_WR_RD_WAIT(3, 0, 0, 1), PRED_P1
    S_LDG_HINT      R32, R12, 0, 0x0c2e1d00, CTRL_WR_RD_WAIT(3, 0, 0, 2), PRED_P1
    S_SHF_R_U32_I   R37, R28, 4, CTRL_WAIT(4, 1)
    S_LOP3_I        R36, R28, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I        R40, R15, 0xff, LOP3_AND, CTRL_ALU(1)
    S_PRMT_I        R42, R15, 0x4441, RZ, CTRL_ALU(2)
    S_LOP3_I        R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8      R36, R36, R18, RZ, CTRL_WAIT(16, 1)
    S_PRMT_I        R41, R15, 0x7652, R4, CTRL_ALU(1)
    S_PRMT_I        R43, R15, 0x7634, R5, CTRL_ALU(3)
    S_IDP4A_S8      R37, R37, R19, RZ, CTRL_ALU(1)
    S_IMAD_R        R36, R36, R40, R2, CTRL_ALU(1)
    S_F16_TO_F32_H0 R38, R14, CTRL_ALU(1)
    S_F16_TO_F32_H1 R39, R14, CTRL_ALU(1)
    S_FADD_I        R41, R41, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I        R43, R43, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_IMAD_R        R37, R37, R42, R2, CTRL_ALU(1)
    S_FADD_I        R36, R36, 0xcb400000, CTRL_ALU(5)
    S_FADD_I        R37, R37, 0xcb400000, CTRL_ALU(1)
    S_FMUL_R        R36, R36, R24, CTRL_ALU(1)
    S_FMUL_R        R41, R41, R25, CTRL_ALU(1)
    S_FMUL_R        R43, R43, R27, CTRL_ALU(6)
    S_FADD_R        R41, R41, R43, CTRL_ALU(5)
    S_FFMA_R        R36, R37, R26, R36, CTRL_ALU(6)
    S_FFMA_R        R29, R38, R36, R29, CTRL_ALU(6)
    S_FFMA_NEGA_R   R29, R39, R41, R29, CTRL_ALU(6)
    S_BRA .q4d1_done, PRED_NP1, CTRL_ALU(5)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA .q4d1_lp, PRED_PT, CTRL_ALU(5)
.q4d1_done:
    S_SHFL_BFLY     R20, R29, 16, CTRL_WR_WAIT(1, WB120(2), 4)
    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY     R20, R29, 8, CTRL_WR_WAIT(1, WB120(2), 4)
    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY     R20, R29, 4, CTRL_WR_WAIT(1, WB120(2), 4)
    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY     R20, R29, 2, CTRL_WR_WAIT(1, WB120(2), 4)
    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY     R20, R29, 1, CTRL_WR_WAIT(1, WB120(2), 4)
    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_MOV_C0            R6,  0x160, CTRL_WAIT(WB120(1), 1)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q4d1_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q4d1_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

align 256
k_matvec_q4_k_q8_1_4w:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)
    S_SHF_R_U32_I       R23, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R22, R3, 8, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R23, R22, CTRL_YLD(13)
    S_BRA               .q4d4_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)
    S_SHF_R_U32_I       R5, R3, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(6)
    S_IMAD_I            R5, R18, 8, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R5, 1, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R23, 32, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R23, 128, R10, CTRL_ALU(6)
    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)
    S_SHL_I R14, R0, 3, CTRL_ALU(6)
    S_IMAD_I            R14, R23, 256, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 1, R8, CTRL_ALU(1)
    S_IMAD_I            R15, R23, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R15, R5, 16, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R15, 1, R12, CTRL_ALU(2)
    S_MOV_R             R3, R23, CTRL_ALU(1)
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)
    S_LDG_HINT      R16, R6, 0, 0x0c0e1b30, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_HINT      R20, R10, 0, 0x0c0e1930, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_HINT      R30, R8, 0, 0x0c2e1b00, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_HINT      R32, R12, 0, 0x0c2e1d00, CTRL_WR_RD_WAIT(3, 0, 0, 2)
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_R       CMP_LT, P1, R3, R22, CTRL_YLD(13)
.q4d4_lp:
    S_LDG_HINT      R14, R6, 128, 0x0c0e1b30, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_HINT      R28, R10, 512, 0x0c0e1930, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_HINT      R18, R8, 1024, 0x0c2e1b00, CTRL_WR_RD_WAIT(4, 0, 0, 1), PRED_P1
    S_LDG_HINT      R24, R12, 256, 0x0c2e1d00, CTRL_WR_RD_WAIT(4, 0, 0, 2), PRED_P1
    S_SHF_R_U32_I   R37, R20, 4, CTRL_WAIT(2, 1)
    S_LOP3_I        R36, R20, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I        R40, R17, 0xff, LOP3_AND, CTRL_ALU(1)
    S_PRMT_I        R42, R17, 0x4441, RZ, CTRL_ALU(2)
    S_LOP3_I        R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8      R36, R36, R30, RZ, CTRL_WAIT(8, 1)
    S_PRMT_I        R41, R17, 0x7652, R4, CTRL_ALU(1)
    S_PRMT_I        R43, R17, 0x7634, R5, CTRL_ALU(3)
    S_IDP4A_S8      R37, R37, R31, RZ, CTRL_ALU(1)
    S_IMAD_R        R36, R36, R40, R2, CTRL_ALU(1)
    S_F16_TO_F32_H0 R38, R16, CTRL_ALU(1)
    S_F16_TO_F32_H1 R39, R16, CTRL_ALU(1)
    S_FADD_I        R41, R41, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I        R43, R43, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_IMAD_R        R37, R37, R42, R2, CTRL_ALU(1)
    S_FADD_I        R36, R36, 0xcb400000, CTRL_ALU(5)
    S_FADD_I        R37, R37, 0xcb400000, CTRL_ALU(1)
    S_FMUL_R        R36, R36, R32, CTRL_ALU(1)
    S_FMUL_R        R41, R41, R33, CTRL_ALU(1)
    S_FMUL_R        R43, R43, R35, CTRL_ALU(6)
    S_FADD_R        R41, R41, R43, CTRL_ALU(5)
    S_FFMA_R        R36, R37, R34, R36, CTRL_ALU(6)
    S_FFMA_R        R29, R38, R36, R29, CTRL_ALU(6)
    S_FFMA_NEGA_R   R29, R39, R41, R29, CTRL_ALU(6)
    S_BRA .q4d4_done, PRED_NP1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R21, 256, R6, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R21, 1024, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R21, 2048, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R21, 512, R12, CTRL_ALU(1)
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_R       CMP_LT, P1, R3, R22, CTRL_YLD(13)
    S_LDG_HINT      R16, R6, 0, 0x0c0e1b30, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_HINT      R20, R10, 0, 0x0c0e1930, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_HINT      R30, R8, 0, 0x0c2e1b00, CTRL_WR_RD_WAIT(3, 0, 0, 1), PRED_P1
    S_LDG_HINT      R32, R12, 0, 0x0c2e1d00, CTRL_WR_RD_WAIT(3, 0, 0, 2), PRED_P1
    S_SHF_R_U32_I   R37, R28, 4, CTRL_WAIT(4, 1)
    S_LOP3_I        R36, R28, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I        R40, R15, 0xff, LOP3_AND, CTRL_ALU(1)
    S_PRMT_I        R42, R15, 0x4441, RZ, CTRL_ALU(2)
    S_LOP3_I        R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8      R36, R36, R18, RZ, CTRL_WAIT(16, 1)
    S_PRMT_I        R41, R15, 0x7652, R4, CTRL_ALU(1)
    S_PRMT_I        R43, R15, 0x7634, R5, CTRL_ALU(3)
    S_IDP4A_S8      R37, R37, R19, RZ, CTRL_ALU(1)
    S_IMAD_R        R36, R36, R40, R2, CTRL_ALU(1)
    S_F16_TO_F32_H0 R38, R14, CTRL_ALU(1)
    S_F16_TO_F32_H1 R39, R14, CTRL_ALU(1)
    S_FADD_I        R41, R41, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I        R43, R43, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_IMAD_R        R37, R37, R42, R2, CTRL_ALU(1)
    S_FADD_I        R36, R36, 0xcb400000, CTRL_ALU(5)
    S_FADD_I        R37, R37, 0xcb400000, CTRL_ALU(1)
    S_FMUL_R        R36, R36, R24, CTRL_ALU(1)
    S_FMUL_R        R41, R41, R25, CTRL_ALU(1)
    S_FMUL_R        R43, R43, R27, CTRL_ALU(6)
    S_FADD_R        R41, R41, R43, CTRL_ALU(5)
    S_FFMA_R        R36, R37, R26, R36, CTRL_ALU(6)
    S_FFMA_R        R29, R38, R36, R29, CTRL_ALU(6)
    S_FFMA_NEGA_R   R29, R39, R41, R29, CTRL_ALU(6)
    S_BRA .q4d4_done, PRED_NP1, CTRL_ALU(5)
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_R       CMP_LT, P1, R3, R22, CTRL_YLD(13)
    S_BRA .q4d4_lp, PRED_PT, CTRL_ALU(5)
.q4d4_done:
.q4d4_reduce:
    S_SHFL_BFLY     R20, R29, 16, CTRL_WR_WAIT(1, WB120(2), 4)
    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY     R20, R29, 8, CTRL_WR_WAIT(1, WB120(2), 4)
    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY     R20, R29, 4, CTRL_WR_WAIT(1, WB120(2), 4)
    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY     R20, R29, 2, CTRL_WR_WAIT(1, WB120(2), 4)
    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY     R20, R29, 1, CTRL_WR_WAIT(1, WB120(2), 4)
    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R23, 2, CTRL_ALU(6)
    S_STS               R5, 0, R29, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)
    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R22, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R23, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6,  0x160, CTRL_WAIT(WB120(1), 1)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(4)
    S_FADD_R            R29, R20, R21, CTRL_WAIT(15, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q4d4_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q4d4_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

sass_kernels_end:
