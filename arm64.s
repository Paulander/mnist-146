// A standalone AArch64 implementation of the same integer model.
// x0 points to one image. Returns the winning digit in w0, score in x0[63:32].
// The payload is included at assembly time so the routine needs no second pointer.
.text
.globl _digit144, digit144
_digit144:
digit144:
    adr x1, parameters
    mov w2, #-1                      // best score
    mov w3, #9                       // digit
    mov w4, #0                       // bit position
1:
    lsr w8, w4, #3
    ldr x8, [x1, x8]                 // all 45 selectors fit here
    and w9, w4, #7
    lsr x8, x8, x9
    add w4, w4, #45
    movi v3.2s, #0
    mov w5, #3                       // channel
2:
    add x9, x1, x5, lsl #1
    ldrb w10, [x9, #54]
    ldrb w11, [x9, #55]
    mov x6, x0
    mov w7, #5                       // patch rows
3:
    mov w12, #3                      // patch columns
4:
    tst x8, #1
    csel w13, w10, w11, eq
    lsr x8, x8, #1
    add x13, x6, x13
    add x14, x6, #118
    mov w15, #7
    movi v2.4h, #0                   // reset the state at each patch
5:
    ldr d0, [x14], #28
    ldr d1, [x13], #28
    uabdl v0.8h, v0.8b, v1.8b
    addv h0, v0.8h                   // unsigned sum across eight columns
    urhadd v2.4h, v2.4h, v0.4h       // exact integer recurrence
    uaddw v3.4s, v3.4s, v2.4h
    subs w15, w15, #1
    b.ne 5b
    add x6, x6, #5
    subs w12, w12, #1
    b.ne 4b
    add x6, x6, #97
    subs w7, w7, #1
    b.ne 3b
    subs w5, w5, #1
    b.ne 2b
    fmov w7, s3
    cmp w7, w2
    csel w2, w7, w2, ge
    csel w16, w3, w16, ge
    subs w3, w3, #1
    b.ge 1b
    orr x0, x16, x2, lsl #32
    ret
parameters:
    .incbin "classifier.bin", 82, 62
