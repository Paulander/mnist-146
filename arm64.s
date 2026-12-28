// Position-independent AArch64 implementation of the shared 45-bit-per-digit model.
// x0 points at one 784-byte image. Return score in x0[63:32] and digit in x0[31:0].
.text
.globl _digit142, digit142
_digit142:
digit142:
    adr x1, parameters-2             // index from two bytes before the masks
    mov x2, #0                       // packed best score and label
    mov w3, #9                       // digit
    mov w4, #16                      // skip the final two bytes of RET
1:
    movi v3.2s, #0
    mov w5, #58                      // first byte of the first offset pair
2:
    mov x6, x0
    movz w7, #0x2492, lsl #16         // 001 001 001 001 001, then zeros
4:
    ubfx w8, w4, #5, #4              // word 0 through word 14
    ldr w8, [x1, x8, lsl #2]
    lsr w8, w8, w4                   // shift count is bit position modulo 32
    add w4, w4, #1
    bfxil w5, w8, #0, #1             // replace only the low bit of the pair index
    ldrb w8, [x1, x5]
    add x13, x6, x8
    add x14, x6, #118
    mov w15, #7
    movi v2.4h, #0
5:
    ldr d0, [x14], #28
    ldr d1, [x13], #28
    uabdl v0.8h, v0.8b, v1.8b
    addv h0, v0.8h
    urhadd v2.4h, v2.4h, v0.4h
    uaddw v3.4s, v3.4s, v2.4h
    subs w15, w15, #1
    b.ne 5b
    adds w7, w7, w7                  // carry moves to next grid row, zero ends channel
    add x6, x6, #5
    add x8, x6, #97
    csel x6, x8, x6, cs
    b.ne 4b
    add w5, w5, #2
    tbz w5, #6, 2b                   // pairs 58/59, 60/61, 62/63 then stop
    fmov w7, s3
    cmp x7, x2, lsr #32
    orr x7, x3, x7, lsl #32
    csel x2, x7, x2, hs              // descending digit order gives ties to lower digits
    subs w3, w3, #1
    b.ge 1b
    mov x0, x2
    ret
parameters:
    .byte 0xc3, 0x8e, 0x4c, 0xce, 0xac, 0x61, 0x22, 0x37
    .byte 0x3a, 0x1a, 0x2f, 0x3b, 0x38, 0x8c, 0xbd, 0x5b
    .byte 0x0d, 0x98, 0xfa, 0x37, 0x9a, 0xb0, 0x7d, 0xb6
    .byte 0x73, 0x20, 0x5b, 0x9b, 0x01, 0x8f, 0xbe, 0x14
    .byte 0x60, 0xc7, 0xd2, 0x15, 0x0f, 0xb7, 0x59, 0xc7
    .byte 0xca, 0xa3, 0x4f, 0x9e, 0xdd, 0x48, 0x69, 0xfe
    .byte 0x09, 0x02, 0xf4, 0xa0, 0xbd, 0xcc, 0x8e, 0xe0
    .byte 0x73, 0x5a, 0x40, 0x93, 0x77, 0x3e
