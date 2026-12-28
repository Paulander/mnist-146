// AArch64, aligned on an 8-byte boundary. x0 points at 784 raw grayscale bytes.
// Return (highest score << 32) | digit in x0. All state uses caller-saved registers.
.text
.p2align 3
.globl _digit142, digit142
_digit142:
digit142:
    adr x1, parameters
    mov x2, #0
    mov x3, #0x900000000             // label lives above the 32-bit accumulator
1:
    fmov d3, x3                     // zero score and current digit in one move
    adr x5, offsets+4
2:
    ldrh w4, [x1], #2               // 15 patch selectors and a leading 1
    add x6, x0, #309                // biased patch pointer
    movz w7, #0x2492, lsl #16       // emit one carry every three patches
3:
    bfxil x5, x4, #0, #1            // insert the selector directly into the address
    lsr x4, x4, #1
    ldrb w8, [x5]
    sub x13, x6, x8                 // offsets store 309 minus the actual displacement
    sub x14, x6, #191                // reference is at 309 - 191 = 118
    movi v2.4h, #0
4:
    ldr d0, [x14], #28
    ldr d1, [x13], #28
    uabdl v0.8h, v0.8b, v1.8b
    addv h0, v0.8h
    urhadd v2.4h, v2.4h, v0.4h
    uaddw v3.4s, v3.4s, v2.4h
    cmp x14, x6                     // x14 - x6 goes from -191 to +5 in seven lines
    b.lo 4b
    adds w7, w7, w7
    add x6, x6, #102
    csel x6, x6, x14, cs            // x14 supplies the horizontal stride for free
    b.ne 3b
    sub x5, x5, #2
    tbz w5, #2, 2b                  // low bits after subtraction are 2/3, 0/1, then 6/7
    fmov x7, d3
    cmp w7, w2
    csel x2, x7, x2, hs
    subs x3, x3, x4, lsl #32        // the 15 shifts left exactly 1 in x4
    b.ge 1b
    ror x0, x2, #32
    ret
parameters:
    .byte 0xc3, 0x8e, 0x99, 0x9c, 0xb3, 0x86
    .byte 0x13, 0xb9, 0xa3, 0xa3, 0xe3, 0xe5
    .byte 0x0e, 0x8e, 0xc6, 0xde, 0x5b, 0x8d
    .byte 0x30, 0xf5, 0xdf, 0xe8, 0x84, 0xed
    .byte 0x67, 0xbb, 0x0e, 0xe4, 0xd6, 0xe6
    .byte 0x80, 0xc7, 0xbe, 0x94, 0xc0, 0x8e
    .byte 0x4b, 0xd7, 0x78, 0xb8, 0x9b, 0xf5
    .byte 0x58, 0xf9, 0xe8, 0x93, 0xcf, 0xee
    .byte 0x48, 0xe9, 0xfc, 0x93, 0x08, 0xd0
    .byte 0x07, 0xed, 0xcb, 0xec, 0x11, 0xfc
offsets:
    .byte 0xbe, 0xf7, 0xf5, 0xa2, 0xc2, 0xdb
