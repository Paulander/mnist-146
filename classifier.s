# A handwritten 32-bit x86 function. Requires MMX and PSADBW (SSE).
# ESI = first of 784 raw grayscale bytes. EBX = address of "base".
# EDI returns the digit 0..9. EDX returns its score. No other inputs.
# Clobbers EAX, ECX, EDX, EDI, EBP, flags and MMX state. See README.
.intel_syntax noprefix
.code32
.text
.global classify, base
classify:
    xor ebp, ebp              # bit index
    cdq                       # arbitrary EAX gives -1 or 0, both valid lower bounds
    push 10
    pop ecx
digit:
    push ecx
    pxor mm0, mm0             # 32-bit accumulator in low lane
    mov cl, 4
channel:
    push esi
    mov eax, ecx              # channel number 4..1, also saves loop counter
    mov cl, 4
row:
    push ecx
    mov cl, 3
column:
    pushad
    bt [ebx+10], ebp          # carry = selector for digit, channel and cell
    adc eax, eax              # table index 2*channel + carry
    xlatb                     # fetch byte at base + index
    mov cl, 8
line:
    movq mm1, [esi+32]        # eight pixels starting at row 1, col 4 of cell
    psadbw mm1, [esi+eax]     # sum of eight absolute pixel differences
    paddd mm0, mm1
    add esi, 28
    loop line
    popad
    inc ebp
    add esi, 6
    loop column
    add esi, 122              # net row stride 3*6 + 122 = 5*28
    pop ecx
    loop row
    pop esi
    xchg eax, ecx
    loop channel
    pop ecx
    movd eax, mm0
    cmp eax, edx
    jl skip                   # equal scores favor smaller digits
    xchg eax, edx
    mov edi, ecx
skip:
    loop digit
base:
    dec edi                   # convert 10..1 counter to digits 9..0
    ret
pairs:
    .byte 0x71, 0x20, 0x20, 0x22, 0x5a, 0x57, 0x58, 0x3a
masks:
    .byte 0x6c, 0x6d, 0x0d, 0x9c, 0xa1, 0xd2  # digit 9
    .byte 0x1c, 0xee, 0x39, 0xfd, 0x3a, 0x9e  # digit 8
    .byte 0x71, 0x3c, 0x24, 0xa1, 0x02, 0xec  # digit 7
    .byte 0xdb, 0x02, 0x7a, 0xc7, 0xed, 0x8b  # digit 6
    .byte 0x89, 0x11, 0x3f, 0x8d, 0x9a, 0xb2  # digit 5
    .byte 0x3f, 0x1c, 0x0c, 0x7d, 0xe1, 0xe2  # digit 4
    .byte 0x64, 0x31, 0x3c, 0xa3, 0x88, 0x96  # digit 3
    .byte 0x34, 0xe2, 0xe1, 0xa7, 0xa2, 0x46  # digit 2
    .byte 0xbf, 0x95, 0x90, 0xac, 0xd8, 0x1e  # digit 1
    .byte 0xf3, 0x72, 0x63, 0x7c, 0x33, 0x97  # digit 0
