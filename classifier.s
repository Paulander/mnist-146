# EDI points to 784 pixels. EBX points to the byte at classify + 80.
# Output ESI is a zero-based digit and EDX holds its winning score.
# Enter with the standard clear direction flag and a valid stack.
.intel_syntax noprefix
.code32
.text
.global classify, masks, offsets
classify:
    xor ebp, ebp
    cdq                         # 0 or -1 is a safe initial lower bound
    push 10
    pop ecx
digit:
    push ecx
    pxor mm0, mm0
    push 28
    pop eax                     # the channel numbers are 28, 29 and 30
channel:
    push edi
    mov cl, 5
row:
    push ecx
    mov cl, 3
column:
    pushad
    bt [ebx], ebp               # read a selection bit directly from the payload
    adc eax, eax
    xlatb                       # offset pair at 2*channel + selection bit
    mov cl, 7
    pxor mm2, mm2               # initialize this patch's recurrent state
line:
    movq mm1, [edi+118]
    psadbw mm1, [edi+eax]       # sum of eight absolute pixel differences
    pavgw mm2, mm1              # h := unsigned (h + sum + 1) >> 1
    paddd mm0, mm2              # sum the hidden states into the digit score
    add edi, 28
    loop line
    popad
    inc ebp
    scasd                       # step four bytes, comparison ignored
    inc edi                     # step one more byte for a stride of five
    loop column
    add edi, 97                # net vertical stride 112 bytes
    pop ecx
    loop row
    pop edi
    inc eax                     # 29 and 30 have even parity, 31 has odd parity
    jp channel                  # stop after exactly three channels
    pop ecx
    movd eax, mm0
    cmp eax, edx
    jl skip
    xchg eax, edx
    mov esi, ecx
skip:
    loop digit
    dec esi
masks:
    ret                         # 0xc3 also holds the first eight model bits
    .byte 0x8e, 0x4c, 0xce, 0xac, 0x61, 0x22, 0x37, 0x3a
    .byte 0x1a, 0x2f, 0x3b, 0x38, 0x8c, 0xbd, 0x5b, 0x0d
    .byte 0x98, 0xfa, 0x37, 0x9a, 0xb0, 0x7d, 0xb6, 0x73
    .byte 0x20, 0x5b, 0x9b, 0x01, 0x8f, 0xbe, 0x14, 0x60
    .byte 0xc7, 0xd2, 0x15, 0x0f, 0xb7, 0x59, 0xc7, 0xca
    .byte 0xa3, 0x4f, 0x9e, 0xdd, 0x48, 0x69, 0xfe, 0x09
    .byte 0x02, 0xf4, 0xa0, 0xbd, 0xcc, 0x8e, 0xe0
offsets:                        # low two bits of the first offset finish the masks
    .byte 0x73, 0x5a, 0x40, 0x93, 0x77, 0x3e
