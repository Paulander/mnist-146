# Optional Unix i386 cdecl adapter for check.c. Link without PIE.
# This contains no model parameters, feature extraction or digit selection.
.intel_syntax noprefix
.code32
.text
.global predict_asm
predict_asm:
    push ebp
    push ebx
    push esi
    push edi
    mov esi, [esp+20]
    mov ebx, offset base
    call classify
    emms
    mov eax, edi
    pop edi
    pop esi
    pop ebx
    pop ebp
    ret
