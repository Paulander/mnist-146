/* A scalar, integer-only reference for the 144-byte reader. Link arm64.s
   and define NATIVE_ARM64 to exercise the native AArch64 implementation.
   The classifier is called with pixels before any label is read. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef NATIVE_ARM64
extern uint64_t digit144(const uint8_t *);
#endif
static void require(int ok, const char *why) {
    if (!ok) { fprintf(stderr, "%s\n", why); exit(EXIT_FAILURE); }
}
static FILE *open_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(EXIT_FAILURE); }
    return f;
}
static uint32_t word(FILE *f, int little) {
    uint8_t x[4];
    require(fread(x, 1, 4, f) == 4, "Short input");
    if (little) return (uint32_t)x[3]<<24 | (uint32_t)x[2]<<16 | (uint32_t)x[1]<<8 | x[0];
    return (uint32_t)x[0]<<24 | (uint32_t)x[1]<<16 | (uint32_t)x[2]<<8 | x[3];
}
static uint64_t reference(const uint8_t *p, const uint8_t *code) {
    const uint8_t *bits = code + 82, *offsets = code + 138;
    unsigned top=0, label=0, bit=0;
    for (int digit=9; digit>=0; --digit) {
        unsigned score=0;
        for (int ch=2; ch>=0; --ch) {
            for (int row=0; row<5; ++row) {
                for (int col=0; col<3; ++col,++bit) {
                    unsigned choice = (bits[bit/8] >> (bit%8)) & 1;
                    unsigned delta = offsets[2*ch+choice];
                    unsigned state=0;
                    for (int line=0; line<7; ++line) {
                        unsigned base=112*row+5*col+28*line;
                        unsigned distance=0;
                        for (int j=0; j<8; ++j) {
                            distance += abs((int)p[base+118+j] - p[base+delta+j]);
                        }
                        state = (state + distance + 1) / 2;
                        score += state;
                    }
                }
            }
        }
        if (score >= top) { top=score; label=(unsigned)digit; }
    }
    return ((uint64_t)top << 32) | label;
}
int main(int argc, char **argv) {
    require(argc==4 || argc==6, "Usage: check classifier.bin images.idx labels.idx [predictions.bin scores.bin]");
    FILE *model=open_file(argv[1]), *x=open_file(argv[2]), *y=open_file(argv[3]);
    FILE *digits=NULL, *scores=NULL;
    if (argc==6) { digits=open_file(argv[4]); scores=open_file(argv[5]); }
    uint8_t blob[144], image[784];
    require(fread(blob,1,sizeof(blob),model)==sizeof(blob) && fgetc(model)==EOF,"Wrong routine length");
    require(blob[82]==0xc3,"Missing shared RET");
    for (int j=138; j<144; ++j) require(blob[j]+448+10+168+7<784,"Image overrun");
    require(word(x,0)==2051 && word(y,0)==2049,"Invalid IDX input");
    int n=(int)word(x,0);
    require(n>0 && n==(int)word(y,0) && word(x,0)==28 && word(x,0)==28,"Invalid IDX shape");
    int correct=0, validation=0;
    for (int i=0; i<n; ++i) {
        require(fread(image,1,sizeof(image),x)==sizeof(image),"Missing image");
        uint64_t result=reference(image,blob);
#ifdef NATIVE_ARM64
        require(digit144(image)==result,"Native ARM64 result differs from C");
#endif
        unsigned label=(unsigned)result, score=(unsigned)(result>>32);
        if (digits) {
            require(fgetc(digits)==(int)label && word(scores,1)==score,"Prediction or score mismatch");
        }
        int truth=fgetc(y);
        require(truth>=0 && truth<=9,"Invalid label");
        correct += label==(unsigned)truth;
        if (n==60000 && i>=50000) validation += label==(unsigned)truth;
    }
    require(fgetc(x)==EOF && fgetc(y)==EOF,"Trailing IDX data");
    if (digits) require(fgetc(digits)==EOF && fgetc(scores)==EOF,"Trailing predictions");
    printf("Scalar C");
#ifdef NATIVE_ARM64
    printf(" and native ARM64 agree on %d digits and scores",n);
#endif
    if (digits) printf(" and match the supplied digit and score files");
    printf(". Correct %d/%d (%.2f%%).\n",correct,n,100.0*correct/n);
    if (n==60000) printf("Training subset %d/50000, validation %d/10000.\n",correct-validation,validation);
    return 0;
}
