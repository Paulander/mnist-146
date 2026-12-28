/*
 * Independent scalar check of the released parameters. Only the .bin file
 * submitted as the classifier is size-counted. This program is a test harness.
 *
 * Run from the project directory. Arguments are the two uncompressed IDX files.
 * Compile with -DNATIVE_X86 and link native.s and classifier.s on 32-bit x86
 * to also check every prediction against a native call to the assembly.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { NUM = 10000, PIXELS = 784, BYTES = 146 };

static void check(int ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "%s\n", why);
        exit(EXIT_FAILURE);
    }
}

static FILE *open_file(const char *name) {
    FILE *f = fopen(name, "rb");
    if (!f) {
        perror(name);
        exit(EXIT_FAILURE);
    }
    return f;
}

static uint32_t read_be32(FILE *f) {
    unsigned char b[4];
    check(fread(b,1,4,f) == 4, "Short IDX header");
    return (uint32_t)b[0]<<24 | (uint32_t)b[1]<<16 | (uint32_t)b[2]<<8 | b[3];
}

static int predict(const unsigned char pixels[PIXELS], const unsigned char parameters[68]) {
    const unsigned char *masks = parameters + 8;
    int best_score = -1, winner = -1;
    for (int digit=0; digit<10; digit++) {
        int score = 0;
        for (int channel=0; channel<4; channel++) {
            for (int cell=0; cell<12; cell++) {
                int bit = (9-digit)*48 + channel*12 + cell;
                int choose = (masks[bit/8] >> (bit%8)) & 1;
                int shift = parameters[2*(3-channel) + choose];
                int top = (cell/3)*140 + (cell%3)*6;
                for (int y=0; y<8; y++) {
                    for (int x=0; x<8; x++) {
                        int i = top + 28*y + x;
                        score += abs((int)pixels[i+32] - (int)pixels[i+shift]);
                    }
                }
            }
        }
        if (score > best_score) {
            winner = digit;
            best_score = score;
        }
    }
    return winner;
}

#ifdef NATIVE_X86
extern int predict_asm(const unsigned char *pixels);
#endif

int main(int argc, char **argv) {
    check(argc == 3, "Usage: ./check data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte");
    unsigned char blob[BYTES], image[PIXELS];
    FILE *model = open_file("classifier.bin");
    check(fread(blob,1,BYTES,model) == BYTES && fgetc(model) == EOF, "Bad classifier size");
    fclose(model);
    const unsigned char *params = blob+BYTES-68;
    for (int i=0; i<8; i++) check(params[i]+420+12+196+7 < PIXELS, "Invalid offset");
    FILE *images = open_file(argv[1]);
    FILE *labels = open_file(argv[2]);
    FILE *saved = open_file("predictions.bin");
    check(read_be32(images)==2051 && read_be32(images)==NUM &&
          read_be32(images)==28 && read_be32(images)==28, "Invalid image header");
    check(read_be32(labels)==2049 && read_be32(labels)==NUM, "Invalid label header");
    int hits = 0;
    for (int n=0; n<NUM; n++) {
        check(fread(image,1,PIXELS,images)==PIXELS, "Short image");
        int digit = predict(image,params);
#ifdef NATIVE_X86
        check(digit == predict_asm(image), "Native call differs");
#endif
        check(digit == fgetc(saved), "Recorded prediction differs");
        int label = fgetc(labels);
        check(label>=0 && label<10, "Invalid label");
        hits += (digit==label);
    }
    check(fgetc(images)==EOF && fgetc(labels)==EOF && fgetc(saved)==EOF, "Trailing data");
    fclose(images);
    fclose(labels);
    fclose(saved);
    printf("%d/%d correct (%.2f%%), all saved predictions match.\n", hits,NUM,100.0*hits/NUM);
    return hits >= 9526 ? EXIT_SUCCESS : EXIT_FAILURE;
}
