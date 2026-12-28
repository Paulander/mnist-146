/* Independent scalar C check of each frozen Jelly program on raw, uncompressed IDX.
   It uses a direct binomial convolution, independent of the inference loop. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Both complete programs carry the same 450-bit budget. The double pass
   has two extra bytes, 0x09 0x8a, between the update and the final slice. */
static int load(const char *file, int bits[10][45]) {
    const unsigned char prefix[32]={
        0x5a,0x2b,0x96,0x24,0x39,0x00,0x0a,0x09,0x5f,0x96,0x16,0xd8,0x49,0x82,0x09,
        0x89,0x11,0x1f,0x37,0x1c,0x85,0x0d,0x53,0xe9,0x0c,0x09,0x8a,0x0d,0x69,0x46,0x09,0xfe
    };
    const unsigned char update[8]={253,66,115,52,53,233,72,43};
    const unsigned char end[4]={237,133,77,253};
    FILE *p=fopen(file,"rb");
    if (!p) return 0;
    unsigned char code[104],t[57]={0};
    int n=(int)fread(code,1,sizeof code,p);
    fclose(p);
    if ((n!=101 && n!=103) || memcmp(code,prefix,32) ||
        memcmp(code+89,update,8) || memcmp(code+n-4,end,4)) return 0;
    if (n==103 && (code[97]!=9 || code[98]!=138)) return 0;
    for (int i=32;i<89;i++) {
        unsigned carry=code[i]+1;
        if (carry>250) return 0;
        for (int j=56;j>=0;j--) {
            unsigned v=(unsigned)t[j]*250+carry;
            t[j]=(unsigned char)(v&255);
            carry=v>>8;
        }
        if (carry) return 0;
    }
    if ((t[0]>>1)!=1) return 0;
    int pos=6;
    for (int d=0;d<10;d++)
        for (int j=0;j<45;j++,pos++)
            bits[d][j]=(t[pos/8]>>(7-pos%8))&1;
    return n==103 ? 2 : 1;
}

static int classify(const unsigned char pixels[784], const int mask[10][45], int passes) {
    const int five[5]={1,4,6,4,1},six[6]={1,5,10,10,5,1};
    double x[23][24],K[7][24],features[56]={0};
    for (int i=0;i<23;i++) for (int j=0;j<24;j++) {
        int total=0;
        for (int r=0;r<5;r++) for (int c=0;c<6;c++)
            total+=five[r]*six[c]*pixels[(j+r)*28+i+c];
        x[i][j]=sqrt((double)total);
    }
    for (int r=0;r<7;r++) for (int k=0;k<24;k++) K[r][k]=sin((r+1)*(k+1)/10.);
    for (int i=0;i<23;i++) for (int j=0;j<24;j++) {
        double b=j<23 ? x[i][j+1]-x[i][j] : 0;
        double a=i<22 ? x[i][j]-x[i+1][j] : b;
        if (i==22) b=0;
        for (int r=0;r<4;r++) for (int c=0;c<7;c++) {
            double k=K[r][i]*K[c][j];
            features[14*r+2*c]+=(a*a-b*b)*k;
            features[14*r+2*c+1]+=2*a*b*k;
        }
    }
    for (int step=0;step<passes;step++) {
        double next[10];
        for (int d=0;d<10;d++) {
            double total=0;
            for (int k=0;k<45;k++) total+=mask[d][k]*features[k];
            next[d]=features[d]+total/2.0;
        }
        memcpy(features,next,sizeof next);
    }
    double best=-INFINITY;
    int winner=-1;
    for (int d=0;d<10;d++) {
        double z=features[d];
        if (z==best) winner=-1;
        if (z>best) { best=z; winner=d; }
    }
    return winner;
}
static uint32_t word(FILE *f) {
    unsigned char b[4];
    if (fread(b,1,4,f)!=4) return 0;
    return (uint32_t)b[0]<<24|(uint32_t)b[1]<<16|(uint32_t)b[2]<<8|b[3];
}
int main(int argc,char **argv) {
    if (argc!=5) {
        fprintf(stderr,"usage: check digit103.jelly images.idx labels.idx predictions103.bin\n");
        return 2;
    }
    int bits[10][45]={{0}};
    int passes=load(argv[1],bits);
    if (!passes) { fprintf(stderr,"Unsupported program\n"); return 3; }
    FILE *x=fopen(argv[2],"rb"),*y=fopen(argv[3],"rb"),*p=fopen(argv[4],"rb");
    if (!x || !y || !p) return 4;
    if (word(x)!=2051 || word(x)!=10000 || word(x)!=28 || word(x)!=28 ||
        word(y)!=2049 || word(y)!=10000) return 5;
    int hits=0;
    for (int i=0;i<10000;i++) {
        unsigned char image[784];
        if (fread(image,1,784,x)!=784) return 6;
        int prediction=classify(image,bits,passes),label=fgetc(y);
        if (prediction<0 || prediction!=fgetc(p) || label<0 || label>9) {
            fprintf(stderr,"Mismatch at index %d\n",i);
            return 7;
        }
        hits+=label==prediction;
    }
    if (fgetc(x)!=EOF||fgetc(y)!=EOF||fgetc(p)!=EOF) return 8;
    fclose(x); fclose(y); fclose(p);
    printf("%s  %d / 10000, all predictions matched\n",argv[1],hits);
    return 0;
}
