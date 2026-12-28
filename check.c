/* Native C cross-check. The byte count belongs to the Jelly source only. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int load_bits(const unsigned char code[85], int bits[350]) {
    unsigned char t[44]={0};
    for (int p=32; p<76; ++p) {
        unsigned carry=code[p]+1;
        if (carry>250) return 1;
        for (int i=43;i>=0;i--) {
            unsigned v=(unsigned)t[i]*250+carry;
            t[i]=v & 255;
            carry=v>>8;
        }
        if (carry) return 1;
    }
    if ((t[0]>>5)!=1) return 1;
    for (int i=0;i<350;i++) bits[i]=(t[(i+2)/8]>>(7-(i+2)%8)) & 1;
    return 0;
}

static int classify(const uint8_t x[784], const int mask[350]) {
    double state[2][28][28], s[7][24], pooled[35]={0};
    int h=28,w=28;
    for (int i=0;i<h;i++) for (int j=0;j<w;j++) state[0][i][j]=x[i*w+j];
    for (int step=0;step<8;++step) {
        double (*in)[28]=state[step&1], (*out)[28]=state[1-(step&1)];
        for (int i=0;i<h-1;i++) for (int j=0;j<w;j++) out[j][i]=in[i][j]+in[i+1][j];
        int tmp=h; h=w; w=tmp-1;
    }
    double u[24][24];
    for (int i=0;i<24;i++) for (int j=0;j<24;j++) u[i][j]=sqrt(state[0][j][i]);
    for (int r=0;r<7;r++) for (int i=0;i<24;i++) s[r][i]=sin((r+1)*(i+1)/10.);
    for (int i=0;i<24;i++) for (int j=0;j<24;j++) {
        double b=j<23 ? u[i][j+1]-u[i][j] : 0;
        double a=i<23 ? u[i][j]-u[i+1][j] : b;
        if (i==23) b=0;
        for (int r=0;r<3;r++) for (int c=0;c<7;c++) {
            int k=2*(r*7+c);
            double f=s[r][i]*s[c][j];
            if (k<35) pooled[k]+=(a*a-b*b)*f;
            if (k+1<35) pooled[k+1]+=2*a*b*f;
        }
    }
    double best=-INFINITY;
    int which=-1;
    for (int d=0;d<10;d++) {
        double z=0;
        for (int p=0;p<35;p++) z+=mask[d*35+p]*pooled[p];
        if (z>best) { best=z; which=d; }
    }
    return which;
}

int main(int argc,char **argv) {
    if (argc!=5) {
        fprintf(stderr,"usage: check eight.jelly images.idx labels.idx predictions.bin\n");
        return 2;
    }
    FILE *p=fopen(argv[1],"rb"),*x=fopen(argv[2],"rb"),*y=fopen(argv[3],"rb"),*r=fopen(argv[4],"rb");
    if (!p||!x||!y||!r) return 2;
    uint8_t code[85],px[784]; int bits[350],correct=0;
    if (fread(code,1,85,p)!=85 || fgetc(p)!=EOF || load_bits(code,bits)) return 3;
    if (fseek(x,16,SEEK_SET)||fseek(y,8,SEEK_SET)) return 4;
    for (int i=0;i<10000;i++) {
        if (fread(px,1,784,x)!=784) return 4;
        int got=classify(px,bits), expected=fgetc(r), label=fgetc(y);
        if (got!=expected || label<0 || label>9) {
            fprintf(stderr,"mismatch at index %d\n",i);
            return 5;
        }
        correct+=got==label;
    }
    if (fgetc(x)!=EOF||fgetc(r)!=EOF||fgetc(y)!=EOF) return 6;
    printf("%d / 10000, all predictions matched\n",correct);
    return 0;
}
