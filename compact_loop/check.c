/* Independent C implementation of the two frozen byte streams.
   Read raw 784-byte images on stdin and emit one digit byte per image on stdout. */
#include <stdio.h>
#include <math.h>
#include <string.h>

static int load(const char *file, int mask[10][31]) {
    const unsigned char prefix[29]={
        0x5a,0x2b,0x96,0x24,0x39,0x00,0x0a,0x09,0x5f,0x96,0x16,0xd8,0x49,0x82,0x09,
        0x89,0x11,0x1f,0x36,0x1c,0x85,0x0d,0x53,0xe9,0x0c,0x09,0x8a,0x0d,0x69
    };
    const unsigned char a[]={9,254}, b[]={70,9,254};
    const unsigned char one[]={253,66,115,51,49,233,70,77,253};
    const unsigned char two[]={253,66,115,6,51,49,233,28,132,43,9,8,233,77,253};
    unsigned char code[87],t[39]={0};
    FILE *p=fopen(file,"rb");
    if (!p) return 0;
    int n=(int)fread(code,1,sizeof code,p);
    fclose(p);
    if ((n!=79 && n!=86) || memcmp(code,prefix,29)) return 0;
    if (n==79 && (memcmp(code+29,a,2)||memcmp(code+70,one,9))) return 0;
    if (n==86 && (memcmp(code+29,b,3)||memcmp(code+71,two,15))) return 0;
    int start=n==79?31:32;
    for (int i=0;i<39;i++) {
        unsigned carry=code[start+i]+1;
        if (carry>250) return 0;
        for (int j=38;j>=0;j--) {
            unsigned v=(unsigned)t[j]*250+carry;
            t[j]=(unsigned char)(v&255);
            carry=v>>8;
        }
        if (carry) return 0;
    }
    if ((t[0]>>5)!=1) return 0;
    for (int d=0,pos=2;d<10;d++)
        for (int j=0;j<31;j++,pos++)
            mask[d][j]=(t[pos/8]>>(7-pos%8))&1;
    return n==79?1:2;
}

/* Transpose-and-sum unrolled as a separable binomial filter. */
static int classify(const unsigned char pixels[784], const int mask[10][31], int passes) {
    const int five[5]={1,4,6,4,1},six[6]={1,5,10,10,5,1};
    double x[23][24],K[6][24],features[36]={0};
    for (int i=0;i<23;i++) for (int j=0;j<24;j++) {
        int total=0;
        for (int r=0;r<5;r++) for (int c=0;c<6;c++)
            total+=five[r]*six[c]*pixels[(j+r)*28+i+c];
        x[i][j]=sqrt((double)total);
    }
    for (int r=0;r<6;r++) for (int k=0;k<24;k++) K[r][k]=sin((r+1)*(k+1)/10.);
    for (int i=0;i<23;i++) for (int j=0;j<24;j++) {
        double b=j<23 ? x[i][j+1]-x[i][j] : 0;
        double a=i<22 ? x[i][j]-x[i+1][j] : b;
        if (i==22) b=0;
        for (int r=0;r<3;r++) for (int c=0;c<6;c++) {
            double k=K[r][i]*K[c][j];
            features[12*r+2*c]+=(a*a-b*b)*k;
            features[12*r+2*c+1]+=2*a*b*k;
        }
    }
    double score[10];
    for (int pass=0;pass<passes;pass++) {
        for (int d=0;d<10;d++) {
            double z=0;
            for (int k=0;k<31;k++) z+=mask[d][k]*features[k];
            score[d]=z;
        }
        if (pass+1<passes)
            for (int k=0;k<10;k++) features[k]+=score[k]/16;
    }
    double best=-INFINITY;
    int winner=-1;
    for (int d=0;d<10;d++) {
        if (score[d]==best) winner=-1;
        if (score[d]>best) { best=score[d]; winner=d; }
    }
    return winner;
}
int main(int argc,char **argv) {
    if (argc!=2) return 1;
    int mask[10][31],passes=load(argv[1],mask);
    if (!passes) return 2;
    unsigned char pixels[784];
    for (;;) {
        size_t n=fread(pixels,1,784,stdin);
        if (!n && feof(stdin)) return 0;
        if (n!=784) return 3;
        int prediction=classify(pixels,mask,passes);
        if (prediction<0 || putchar(prediction)==EOF) return 4;
    }
}
