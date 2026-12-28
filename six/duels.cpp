#include <algorithm>
#include <cmath>
#include <vector>
// One candidate row per class. Sum the exact two-class top-one margin on all samples.
// When t is 0 or 1, the other eight classes are represented by their best score.
// Otherwise r is the true class score, m is the best of seven other class scores.
extern "C" int duels(int n,int p,int q,const float *A,const float *B,const int *t,const float *r,const float *m,
    const float *weight,float width,float slack,float hard,float *out){
    if(n<=0||p<=0||q<=0||width<=0)return -1;
    const float gain=1.f/width;
    std::fill(out,out+p*q,0.f);
    auto f=[&](float v)->float{
        float x=std::max(-1.f,std::min(1.f,(v-slack)*gain));
        return x*(1.5f-.5f*x*x)+hard*(v>0.f?1.f:-1.f);
    };
    float keep=0.f;
    const float hi=slack+width,lo=slack-width;
    for(int k=0;k<n;k++){
        auto a=A+(size_t)k*p,b=B+(size_t)k*q;
        const float u=weight[k];
        float am=*std::max_element(a,a+p),bm=*std::max_element(b,b+q);
        if(t[k]==0){
            if(am-m[k]<lo){keep-=u*(1.f+hard);continue;}
            for(int i=0;i<p;i++){
                float*dst=out+i*q;
                for(int j=0;j<q;j++) dst[j]+=u*f(a[i]-std::max(b[j],m[k]));
            }
        }else if(t[k]==1){
            if(bm-m[k]<lo){keep-=u*(1.f+hard);continue;}
            for(int i=0;i<p;i++){
                float v=std::max(a[i],m[k]);
                float*dst=out+i*q;
                for(int j=0;j<q;j++) dst[j]+=u*f(b[j]-v);
            }
        }else{
            float top=std::max(am,bm);
            if(top<=m[k]||r[k]-m[k]<lo){keep+=u*f(r[k]-m[k]);continue;}
            if(r[k]-top>hi){keep+=u*(1.f+hard);continue;}
            for(int i=0;i<p;i++){
                float v=std::max(a[i],m[k]);
                float*dst=out+i*q;
                for(int j=0;j<q;j++) dst[j]+=u*f(r[k]-std::max(b[j],v));
            }
        }
    }
    for(int i=0;i<p*q;i++)out[i]=(out[i]+keep)/n;
    return 0;
}

#include <cstdio>
#include <cmath>
#include <array>
#include <algorithm>
#include <vector>
#include <cstdint>
// Rerank proposals by a combination of near-ties and smooth top-1 success.
extern "C" void margin(int n,int width,const float* logits,const float* sign,
    const float* alt,const float* importance, float delta,float slack,float hard,float* out){
 for(int i=0;i<width;i++){
  const float* p=logits+(size_t)i*n;
  float total=0.f;
  for(int j=0;j<n;j++){
   float diff=(p[j]-alt[j])*sign[j];
   float q=std::min(1.0f,std::max(-1.0f,(diff-slack)*delta));
   float v=q*(1.5f-.5f*q*q);
   total+=importance[j]*(v+hard*(diff>0.f?1.f:-1.f));
  }
  out[i]=total/(float)n;
 }
}
