#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>
// Cost of a violated comparison between the candidate rows of the true and rival classes.
extern "C" int build_graph(int n,int k,const float *s,const int *label,const float *wt,float width,float slack,float hard,float *out){
    if(n<=0||k<=0||width<=slack||hard<0.f||hard>1.f)return -1;
    const size_t size=10*k;
    std::fill(out,out+size*size,0.f);
    float gain=1.f/width;
    for(int i=0;i<n;++i){
        int y=label[i];
        if(y<0||y>=10)return -2;
        auto scores=s+i*size,truth=scores+y*k;
        const float mn=*std::min_element(truth,truth+k),mult=wt[i]/n;
        for(int j=0;j<10;j++){
            if(j==y) continue;
            auto neg=scores+j*k;
            const float cutoff=*std::max_element(neg,neg+k)+width+slack;
            if(mn>=cutoff) continue;
            const float p=(1.f-hard)*.5f*mult,h=hard*mult;
            float* m=out+(y*10+j)*k*k;
            for(int a=0;a<k;a++,m+=k){
                float value=truth[a];
                if(value>=cutoff)continue;
                for(int b=0;b<k;b++){
                    float margin=neg[b]-value;
                    float t=std::max(-1.f,std::min(1.f,(margin+slack)*gain));
                    m[b]+=p*(1.f+t*(1.5f-.5f*t*t))+(margin>0.f?h:0.f);
                }
            }
        }
    }
    for(int i=0;i<10;i++)for(int j=0;j<i;j++){
        float* a=out+(i*10+j)*k*k,*b=out+(j*10+i)*k*k;
        for(int l=0;l<k;l++)for(int u=0;u<k;u++) b[u*k+l]=a[l*k+u]+=b[u*k+l];
    }
    return 0;
}
extern "C" int solve_graph(int k,int runs,int steps,const float *cost,int *start,int seed,float hot,float end,int *out,float *value){
    std::mt19937 r(seed);
    std::uniform_real_distribution<float> u(0,1);
    std::vector<float> z(k),prob(k);
    std::array<int,10> order,choice;
    for(int j=0;j<10;j++) order[j]=j;
    for(int i=0;i<runs;i++){
        auto dest=out+i*10;
        std::copy(start+i*10,start+i*10+10,choice.begin());
        float best=1.e10f;
        float init=hot*std::exp(3.2f*(u(r)-.5f));
        for(int step=0;step<steps;step++){
            const float tau=init*std::pow(end/init,float(step)/(steps-1));
            std::shuffle(order.begin(),order.end(),r);
            for(int j:order){
                std::fill(z.begin(),z.end(),0.f);
                for(int t=0;t<10;t++)if(t!=j){
                    auto row=cost+((t*10+j)*k+choice[t])*k;
                    for(int a=0;a<k;a++)z[a]+=row[a];
                }
                int which=std::min_element(z.begin(),z.end())-z.begin();
                if(step<steps-3){
                    float sum=0.f;
                    for(int a=0;a<k;a++){
                        float v=(z[which]-z[a])/tau;
                        prob[a]=v<-14.f?0.f:std::exp(v);sum+=prob[a];
                    }
                    float q=u(r)*sum;
                    for(int a=0;a<k;a++){q-=prob[a];if(q<0){which=a;break;}}
                }
                choice[j]=which;
            }
            float score=0.f;
            for(int j=0;j<10;j++)for(int t=0;t<j;t++)
                score+=cost[((t*10+j)*k+choice[t])*k+choice[j]];
            if(score<best){
                best=score;
                std::copy(choice.begin(),choice.end(),dest);
            }
        }
        value[i]=best;
    }
    return 0;
}
