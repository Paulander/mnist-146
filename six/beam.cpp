// Training only. Solve approximate binary least squares by expanding a beam
// in triangular order. Each child has one more coefficient set to -1 or +1.
#include <algorithm>
#include <vector>

struct Path {
    float cost;
    int parent;
    int sign;
    bool operator<(const Path &b) const { return cost < b.cost; }
};

extern "C" int beam(int n, int k, int width, float *values, float *lower,
                    float *target, float *out, int count) {
    std::vector<Path> children(width*k);
    std::vector<float> cost(width), next_cost(width);
    std::vector<float> cur(width*n,0), next(width*n,0);
    int size = 1;
    for (int d=0; d<n; ++d) {
        for (int i=0; i<size; ++i) {
            float z = -target[d];
            for (int a=0; a<d; ++a) z += cur[i*n+a]*lower[d*n+a];
            for (int j=0; j<k; ++j) {
                float q = z + values[j]*lower[d*n+d];
                children[i*k+j] = {cost[i]+q*q,i,j};
            }
        }
        int keep = std::min(size*k,width);
        if (keep < size*k)
            std::nth_element(children.begin(),children.begin()+keep,children.begin()+size*k);
        if (d==n-1) std::sort(children.begin(),children.begin()+keep);
        for (int i=0; i<keep; ++i) {
            auto p = children[i];
            auto v = cur.data()+p.parent*n;
            std::copy(v,v+d,next.data()+i*n);
            next[i*n+d] = values[p.sign];
            next_cost[i] = p.cost;
        }
        std::swap(next,cur);
        std::swap(next_cost,cost);
        size = keep;
    }
    count = std::min(count,size);
    std::copy(cur.begin(),cur.begin()+count*n,out);
    return count;
}
