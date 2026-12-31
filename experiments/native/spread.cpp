#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <queue>
#include <limits>
struct Cell {
    int lo,hi,dim=0;
    double a[3],b[3],diag=0.;
    Cell(int l,int h,const double* p,const std::vector<int>& idx):lo(l),hi(h){
        for(int j=0;j<3;j++){
            a[j]=b[j]=p[3*idx[l]+j];
            for(int r=l+1;r<h;r++){
                double q=p[3*idx[r]+j];a[j]=std::min(q,a[j]);b[j]=std::max(q,b[j]);
            }
            diag+=(b[j]-a[j])*(b[j]-a[j]);
            if(b[j]-a[j]>b[dim]-a[dim])dim=j;
        }
    }
    bool operator<(const Cell& v)const{return diag<v.diag||(diag==v.diag && hi-lo<v.hi-v.lo);}
};
extern "C" double reduce_spread(int n,const double* p,int k,int* out){
    std::vector<int> idx(n);std::iota(idx.begin(),idx.end(),0);
    std::priority_queue<Cell> cells;
    cells.emplace(0,n,p,idx);
    while(int(cells.size())<k){
        auto t=cells.top();cells.pop();
        double cut=.5*(t.a[t.dim]+t.b[t.dim]);
        int m=std::partition(idx.begin()+t.lo,idx.begin()+t.hi,[&](int i){return p[3*i+t.dim]<cut;})-idx.begin();
        if(m==t.lo||m==t.hi)m=(t.lo+t.hi)/2;
        cells.emplace(t.lo,m,p,idx);
        cells.emplace(m,t.hi,p,idx);
    }
    double bound=std::sqrt(cells.top().diag);
    while(!cells.empty()){
        auto t=cells.top();cells.pop();
        int best=-1;double loss=std::numeric_limits<double>::infinity();
        for(int i=t.lo;i<t.hi;i++){
            double d=0.;
            for(int j=0;j<3;j++){
                double val=p[3*idx[i]+j]-.5*(t.a[j]+t.b[j]);d+=val*val;
            }
            if(d<loss||(loss==d&&idx[i]<best)){best=idx[i];loss=d;}
        }
        *out++=best;
    }
    return bound;
}
