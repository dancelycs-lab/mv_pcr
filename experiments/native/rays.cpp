// Sparse ray incidence for a fixed-radius disk using a view-specific direction tree.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>
#include <cstddef>

namespace {
using Vec=std::array<double,3>;
struct Ray {Vec u; double dist; int id;};
double dot(const Vec&a,const Vec&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
Vec diff(const double* a,const double* b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
struct Pair {int point,ray;};
struct List {std::vector<Pair> pos,neg;};
struct Search {
    std::vector<Ray> rays;
    List &out;
    std::vector<double> splits;
    double r,tol;
    void build(int l,int h,int axis){
        if(h-l<=16)return;
        int mid=(l+h)/2;
        std::nth_element(rays.begin()+l,rays.begin()+mid,rays.begin()+h,
           [axis](const Ray&a,const Ray&b){return a.u[axis]<b.u[axis];});
        splits[mid]=rays[mid].u[axis];
        build(l,mid,(axis+1)%3);
        build(mid,h,(axis+1)%3);
    }
    void visit(int l,int h,int axis,const Vec&u,double rad,const Vec&v,const Vec&n,double plane,int i){
        if(h-l>16){
            int mid=(l+h)/2;
            double d=u[axis]-splits[mid];
            if(d<=rad)visit(l,mid,(axis+1)%3,u,rad,v,n,plane,i);
            if(d>=-rad)visit(mid,h,(axis+1)%3,u,rad,v,n,plane,i);
            return;
        }
        for(int a=l;a<h;a++){
            const auto& y=rays[a];
            double den=dot(n,y.u);
            if(std::abs(den)<=1.e-9)continue;
            double depth=plane/den;
            if(depth<=0 || depth-y.dist>tol)continue;
            Vec d{depth*y.u[0]-v[0],depth*y.u[1]-v[1],depth*y.u[2]-v[2]};
            if(dot(d,d)>r*r)continue;
            out.pos.push_back({i,y.id});
            if(depth-y.dist < -tol)out.neg.push_back({i,y.id});
        }
    }
};
}
extern "C" void* compute(int count,const double* x,const double* normal,int views,
               const double* cameras,const double* targets,const int* offsets,
               double radius,double tolerance,long long* total){
    List* out=new List;
    Search q{{},*out,{},radius,tolerance};
    for(int j=0;j<views;j++){
        const double* eye=cameras+3*j;
        q.rays.clear();
        for(int i=offsets[j];i<offsets[j+1];i++){
            Vec ray=diff(targets+3*i,eye);
            double d=std::sqrt(dot(ray,ray));
            if(d==0)continue;
            for(double& a:ray)a/=d;
            q.rays.push_back({ray,d,i});
        }
        int m=q.rays.size();
        q.splits.resize(m);
        q.build(0,m,0);
        for(int i=0;i<count;i++){
            Vec v=diff(x+3*i,eye), n{normal[3*i],normal[3*i+1],normal[3*i+2]};
            double d=std::sqrt(dot(v,v));
            if(!d)continue;
            Vec u{v[0]/d,v[1]/d,v[2]/d};
            double rad=d<=radius?2.01:2*std::sin(.5*std::asin(radius/d))+1.e-10;
            q.visit(0,m,0,u,rad,v,n,dot(v,n),i);
        }
    }
    *total=out->pos.size()+out->neg.size();
    return out;
}
extern "C" void emit(void* handle,int m,int* rows,int* cols){
    auto* x=static_cast<List*>(handle);
    for(auto e:x->pos){*rows++=e.point;*cols++=e.ray;}
    for(auto e:x->neg){*rows++=e.point;*cols++=e.ray+m;}
    delete x;
}
