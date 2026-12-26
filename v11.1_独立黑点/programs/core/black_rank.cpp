// v11.1。精确计算每个刚体假设到实测暗峰的截断最近邻损失。
// 栅格只加快查询，不取整原始像素。在一个查询半径以内的对应必在同格或相邻格中。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {
using Point = std::array<double,2>;
using XYZ = std::array<double,3>;
struct Grid {
    int nx=0, ny=0;
    double h=0.;
    std::vector<int> first, next;
    std::vector<Point> points;

    void build(double radius) {
        h=radius;
        for (const auto& p:points) {
            nx=std::max(nx,static_cast<int>(std::floor(p[0]/h))+2);
            ny=std::max(ny,static_cast<int>(std::floor(p[1]/h))+2);
        }
        ++nx;
        ++ny;
        first.assign(static_cast<size_t>(nx)*ny,-1);
        next.reserve(9*points.size());
        for (size_t i=0;i<points.size();++i) {
            int x=static_cast<int>(std::floor(points[i][0]/h))+1;
            int y=static_cast<int>(std::floor(points[i][1]/h))+1;
            for (int j=y-1;j<=y+1;++j) for (int k=x-1;k<=x+1;++k) {
                const int slot=j*nx+k;
                next.push_back(first[slot]);
                first[slot]=static_cast<int>(next.size())-1;
            }
        }
    }

    double nearest(double x,double y) const {
        double d=h*h;
        const double a=std::floor(x/h)+1., b=std::floor(y/h)+1.;
        if (!(a>=0. && a<nx && b>=0. && b<ny)) return d;
        const int cell=static_cast<int>(b)*nx+static_cast<int>(a);
        for (int i=first[cell];i>=0;i=next[i]) {
            const auto& p=points[static_cast<size_t>(i)/9];
            const double dx=x-p[0], dy=y-p[1];
            d=std::min(d,dx*dx+dy*dy);
        }
        const double s=std::sqrt(d);
        return s*s;
    }
};
inline XYZ apply_pose(const double* M,const double* X) {
    XYZ r;
    for (int k=0;k<3;++k) {
        const auto* m=M+4*k;
        r[k]=((m[0]*X[0]+m[1]*X[1])+m[2]*X[2])+m[3];
    }
    return r;
}
}

extern "C" int score_views(int n,int m,int cameras,int used,int count,
                const double* H,const double* body,const double* T,const double* P,
                const int32_t* active,const int32_t* labels,const double* xy,
                double radius,double scale,double* result) {
    if (n<0 || m<1 || cameras<1 || used<1 || count<0 || !(scale>0.) || !(radius>=1.)) return 1;
    try {
        std::vector<Grid> cells(cameras);
        for (int j=0;j<count;++j) {
            const int c=labels[j];
            const double x=xy[2*j], y=xy[2*j+1];
            if (c<0 || c>=cameras || !(x>=0. && x<4096. && y>=0. && y<3000.)) return 2;
            cells[c].points.push_back({x,y});
        }
        for (int j=0;j<used;++j) {
            if (active[j]<0 || active[j]>=cameras) return 3;
            cells[active[j]].build(radius);
        }
        std::vector<XYZ> world(m);
        const double inf=std::numeric_limits<double>::infinity();
        const double variance=scale*scale;
        for (int i=0;i<n;++i) {
            for (int k=0;k<m;++k) world[k]=apply_pose(H+12*i,body+3*k);
            double cost=0.;
            for (int j=0;j<used;++j) {
                const int c=active[j];
                const double* p=P+9*c;
                double camera_cost=0.;
                for (const auto& q:world) {
                    const XYZ v=apply_pose(T+12*c,q.data());
                    if (!(v[2]>0.)) {camera_cost=inf;break;}
                    const double x=v[0]/v[2], y=v[1]/v[2];
                    const double r=x*x+y*y;
                    const double f=1.+r*(p[4]+r*(p[5]+r*p[8]));
                    const double u=(x*f+2.*p[6]*x*y+p[7]*(r+2.*x*x))*p[0]+p[2];
                    const double w=(y*f+2.*p[7]*x*y+p[6]*(r+2.*y*y))*p[1]+p[3];
                    if (!std::isfinite(u) || !std::isfinite(w)) {camera_cost=inf;break;}
                    const double d=cells[c].nearest(u,w);
                    camera_cost+=2.*d/(1.+std::sqrt(1.+d/variance));
                }
                cost+=camera_cost;
                if (!std::isfinite(cost)) break;
            }
            result[i]=cost;
        }
    } catch (const std::bad_alloc&) {
        return 4;
    }
    return 0;
}
