// 原始八位灰度的精确离散噪声、配对像素和圆环运算。编译禁用快速数学及乘加融合。
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <vector>
#include <new>
using byte=std::uint8_t;

template<std::size_t N>
static int medians(const std::array<int,N>&hist,int n){
    int a=(n-1)/2,b=n/2,low=-1,acc=0;
    for (int i=0;i<(int)N;++i){
        acc+=hist[i];
        if (low<0 && acc>a) low=i;
        if (acc>b) return low+i;
    }
    return -1;
}
extern "C" double haar_mad(const byte*image,int h,int w,int stride){
    if(!image || h<2||w<2||stride<-20000||stride>20000||std::abs(stride)<w||w>20000||h>20000) return -1;
    std::array<int,1021>hist{};
    for(int y=0;y+1<h;y+=2){
        const byte *a=image+y*stride,*b=a+stride;
        for(int x=0;x+1<w;x+=2) hist[a[x]-b[x]-a[x+1]+b[x+1]+510]++;
    }
    int n=(h/2)*(w/2);
    // 直方图横坐标为两倍灰差平移 510。两次中位数保留偶数点的半格。
    const int center=medians(hist,n);
    std::array<int,2041>dist{};
    for(int i=0;i<=1020;++i) dist[std::abs(2*i-center)]+=hist[i];
    return medians(dist,n)*.125;
}
extern "C" int paired(const double*image,int h,int w,const double*delta,int n,double px,double py,double*r,double*jac){
    if(!image||!delta||!r||!jac||h<2||w<2||n<2||w>20000||h>20000||n>768) return -1;
    for(int k=0;k<n;++k){
        double gx[2],gy[2],v[2];
        for(int j=0;j<2;++j){
            double x=(j?-delta[2*k]:delta[2*k])+px;
            double y=(j?-delta[2*k+1]:delta[2*k+1])+py;
            if(!(x>=0 && y>=0 && x<w-1 && y<h-1)) return -2;
            int u=(int)x,t=(int)y;
            const double *row=image+t*w+u;
            double a=row[0],b=row[1],c=row[w],d=row[w+1],dx=x-u,dy=y-t;
            double cross=d+a-b-c;
            gx[j]=b-a+cross*dy;
            gy[j]=c-a+cross*dx;
            v[j]=a+(c-a)*dy+gx[j]*dx;
        }
        jac[2*k]=gx[0]-gx[1];jac[2*k+1]=gy[0]-gy[1];r[k]=v[0]-v[1];
    }
    return n;
}
extern "C" int ring_coords(const double*mean,const double*uv,const double*rad,int n,int nr,int nd,int w,int h,float*coords,byte*ok){
    if(!mean||!uv||!rad||!coords||!ok||nr<4||nd<1||n<=0) return -1;
    for(int i=0;i<n;++i)for(int k=0;k<nr;++k)for(int j=0;j<nd;++j){
        const double*vec=uv+2*(i*nd+j);
        double x=mean[2*i]+vec[0]*rad[k];
        double y=(h-1)-(mean[2*i+1]+vec[1]*rad[k]);
        int m=(i*nr+k)*nd+j;
        ok[m]=(x>=0&&y>=0&&x<w-1&&y<h-1);
        coords[2*m]=(float)x;
        coords[2*m+1]=(float)y;
    }
    return n;
}
extern "C" int ring_test(const byte*img,const byte*ok,int n,int nr,int nd,byte*good){
    if(!img||!ok||!good||nr<5||nd<1||n<=0) return -1;
    for(int i=0;i<n;++i)for(int j=0;j<nd;++j){
        const int p=i*nr*nd+j;
        int white=std::min(img[p],img[p+nd]);
        int dark=std::max(img[p+2*nd],img[p+3*nd]);
        int outside=-1;
        for(int k=4;k<nr;++k) if(ok[p+k*nd]) outside=std::max(outside,(int)img[p+k*nd]);
        good[i*nd+j]=(ok[p]&&ok[p+nd]&&ok[p+2*nd]&&ok[p+3*nd]&&white-dark>=8&&outside-dark>=8);
    }
    return n;
}

// 按灰度降序、同灰度线性索引升序排列。每个元素按原左、右、上、下次序访问邻居。
struct Box { std::int16_t xl,xr,yt,yb; };
extern "C" int ordered_peaks(const byte*q,int h,int w,int span,int contrast,int*dst,int cap){
    if(!q||!dst||h<=0||w<=0||h>5000||w>5000||span<=0||contrast<=0||cap<1)return -1;
    const int n=w*h;
    static thread_local std::vector<Box> rect;
    static thread_local std::vector<int> parent,order;
    try {
        if((int)rect.size()<n)rect.resize(n);
        if((int)parent.size()<n)parent.resize(n);
        if((int)order.size()<n)order.resize(n);
    } catch(const std::bad_alloc&){return -4;}
    std::array<int,256> counts{},offset{};
    for(int i=0;i<n;i++)++counts[q[i]];
    int acc=0;
    for(int g=255;g>=0;--g){offset[g]=acc;acc+=counts[g];}
    // 每行顺序预计算四条邻边，灰度排序后保留原访问次序。
    // 行列各用 13 位，邻接信息用 4 位。两边均不超过 5000，总共使用 30 位。
    std::array<byte,5000> masks{};
    for(int y=0;y<h;++y){
        const byte*u=q+y*w,*north=y?u-w:u,*south=y+1<h?u+w:u;
        auto one=[&](int x){
            return (int(u[x-1]>=u[x]))|(int(u[x+1]>u[x])<<1)|
                (int(north[x]>=u[x])<<2)|(int(south[x]>u[x])<<3);
        };
        for(int x=1;x<w-1;++x)masks[x]=one(x);
        masks[0]= (w>1?int(u[1]>u[0])<<1:0)|(int(north[0]>=u[0])<<2)|(int(south[0]>u[0])<<3);
        if(w>1)masks[w-1]=int(u[w-2]>=u[w-1])|(int(north[w-1]>=u[w-1])<<2)|(int(south[w-1]>u[w-1])<<3);
        const int valid=y?15:11;
        for(int x=0;x<w;++x)order[offset[u[x]]++]=(y<<17)|(x<<4)|(masks[x]&valid);
    }
    Box*d=rect.data();int*r=parent.data();
    int found=0;
    auto root=[&](int i){
        int j=r[i];
        while(j>=0 && j!=i){
            int k=r[j];
            if(k==j)return j;
            r[i]=k;
            i=j;j=k;
        }
        return j;
    };
    auto emit=[&](int i,int g){
        if(q[i]-g<contrast)return;
        if(found<cap){dst[found*3]=i;dst[found*3+1]=q[i];dst[found*3+2]=g;}
        ++found;
    };
    // 超出跨度的集合只会扩大，今后与其合并的任何集合都不可能再满足跨度。
    // -1 表示已超限。只记这个状态，不再存储超限集合之间的亲缘关系。
    for(int k=0;k<n;++k){
        const int z0=order[k],x=(z0>>4)&8191,y=z0>>17,p=y*w+x,g=q[p];
        int a=p;
        auto merge=[&](int j){
            int b=root(j);
            if(a==b)return;
            if(a<0){emit(b,g);r[b]=-1;return;}
            if(b<0){
                if(a!=p){emit(a,g);r[a]=-1;}
                a=-1;return;
            }
            // 第一次与已开放邻居合并时，新像素一定让位给已有根。
            // 同灰度时邻居根序号更小，新像素自身的对比度必为零。
            if(a==p){
                a=b;auto&v=d[a];
                if(x<v.xl)v.xl=x;else if(x>v.xr)v.xr=x;
                if(y<v.yt)v.yt=y;else if(y>v.yb)v.yb=y;
            }else{
                if(q[a]<q[b]||(q[a]==q[b]&&a>b))std::swap(a,b);
                emit(b,g);r[b]=a;
                auto &v=d[a],&z=d[b];
                v.xl=std::min(v.xl,z.xl);v.xr=std::max(v.xr,z.xr);
                v.yt=std::min(v.yt,z.yt);v.yb=std::max(v.yb,z.yb);
            }
            auto&v=d[a];
            if(v.xr-v.xl>=span||v.yb-v.yt>=span){emit(a,g);r[a]=-1;a=-1;}
        };
        const int directions[4]={-1,1,-w,w};
        unsigned bits=z0&15;
        // 已有邻居指向超限集合时，新像素自身不再生成候选。
        // 若其他邻居也已超限，合并时不会再产生可登记的峰。
        while(bits){
            int i=__builtin_ctz(bits),j=p+directions[i];
            if(r[j]<0){
                if(a>=0&&a!=p){emit(a,g);r[a]=-1;}
                a=-1;
            }else merge(j);
            bits&=bits-1;
        }
        r[p]=a;
        if(a==p){auto&u=d[p];u.xl=u.xr=x;u.yt=u.yb=y;}
    }
    int z=root(0);
    if(z>=0)emit(z,-1);
    return found;
}

// 只在原尺寸恰好缩小四倍时把每个 4×4 面积和写成一次无损整数运算。

#include <immintrin.h>
extern "C" int reduce4(const byte*src,int stride,int h,int w,byte*dst){
    if(!src||!dst||w<4||h<4||h%4||w%4||stride<w||stride>20000||h>20000)return -1;
    const __m256i one8=_mm256_set1_epi8(1);
    const __m256i one16=_mm256_set1_epi16(1);
    const __m256i mask=_mm256_set1_epi32(1);
    const __m256i bias=_mm256_set1_epi32(7);
    for(int y=0;y<h;y+=4){
        const byte*a=src+y*stride,*b=a+stride,*c=b+stride,*d=c+stride;
        byte*out=dst+((h-y)/4-1)*(w/4);
        int x=0;
        for(;x+32<=w;x+=32){
            auto pairs=[&](const byte*ptr){return _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(ptr+x)),one8);};
            __m256i q=_mm256_add_epi16(_mm256_add_epi16(pairs(a),pairs(b)),_mm256_add_epi16(pairs(c),pairs(d)));
            __m256i sum=_mm256_madd_epi16(q,one16);
            __m256i odd=_mm256_and_si256(_mm256_srli_epi32(sum,4),mask);
            __m256i rounded=_mm256_srli_epi32(_mm256_add_epi32(sum,_mm256_add_epi32(bias,odd)),4);
            __m128i small=_mm_packs_epi32(_mm256_castsi256_si128(rounded),_mm256_extracti128_si256(rounded,1));
            _mm_storel_epi64((__m128i*)(out+x/4),_mm_packus_epi16(small,small));
        }
        for(;x<w;x+=4){
            int v=0;
            for(int i=x;i<x+4;++i)v+=a[i]+b[i]+c[i]+d[i];
            out[x/4]=(v+7+((v>>4)&1))>>4;
        }
    }
    return 0;
}

// 同一峰同一灰度的四连通分量。精确整数矩在局部包围盒坐标系计算。
extern "C" int moments4(const byte*q,int h,int w,const int*peaks,int n,int span,int*stats){
    if(!q||!peaks||!stats||n<0||h<1||w<1||w>5000||h>5000||span<1||span>113)return -1;
    static thread_local std::vector<int> used;
    static thread_local std::vector<int> queue;
    try {
        if((int)used.size()<h*w)used.resize(h*w);
        int capacity=(2*span+1)*(2*span+1);
        if((int)queue.size()<capacity)queue.resize(capacity);
    } catch(const std::bad_alloc&){return -4;}
    std::fill_n(used.data(),w*h,-1);
    for(int k=0;k<n;++k){
        int seed=peaks[k*3];
        int threshold=(peaks[k*3+1]+peaks[k*3+2])/2;
        if(seed<0||seed>=w*h||q[seed]<=threshold)return -2;
        int cy=seed/w,cx=seed%w;
        const int l=std::max(cx-span,0),t=std::max(cy-span,0);
        const int r=std::min(cx+span,w-1),d=std::min(cy+span,h-1);
        int x0=cx,y0=cy,x2=cx,y2=cy;
        int size=1;
        queue[0]=seed;used[seed]=k;
        auto push=[&](int j){
            if(used[j]!=k&&q[j]>threshold){queue[size++]=j;used[j]=k;}
        };
        for(int i=0;i<size;++i){
            int s=queue[i],y=s/w,x=s%w;
            x0=std::min(x,x0);x2=std::max(x,x2);y0=std::min(y,y0);y2=std::max(y,y2);
            if(x>l)push(s-1);
            if(x<r)push(s+1);
            if(y>t)push(s-w);
            if(y<d)push(s+w);
        }
        if(std::max(x2-x0,y2-y0)>=span)return -3;
        int mx=0,my=0,mxx=0,mxy=0,myy=0;
        for(int i=0;i<size;++i){
            int p=queue[i],x=p%w-x0,y=p/w-y0;
            mx+=x;my+=y;mxx+=x*x;mxy+=x*y;myy+=y*y;
        }
        int*row=stats+k*8;
        row[0]=x0;row[1]=y0;row[2]=size;row[3]=mx;row[4]=my;row[5]=mxx;row[6]=mxy;row[7]=myy;
    }
    return n;
}

// 单实体二维中心。保留原有像素对、解析导数和软绝对值损失，在缩放信赖域内解带矩形约束的二次子问题。
#include <cmath>
#include <limits>
#include <algorithm>
namespace center11 {
struct Vec {double x,y;};
static double length(Vec p){return std::hypot(p.x,p.y);}
struct Model {
    double cost=0,a=0,b=0,c=0;
    Vec g={0.,0.};
};
struct Samples {
    const double *image,*delta;
    int h,w,n;
    double scale;
    bool evaluate(Vec x,Model& z)const{
        double f[768],J[1536];
        if(paired(image,h,w,delta,n,x.x,x.y,f,J)!=n)return false;
        z=Model{};
        const double s2=scale*scale;
        for(int i=0;i<n;++i){
            double r=f[i],u=J[2*i],v=J[2*i+1],q=1.+r*r/s2;
            double hq=std::sqrt(q),w1=1./hq,w3=w1/q;
            z.cost+=s2*(hq-1.);
            z.g.x+=w1*r*u;z.g.y+=w1*r*v;
            z.a+=w3*u*u;z.b+=w3*u*v;z.c+=w3*v*v;
        }
        return std::isfinite(z.cost)&&std::isfinite(z.a+z.c);
    }
};
struct BoundedQuadratic {
    Vec lo,hi;
    double a,b,c;
    Vec g;
    double reduction(Vec p)const{
        return -(g.x*p.x+g.y*p.y+.5*(a*p.x*p.x+2.*b*p.x*p.y+c*p.y*p.y));
    }
    // 严格凸二次型在矩形上的极小点位于内部或某条边上，边端点就是四角。
    bool minimum(double mu,Vec& p)const{
        const double A=a+mu,C=c+mu;
        const long double det=(long double)A*C-(long double)b*b;
        if(!(A>0.&&C>0.&&det>0.))return false;
        p={double(((long double)b*g.y-(long double)C*g.x)/det),
           double(((long double)b*g.x-(long double)A*g.y)/det)};
        if(p.x>=lo.x&&p.x<=hi.x&&p.y>=lo.y&&p.y<=hi.y)return true;
        double best=std::numeric_limits<double>::infinity();
        auto take=[&](Vec t){
            double f=-reduction(t)+.5*mu*(t.x*t.x+t.y*t.y);
            if(f<best){best=f;p=t;}
        };
        for(double x:{lo.x,hi.x})take({x,std::clamp(-(g.y+b*x)/C,lo.y,hi.y)});
        for(double y:{lo.y,hi.y})take({std::clamp(-(g.x+b*y)/A,lo.x,hi.x),y});
        return std::isfinite(best);
    }
    bool step(double radius,Vec& p)const{
        if(!minimum(0.,p))return false;
        if(length(p)<=radius)return true;
        // 乘子增大时最小点的范数单调不增。零步可行，故右端点由梯度范数给出。
        double low=0.,high=length(g)/radius;
        Vec t;
        if(!(high>0.)||!std::isfinite(high)||!minimum(high,p))return false;
        if(length(p)>radius*(1.+1.e-12))return false;
        for(int i=0;i<1100;++i){
            double mid=low+.5*(high-low);
            if(mid==high||mid==low)return true;
            if(!minimum(mid,t))return false;
            if(length(t)>radius)low=mid;
            else {p=t;high=mid;}
        }
        return false;
    }
};
}
extern "C" int fit_center(const double*image,int h,int w,const double*delta,int n,
        double*x,const double*lo,const double*hi,double scale,double xtol,double ftol,int limit){
    using namespace center11;
    if(!x||!lo||!hi||!(scale>0.&&xtol>0.&&ftol>0.)||limit<2||n>768||n<2)return -1;
    for(int i=0;i<2;++i)if(!(lo[i]<x[i]&&x[i]<hi[i]))return -1;
    Samples samples{image,delta,h,w,n,scale};
    Vec point{x[0],x[1]};
    Model s;
    if(!samples.evaluate(point,s))return -2;
    int used=1;
    double radius=0.;
    auto done=[&](){x[0]=point.x;x[1]=point.y;return used;};
    while(true){
        auto distance=[&](int i,double g,double here){
            return g<0.?hi[i]-here:(g>0.?here-lo[i]:1.);
        };
        const double vx=distance(0,s.g.x,point.x),vy=distance(1,s.g.y,point.y);
        if(std::max(std::abs(s.g.x*vx),std::abs(s.g.y*vy))<1.e-8)return done();
        if(used>=limit)return 0;
        const double u=std::sqrt(vx),v=std::sqrt(vy);
        if(used==1){
            radius=std::hypot(point.x/u,point.y/v);
            if(radius==0.)radius=1.;
        }
        if(!(radius>0.&&std::isfinite(radius)))return -3;
        BoundedQuadratic q{{(lo[0]-point.x)/u,(lo[1]-point.y)/v},{(hi[0]-point.x)/u,(hi[1]-point.y)/v},
               s.a*vx+std::abs(s.g.x),s.b*u*v,s.c*vy+std::abs(s.g.y),{u*s.g.x,v*s.g.y}};
        Vec p;
        if(!q.step(radius,p))return -4;
        double predicted=q.reduction(p);
        Vec step{u*p.x,v*p.y};
        Vec trial{point.x+step.x,point.y+step.y};
        auto inside=[&](int i,double z){
            if(z<=lo[i])return std::nextafter(lo[i],hi[i]);
            if(z>=hi[i])return std::nextafter(hi[i],lo[i]);
            return z;
        };
        trial={inside(0,trial.x),inside(1,trial.y)};
        Model fresh;
        if(!samples.evaluate(trial,fresh))return -2;
        ++used;
        double change=s.cost-fresh.cost;
        double ratio=predicted>0.?change/predicted:((predicted==0.&&change==0.)?1.:0.);
        bool stop=(change<ftol*s.cost&&ratio>.25)||length(step)<xtol*(xtol+length(point));
        if(change>0.){point=trial;s=fresh;}
        if(stop)return done();
        if(ratio<.25)radius=.25*length(p);
        else if(ratio>.75&&length(p)>.95*radius)radius*=2.;
    }
}


// 连通亮区的外边界。每个水平游程只同上一行接触，角点也算相连。
// 始终用最早出现的游程作根，逆序枚举根即为外轮廓的原枚举顺序。
namespace white_border {
struct Run {
    int start, end, parent, x0, x1, y0, y1;
};
int trace(const byte* mask,int w,int h,int x,int y,int* xy,int cap){
    constexpr int dx[]={-1,-1,0,1,1,1,0,-1};
    constexpr int dy[]={0,1,1,1,0,-1,-1,-1};
    const int sx=x, sy=y;
    int back=0, first=-1, n=0, twice_area=0;
    // 从左上首像素的西侧起沿八邻域绕行，首条有向边再次出现时才闭合。
    for(;;){
        int hit=-1, xx=0, yy=0;
        for(int t=1;t<=8;++t){
            const int k=(back+t)&7;
            xx=x+dx[k]; yy=y+dy[k];
            if(xx>=0 && xx<w && yy>=0 && yy<h && mask[yy*w+xx]){
                hit=k;break;
            }
        }
        if(hit<0)return n==0?0:-1;
        if(first<0)first=hit;
        else if(sx==x && sy==y && first==hit)break;
        // 至多经过每个前景像元的每条有向邻接边一次。
        if(n>=cap || n>=8*w*h)return -1;
        xy[2*n]=x;xy[2*n+1]=y;
        ++n;twice_area+=x*yy-y*xx;
        x=xx;y=yy;back=(hit+4)&7;
    }
    return twice_area<0?n:0;
}
}
extern "C" int white_outer(const byte*mask,int h,int w,double sx,double sy,int min_len,int*xy,int*ends,int cap){
    using namespace white_border;
    if(!mask||!xy||!ends||h<1||w<1||h>145||w>145||min_len<1||cap<8*h*w||
       !std::isfinite(sx)||!std::isfinite(sy))return -1;
    static thread_local std::vector<Run> runs;
    runs.clear();
    try{runs.reserve(h*((w+1)/2));}catch(const std::bad_alloc&){return -2;}
    auto root=[&](int k){
        while(runs[k].parent!=k){
            runs[k].parent=runs[runs[k].parent].parent;
            k=runs[k].parent;
        }
        return k;
    };
    int prev=0;
    for(int y=0;y<h;++y){
        const byte* row=mask+y*w;
        const int current=int(runs.size());
        int cursor=prev;
        auto append=[&](int a,int b){
            int r=int(runs.size());
            runs.push_back({a,b,r,a,b,y,y});
            while(cursor<current && runs[cursor].end<a-1)++cursor;
            for(int j=cursor;j<current && runs[j].start<=b+1;++j){
                int s=root(j);
                if(s==r)continue;
                if(s<r)std::swap(r,s);
                auto& p=runs[r];auto& q=runs[s];
                q.parent=r;
                p.x0=std::min(p.x0,q.x0);
                p.x1=std::max(p.x1,q.x1);
                p.y1=std::max(p.y1,q.y1);
            }
        };
        // 每位代表一个非零像素。相邻位异或只保留游程的起止边界，跨字延续前一段。
        int begin=-1;
        auto scan=[&](std::uint32_t bits,int x,int width){
            std::uint32_t edges=bits^((bits<<1)|std::uint32_t(begin>=0));
            if(width<32)edges&=(std::uint32_t(1)<<width)-1;
            while(edges){
                const int edge=x+__builtin_ctz(edges);
                if(begin<0)begin=edge;
                else{append(begin,edge-1);begin=-1;}
                edges&=edges-1;
            }
        };
        auto active=[](const byte* p){
            const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            return ~std::uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,_mm256_setzero_si256())));
        };
        int x=0;
        for(;x+32<=w;x+=32)scan(active(row+x),x,32);
        if(x<w){
            const int tail=w-x;
            std::uint32_t bits=0;
            // 末尾不足一字时只从本行取值，已扫描的前缀不再参与。
            if(w>=32)bits=active(row+w-32)>>(32-tail);
            else for(int j=0;j<tail;++j)bits|=std::uint32_t(row[x+j]!=0)<<j;
            scan(bits,x,tail);
        }
        if(begin>=0)append(begin,w-1);
        prev=current;
    }
    int count=0,offset=0;
    for(int j=int(runs.size())-1;j>=0;--j){
        const auto& u=runs[j];
        if(u.parent!=j)continue;
        if(std::abs((u.x0+u.x1)*.5-sx)>22. || std::abs((u.y0+u.y1)*.5-sy)>22.)continue;
        int n=trace(mask,w,h,u.start,u.y0,xy+2*offset,cap-offset);
        if(n<0)return -3;
        if(n>=min_len){offset+=n;ends[count++]=offset;}
    }
    return count;
}

/* 原始双线性像素按正侧、负侧和四个邻点的固定顺序累加。输出原列数供矩阵内积使用。 */
extern "C" int pixel_rhs(int h,int width,int n,const double* center,const double* offsets,
                          const double* J,const double* w,double* out) {
    if (h<2 || width<2 || h>20000 || width>20000 || n<2 || n>768) return -1;
    const int stride=h*width;
    int size=0;
    for(int side=0;side<2;++side) {
        for(int i=0;i<n;++i) {
            double x=side ? center[0]-offsets[2*i] : center[0]+offsets[2*i];
            double y=side ? center[1]-offsets[2*i+1] : center[1]+offsets[2*i+1];
            if (!(x>=0. && y>=0. && x<width-1 && y<h-1)) return -2;
            int ix=int(x), iy=int(y);
            int k=iy*width+ix;
            size=std::max(size,k+width+2);
            double dx=x-ix, dy=y-iy;
            double c[4]={(1.-dx)*(1.-dy),dx*(1.-dy),(1.-dx)*dy,dx*dy};
            double sq=w[i]*w[i];
            for(int d=0;d<2;++d) {
                double gain=J[2*i+d]*sq;
                if (side) gain=-gain;
                double* p=out+d*stride+k;
                p[0]+=c[0]*gain;
                p[1]+=c[1]*gain;
                p[width]+=c[2]*gain;
                p[width+1]+=c[3]*gain;
            }
        }
    }
    return size;
}
