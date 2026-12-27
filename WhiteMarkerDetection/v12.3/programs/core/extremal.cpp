// 灰度从高到低开放像素。每个连通分支用最高亮度的峰作代表。
// 当分支遇到更高的峰或大于物理允许的单孔尺寸时，记录刚才仍独立的极值。
// 等高平台固定按最小线性序号代表，同一平台内的零落差不会成为候选。
#include <algorithm>
#include <array>
#include <vector>
#include <cstdint>
struct Box { int xl,xr,yt,yb; };
extern "C" int regional_peaks(const uint8_t *q, int h, int w, int span, int contrast, int *answer, int capacity){
 if(!q || !answer || h<=0 || w<=0 || h>5000 || w>5000 || span<=0 || contrast<=0 || capacity<1)return -1;
 int n=h*w;
 std::vector<int> p(n,-1), next(n);
 std::vector<Box> b(n);
 std::array<int,256> first;first.fill(-1);
 for(int i=n-1;i>=0;--i){ next[i]=first[q[i]];first[q[i]]=i; }
 int count=0;
 auto root=[&](int i){
   while(p[i]!=i){p[i]=p[p[i]];i=p[i];}
   return i;
 };
 auto finish=[&](int i,int level){
   if(b[i].xl<0 || q[i]-level<contrast)return;
   if(count<capacity){
    int *a=answer+count*3;a[0]=i;a[1]=q[i];a[2]=level;
   }
   ++count;
 };
 auto merge=[&](int i,int j,int level){
   if(p[j]<0)return;
   i=root(i);j=root(j);if(i==j)return;
   bool ib=b[i].xl<0,jb=b[j].xl<0;
   if((ib<jb)||(ib==jb&&(q[i]<q[j]||(q[i]==q[j]&&i>j))))std::swap(i,j);
   finish(j,level);p[j]=i;
   if(b[i].xl<0)return;
   const Box &u=b[i],&v=b[j];
   Box z{std::min(u.xl,v.xl),std::max(u.xr,v.xr),std::min(u.yt,v.yt),std::max(u.yb,v.yb)};
   if(z.xr-z.xl+1>span || z.yb-z.yt+1>span){
    finish(i,level);b[i].xl=-1;
   }else b[i]=z;
 };
 for(int g=255;g>=0;--g)for(int i=first[g];i>=0;i=next[i]){
   int y=i/w,x=i-y*w;
   p[i]=i;b[i]={x,x,y,y};
   if(x)merge(i,i-1,g);
   if(x<w-1)merge(i,i+1,g);
   if(y)merge(i,i-w,g);
   if(y<h-1)merge(i,i+w,g);
 }
 if(b[root(0)].xl>=0)finish(root(0),-1);
 return count;
}
