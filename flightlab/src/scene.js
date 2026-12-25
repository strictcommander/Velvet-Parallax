'use strict';
const $=id=>document.getElementById(id);
const ink='#edf4ef',muted='#a8bbc4',edge='#29404c',cyan='#86e5cd',orange='#f9be7b',violet='#c4a6ff';
const rgb=[cyan,orange,'#94baff'],mcols=[cyan,orange,'#9abefe','#f79fc0'];
const labels=['左主翼','右主翼','左尾翼','右尾翼'],marks=['棋盘角点','圆环中心','灰度散斑'];
const fmt=(v,n=3)=>Number.isFinite(v)?v.toFixed(n):'—', num=n=>n.toLocaleString('zh-CN'), pct=v=>(100*v).toFixed(2)+'%';
const $text=(id,t)=>$(id).textContent=t;
const dot=col=>'<i class="swatch" style="--color:'+col+'"></i>';
const btn=(v,on)=>v.setAttribute('aria-pressed',String(on));
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const vnorm=v=>Math.sqrt(v.reduce((s,a)=>s+a*a,0));
const at=(p,j)=>p?p[j]:null;
let air=true,data=D.air,index=0,angles=[1.08,.54],shift=1,mode='space',playing=false,request=0,referenceTime=0,origin=0;
let vars=[],extent=[],chartAreas=[],lastIndex=[D.air.pick,0],shown=[[true,true,true],[true,true,true]],picture=null,picSeq=0;
const cache=new Map(),drawInfo=[];
function nearest(ts,x){
 let l=0,h=ts.length-1;
 while(h-l>1){const m=(l+h)>>1;if(ts[m]<x)l=m;else h=m}
 return Math.abs(ts[l]-x)<=Math.abs(ts[h]-x)?l:h;
}
function canvas(el){
 const b=el.getBoundingClientRect(),ratio=Math.min(2,window.devicePixelRatio||1);
 const w=Math.max(1,Math.round(b.width)),h=Math.max(1,Math.round(b.height));
 if(el.width!==Math.round(w*ratio)||el.height!==Math.round(h*ratio)){el.width=Math.round(w*ratio);el.height=Math.round(h*ratio)}
 const c=el.getContext('2d');
 c.setTransform(ratio,0,0,ratio,0,0);c.clearRect(0,0,w,h);c.lineJoin='round';c.lineCap='round';
 return [c,w,h]
}
function path(c,pt,col,width=1,fill=null,dash=[]){
 if(!pt.length)return;
 c.beginPath();c.moveTo(...pt[0]);for(const p of pt.slice(1))c.lineTo(...p);
 if(fill){c.closePath();c.fillStyle=fill;c.fill()}
 if(col){c.lineWidth=width;c.strokeStyle=col;c.setLineDash(dash);c.stroke();c.setLineDash([])}
}
function point(c,p,r,col,line=null,width=1){
 c.beginPath();c.arc(p[0],p[1],r,0,2*Math.PI);
 if(col){c.fillStyle=col;c.fill()}if(line){c.lineWidth=width;c.strokeStyle=line;c.stroke()}
}
function text(c,p,s,col=muted,align='left',size=12){
 c.fillStyle=col;c.textAlign=align;c.textBaseline='middle';
 c.font=size+'px Consolas,"Microsoft YaHei","Droid Sans Fallback",monospace';
 c.fillText(s,p[0],p[1]);
}
const projectLocal=(q,R,p)=>R.map((r,k)=>p[k]+r[0]*q[0]+r[1]*q[1]+r[2]*q[2]);
function drawScene(){
 const [c,w,h]=canvas($('stage'));
 if(!air&&mode==='capture'){
  if(picture){
   const ratio=Math.min((h-15)/540,w/400),x=w/2-200*ratio,y=h/2-270*ratio;
   c.drawImage(picture,x,y,400*ratio,540*ratio);
   if($('showpoints').checked)for(let k=0;k<3;k++){
    const p=data.xy[index][k];cross(c,x+(p[0]-329.5)*ratio,y+(p[1]-415.5)*ratio,rgb[k],7)
   }
  }return
 }
 const az=angles[0],el=angles[1],sa=Math.sin(az),ca=Math.cos(az),se=Math.sin(el),ce=Math.cos(el);
 const v0=air?[0,0,.82]:[-1.05,-3.02,0];
 function ortho(x,y,z){return [(x-v0[0])*ca-(y-v0[1])*sa,-((x-v0[0])*sa+(y-v0[1])*ca)*se-(z-v0[2])*ce]}
 const cameraOn=air&&$('cams').checked;
 const dx=air?[-1.5,1.5]:[-2.5,.5],dy=air?[-1.5,1.5]:[-6.5,.5];
 const q=dx.flatMap(x=>dy.map(y=>ortho(x,y,0)));
 if(air){q.push(...D.air.center.filter(Boolean).map(p=>ortho(...p)));q.push(ortho(0,0,1.9));if(cameraOn)q.push(...data.cams.map(p=>ortho(...p)))}
 const bounds=[0,1].map(k=>[Math.min(...q.map(p=>p[k])),Math.max(...q.map(p=>p[k]))]);
 let magnify=Math.min((w-72)/(bounds[0][1]-bounds[0][0]),(h-58)/(bounds[1][1]-bounds[1][0]))*shift;
 const offset=bounds.map(e=>(e[0]+e[1])/2);
 function P(p){const [a,b]=ortho(...p);return [w/2+(a-offset[0])*magnify,h/2+(b-offset[1])*magnify+3]}
 const L=(v,color,width=1,fill=null,dash=[])=>path(c,v.map(P),color,width,fill,dash);
 const corner=[[dx[0],dy[0],0],[dx[1],dy[0],0],[dx[1],dy[1],0],[dx[0],dy[1],0]];
 L(corner,'#375360',1,'#142934');
 for(let x=dx[0];x<=dx[1];x+=.5)L([[x,dy[0],0],[x,dy[1],0]],x===0?'#4f6d77':'#284451',x===0?1.3:.8);
 for(let y=dy[0];y<=dy[1];y+=.5)L([[dx[0],y,0],[dx[1],y,0]],y===0?'#4f6d77':'#284451',y===0?1.3:.8);
 if(air){
  L(data.ground,'#87a2a8',1.2,'#203742');
  if(mode==='side')for(let z=.5;z<=2;z+=.5)L([[-1.5,0,z],[1.5,0,z]],'#2b4551',1,null,[3,5]);
  if(cameraOn)data.cams.forEach((p,k)=>{
    const foot=[p[0],p[1],0];L([foot,p],'#617b86',1,null,[3,4]);point(c,P(p),4,'#bdccd4');
    const s=P(p);text(c,[s[0],s[1]-13],D.names[k].replace('BC-PC',''),'#cddee3','center',11);
    const look=[0,0,1.4];L([p,p.map((x,j)=>x*.83+look[j]*.17)],'#6e98a6',1.5)
  });
 }
 const O=[0,0,0],zero=P(O),axes=air?[[1.5,0,0],[0,1.5,0],[0,0,1.88]]:[[.5,0,0],[0,.5,0]];
 axes.forEach((end,k)=>{
  const u=P(end),dir=[u[0]-zero[0],u[1]-zero[1]],len=vnorm(dir);
  if(len<12)return;
  L([O,end],rgb[k]+'a8',1.25);
  const xx=dir[0]/len,yy=dir[1]/len;
  path(c,[[u[0]-xx*7+yy*3,u[1]-yy*7-xx*3],u,[u[0]-xx*7-yy*3,u[1]-yy*7+xx*3]],rgb[k],1.45);
  text(c,[u[0]+xx*11,u[1]+yy*11],'XYZ'[k],rgb[k],'center',12)
 });
 point(c,zero,2,'#d5e2e2');text(c,[zero[0]-8,zero[1]+12],'O','#b1c8ca','center',11);
 if(air){
  const pos=data.center,now=pos[index],views=data.views;
  if($('traces').checked){
   for(let i=0;i<pos.length;i++)if(pos[i]){
    const color=data.outline[i]?violet:views[i]===1?orange:cyan;
    if(i&&pos[i-1])L([pos[i-1],pos[i]],color+(i<=index?'ee':'73'),i<=index?2.2:1.55);
    else point(c,P(pos[i]),2,color);
    if(i%26===0||views[i]===1)point(c,P(pos[i]),views[i]===1?1.9:1.35,color)
   }
  }
  if(now){
   const bottom=[now[0],now[1],0];
   L([now,bottom],'#b1d9d0',1,null,[4,4]);point(c,P(bottom),3,'#0c161e','#9dd3ca');
   const R=data.R[index],body=data.body,span=body[1][1],tail=body[2][0];
   const proj=q=>P(projectLocal(q,R,now));
   const hull=(ps,fill,col)=>path(c,ps.map(proj),col,1.15,fill);
   hull([[.06,0,0],[.055,-span-.015,0],[-.04,-span-.015,0],[-.07,0,0],[-.04,span+.015,0],[.055,span+.015,0]],'#9bc7d4e8','#d2eff3');
   hull([[tail+.036,0,0],[tail+.015,body[2][1]-.018,0],[tail-.04,body[2][1]-.018,0],[tail-.04,body[3][1]+.018,0],[tail+.015,body[3][1]+.018,0]],'#90afc5','#c9dfef');
   hull([[.217,0,0],[.115,-.025,0],[tail-.035,-.012,0],[tail-.035,.012,0],[.115,.025,0]],'#f0f5ec','#ffffff');
   path(c,[proj([.14,0,0]),proj([.215,0,0])],orange,3.4);
   point(c,P(now),4,'#11222c','#f3f5ea',1.6);
   body.forEach((p,k)=>point(c,proj(p),3.3,mcols[k],'#111c21',1));
  }
  data.tri[index].forEach((p,k)=>{if(p)point(c,P(p),5.3,null,mcols[k],1.3)});
 }else{
  for(let k=0;k<3;k++){
    if($('traces').checked){L(data.plane.map(x=>x[k]),rgb[k]+'a0',2);point(c,P(data.plane[0][k]),4,null,rgb[k])}
    let q=P(data.plane[index][k]);point(c,q,5,rgb[k],'#17232a',2);point(c,q,8,null,rgb[k]+'8a');
    text(c,[q[0]-12,q[1]+(k===0?18:-16)],marks[k],rgb[k],'right',12)
  }
  if(mode!=='capture'){
    const selected=data.plane[index];
    L(selected,'#d5e2e2',1,null,[3,3]);
    text(c,[w-18,h-34],'平面约束  Z = 0',muted,'right',12)
  }
 }
}
function limits(block){
 let lo=Infinity,hi=-Infinity;
 for(const p of block)if(p)for(const v of p)if(Number.isFinite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v)}
 const rough=(hi-lo)/4||1,e=10**Math.floor(Math.log10(rough)),step=([1,2,2.5,5,10].find(v=>v>=rough/e)||10)*e;
 return [Math.floor(lo/step)*step,Math.ceil(hi/step)*step,step]
}
function graph(j){
 const [c,w,h]=canvas($('c'+j)),t=data.t,values=vars[j],a=extent[j],x0=42,x1=w-11,y0=10,y1=h-22;
 const X=x=>x0+x/t.at(-1)*(x1-x0),Y=y=>y1-(y-a[0])/(a[1]-a[0])*(y1-y0);
 chartAreas[j]=[x0,x1];
 const precision=a[2]<.1?2:(a[2]%1?1:0);
 for(let v=a[0];v<a[1]+a[2]*.5;v+=a[2]){
  path(c,[[x0,Y(v)],[x1,Y(v)]],Math.abs(v)<1e-8?'#4d6570':edge,.8);
  text(c,[x0-7,Y(v)],fmt(Math.abs(v)<1e-8?0:v,precision),muted,'right',11)
 }
 const ticks=w>410?5:4;
 for(let i=0;i<=ticks;i++){
  const time=i/ticks*t.at(-1);
  text(c,[X(time),h-7],(time===0?'0':fmt(time,1))+(i===ticks?' s':''),muted,i===ticks?'right':'center',11)
 }
 for(let k=0;k<3;k++){
  if(!shown[j][k])continue;
  let prev=null;
  c.beginPath();
  for(let i=0;i<t.length;i++){
   const v=at(values[i],k);
   if(!Number.isFinite(v)){prev=null;continue}
   if(prev===null||(air&&j===1&&Math.abs(prev-v)>180))c.moveTo(X(t[i]),Y(v));
   else c.lineTo(X(t[i]),Y(v));
   prev=v
  }
  c.strokeStyle=rgb[k];c.lineWidth=1.6;c.stroke()
 }
 const now=X(t[index]);
 path(c,[[now,y0-3],[now,y1]],'#d8eaecaa',1,null,[3,3]);
 for(let k=0;k<3;k++){
  const v=at(values[index],k);
  $('val'+j+k).textContent=fmt(v,air&&j===0?3:2);
  if(shown[j][k]&&Number.isFinite(v))point(c,[now,Y(v)],3.5,rgb[k],'#0d1a22',1.3)
 }
}
function ribbon(){
 const [c,w,h]=canvas($('ribbon')),t=data.t;
 for(let i=0;i<t.length;i++){
   const color=air?(data.center[i]?data.outline[i]?violet:data.views[i]===1?orange:'#60bcaa':'#344a56'):'#60bcaa';
   const x=w*i/t.length;
   c.fillStyle=color;c.fillRect(x,0,Math.ceil(w/t.length+.1),h)
 }
}
