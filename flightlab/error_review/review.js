'use strict';
// 所有页面只读取本目录数据，无网络请求。数值显示时再舍入。
const $=id=>document.getElementById(id);
const P=JSON.parse($('vp').textContent), qs=new URLSearchParams(location.search);
const palette=['#86e5cd','#ffc17d','#9abbff','#fc9fb3','#c7b2ff'];
const [mint,amber,blue,rose,violet]=palette;
const isNum=Number.isFinite, clamp=(n,a,b)=>Math.max(a,Math.min(n,b));
const num=(v,n=3)=>isNum(v)?v.toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n}):'—';
const fmt=v=>num(v,0);
const ratio=(n,N)=>N>0?(n/N*100).toFixed(2)+'%':'—';
const text=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const ident=x=>({main_left:'左主翼',main_right:'右主翼',tail_left:'左尾翼',tail_right:'右尾翼',saddle:'棋盘角点',ring:'圆环中心',speckle:'散斑',single:'固定相机'})[x]||x;
const cam=x=>ident(x)?.replace(/^BC-/,'');
const sw=(color,kind='')=>`<i class="sw ${kind}" style="--s:${color}"></i>`;
const keyLabel=(color,title,value='',kind='')=>`<span>${sw(color,kind)}${text(title)}${value!==''?` <b>${text(value)}</b>`:''}</span>`;
const icon=(d,fill='none')=>`<svg viewBox="0 0 24 24" aria-hidden="true" fill="${fill}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${d}"/></svg>`;
const playIcon=icon('M7 4L20 12 7 20Z','currentColor'),pauseIcon=icon('M8 5h2v14H8zM15 5h2v14h-2z','currentColor');
const vals=(obj,chosen)=>Object.entries(obj).map(([k,x])=>`<option value="${text(k)}"${k===chosen?' selected':''}>${text(x)}</option>`).join('');
const group=(items,sel,attr)=>`<div class="group">${Object.entries(items).map(([v,s])=>`<button type="button" data-${attr}="${v}" aria-pressed="${v===sel}">${s}</button>`).join('')}</div>`;
const routeId=q=>q.route+(q.extra?'_near':'');
const durl=(r,m='',f=null)=>`${r.v}/误差分析.html?r=${routeId(r)}${m?'&m='+m:''}${f===null?'':'&f='+f}`;
function mlabel(m,mode){
 if(m==='hold'&&mode==='white')return '固定编号留机';
 if(m==='self'&&mode==='black')return '黑点直接回投';
 return P.defs[m][0];
}
function about(m,mode){
 const hold=mode==='black'?'各机单独识别编号，用其他相机的同号点求三维位置，再预测被留出相机的像素。':'先固定多机已经分配的编号，拿掉一台相机，再从其余至少两台重建并预测这台相机。它检验几何一致性，编号仍来自联合识别。';
 return ({
  self:'把多台相机量出的三维点投回参与求解的图像，量预测位置到实测位置的直线距离。只有一个视角时不能计算。',
  rigid:'把黑点在机体上的固定位置按本帧姿态投回图像。姿态、黑点构型、相机参数和编号都会影响这个距离。',
  hold, test:'只看事先留出的 144 个时刻。'+hold,
  poseHold:'只用其余三台相机求整机姿态，再向留出相机投影黑点构型。检验同时受姿态与独立编号的影响。',
  poseTest:'在留出的 144 个时刻，用其他相机的姿态和固定构型预测该相机的观测。单独识别会带来编号分歧。',
  pair:'四台相机分为两对，各自重建同一编号，量两组三维坐标之间的距离。每个四机共视点有三种分组，它们共享像点。0、1、2、3 依次对应 PC01-C0、PC01-C1、PC08-C0、PC08-C1。',
  outPos:'按时间正向和反向分别用轮廓定姿，比较两个中心的空间距离。包含有双向解但未通过的帧，只有单向解时无法求差。原允许差为 10 mm。',
  outAng:'比较正向、反向两组旋转矩阵的夹角。保留双向都有解但未通过的帧。原允许差为 1°。',
  delta:'实测和参考各自减去首帧位置，再量两个位移向量之差。固定单机只能验证二维位移，不能独立测出深度。',
  absolute:'实测位置与参考位置统一到零起点像素坐标后直接相减。散斑初始选点不同，名称相同不能保证物理点相同。',
  dist:'黑点结果冻结后，仅用开发时段统一坐标系、机体原点和朝向，再与历史 v10.2 比较。未重新缩放。这里衡量两种方法的分歧。',
  ang:'把冻结后的黑点姿态与历史 v10.2 放在相同坐标系，计算从一种朝向转到另一种朝向所需的最小转角。',
  roll:'与历史 v10.2 比较横滚分量，取环绕后的角度差绝对值。三轴差不能相加得到总旋转差。',
  pitch:'与历史 v10.2 比较俯仰分量，取环绕后的角度差绝对值。三轴差不能相加得到总旋转差。',
  yaw:'与历史 v10.2 比较偏航分量，取环绕后的角度差绝对值。偏航跨过 ±180° 时按最短方向取差。'
 })[m];
}
function saveTable(name,rows){
 const contents=rows.map(r=>r.map(x=>'"'+String(x??'').replaceAll('"','""')+'"').join(',')).join('\r\n');
 const a=document.createElement('a');a.download=name+'.csv';
 a.href=URL.createObjectURL(new Blob(['\ufeff',contents],{type:'text/csv;charset=utf-8'}));
 document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
}
function exportRows(rows, name){
 const out=[['版本','路线','指标','单位','有效观测','统计分母','可核','未能核对','平均','中位','P95','最大','均方根','不超过1个对应单位','峰值帧']];
 rows.forEach(r=>Object.entries(r.metrics).forEach(([k,a])=>{
  const [n,mu,med,hi,mx,g,rms]=a.stats,peak=(a.top||a.peak)[0];
  out.push([r.v,r.title,mlabel(k,r.mode),P.defs[k][1],r.count,a.expected,n,a.expected-n,mu,med,hi,mx,rms,n?g:null,isNum(peak)?r.first+peak:null]);
 }));
 saveTable(name,out);
}
const tip=document.createElement('div');tip.id='hover';tip.setAttribute('role','status');document.body.appendChild(tip);
function tooltip(event,html){
 tip.innerHTML=html;tip.style.display='block';
 const x=event.clientX,y=event.clientY;
 tip.style.left=clamp(x+15,5,window.innerWidth-tip.offsetWidth-10)+'px';
 tip.style.top=(y+tip.offsetHeight+23>innerHeight?Math.max(4,y-tip.offsetHeight-11):y+15)+'px';
}
function hideTip(){tip.style.display='none'}
addEventListener('scroll',hideTip,{passive:true});
function canvas(id){
 const el=typeof id==='string'?$(id):id,rect=el.getBoundingClientRect(),w=Math.max(1,rect.width),h=Math.max(1,rect.height);
 const d=Math.min(window.devicePixelRatio||1,2.5),ctx=el.getContext('2d');
 if(el.width!==Math.round(w*d)||el.height!==Math.round(h*d)){el.width=Math.round(w*d);el.height=Math.round(h*d)}
 ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);ctx.lineJoin='round';ctx.lineCap='round';
 return {ctx,w,h,el};
}
function stroke(ctx,points,col,weight=1.3,dash=[]){
 ctx.beginPath();let open=false;for(const p of points){if(p===null){open=false;continue}if(open)ctx.lineTo(...p);else ctx.moveTo(...p);open=true}
 ctx.strokeStyle=col;ctx.setLineDash(dash);ctx.lineWidth=weight;ctx.stroke();ctx.setLineDash([]);
}
function dot(ctx,p,r,col,border=null,weight=1.1){
 ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);
 if(col){ctx.fillStyle=col;ctx.fill()}if(border){ctx.strokeStyle=border;ctx.lineWidth=weight;ctx.stroke()}
}
function label(ctx,x,y,t,align='left',color='#b2c7d2',font='12px Consolas,monospace'){
 ctx.fillStyle=color;ctx.font=font;ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillText(t,x,y);
}
function niceStep(raw){
 const e=10**Math.floor(Math.log10(Math.max(1e-12,raw))),d=raw/e;
 return (d<=1?1:d<=2?2:d<=2.5?2.5:d<=5?5:10)*e
}
const shortNum=x=>Math.abs(x)>=1000?+(x/1000).toFixed(3)+'k':String(+x.toFixed(4));
// 一条线段只能连接相邻有值的帧。独立单点额外画圆；角度跨 ±180° 时断线。
function lines(id,arr,focus,first,options={}){
 const {ctx:c,w,h,el}=canvas(id), n=arr[0].values.length;
 let lo=0,hi=options.ref||0,any=false;
 for(const ds of arr)for(const v of ds.values)if(isNum(v)){lo=Math.min(lo,v);hi=Math.max(hi,v);any=true}
 const ticks=h<148?3:4;
 const step=niceStep((hi>lo?hi-lo:1)/ticks);
 lo=Math.floor(lo/step)*step;hi=Math.ceil(hi/step)*step;if(hi<=lo)hi=lo+step;
 const L=Math.max(32,Math.max(shortNum(hi).length,shortNum(lo).length,shortNum(step).length)*7+12),R=w-15,T=11,B=h-22;
 const X=i=>L+(R-L)*i/Math.max(1,n-1),Y=v=>B-(v-lo)*(B-T)/(hi-lo);
 el._at=x=>clamp(Math.round((x-el.getBoundingClientRect().left-L)/(R-L)*(n-1)),0,n-1);
 for(let j=0;j<=(hi-lo)/step+1e-6;j++){
  const v=lo+j*step,y=Y(v);stroke(c,[[L,y],[R,y]],Math.abs(v)<1e-10?'#496472':'#2c4350',1);
  label(c,L-7,y,shortNum(v),'right');
 }
 const cnt=w<370?3:w<560?4:6;
 for(let j=0;j<=cnt;j++){
  const i=Math.round(j*(n-1)/cnt);
  label(c,X(i),h-7,String(first+i),j===cnt?'right':j===0?'left':'center');
 }
 if(!any){label(c,(L+R)/2,(T+B)/2,'没有满足条件的观测','center','#b0c3ce','14px "Microsoft YaHei"');return}
 if(isNum(options.ref)&&options.ref>=lo&&options.ref<=hi){
  const y=Y(options.ref);stroke(c,[[L,y],[R,y]],'#a7bbcd',1,[3,5]);
  if(y>T+7&&y<B-6)label(c,R-3,y-8,options.ref+' '+(options.unit||''),'right','#bccddd','11px Consolas');
 }
 for(const s of arr){
  const pts=[];let last=null;
  for(let i=0;i<n;i++){
   const val=s.values[i];
   if(!isNum(val)){pts.push(null);last=null;continue}
   if(options.angles&&last!==null&&Math.abs(val-last)>180)pts.push(null);
   const p=[X(i),Y(val)];pts.push(p);last=val;
   if(!isNum(s.values[i+1])&&!isNum(s.values[i-1]))dot(c,p,1.9,s.color);
  }
  stroke(c,pts,s.color,s.width||1.4,s.dash||[]);
 }
 if(focus>=0&&focus<n){
  const x=X(focus);
  stroke(c,[[x,T],[x,B]],'#cfdeed',1,[3,3]);
  for(const s of arr){
   const v=s.values[focus];
   if(isNum(v))dot(c,[x,Y(v)],3.8,s.color,'#0f1c25',1.3)
  }
 }
}
function hist(el, bins,unit,total){
 const {ctx:c,w,h}=canvas(el);
 const ranges=['≤0.25','0.5','1','2','5','10','25','100','500','>500'];
 const cond=['0 至 0.25','>0.25 至 0.5','>0.5 至 1','>1 至 2','>2 至 5','>5 至 10','>10 至 25','>25 至 100','>100 至 500','>500'];
 const L=6,R=w-6,B=h-25,T=20,bw=(R-L)/bins.length,top=Math.max(...bins,1);
 stroke(c,[[L,B],[R,B]],'#52707e',1);
 for(let i=0;i<bins.length;i++){
  const x=L+bw*(i+.5),bar=bw*.64,height=(B-T)*bins[i]/top;
  c.fillStyle=i<=2?mint:i<=5?amber:rose;
  c.fillRect(x-bar*.5,B-height,bar,height);
  const value=total?100*bins[i]/total:0;
  if(bins[i])label(c,x,Math.max(9,B-height-10),value<.1?'<0.1%':value.toFixed(w<455?0:1)+'%','center','#e7f0f5',w<455?'10px Consolas':'12px Consolas');
  label(c,x,B+14,ranges[i],'center','#bbced9',w<455?'10px Consolas':'12px Consolas');
 }
 const e=typeof el==='string'?$(el):el;
 e.onpointermove=ev=>{const j=clamp(Math.floor((ev.clientX-e.getBoundingClientRect().left-L)/bw),0,9);tooltip(ev,`<b>${text(cond[j])} ${text(unit)}</b><br>${fmt(bins[j])} 项　${ratio(bins[j],total)}`)};
 e.onpointerleave=hideTip;
}
function reportTable(headers,rows,cls=''){
 return `<div class="scroll ${cls}"><table><thead><tr>${headers.map(z=>`<th scope="col">${z}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`
}
function aggRow(name,s,unit){
 const [n,avg,mid,p95,max,ok]=s;
 return `<tr><td class="name">${name}</td><td>${fmt(n)}</td><td class="mint">${num(avg)}</td><td>${num(mid)}</td><td>${num(p95)}</td><td>${num(max)}</td><td>${ratio(ok,n)}</td></tr>`
}
const heads=unit=>['对象','可核',`平均 ${unit}`,'中位','P95','最大','≤1 '+unit];
function mediaInit(k){
 window.VPmedia={mime:'image/webp',a:Array(736),b:Array(2019)};
 const pending=new Map();
 return async index=>{
  if(!VPmedia[k][index]){
   const name=k+String(Math.floor(index/64)).padStart(2,'0')+'.js';
   if(!pending.has(name))pending.set(name,new Promise((ok,fail)=>{
    const tag=document.createElement('script');tag.src='../回放资源/'+name;
    tag.onload=ok;tag.onerror=()=>fail(new Error('预览资源缺失 '+name));document.head.appendChild(tag)
   }));
   await pending.get(name);
  }
  if(!VPmedia[k][index])throw Error('缺少这帧的压缩预览');
  const img=new Image();img.src='data:image/webp;base64,'+VPmedia[k][index];await img.decode();return img
 }
}
function gallery(){
 const archive=P.replays['v10.1'],now=P.catalog.find(z=>z.v==='v10.1');
 const library=Object.entries(P.replays).map(([v,r])=>{
  const p=P.catalog.find(a=>a.v===v);
  return `<tr><td><a href="${v}/历史轨迹回放.html?f=220">${v}</a></td><td class="name">${text(r.tracker)}</td><td>${fmt(r.count)}</td><td>${r.poses} / ${p.n}</td><td>${v==='v8.1'||v==='v8.2'?'配套预览版':'原有离线版'}</td><td>${p.pose} / ${p.n}</td><td><a href="${v}/历史轨迹回放.html?f=220">播放历史版</a>　<a href="${v}/误差分析.html?f=220&view=motion">本轮同帧</a></td></tr>`
 });
 const listing=(pred)=>P.catalog.filter(pred).map(r=>`<a href="${r.v}/误差分析.html?view=motion" title="${text(r.name)}">${r.v}</a>`).join('');
 $('main').innerHTML=`<section class="lead"><div><h1>轨迹回放馆</h1><p>历史四机回放、独立黑点记录，以及本轮逐版误差回放。所有画面均来自实拍压缩预览。</p></div><a class="ghost" href="误差分析总览.html">对比各版误差</a></section>
 <section class="paper shelf"><a class="demo" href="v10.1/历史轨迹回放.html?f=220" aria-label="打开 v10.1 历史回放，定位到第 220 帧"><img src="回放资源/轨迹复核预览.png" style="display:block;width:100%;height:auto" alt="轨迹复核界面，左侧三维飞机与相机，右侧位置、姿态曲线，下方四机画面"></a>
 <article><h2>四视角飞机 · v10.1</h2><p>从第 220 帧打开。拖动三维图旋转视角，点曲线或拖时间条定位，四路实拍随帧号切换。</p>
 <div class="actions"><a class="primary" href="v10.1/历史轨迹回放.html?f=220">${playIcon} 播放同款回放</a><a class="ghost" href="v10.1/历史轨迹回放.html?set=markers">三种标记点</a></div>
 <p class="foot">历史标定下共 ${fmt(archive.count)} 个标记观测、${fmt(archive.poses)} 帧姿态。本轮独立重算为 ${fmt(now.count)} 个观测、${fmt(now.pose)} 帧姿态，分别保留。</p></article></section>
 <div class="splitbar"><h2>六版同款历史回放</h2><span class="note">三种标记点页共用 v7.5 的单机结果</span></div>
 <div class="paper">${reportTable(['历史版本','白点来源','历史观测','历史姿态','原来的发布形式','本轮姿态','查看'],library)}
 <div class="proof"><p>本机六版共用同批压缩画面。历史标定和本轮逐版重建采用不同参数，表中分开列出。v8.4 与 v8.10 的测量曾作为其他版本的输入。</p></div></div>
 <div class="splitbar"><h2>纯黑点 · 原有回放</h2><span class="note">每版都保留原有的两个界面</span></div>
 <div class="paper two">${['v11','v11.1'].map(v=>`<article><h2 class="mint">${v}</h2><p>三维页可选 398 个编号，切换点轨迹和机体姿态。独立实拍抽查含 24 个时刻。要连续查看 736 个时刻的标点实拍，打开本轮误差页。</p><div class="actions"><a class="ghost" href="${v}/黑点轨迹回放.html">三维轨迹</a><a class="ghost" href="${v}/黑点实拍抽查.html">24 帧实拍</a><a href="${v}/误差分析.html?m=poseHold">查看最大分歧</a></div></article>`).join('')}</div>
 <div class="splitbar"><h2>本轮新做的逐版回放</h2><span class="note">${P.catalog.length} 版从本轮各自的独立测量结果读取</span></div>
 <div class="paper"><div class="proof"><h3>有飞机姿态 · ${P.catalog.filter(z=>z.pose).length} 版</h3><p class="note">三维位置、姿态曲线、误差与四路实拍联动。没有可靠解的时刻不补帧，v8.12 只作实验记录。</p><div class="launch" style="margin-top:14px">${listing(r=>r.pose)}</div></div>
 <div class="proof"><h3>只有点或二维位移 · ${P.catalog.filter(z=>!z.pose).length} 版</h3><p class="note">v7 至 v7.3 显示实测点和直接交会。v7.4、v7.5 显示单机二维轨迹。</p><div class="launch" style="margin-top:14px">${listing(r=>!r.pose)}</div></div></div>`
}
if(document.body.dataset.kind==='gallery')gallery();
