'use strict';
(()=>{
const branches=P.rows, isBlack=branches[0].mode==='black', mono=branches[0].mode==='mono';
const first=branches[0].first,n=branches[0].n,hasPose=!!branches[0].pose;
const frames=isBlack?window.VProws:null;
if(isBlack&&(!frames||frames.length!==n||frames.some((r,i)=>r.frame!==i+first||r.xyz.length!==branches[0].xyzCount[i]||r.uv.reduce((s,a)=>s+a.length,0)!==branches[0].obsCount[i])))throw new Error('黑点回放与验收的帧或点数不一致');
const times=isBlack?frames.map(x=>x.t):P.time;
const requested=Number(qs.get('f')), reqMetric=qs.get('m');
let route=branches.find(o=>routeId(o)===qs.get('r'))||branches[0],k=Object.hasOwn(route.metrics,reqMetric)?reqMetric:(mono?'delta':isBlack?'rigid':'self');
let metric=route.metrics[k],unit=P.defs[k][1];
let current=Number.isInteger(requested)&&requested>=first&&requested<first+n?requested-first:metric.top[0]??0;
const defaultAz=isBlack?-1.24:-.18,defaultEl=isBlack?.71:.39;
let mode=qs.get('view')==='motion'?'motion':'residual',angle=[defaultAz,defaultEl],view='space',zoom=1;
let picked=hasPose?-1:0,centers=[],model=[],ext=null;
let start=0,origin=0,raf=null,film=null,filmIndex=-1,seq=0,tile=0,playspeed=1;
const fetchShot=mediaInit(mono?'b':'a');
const options=k=>Object.fromEntries(Object.keys(route.metrics).map(v=>[v,mlabel(v,route.mode)+' · '+P.defs[v][1]]));
const pictures=mono?['全景','棋盘角点','圆环中心','散斑']:route.cams;
const pointName=j=>ident((metric.ids||route.ids)[j]);
const cameraName=j=>cam((metric.labels||route.cams)[j]);
const axisInfo=isBlack?'以四孔中心为世界原点。黑点构型中心和主方向定义机体坐标，不能把它当成真实重心或已知机头朝向。':mono?'像素原点在图像左上角，向右和向下为正。三种标记由一台固定相机拍摄，无法单独测出深度。':'按本版独立标定坐标显示，长度单位为米。与历史回放的原点和朝向可能不同。';
const stateName=()=>{
 if(mono)return '单机二维';
 if(!hasPose)return '点跟踪，无整机姿态';
 return ['整机未解','标记点定姿','轮廓定姿','直接三维点不足'][route.poseSource[current]].replace('标记点定姿',isBlack?'直接点足够定姿':'白点定姿');
};
function frameUrl(path){return path+'?f='+(first+current)}
function labelRow(x){
 if(!x)return '不可核验';
 return (metric.labels&&metric.labels[0]==='整机')?'机体整体':`${text(cameraName(x[4]))} · ${text(pointName(x[5]))}`;
}
function drawPage(){
 const v=P.v,old=P.replay;
 const family=mono?'三标记单机':isBlack?'纯黑点 · 四机':'白点 · 四机';
 const back=v==='v7.3'?(route.extra?'近帧查询专项.html':'测量结果.html#'+route.route):'测量结果.html';
 const branchSelect=branches.length>1?`<select id="branch" aria-label="选择跟踪路线">${vals(Object.fromEntries(branches.map(r=>[routeId(r),r.title])),routeId(route))}</select>`:'';
 const replayLinks=old?'<a class="ghost" id="linked" href="历史轨迹回放.html">历史回放</a>':isBlack?'<a class="ghost" id="linked" href="黑点轨迹回放.html">黑点原版</a><a class="ghost" href="黑点实拍抽查.html">实拍抽查</a>':'';
 const special=v==='v8.12'?'<span class="sig">未采用实验</span>':route.extra?'<span class="sig">近帧查询专项</span>':'';
 const poses=hasPose?`　${fmt(route.solved)} / ${fmt(n)} 帧姿态`:'';
 const field=v==='v7'||v==='v7.1'||v==='v7.2'?'可见预测':'实测观测';
 const proof=route.extra?P.evidence.near:P.evidence;
 $('main').innerHTML=`<section class="lead"><div><h1><b>${v}</b>${text(route.method.name)}${special}</h1><p>${family}　${first}–${first+n-1} 帧　${fmt(route.count)} 次${field}${mono?'':`　${fmt(route.direct)} 个直接三维点次`}${poses}</p></div>
 <div class="actions">${branchSelect}<select id="metric" aria-label="切换检验方法">${vals(options(),k)}</select><a class="ghost" href="${back}">测量结果</a>${replayLinks}</div></section>
 <dl class="stats" id="stats"></dl>
 <section class="viewport" aria-label="逐帧测量与偏差回放">
 <article class="studio">
  <div class="bar"><h2>${mono?'标记点位移':'三维轨迹'}</h2>
   <div class="actions">${mono?'':group({space:'三维',top:'俯视',side:'侧视'},view,'view')+'<button class="reset" title="复位视角" aria-label="复位视角" id="reset">↶</button>'}</div>
  </div>
  <div class="space"><canvas id="world" role="img" tabindex="0" aria-label="${mono?'二维运动，缺帧留空':'可拖动旋转的三维轨迹，俯视和侧视按钮也能切换视角'}"></canvas><div id="state" class="tagline"></div><span id="scale" class="scale"></span></div>
  <div class="basebar">
   <select aria-label="查看物理点轨迹" id="point">${hasPose?'<option value="-1">'+(isBlack?'黑点构型中心':'机体原点')+'</option>':''}${route.ids.map((name,i)=>`<option value="${i}">${ident(name)}</option>`).join('')}</select>
   <div class="options">${mono?'':`${hasPose?'<label><input type="checkbox" id="structure" checked>构型</label>':''}<label><input type="checkbox" id="cam" ${hasPose?'checked':''}>相机</label>`}<label><input type="checkbox" checked id="traces">轨迹</label></div>
  </div>
 </article>
 <aside class="chartstack">
  <div class="bar"><span class="muted" id="kindnote">按观测计算</span>${group({residual:'误差',motion:hasPose?'位置与姿态':mono?'二维位移':'三维坐标'},mode,'panel')}</div>
  ${[0,1].map(j=>`<section class="subplot"><div class="heads"><h3 id="plotTitle${j}"></h3><span class="value" id="plotValue${j}"></span></div><div class="legend" id="legend${j}"></div><div class="plotarea"><canvas id="graph${j}" tabindex="0" role="img" aria-label="逐帧曲线或误差分布"></canvas></div></section>`).join('')}
 </aside>
 <section class="transport">
  <div class="player"><button id="prev" aria-label="上一帧" title="上一帧">${icon('M5 5v14M18 5L8 12l10 7Z')}</button><button class="play" id="play" aria-label="播放">${playIcon}</button><button id="next" aria-label="下一帧" title="下一帧">${icon('M19 5v14M6 5l10 7L6 19Z')}</button></div>
  <div class="framebox"><label>帧 <input id="number" type="number" min="${first}" max="${first+n-1}" step="1" aria-label="输入帧号"></label><b id="seconds"></b></div>
  <div class="seek"><div class="frameview"><canvas id="ribbon" aria-hidden="true"></canvas><input id="frame" aria-label="拖动定位帧号" type="range" min="0" max="${n-1}" value="${current}"></div><div class="caps"><span>${first} 帧</span><span id="ribbonlabel">本帧最大偏差</span><span>${first+n-1} 帧</span></div></div>
  <button class="step" id="peak" ${metric.top.length?'':'disabled'}>最大偏差</button>
  <select id="rate" aria-label="播放速度">${[.1,.25,.5,1,2,4].map(r=>`<option value="${r}" ${r===playspeed?'selected':''}>${r}×</option>`).join('')}</select>
 </section></section>
 <div class="subline" id="ribbonNote"></div>
 <div class="splitbar"><h2>同步实拍 <small>第 <span id="now"></span> 帧</small></h2><div class="legend">${isBlack?keyLabel(mint,'黑点实测')+keyLabel(rose,'编号争议'):route.ids.map((x,i)=>keyLabel(palette[i],ident(x))).join('')}${'<span id="spotKey">'+keyLabel(amber,'本帧最大偏差','','sq')+'</span>'}<label><input type="checkbox" id="marks" checked>标点</label></div></div>
 <div class="photo-grid ${mono?'monoimg':''}" id="photos">${pictures.map((p,i)=>`<button class="photo" aria-label="放大${text(p)}实拍" data-tile="${i}"><span class="framepic"><canvas id="shot${i}"></canvas></span><span class="picname">${text(p)}<small id="info${i}"></small></span></button>`).join('')}</div>
 <div class="picnote" id="photoNote"></div>
 <dialog id="enlarge"><div class="heads"><h2 id="photoTitle"></h2><button id="dismiss" aria-label="关闭大图">关闭 ×</button></div><canvas id="large"></canvas><div id="zoomNote" class="note"></div></dialog>
 <section id="analysis">
 <div class="splitbar"><h2>结果分析</h2><div class="actions">${v.startsWith('v10')?'<a id="outjump" href="../轮廓定姿对照.html">轮廓定姿对照</a>':isBlack?'<a href="../黑点逐点轨迹.html">黑点逐点轨迹</a>':''}<a href="../同点轨迹叠加.html">同点轨迹叠加</a></div></div>
 <div class="paper"><div class="two"><article><h2>算法原理</h2><ol>${route.method.steps.map(s=>`<li>${text(s)}</li>`).join('')}</ol><p>${text(route.method.limit)}</p><p class="foot">程序与出处　${text(route.method.source)}</p></article>
 <article><h2>为什么误差会变大</h2><p>${text(proof.fact)}</p><p>${text(proof.analysis)}</p><div class="actions" id="case" style="margin:12px 0"></div><p class="foot">记录依据　${text(proof.source)}</p></article></div>
 <div class="proof" id="interpret"></div></div></section>
 <section id="methods"><div class="splitbar"><h2>各项误差 <small>点击检验名称切换上方图表</small></h2><button id="csvCurrent">导出本指标逐帧统计</button></div><div id="allStats" class="paper"></div></section>
 <div class="cols"><section><div class="splitbar"><h2>偏差最大的时刻 <small>每帧取一项</small></h2><button id="nextpeak">下一个峰值</button></div><div class="paper" id="peaks"></div></section>
 <section><div class="splitbar"><h2>偏差集中在哪里</h2><span id="measureLabel" class="note"></span></div><div class="paper" id="slices"></div></section></div>
 <div id="frameData" class="paper" style="margin-top:18px"><details id="seriesTable"><summary>逐帧数值及缺测记录</summary><div id="seriesRows"></div></details><details><summary>统计方法、坐标和数据来源</summary><div id="sources" class="proof"></div></details></div>`;
 $('version').value=v;$('point').value=picked;
 bind();summarize();makeScene();ribbon();show(current,true)
}
function legendForMetric(){
 const px=unit==='px';
 return [keyLabel(mint,'≤1 '+unit,'','sq'),keyLabel(amber,'1–3','','sq'),keyLabel(rose,'>3','','sq'),keyLabel('#425661','不可核','','gap'),
   `<span>${px?'目标为 1 像素':'数值分段不代表验收阈值'}　·　${mono?'点击曲线定位':'拖动三维图旋转，点击曲线定位'}</span>`].join('')
}
function summarize(){
 const a=metric.stats,[count,avg,mid,high,max,within,rms]=a;
 const total=metric.expected,missing=total-count;
 const read=[['平均误差',num(avg),unit],['中位误差',num(mid),unit],['95 分位',num(high),unit],['最大偏差',num(max),unit],['≤1 '+unit,ratio(within,count),null],['可核 / 对应分母',fmt(count),'/ '+fmt(total)]];
 $('stats').innerHTML=read.map(([title,v,u],i)=>`<div ${i===3?'class="peak"':''}><dt>${title}</dt><dd>${v}${u?' <small>'+u+'</small>':''}</dd></div>`).join('');
 $('ribbonNote').innerHTML=legendForMetric();
 $('interpret').innerHTML=`<p><b>${text(mlabel(k,route.mode))}</b>　${about(k,route.mode)}</p><p>分母为 ${fmt(total)} 项，可核 ${fmt(count)} 项，${fmt(missing)} 项无可比数值。${count?`不超过 1 ${unit} 的有 ${fmt(within)} 项，占可核项 ${ratio(within,count)}，占对应分母 ${ratio(within,total)}。均方根为 ${num(rms)} ${unit}。`:'本指标没有可计算的平均误差。'} ${unit==='px'?'':'毫米与度的分段只用于读数。'}</p>`;
 if(isBlack){
  const sufficient=route.poseSource.filter(x=>x===1).length,insufficient=route.poseSource.filter(x=>x===3).length;
  $('interpret').innerHTML+=`<p>${route.solved} 个时刻有姿态输出，${sufficient} 个有足够直接三维点，另 ${insufficient} 个依靠黑点构型或像平面约束。直接交会和构型推算分开显示。没有外部真值，无法由自洽性证明真实位置或编号正确。</p>`;
 }
 if(route.cameraStudy&&k==='self'){
  const s=route.cameraStudy;
  $('interpret').innerHTML+=`<p><b>历史相机对照</b>　旧版 ${fmt(s.n)} 个可核观测保持不变，用当时本版参数得到 ${num(s.own,4)} px，用 v8.2 参数得到 ${num(s.standard,4)} px。两者均是历史存档的平均回投偏差，和本轮重新跟踪的数据分列。</p>`;
 }
 if(P.v==='v8.12')$('interpret').innerHTML+='<p>本路线是保留的实验，未被采用，不作为正式版本的最优基准。</p>';
 if(route.extra)$('interpret').innerHTML+='<p>近帧查询和正式路线分开计算，切换路线可查看正式结果。</p>';
 const rows=Object.entries(route.metrics).map(([key,p])=>{
  const s=p.stats,[u,sign]=P.defs[key];
  return `<tr class="${key===k?'chosen':''}"><td><button data-select="${key}">${text(mlabel(key,route.mode))}</button></td><td>${sign}</td><td>${fmt(s[0])} / ${fmt(p.expected)}</td><td class="mint">${num(s[1])}</td><td>${num(s[2])}</td><td>${num(s[3])}</td><td class="amber">${num(s[4])}</td><td>${num(s[6])}</td><td>${ratio(s[5],s[0])}</td></tr>`;
 });
 $('allStats').innerHTML=reportTable(['检验','单位','可核 / 对应分母','平均值','中位数','P95','最大值','均方根','≤1 单位'],rows);
 const list=metric.top.map((j,i)=>{
  const s=metric.series[j];
  return `<tr data-hit="${j}"><td><button data-jump="${j}">${first+j} ↗</button></td><td class="name">${labelRow(s)}</td><td class="mint">${num(s[2])}</td><td class="amber">${num(s[3])}</td><td>${fmt(s[0])}</td></tr>`;
 });
 $('peaks').innerHTML=list.length?reportTable(['帧号','峰值对应','帧均值','峰值 '+unit,'可核'],list):'<div class="proof">没有可核项。可以切换到有实测的其他检验。</div>';
 $('nextpeak').disabled=!list.length;
 const parts=Object.entries(metric.parts||{});
 let slices='';
 if(metric.cams.length>1)slices+=reportTable(heads(unit),metric.cams.map((s,i)=>aggRow(cameraName(i),s,unit)),'compact');
 if(parts.length)slices+=reportTable(heads(unit),parts.map(([m,s])=>aggRow(text(m),s,unit)),'compact');
 if(metric.points.length>1){
  const r=metric.points.map((s,i)=>[s,i]).sort((a,b)=>(b[0][1]??-1)-(a[0][1]??-1));
  slices+=`<div class="proof"><h3>按物理编号 · 平均误差从大到小</h3><p class="note">${isBlack?'全部 398 个编号，点编号查看实测轨迹。':'点名称查看轨迹，未观测的项目单列。'}</p></div>`;
  slices+=reportTable(heads(unit),r.map(([s,i])=>aggRow(`<button data-point="${i}">${text(pointName(i))}</button>`,s,unit)),'tall compact')
 }
 const edges=['[0, 0.25]','(0.25, 0.5]','(0.5, 1]','(1, 2]','(2, 5]','(5, 10]','(10, 25]','(25, 100]','(100, 500]','>500'];
 slices+='<details><summary>分布区间和数量</summary>'+reportTable(['范围 / '+unit,'数目','占比'],metric.bins.map((n,i)=>`<tr><td>${edges[i]}</td><td>${fmt(n)}</td><td>${ratio(n,count)}</td></tr>`))+'</details>';
 if(parts.length&&k!=='rigid'&&k!=='self'&&metric.parts['原参考无白点'])slices+='<div class="proof"><p>各行可重叠，原参考无白点的时刻也属于原轮廓定姿时段。</p></div>';
 $('slices').innerHTML=slices;
 $('measureLabel').textContent=mlabel(k,route.mode)+' / '+unit;
 $('sources').innerHTML=`<p>${text(axisInfo)}</p><p>平均是各条距离或绝对角差的算术平均。P95 是 95 分位数，均方根为平方平均后再开方。缺失不记为零。位置差与姿态角差表示方法间差异，不能代替物理真值。</p>
 <p>时间来自拍摄记录，画面为压缩预览。曲线按帧号排列，截图与图表显示的位数不参与重算。${P.replay?'历史轨迹页单独保留早期标定，重算的原点与覆盖可能不同。':''}</p><p style="overflow-wrap:anywhere">数据来源　${text(route.source)}　/　${text(P.archive)}</p>`;
 const [ex,frame]=(route.extra?P.evidence.near:P.evidence).jump;
 const prefix=P.v==='v7.3'&&!route.extra?'正式 BootsTAPIR · ':'定位到';
 const anglePeak=isBlack?first+route.metrics.ang.top[0]:null;
 $('case').innerHTML=`<button data-case="${ex}" data-f="${frame}">${prefix}第 ${frame} 帧</button>`+(isBlack?`<button data-case="ang" data-f="${anglePeak}">最大角差 · 第 ${anglePeak} 帧</button>`:'');
}
function posexyz(i){
 if(mono)return null;
 if(picked<0)return route.pose[i]?.slice(0,3)||null;
 if(isBlack){const x=frames[i].xyz.find(j=>j[0]===picked);return x?x.slice(1):null}
 const pt=route.xyz[i][picked];return pt.every(isNum)?pt:null;
}
function makeScene(){
 if(mono){
  const base=route.uv[0].find(x=>x[1]===picked);
  centers=route.uv.map(row=>{const a=row.find(x=>x[1]===picked);return a?[a[2]-base[2],base[3]-a[3],0]:null});
  model=[];ext=centers.filter(Boolean);return;
 }
 centers=Array.from({length:n},(_,i)=>posexyz(i));
 model=isBlack?VPbase.body:route.shape;
 const cloud=centers.filter(Boolean).slice();
 if(!hasPose||picked>=0){
  if(!isBlack){for(const row of route.xyz)for(const pt of row)if(pt.every(isNum))cloud.push(pt)}
 }
 if(hasPose)for(const p of route.pose)if(p)cloud.push(p.slice(0,3));
 ext=cloud;
}
function bbox(pts){
 const a=[Infinity,Infinity,Infinity],b=[-Infinity,-Infinity,-Infinity];
 for(const p of pts)for(let j=0;j<3;j++){if(p[j]<a[j])a[j]=p[j];if(p[j]>b[j])b[j]=p[j]}
 const origin=a.map((x,i)=>(x+b[i])/2),span=a.map((x,i)=>b[i]-x);
 return {a,b,origin,span}
}
function monoScene(c,w,h){
 const e=bbox(ext),x=e.span[0],y=e.span[1],s=Math.min((w-100)/(x||1),(h-95)/(y||1));
 const project=p=>[w/2+(p[0]-e.origin[0])*s,h/2+14-(p[1]-e.origin[1])*s];
 const step=niceStep(Math.max(x,y)/6),dx=step*s;
 for(let j=0;j<2;j++){
  const mid=project([0,0,0])[j],start=j?49:33;
  for(let i=Math.ceil((start-mid)/dx);mid+i*dx<(j?h-24:w-18);i++){
   const t=mid+i*dx;
   stroke(c,j?[[32,t],[w-16,t]]:[[t,49],[t,h-24]],i?'#29424f':'#557985',1);
   label(c,j?24:t,j?t:h-13,shortNum((j?-i:i)*step),j?'right':'center');
  }
 }
 if($('traces').checked)stroke(c,centers.map(p=>p&&project(p)),palette[picked],1.5);
 if(centers[current])dot(c,project(centers[current]),5,palette[picked],'#fff',1.6);
 $('scale').textContent='';$('state').innerHTML+='<span>向右 / 向上为正 · px</span>';
}
// 三维坐标用正交投影，世界坐标各轴等比例，拖动仅改变观察方向。
function space(){
 const {ctx:c,w,h} = canvas('world');
 $('state').innerHTML=`<span class="${hasPose&&!route.poseSource[current]?'amber':'mint'}">${stateName()}</span><span>${route.obsCount[current]} 个观测${mono?'':`　${route.xyzCount[current]} 个直接三维点`}</span>`;
 if(mono){monoScene(c,w,h);return}
 const showCam=$('cam').checked, showShape=hasPose&&$('structure').checked;
 const pts=[...ext,[0,0,0],...showCam?route.camPos:[]],box=bbox(pts);
 const [az,el]=angle, cos=Math.cos(az),sin=Math.sin(az),ce=Math.cos(el),se=Math.sin(el);
 const project=([x,y,z])=>[x*cos-y*sin,-(x*sin+y*cos)*se-z*ce];
 const edge=box.a.map((a,i)=>Math.max(.1,box.span[i]*.08));
 const low=box.a.map((a,i)=>a-edge[i]),high=box.b.map((a,i)=>a+edge[i]);
 const grid=niceStep(Math.max(.1,box.span[0],box.span[1])/8);
 const check=pts.map(project);
 for(const x of [low[0],high[0]])for(const y of [low[1],high[1]])check.push(project([x,y,0]));
 const a=check.map(p=>p[0]),b=check.map(p=>p[1]);
 const X0=Math.min(...a),X1=Math.max(...a),Y0=Math.min(...b),Y1=Math.max(...b);
 const scale=zoom*Math.min((w-96)/Math.max(.1,X1-X0),(h-89)/Math.max(.1,Y1-Y0));
 const trans=p=>{const [x,y]=project(p);return [w/2+(x-(X0+X1)/2)*scale,h/2+15+(y-(Y0+Y1)/2)*scale]};
 c.save();c.beginPath();c.rect(0,30,w,h-33);c.clip();
 const boxpath=[[low[0],low[1],0],[high[0],low[1],0],[high[0],high[1],0],[low[0],high[1],0],[low[0],low[1],0]].map(trans);
 stroke(c,boxpath,'#305262',1.2);c.fillStyle='#142b36';c.fill();
 for(let i=0;i<2;i++){
  for(let a=Math.ceil(low[i]/grid);a*grid<=high[i]+1e-7;a++){
   stroke(c,[low[1-i],high[1-i]].map(d=>trans(i?[d,grid*a,0]:[grid*a,d,0])),'#264655',1)
  }
 }
 const zero=trans([0,0,0]);
 for(let j=0;j<3;j++){
  const p=[0,0,0];p[j]=grid*1.8;
  const end=trans(p),dist=Math.hypot(end[0]-zero[0],end[1]-zero[1]);
  if(dist<7)continue;
  stroke(c,[zero,end],palette[j],1.4);
  const u=Math.atan2(end[1]-zero[1],end[0]-zero[0]);
  for(const d of [-.5,.5])stroke(c,[end,[end[0]-6*Math.cos(u+d),end[1]-6*Math.sin(u+d)]],palette[j],1.3);
  label(c,end[0]+11*Math.cos(u),end[1]+11*Math.sin(u),'XYZ'[j],'center',palette[j]);
 }
 dot(c,zero,2.9,'#e2e6e8');
 const captionBoxes=[];
 if(showCam)route.camPos.forEach((p,i)=>{
  const at=trans(p),ground=trans([p[0],p[1],0]);
  stroke(c,[at,ground],'#668795',1,[3,4]);dot(c,at,4.1,'#c0d1e0','#0c161e');
  const target=trans(box.origin);
  const a=Math.atan2(target[1]-at[1],target[0]-at[0]);
  stroke(c,[at,[at[0]+23*Math.cos(a),at[1]+23*Math.sin(a)]],'#8eafb8',1.5);
  if(at[0]<0||at[0]>w||at[1]<0||at[1]>h)return;
  // 仅调整文字排版，圆点仍标在相机投影位置。
  const caption=route.cams[i].replace('BC-PC','');
  const x=Math.max(26,Math.min(w-26,at[0]));
  const y=Array.from({length:2*Math.ceil(h/19)},(_,j)=>at[1]+((j+i)%2?1:-1)*(15+19*Math.floor(j/2)))
   .find(y=>y>=11&&y<=h-11&&!captionBoxes.some(([u,v])=>Math.abs(u-x)<48&&Math.abs(v-y)<18));
  if(y!==undefined){
   captionBoxes.push([x,y]);
   if(Math.abs(y-at[1])>17)stroke(c,[at,[x,y+Math.sign(at[1]-y)*9]],'#91b0bd',.8);
   label(c,x,y,caption,'center','#c6d9e1');
  }
 });
 if($('traces').checked){
  function path(arr,col,w){
   const path=arr.map(p=>p?trans(p):null);
   stroke(c,path,col,w);
   path.forEach((p,i)=>{if(p&&(!path[i-1]||!path[i+1]))dot(c,p,1.5,col)});
  }
  if(!hasPose&&!isBlack)for(let j=0;j<route.ids.length;j++)if(j!==picked)path(route.xyz.map(row=>row[j].every(isNum)?row[j]:null),palette[j]+'66',1);
  if(picked<0&&hasPose){
   const p=centers.map(p=>p?trans(p):null);
   p.forEach((a,i)=>{if(!a)return;let col=route.poseSource[i]===2?violet:route.poseSource[i]===3?amber:mint;
    if(i&&p[i-1])stroke(c,[p[i-1],a],col,1.55);if(i%8===0||!p[i-1])dot(c,a,1.5,col)});
  }else path(centers,picked>=0&&!isBlack?palette[picked]:mint,1.7);
 }
 if(isBlack){
  const row=frames[current];
  if(showShape&&row.h){
   for(const p of model){
    const xyz=row.h.map(t=>t[0]*p[0]+t[1]*p[1]+t[2]*p[2]+t[3]);
    dot(c,trans(xyz),1.15,'#9bbff5a6')
   }
  }
  for(const [id,x,y,z] of row.xyz)dot(c,trans([x,y,z]),id===picked?4:1.75,id===picked?amber:mint);
 }else{
  if(showShape&&route.pose[current]){
   const points=route.fit[current];
   const middle=(p,q)=>p.map((x,i)=>(x+q[i])/2);
   const a=points.map(trans),core=trans(middle(points[0],points[1])),tail=trans(middle(points[2],points[3]));
   // 只连已解出的主翼、尾翼和两翼中点。这个标记骨架没有臆造机头几何。
   [[a[0],a[1],5.6],[a[2],a[3],3.5],[core,tail,3]].forEach(([u,v,z])=>{stroke(c,[u,v],'#08161f',z+3);stroke(c,[u,v],'#c2e6ef',z)});
   a.forEach((p,j)=>dot(c,p,3.7,null,palette[j],1.5));
  }
  for(let j=0;j<route.ids.length;j++){
   const xyz=route.xyz[current][j];
   if(xyz.every(isNum))dot(c,trans(xyz),j===picked?5:3.8,palette[j],'#0c151c');
  }
 }
 if(centers[current]){
  const p=centers[current],pt=trans(p);
  stroke(c,[pt,trans([p[0],p[1],0])],'#c9dde7',1,[3,4]);
  dot(c,pt,5.5,'#132731','#f6fbff',1.9)
 }
 c.restore();
 $('scale').textContent=`网格 ${shortNum(grid)} m　${picked>=0&&!centers[current]?'本帧缺测':''}`;
}
let lineSets=[];
function prepareLines(){
 const multi=hasPose&&!mono;
 const where=multi&&picked<0?route.pose:centers;
 const primary=(mono?['右移','上移']:['X','Y','Z']).map((name,i)=>({name,values:where.map(p=>p?p[i]:null),color:palette[i]}));
 const motion2=multi?['横滚','俯仰','偏航'].map((name,i)=>({name,values:route.pose.map(p=>p?p[i+3]:null),color:palette[i]})):[{name:'观测',values:route.obsCount,color:mint},...mono?[]:[{name:'直接三维点',values:route.xyzCount,color:blue}]];
 const err=[{name:'最大',values:metric.series.map(s=>s?s[3]:null),color:amber,width:1.25},{name:'平均',values:metric.series.map(s=>s?s[2]:null),color:mint,width:1.8}];
 if(metric.ids?.[0]==='整机'){err.shift();err[0].name='单帧偏差'}
 const motionName=mono?'相对首帧位移':hasPose&&picked<0?(isBlack?'黑点构型中心':'机体原点'):'直接交会 · '+ident(route.ids[picked]);
 lineSets=mode==='motion'?[{data:primary,title:motionName,unit:mono?'px':'m'},{data:motion2,title:multi?'姿态角 · ZYX':'本帧覆盖',unit:multi?'°':'个',angles:multi}]:
 [{data:err,title:'逐帧误差',unit,ref:unit==='px'||k==='outAng'?1:k==='outPos'?10:null},{hist:true,title:'全段分布'}];
 for(const j of [0,1]){
  const g=lineSets[j],el=$('graph'+j);
  $('plotTitle'+j).textContent=g.title;
  el.setAttribute('aria-label',g.hist?'全段分布，详细区间见下方表格':g.title+'，单位'+g.unit+'，横轴为帧号，左右键逐帧查看');
  if(g.hist){
   $('plotTitle1').textContent=(k==='test'||k==='poseTest')?'留出段分布':'偏差分布';
   $('legend1').innerHTML=`<span>横轴为区间上界 · ${unit}</span><span>纵轴为观测占比</span>`;
   $('plotValue1').textContent=fmt(metric.stats[0])+' 项';
   el.onclick=null;el.style.cursor='default'
  }else{
   el.style.cursor='crosshair';
   el.onpointermove=e=>{
    const i=el._at(e.clientX);if(e.buttons===1){seek(i);return}
    tooltip(e,`<b>第 ${first+i} 帧</b><br>`+g.data.map(d=>`${text(d.name)}　${num(d.values[i],g.unit==='个'?0:3)} ${g.unit}`).join('<br>'))
   };
   el.onclick=e=>seek(el._at(e.clientX));el.onpointerleave=hideTip;
  }
 }
 $('kindnote').textContent=mode==='motion'?'横轴为帧号':mlabel(k,route.mode);
}
function graphs(full){
 if(full)prepareLines();
 for(let j=0;j<2;j++){
  const g=lineSets[j];if(g.hist){if(full)hist('graph1',metric.bins,unit,metric.stats[0]);continue}
  $('legend'+j).innerHTML=g.data.map((d,l)=>keyLabel(d.color,d.name,num(d.values[current],g.unit==='个'?0:g.unit==='°'?2:3),l?'sq':'')).join('');
  $('plotValue'+j).textContent=g.unit+(mode==='residual'&&j===0?`　${metric.series[current]?.[0]||0} 项`:'');
  lines('graph'+j,g.data,current,first,{ref:g.ref,unit:g.unit,angles:g.angles});
 }
}
function ribbon(){
 const {ctx:c,w,h}=canvas('ribbon'),rx=w/n;
 const series=metric.series;
 for(let i=0;i<n;i++){
  const x=i*rx,s=series[i];
  c.fillStyle=!s?'#304653':s[3]<=1?mint:s[3]<=3?amber:rose;
  c.fillRect(x,0,rx+.15,h);
  if(!s&&i%6===0)stroke(c,[[x,0],[x,h]],'#5b7986',.8)
 }
}
function observations(i,currentFrame){
 if(!isBlack)return route.uv[currentFrame].filter(r=>r[0]===i).map(r=>[r[1],r[2],r[3],false]);
 return frames[currentFrame].uv[i].map(r=>[r[0],r[1],r[2],r[4]]);
}
function crop(j){
 if(!mono)return [j%2*512,Math.floor(j/2)*375,512,375];
 return [[0,0,400,540],[0,35,400,156],[0,195,400,156],[0,352,400,156]][j];
}
function cross(c,x,y,r,color){
 for(let i=0;i<2;i++){
  const s=i?color:'#041017',lw=i?1.6:3.3;
  dot(c,[x,y],r,null,s,lw);
  for(const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]])stroke(c,[[x+dx*(r-2),y+dy*(r-2)],[x+dx*(r+3),y+dy*(r+3)]],s,lw)
 }
}
function drawPhoto(i,big=false){
 const el=$(big?'large':'shot'+i);
 let context;
 const [sx,sy,sw,sh]=crop(i);
 if(big){el.width=mono?800:1024;el.height=el.width*sh/sw;context={ctx:el.getContext('2d'),w:el.width,h:el.height}}
 else context=canvas(el);
 const {ctx:c,w,h}=context;
 if(!film||filmIndex!==current){
  c.fillStyle='#101c24';c.fillRect(0,0,w,h);return
 }
 const scale=big?w/sw:Math.min(w/sw,h/sh);
 const ox=(w-scale*sw)/2,oy=(h-scale*sh)/2;
 c.fillStyle='#0c161e';c.fillRect(0,0,w,h);
 c.drawImage(film,sx,sy,sw,sh,ox,oy,sw*scale,sh*scale);
 const rows=observations(mono?0:i,current).filter(t=>!mono||!i||t[0]===i-1);
 if(!big)$('info'+i).textContent=rows.length+' 点';
 if(!$('marks').checked)return;
 const convert=(x,y)=>mono?[ox+(x-329.5)*scale,oy+(y-415.5-sy)*scale]:[ox+(x+.5)*scale/8,oy+(y+.5)*scale/8];
 for(const [j,x,y,doubt] of rows){
  const [u,v]=convert(x,y);
  if(isBlack)dot(c,[u,v],j===picked?(big?5:3):big?2:1.5,j===picked?amber:doubt?rose:mint,'#06101a',.6);
  else cross(c,u,v,big?10:5.5,palette[j]);
 }
 const p=metric.series[current];
 if(p?.length>=8&&(mono?(!i||i===p[5]+1):i===p[4])){
  const [x,y]=convert(p[6],p[7]),r=big?16:10;
  c.strokeStyle='#071b1e';c.lineWidth=4;c.strokeRect(x-r,y-r,2*r,2*r);
  c.strokeStyle=amber;c.lineWidth=2;c.strokeRect(x-r,y-r,2*r,2*r);
  if(p.length===10){
   const [a,b]=convert(p[8],p[9]);
   stroke(c,[[x,y],[a,b]],'#ffced7',1.6,[4,3]);
   if(a>=0&&a<=w&&b>=0&&b<=h)dot(c,[a,b],big?5:3,null,rose,2)
  }
 }
}
function paintPhotos(){
 for(let i=0;i<4;i++)drawPhoto(i);
 if($('enlarge').open)drawPhoto(tile,true)
}
async function updatePhotos(){
 const token=++seq,i=current;
 if(filmIndex===i){paintPhotos();return}
 film=null;filmIndex=-1;
 paintPhotos();
 try{
  const im=await fetchShot(i);
  if(token!==seq||i!==current)return;
  film=im;filmIndex=i;paintPhotos()
 }catch(e){if(token===seq)$('photoNote').textContent='本帧未载入。'+e.message}
}
function details(){
 const p=metric.series[current],at=current+first;
 $('now').textContent=at;
 for(const el of document.querySelectorAll('[data-tile]')){
  const i=Number(el.dataset.tile),j=mono?0:i;
  el.classList.toggle('current',!!p&&p.length>=8&&(mono?i===p[5]+1:p[4]===i));
  $('info'+i).textContent=observations(j,current).filter(x=>!mono||!i||x[0]===i-1).length+' 点';
 }
 const machine=metric.ids?.[0]==='整机';
 $('spotKey').hidden=!p||p.length<8;
 let s=p?`<strong>${labelRow(p)}</strong>　${machine?'本帧差值':'本帧最大偏差'} <b class="amber">${num(p[3])} ${unit}</b>`:
 ((k==='test'||k==='poseTest')&&!route.test[current]?'这帧不在预留检验时段。':'当前检验在此帧无可核项。');
 if(p&&p.length>=8){
  s+=`　测量 (${num(p[6],2)}, ${num(p[7],2)}) px`;
  if(p.length===10){
   const outside=!mono&&(p[8]<0||p[8]>=4096||p[9]<0||p[9]>=3000);
   s+=`　${mono?'参考':'预测'} (${num(p[8],2)}, ${num(p[9],2)}) px${outside?'，在画面外':''}`;
  }
 }
 if(isBlack&&['hold','test','poseHold','poseTest'].includes(k))s+='　方框为单机独立认号，圆点为全机识别。';
 else if(!p||p.length<8)s+='　实拍仍显示本帧已观测到的标记。';
 $('photoNote').innerHTML=s;
 if($('linked'))$('linked').href=frameUrl(isBlack?'黑点轨迹回放.html':'历史轨迹回放.html');
 if($('outjump'))$('outjump').href='../轮廓定姿对照.html#'+at;
 document.querySelectorAll('#peaks tr[data-hit]').forEach(r=>r.classList.toggle('chosen',Number(r.dataset.hit)===current))
}
function show(i,full=false){
 current=clamp(Math.round(i),0,n-1);
 $('frame').value=current;$('number').value=current+first;
 $('seconds').textContent=num(times[current],3)+' s';
 $('prev').disabled=!current;$('next').disabled=current===n-1;
 $('ribbonlabel').textContent=metric.series[current]?`本帧最大 ${num(metric.series[current][3])} ${unit}`:'本帧不可核';
 space();graphs(full);details();updatePhotos()
}
function stop(){
 if(raf!==null)cancelAnimationFrame(raf);raf=null;
 $('play').innerHTML=playIcon;$('play').setAttribute('aria-label','播放');
}
function seek(i){if(!isNum(i))return;stop();hideTip();show(i)}
function advance(now){
 const elapsed=origin+(now-start)/1000*playspeed;
 let a=current,b=n-1;
 while(a<b){
  const h=Math.ceil((a+b)/2);if(times[h]<=elapsed)a=h;else b=h-1
 }
 if(a!==current)show(a);
 if(current===n-1){stop();return}
 raf=requestAnimationFrame(advance)
}
function toggle(){
 if(raf!==null){stop();return}
 if(current===n-1)show(0);
 start=performance.now();origin=times[current];
 $('play').innerHTML=pauseIcon;$('play').setAttribute('aria-label','暂停');
 raf=requestAnimationFrame(advance)
}
function change(m,idx){
 stop();k=m;metric=route.metrics[k];unit=P.defs[k][1];
 mode='residual';current=idx??metric.top[0]??0;
 history.replaceState(null,'','?r='+routeId(route)+'&m='+k+'&f='+(first+current));
 drawPage()
}
function jumpTop(){$('stats').scrollIntoView({block:'start'})}
function choosePoint(id,jump=false){
 picked=id;$('point').value=id;
 makeScene();stop();let i=current;
 if(jump){
  const matches=metric.series.map((s,j)=>s&&s[5]===id?j:-1).filter(j=>j>=0);
  if(matches.length)i=matches.sort((x,y)=>metric.series[y][3]-metric.series[x][3])[0];
  else {const x=centers.findIndex(Boolean);if(x>=0)i=x}
  jumpTop()
 }
 show(i,true)
}
function bind(){
 $('metric').onchange=e=>change(e.target.value);
 if($('branch'))$('branch').onchange=e=>{
  const q=branches.find(r=>routeId(r)===e.target.value);
  route=q;change(Object.hasOwn(q.metrics,k)?k:'self',current)
 };
 $('prev').onclick=()=>seek(current-1);$('next').onclick=()=>seek(current+1);
 $('play').onclick=toggle;
 $('rate').onchange=e=>{playspeed=Number(e.target.value);if(raf!==null){origin=times[current];start=performance.now()}};
 $('frame').oninput=e=>seek(e.target.valueAsNumber);
 $('number').onchange=e=>seek(isNum(e.target.valueAsNumber)?e.target.valueAsNumber-first:current);
 $('number').onkeydown=e=>{if(e.key==='Enter')e.target.blur()};
 $('peak').onclick=()=>{if(mode!=='residual'){mode='residual';drawPage()}seek(metric.top[0])};
 $('nextpeak').onclick=()=>{const ix=metric.top.indexOf(current);seek(metric.top[(ix+1)%metric.top.length]);jumpTop()};
 $('seriesTable').ontoggle=e=>{
  if(!e.target.open||$('seriesRows').childNodes.length)return;
  $('seriesRows').innerHTML=reportTable(['帧号','观测','可核','平均','最大','≤ 1 '+unit,'峰值对象'],metric.series.map((row,j)=>`<tr><td><button data-jump="${j}">${first+j}</button></td><td>${fmt(route.obsCount[j])}</td><td>${row?fmt(row[0]):'0'}</td><td>${num(row?.[2])}</td><td>${num(row?.[3])}</td><td>${row?fmt(row[1]):'—'}</td><td>${labelRow(row)}</td></tr>`),'tall')
 };
 $('csvCurrent').onclick=()=>saveTable(route.title.replaceAll(' ','_')+'_'+k+'_逐帧',[
  ['版本','指标','单位','帧号','相对秒','观测数','可核数','平均','最大','不超过1个对应单位','峰值机位或配对','峰值编号','该项实测x','该项实测y','该项预测或参考x','该项预测或参考y'],
  ...metric.series.map((s,i)=>[route.title,mlabel(k,route.mode),unit,first+i,times[i],route.obsCount[i],s?.[0]??0,s?.[2],s?.[3],s?.[1],s?cameraName(s[4]):null,s?pointName(s[5]):null,...(s?s.slice(6):[]),...Array(s?10-s.length:4).fill(null)])]);
 $('marks').onchange=paintPhotos;
 $('point').onchange=e=>choosePoint(+e.target.value);
 for(const id of ['structure','cam','traces'])if($(id))$(id).onchange=space;
 const world=$('world');
 if(!mono){
  let drag=null;
  function setView(a,b,id){angle=[a,b];view=id;document.querySelectorAll('[data-view]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.view===id)));space()}
  $('reset').onclick=()=>{zoom=1;setView(defaultAz,defaultEl,'space')};
  document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{
   const a=b.dataset.view;setView(...({space:[defaultAz,defaultEl],top:[0,Math.PI/2],side:[0,0]})[a],a)
  });
  world.onpointerdown=e=>{world.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,...angle]};
  world.onpointermove=e=>{if(drag)setView(drag[2]+(e.clientX-drag[0])*.009,clamp(drag[3]+(e.clientY-drag[1])*.008,-Math.PI/2,Math.PI/2),'space')};
  world.onlostpointercapture=()=>drag=null;
  world.onwheel=e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.32,12);space()};
 }
 document.querySelectorAll('[data-panel]').forEach(btn=>btn.onclick=()=>{
  mode=btn.dataset.panel;document.querySelectorAll('[data-panel]').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));graphs(true)
 });
 document.querySelectorAll('[data-tile]').forEach(btn=>btn.onclick=()=>{
  stop();tile=Number(btn.dataset.tile);
  $('photoTitle').textContent=pictures[tile]+'　/　第 '+(first+current)+' 帧';
  $('zoomNote').textContent=$('photoNote').textContent+'　压缩预览，标点按原图坐标等比例换算。';
  $('enlarge').showModal();drawPhoto(tile,true);
 });
 $('dismiss').onclick=()=>$('enlarge').close();
 $('enlarge').onclose=()=>$('large').getContext('2d').clearRect(0,0,$('large').width,$('large').height);
}
$('save').onclick=()=>exportRows(branches,P.v+'_误差统计');
$('version').onchange=e=>{const v=e.target.value,otherMono=['v7.4','v7.5'].includes(v);location.href='../'+v+'/误差分析.html?m='+k+(mono===otherMono?'&f='+(first+current):'')+'&view='+mode};
$('main').addEventListener('click',e=>{
 const b=e.target.closest('button');
 if(!b)return;
 if(b.dataset.select){change(b.dataset.select);jumpTop()}
 if(b.dataset.jump!=null){seek(+b.dataset.jump);jumpTop()}
 if(b.dataset.point!=null)choosePoint(+b.dataset.point,true);
 if(b.dataset.case){
  if(P.v==='v7.3'&&!route.extra)route=branches.find(z=>z.route==='boots'&&!z.extra);
  change(b.dataset.case,Number(b.dataset.f)-first);jumpTop()
 }
});
document.addEventListener('keydown',e=>{
 if($('enlarge').open||['SELECT','INPUT','TEXTAREA'].includes(e.target.tagName))return;
 if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();seek(current+(e.key==='ArrowLeft'?-1:1))}
 if(e.code==='Space'&&!['BUTTON','A','SUMMARY'].includes(e.target.tagName)){e.preventDefault();toggle()}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
let pending=false;
addEventListener('resize',()=>{if(!pending){pending=true;requestAnimationFrame(()=>{pending=false;space();ribbon();graphs(true);paintPhotos()})}});
drawPage();
if(location.hash==='#analysis')$('analysis').scrollIntoView();

})();
