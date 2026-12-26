'use strict';
(()=>{
const all=P.rows, chosen=m=>P.defs[m], title='飞机跟踪各版本误差';
const primary=r=>r.mode==='mono'?'delta':r.mode==='black'?'rigid':'self';
const statChoices={default:'各版主指标',self:'直接三维回投',hold:'留一台相机',rigid:'黑点刚体回投',test:'留段＋留机 · 直接交会',poseHold:'黑点刚体留机',poseTest:'留段＋留机 · 刚体',pair:'双机分组空间差',outPos:'轮廓双向中心差',outAng:'轮廓双向角差',delta:'单机位移差',absolute:'单机同名位置差',dist:'黑点中心位置差',ang:'黑点总旋转角差',roll:'横滚角差',pitch:'俯仰角差',yaw:'偏航角差'};
const routeName=r=>r.title+(r.v==='v8.12'?' · 未采用':'');
const list=r=>r.extra?'近帧专项':r.mode==='mono'?'单机三标记':r.mode==='black'?'纯黑点':r.v.startsWith('v7')?'白点 · 直接跟踪':'白点 · 联合定位';
let metric=Object.hasOwn(statChoices,qs.get('m'))?qs.get('m'):'default',seriesKind='mean',family='all',sortKey='version',pos=P.examples[1][2]-all.find(r=>r.v===P.examples[1][0]).first;
let left=all.find(r=>r.v==='v10.1'),right=all.find(r=>r.v==='v10.2');
const which=r=>metric==='default'?primary(r):metric;
function visible(){
 return all.filter(r=>(family==='all'||family===list(r))&&r.metrics[which(r)])
}
function grouped(){
 const map=new Map();
 for(const r of visible()){
  const tag=list(r);if(!map.has(tag))map.set(tag,[]);
  map.get(tag).push(r)
 }
 return map
}
const chartTip='横轴为图像帧号。点击曲线可同时定位两版，再点下方链接看相应画面。';
const oldTable=P.old.map(r=>`<tr><td><a href="历史摘要/${r.B}.html">${r.B}</a></td><td class="name">${text(r.C)}</td><td>${fmt(r.E==null?null:+r.E)}</td><td>${fmt(r.H==null?null:+r.H)}</td><td><small>${r.H?'未记录':'无跟踪'}</small></td>${['Q','I','J'].map(k=>`<td>${num(r[k]?+r[k]:null)}</td>`).join('')}<td>${r.H?ratio(+r.H-Number(r.R),+r.H):'—'}</td><td class="left name">${text(r.D)}</td></tr>`);
const familyOptions={all:'全部测量对象',...Object.fromEntries([...new Set(all.map(list))].map(k=>[k,k]))};
function study(){
 const entries=Object.entries(P.cameraStudy).sort(([u],[v])=>u.localeCompare(v,'en',{numeric:true}));
 const max=Math.max(...entries.flatMap(([,s])=>[s.own,s.standard]));
 const rows=entries.map(([v,s])=>{
  const r=all.find(z=>z.v===v&&!z.extra);
  const bar=(y,c)=>`<i style="display:block;background:${c};height:7px;width:${100*y/max}%;margin:3px 0"></i>`;
  return `<tr><td><a href="${durl(r,'self')}">${v}</a></td><td>${fmt(s.n)}</td><td class="amber">${num(s.own,4)}</td><td class="mint">${num(s.standard,4)}</td><td style="min-width:160px;width:38%" aria-hidden="true">${bar(s.own,amber)}${bar(s.standard,mint)}</td></tr>`;
 });
 return `<div class="splitbar"><h2>同一批点，更换标定会差多少</h2><span class="note">历史记录 · 直接回投的平均误差</span></div>
 <section class="paper">${reportTable(['版本','历史可核项','本版相机 px','统一相机 px','同一刻度，从 0 起'],rows)}
 <div class="proof"><p>每行保持历史二维观测不变。橙条用本版保存的相机参数，绿条改用 v8.2 的相机参数重新交会。后者复现了历史总表的可核数、中位数、P95、最大值和 1 像素内的数量。<a href="${P.history}">查看原版全表 ↗</a></p>
 <p>相机参数会改变回投误差。这组变化不能记作跟踪器的改进。上方独立实测从原图重新开始，两处结果分开比较。</p></div></section>`;
}
$('main').innerHTML=`<section class="lead"><div><h1>各版本误差对比</h1><p>27 版独立实测，另列 10 版历史摘要。平均值按每个可核观测等权计算，缺测不记为零。</p></div>
<div class="actions"><select aria-label="测量对象" id="family">${vals(familyOptions,family)}</select><select aria-label="选择误差指标" id="metric">${vals(statChoices,metric)}</select><a class="ghost" href="#past">早期版本</a></div></section>
<section class="paper paired" id="compare"><article>
<div class="groupbar"><div class="actions"><label><span class="mint">A</span> <select aria-label="比较版本 A" id="a"></select></label><label><span class="amber">B</span> <select aria-label="比较版本 B" id="b"></select></label></div>
${group({mean:'帧均值',peak:'帧峰值'},'mean','trace')}</div>
<div class="legend resize" id="linelegend"></div><div class="fixedcanvas"><canvas id="trace" tabindex="0" role="img" aria-label="两版随帧号变化的误差，用左右键定位。"></canvas></div><div class="keyline" id="jump"></div></article>
<article><div class="groupbar"><h3 id="comparisonHeading">差值分布</h3><span class="muted" id="unit"></span></div><div id="pairStats"></div><p id="why" class="foot"></p><div id="paired"></div></article></section>
<p class="reportline" id="help"></p>
<div class="splitbar" id="summarytop"><h2>全段统计 <small id="numberRows"></small></h2><div class="legend" id="heatLegend"></div></div>
<div id="ranking"></div><section class="paper" style="margin-top:18px"><div class="proof"><h3>平均值怎么算</h3><p>距离按每条可核记录直接相加，再除以可核数。一个时刻含多个点时，先求每帧均值再平均会改变权重。右侧色带按时间分区显示帧均值，表内数字仍按逐项计算。P95 是 95% 的偏差不超过的值。</p>
<p>像素、毫米、角度与不同观测集合分别统计。同样的轨迹在多个版本复用，跨版本合成一个总平均会重复计算，不能代表飞机的测量精度。</p></div><details><summary>核对同一点与测量条件</summary><p>白点按同一机位、帧号、编号计一次。固定编号留机与黑点独立留机的识别条件不同。三种标记的散斑起点不同。黑点构型原点与白点主翼中点定义不同。<a href="${P.history}">进入同点交集与速度对照</a>　<a href="同点轨迹叠加.html">查看同点轨迹叠加</a></p></details></section>
<div class="splitbar"><h2>大误差出在哪里</h2><span class="note">点击案例，直接查看相应算法、机位和帧</span></div>
<div class="blocks" id="cases"></div>
${study()}
<section id="past"><div class="splitbar"><h2>历史摘要 <small>v1 至 v6</small></h2><a href="${P.history}">原版全表</a></div><div class="paper">
${reportTable(['版本','范围','有效点','可核项','均值 px','中位 px','P95 px','最大 px','≤1 px','方法'],oldTable)}
<div class="proof"><p>旧版表格保存了分位数、最大差和超限数，未记录算术平均值。v2 与 v2.1 只有扫描记录。此处沿用当时的统计，不与上方重算结果混排。</p></div></div></section>`;
const cases=P.examples;
$('cases').innerHTML=cases.map(([v,m,f,t,n])=>`<article class="paper"><h3><a href="${v}/误差分析.html?m=${m}&f=${f}">${v}　帧 ${f} ↗</a></h3><p><strong>${t}</strong></p><p>${n}</p></article>`).join('');
function same(a,b){return b&&a&&b.mode===a.mode&&which(a)===which(b)&&a.n===b.n}
function matched(a,b,m){
 if(!b||a.mode!=='white'||!['self','hold'].includes(m))return '';
 const id=r=>r.v+'/'+routeId(r);
 const direct=P.pairs[id(a)+'|'+id(b)],x=(direct||P.pairs[id(b)+'|'+id(a)])[m];
 const n=`同帧、同机、同编号可核 ${fmt(x.common)} 项，参与重建的机位也相同的有 <b>${fmt(x.n)} 项</b>，覆盖 ${fmt(x.moments)} 帧。`;
 if(!x.n)return `<h3>同点复核</h3><p>${n}没有可比的平均值。</p>`;
 const [u,v,good,bad]=direct?[x.left,x.right,x.improved,x.worsened]:[x.right,x.left,x.worsened,x.improved];
 const delta=direct?x.diff:-x.diff;
 return `<div class="groupbar"><h3>同点复核</h3><button class="step" id="downloadPairs">全部配对 CSV</button></div>
 <div class="paired-values"><span class="mint">A ${num(u,4)}</span><span class="amber">B ${num(v,4)}</span><strong>B − A ${delta>0?'+':''}${num(delta,4)} px</strong></div>
 <p>${n}从 A 到 B，${fmt(good)} 项降到 1 像素以内，${fmt(bad)} 项由达标变为超过 1 像素。编号一致仍可能认错实物。</p>`;
}
function savePairs(){
 const out=[['A','B','检验','同帧同机同编号','机位也相同','共同帧数','A平均_px','B平均_px','B减A_px','A不超过1px','B不超过1px','由大于1到不超过1','由不超过1到大于1']];
 const names=Object.fromEntries(all.map(q=>[q.v+'/'+routeId(q),routeName(q)]));
 for(const [key,metrics] of Object.entries(P.pairs)){
  const [a,b]=key.split('|');
  for(const [m,x] of Object.entries(metrics))out.push([names[a],names[b],mlabel(m,'white'),x.common,x.n,x.moments,x.left,x.right,x.diff,x.leftWithin,x.rightWithin,x.improved,x.worsened]);
 }
 saveTable('白点相同机位和编号配对',out);
}
function selectRows(){
 const candidates=visible().filter(r=>r.metrics[which(r)].stats[0]);
 const pool=candidates.length?candidates:visible();
 if(!pool.includes(left))left=pool[0];
 $('compare').hidden=!left;
 if(!left){$('help').textContent='本组没有该类验证。请选择其他指标或测量对象。';return}
 const sub=pool.filter(r=>r!==left&&same(left,r));
 if(!sub.includes(right))right=sub[0]||null;
 $('a').innerHTML=vals(Object.fromEntries(pool.map(r=>[all.indexOf(r),routeName(r)])),String(all.indexOf(left)));
 $('b').innerHTML=sub.length?vals(Object.fromEntries(sub.map(r=>[all.indexOf(r),routeName(r)])),String(all.indexOf(right))):'<option>无同组版本</option>';
 $('b').disabled=!sub.length;
 const m=which(left),s=left.metrics[m],a=P.defs[m];
 if(pos>=left.n||(!s.series[pos]&&!right?.metrics[m]?.series[pos]))pos=s.peak[0]??0;
 $('help').innerHTML=`<strong>${mlabel(m,left.mode)}</strong>　${about(m,left.mode)} <span class="ink">${chartTip}</span>`;
 $('comparisonHeading').textContent=mlabel(m,left.mode)+(m==='test'||m==='poseTest'?' · 留出段':' · 全段');
 $('unit').textContent='单位 '+a[1];
 const cols=[left,right].filter(Boolean).map((r,i)=>{
  const stats=r.metrics[m].stats;
  return `<tr><td class="name"><a href="${durl(r,m)}" class="${i?'amber':'mint'}">${text(routeName(r))}</a></td><td>${fmt(stats[0])}</td><td class="${i?'amber':'mint'}">${num(stats[1])}</td><td>${num(stats[2])}</td><td>${num(stats[3])}</td><td>${num(stats[4])}</td></tr>`
 });
 $('pairStats').innerHTML=reportTable(['版本','可核','平均','中位','P95','最大'],cols,'compact')+'<div class="fixedcanvas" style="height:115px;margin-top:10px"><canvas id="bars" role="img" aria-label="两版的平均、中位和95分位比较"></canvas></div>';
 let note='';
 if(right){
  const t=right.metrics[m].stats, d=t[1]-s.stats[1];
  note=`B 减 A 的平均差为 <strong>${(d>0?'+':'')+num(d,4)} ${a[1]}</strong>。`;
  if(s.stats[0]!==t[0]||left.count!==right.count)note+='两版可用观测不同，需同时检查覆盖范围。';
  else if(m!=='self'&&m!=='hold')note+='数量相同也要检查物理编号和观测范围。';
 }else note='本指标仅有一版具备对应记录。';
 if(m==='test'||m==='poseTest')note+=' 本表只计留出的 144 个时刻。';
 $('why').innerHTML=note;
 $('paired').innerHTML=matched(left,right,m);
 if($('downloadPairs'))$('downloadPairs').onclick=savePairs;
 drawCompare()
}
function traceLabel(idx){
 if(!left)return;
 const m=which(left),unit=chosen(m)[1],at=idx+left.first;
 $('linelegend').innerHTML=`<span>第 ${at} 帧</span>`+[left,right].filter(Boolean).map((r,i)=>{
  const s=r.metrics[m].series[idx];
  return keyLabel(palette[i],i?'B':'A',s?num(s[seriesKind==='mean'?1:2])+' '+unit:'不可核',i?'rule dotted':'rule')
 }).join('');
 $('jump').innerHTML=`<span class="muted">横轴为帧号</span><div class="actions">`+[left,right].filter(Boolean).map((r,i)=>`<a href="${durl(r,m,at)}">${i?'B':'A'} · 第 ${at} 帧 ↗</a>`).join('')+'</div>';
}
function drawCompare(){
 if(!left||$('compare').hidden)return;
 const m=which(left),unit=P.defs[m][1],r=[left,right].filter(Boolean);
 const sets=r.map((x,i)=>({values:x.metrics[m].series.map(j=>j?j[seriesKind==='mean'?1:2]:null),color:palette[i],width:i?1.6:2,dash:i?[5,4]:[]}));
 lines('trace',sets,pos,left.first,{ref:unit==='px'?1:null,unit});traceLabel(pos);
 const {ctx:c,w,h}=canvas('bars');
 const high=Math.max(...r.map(x=>x.metrics[m].stats[3]||0),...r.map(x=>x.metrics[m].stats[1]||0),1e-9);
 ['平均','中位','P95'].forEach((key,j)=>{
  const y=j*37+17;
  label(c,0,y,key,'left','#bdd0db','13px Microsoft YaHei');
  r.forEach((s,i)=>{
   const v=s.metrics[m].stats[j+1];
   if(v===null)return;
   const off=y-10+12*i;
   const z=(w-125)*v/high;
   c.fillStyle=palette[i];c.fillRect(47,off,z,7);
   label(c,z+53,off+4,num(v),'left',palette[i]);
  })
 });
}
function mapcolor(v){return v==null?'#253643':v<=1?'#70c9b6':v<=3?'#89acd0':v<=10?'#f0b874':'#f58e9f'}
const legend=()=>['≤1','1–3','3–10','>10','不可核'].map((t,i)=>keyLabel(mapcolor([1,2,4,11,null][i]),t,'',i===4?'sq gap':'sq')).join('');
function drawBands(){
 for(const cv of document.querySelectorAll('.heat canvas')){
  const q=all[+cv.dataset.id],st=q.metrics[which(q)],{ctx:c,w,h}=canvas(cv);
  const cols=Math.min(q.n,Math.floor(w));
  function read(j){
   let total=0,n=0,peak=0,miss=0;
   const lo=Math.floor(j*q.n/cols),end=Math.floor((j+1)*q.n/cols);
   for(let i=lo;i<end;i++){
    const a=st.series[i];if(!a){miss++;continue}
    n+=a[0];total+=a[0]*a[1];peak=Math.max(peak,a[2])
   }
   return {mu:n?total/n:null,peak,n,miss,lo,end}
  }
  for(let i=0;i<cols;i++){
   const a=read(i),x=i*w/cols;
   c.fillStyle=mapcolor(a.mu);c.fillRect(x,0,w/cols+.2,h);
   if(a.n&&a.miss){c.fillStyle='#33424b';c.fillRect(x,h-4,w/cols+.2,4)}
   if(!a.n&&i%5===0)stroke(c,[[x,0],[x,h]],'#506570',.7)
  }
  const idx=e=>clamp(Math.floor((e.clientX-cv.getBoundingClientRect().left)/w*q.n),0,q.n-1);
  cv.onpointermove=e=>{const i=idx(e),a=read(clamp(Math.floor(i*cols/q.n),0,cols-1));tooltip(e,`<b>${text(q.title)}　帧 ${q.first+a.lo}–${q.first+a.end-1}</b><br>可核 ${fmt(a.n)} 项　不可核 ${a.miss} 帧<br>均值 ${num(a.mu)}　峰值 ${num(a.n?a.peak:null)} ${P.defs[which(q)][1]}<br>点击查看第 ${q.first+i} 帧`)};
  cv.onpointerleave=hideTip;
  cv.onclick=e=>location.href=durl(q,which(q),q.first+idx(e));
 }
}
function showRank(){
 const sections=grouped();let table=[];
 const sortFields={version:'版本 / 路线',n:'可核项',mean:'平均误差',med:'中位',high:'P95',max:'最大',good:'≤1',coverage:'观测数'};
 const stvalue=(q,k)=>{
  const a=q.metrics[which(q)].stats;
  const val={n:a[0],mean:a[1],med:a[2],high:a[3],max:a[4],good:a[0]?a[5]/a[0]:null,coverage:q.count}[k];
  return val??Infinity
 };
 for(const [name,group] of sections){
  const first=group[0],key=which(first),unit=P.defs[key][1];
  if(sortKey!=='version')group.sort((a,b)=>{
   const x=stvalue(a,sortKey),y=stvalue(b,sortKey);
   return (['good','n','coverage'].includes(sortKey)?(x===Infinity?1:y===Infinity?-1:y-x):x-y)||all.indexOf(a)-all.indexOf(b)
  });
  const top=Math.max(...group.map(r=>r.metrics[key].stats[1]||0),1e-9);
  table.push(`<tr class="sep"><td colspan="10"><b>${name} · ${mlabel(key,first.mode)} / ${unit}</b>${name==='近帧专项'?'起点覆盖专项，不计入正式版本。':first.mode==='black'&&key==='test'?'只看留出 144 个时刻。':key==='pair'?'每个四机同号点最多比较三种分组。':first.mode==='mono'?'414–2432 帧，固定单机无独立深度。':'135–870 帧，四机同步时刻。'}</td></tr>`);
  for(const r of group){
   const id=all.indexOf(r),a=r.metrics[key],s=a.stats,idx=a.peak[0],n=s[0],url=durl(r,key);
   table.push(`<tr data-n="${id}" class="${r===left?'chosen':''}"><td><a href="${url}">${text(routeName(r))}</a></td><td>${fmt(r.count)}</td><td title="可核 / 对应分母">${fmt(n)} <small>/ ${fmt(a.expected)}</small></td>
   <td class="coeff number"><i style="width:${100*(s[1]||0)/top}%"></i><span>${num(s[1])}</span></td>
   <td>${num(s[2])}</td><td>${num(s[3])}</td><td>${isNum(idx)?`<a class="amber" href="${durl(r,key,r.first+idx)}" title="查看第 ${idx+r.first} 帧">${num(s[4])}</a>`:'—'}</td><td>${ratio(s[5],n)}</td>
   <td class="heat"><canvas data-id="${id}" role="img" aria-label="${text(r.title)} 的帧平均误差时间带，图中缺口无可核项"></canvas></td>
   <td><button data-pair="${id}" ${!n?'disabled':''}>${n?'对比':'无可核'}</button></td></tr>`)
  }
 }
 const sort=k=>`<button data-sort="${k}" aria-pressed="${sortKey===k}">${sortFields[k]}${sortKey===k?(k==='version'?'':(['n','coverage','good'].includes(k)?' ↓':' ↑')):''}</button>`;
 $('ranking').innerHTML=table.length?`<div class="paper"><div class="scroll"><table class="compact"><thead><tr>${['version','coverage','n','mean','med','high','max','good'].map(k=>'<th>'+sort(k)+'</th>').join('')}<th class="left">帧均值随时间变化</th><th>选择 A</th></tr></thead><tbody>${table.join('')}</tbody></table></div><div class="proof"><p>平均列的条形从零起，按各组最大均值定标。色带每一列表示一个时间区间，按观测数加权，底边深色表示区间内含不可核帧。点击版本或最大值可看具体帧。</p><p>观测数为主结果的记录数。可核分母按当前检验对象确定，不能把观测数当成正确率。没有配对、留机或跟踪条件的记录单独保留。</p></div></div>`:'<div class="paper proof">本组没有这个指标，请切换测量对象。</div>';
 $('heatLegend').innerHTML=legend();
 $('numberRows').textContent=`${new Set(visible().map(x=>x.v)).size} 版 · ${visible().length} 条记录`;
 drawBands();
}
$('ranking').onclick=e=>{
 const s=e.target.closest('[data-sort]'),r=e.target.closest('[data-pair]');
 if(s){sortKey=s.dataset.sort;showRank()}
 if(r){left=all[+r.dataset.pair];selectRows();showRank();$('compare').scrollIntoView({block:'start'})}
};
function refresh(){selectRows();showRank()}
$('metric').onchange=e=>{metric=e.target.value;family='all';$('family').value=family;refresh()};
$('family').onchange=e=>{family=e.target.value;if(!visible().length){metric='default';$('metric').value=metric}refresh()};
$('a').onchange=e=>{left=all[Number(e.target.value)];refresh()};
$('b').onchange=e=>{right=all[Number(e.target.value)];selectRows()};
$('trace').onpointermove=e=>{
 if(!left)return;const i=$('trace')._at(e.clientX),m=which(left);
 tooltip(e,`<b>第 ${i+left.first} 帧 · ${P.defs[m][1]}</b>`+[left,right].filter(Boolean).map(r=>{const a=r.metrics[m].series[i];return `<br>${text(routeName(r))}　${a?num(a[seriesKind==='mean'?1:2])+' / '+fmt(a[0])+' 项':'不可核'}`}).join(''))
};
$('trace').onpointerleave=hideTip;
$('trace').onclick=e=>{pos=$('trace')._at(e.clientX);drawCompare()};
$('trace').onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();pos=clamp(pos+(e.key==='ArrowRight'?1:-1),0,left.n-1);drawCompare()}};
document.querySelectorAll('[data-trace]').forEach(b=>b.onclick=()=>{seriesKind=b.dataset.trace;document.querySelectorAll('[data-trace]').forEach(z=>z.setAttribute('aria-pressed',String(z===b)));drawCompare()});
$('save').onclick=()=>exportRows(all,title);
window.addEventListener('resize',()=>{drawCompare();drawBands()});
refresh();
if(location.hash==='#past')$('past').scrollIntoView()
})();
