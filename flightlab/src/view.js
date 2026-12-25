
function cross(c,x,y,col,r){
 for(const [color,s] of [['#080c12',3.5],[col,1.6]]){
  point(c,[x,y],r,null,color,s);
  for(let j=0;j<4;j++){let u=Math.cos(j*Math.PI/2),v=Math.sin(j*Math.PI/2);path(c,[[x+u*(r-2),y+v*(r-2)],[x+u*(r+4),y+v*(r+4)]],color,s)}
 }
 point(c,[x,y],.9,'#fff')
}
function photo(c,k,big=false){
 const el=c.canvas;
 c.clearRect(0,0,el.width,el.height);c.drawImage(picture,...(air?[k%2*512,Math.floor(k/2)*375,512,375]:[0,k===0?0:k===1?35:k===2?195:352,400,k===0?540:156]),0,0,el.width,el.height);
 if(!$('showpoints').checked)return;
 if(air){
  const u=el.width/4096;
  data.xy[index][k].forEach((p,j)=>{if(!p)return;const a=(p[0]+.5)*u,b=(p[1]+.5)*u;cross(c,a,b,mcols[j],big?12:8)})
 }else{
  const s=el.width/400;
  for(let j=0;j<3;j++){
   if(k!==0&&k!==j+1)continue;
   const p=data.xy[index][j];cross(c,(p[0]-329.5)*s,(p[1]-415.5-[0,35,195,352][k])*s,rgb[j],9)
  }
 }
}
function tiles(){
 if(!picture)return;
 for(let k=0;k<4;k++)photo($('shot'+k).getContext('2d'),k);
 if(!air&&mode==='capture')drawScene()
}
function updatePhoto(){
 const seq=++picSeq,kind=air?'a':'b',id=index,name=kind+String(id).padStart(4,'0');
 picture=null;
 for(let k=0;k<4;k++){
  const el=$('shot'+k),ctx=el.getContext('2d');
  ctx.clearRect(0,0,el.width,el.height)
 }
 const img=cache.get(name)||new Image();
 function done(){if(seq===picSeq){picture=img;tiles()}}
 if(img.complete&&img.naturalWidth){done();return}
 img.onload=done;
 img.onerror=()=>{if(seq===picSeq)$text('caption','未读到这一帧实拍。请检查完整回放文件或 media 文件夹。')};
 img.src=M?'data:'+M.mime+';base64,'+M[kind][id]:'media/'+name+'.jpg';
 cache.set(name,img);
 if(cache.size>30)cache.delete(cache.keys().next().value)
}
function sketch(){
 $('plates').innerHTML='';
 $('plates').classList.toggle('strip',!air);
 for(let k=0;k<4;k++){
   const b=document.createElement('button');b.className='tile';b.title='放大实拍';
   let name=air?D.names[k]:['靶面全景',...marks][k];
   b.innerHTML='<canvas id="shot'+k+'" width="'+(air?512:400)+'" height="'+(air?375:k===0?540:156)+'" aria-label="'+name+'"></canvas><div class="meta"><b>'+name+'</b><span id="count'+k+'"></span></div>';
   b.onclick=()=>{stop();enlarge(k)};
   $('plates').appendChild(b)
 }
}
function modal(title,body,asImage=false){
 stop();$('modal').classList.toggle('image',asImage);
 $text('modTitle',title);$('modBody').innerHTML=body;
 $('modal').showModal()
}
function enlarge(k){
 if(!picture)return;
 const name=air?D.names[k]:['靶面全景',...marks][k],num=data.start+index;
 modal(name+' · 第 '+num+' 帧','<canvas id="enlarge"></canvas><p class="note" id="rawtime"></p>',true);
 const v=$('enlarge');v.width=$('shot'+k).width*2;v.height=$('shot'+k).height*2;photo(v.getContext('2d'),k,true);
 $text('rawtime',(air?'设备时间戳 '+data.stamp[index][k]+'  ·  相机 '+D.names[k]:'原图 '+data.stamp[index])+'  ·  采集后 '+fmt(data.t[index],6)+' 秒')
}
function displayTable(id,headers,rows){
 $(id).innerHTML='<thead><tr>'+headers.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td'+(v==='—'?' class="null"':'')+'>'+v+'</td>').join('')+'</tr>').join('')+'</tbody>'
}
function rowDetails(){
 if(air){
   const list=data.xy[index];
   displayTable('measurements',['标记点','相机数','直接 X / m','直接 Y / m','直接 Z / m','刚体 X / m','刚体 Y / m','刚体 Z / m','最大重投影 / px'],labels.map((v,k)=>[dot(mcols[k])+v,list.filter(x=>x[k]).length,...[0,1,2].map(j=>fmt(at(data.tri[index][k],j),4)),...[0,1,2].map(j=>fmt(at(data.fit[index][k],j),4)),fmt(at(data.err[index],k),3)]));
   for(let k=0;k<4;k++)$text('count'+k,list[k].filter(Boolean).length+' / 4 点');
   $text('precision','尺度以首对相机基线不变为前提');
   $text('caption',data.outline[index]?'紫色时段的姿态取自可见的机体边缘。刚体坐标由姿态换算，白点的直接测量单独列出。':'彩环标出各相机实际识别的点。点击实拍放大并查看设备时间戳。轨迹断开处未给出姿态。')
 }else{
   displayTable('measurements',['图案','原图 x / px','原图 y / px','右移 / px','上移 / px','平面 X / 格','平面 Y / 格','独立 Z','参考偏差 / px'],marks.map((v,k)=>[dot(rgb[k])+v,...data.xy[index][k].map(x=>fmt(x,3)),fmt(vars[0][index][k]),fmt(vars[1][index][k]),...data.plane[index][k].slice(0,2).map(x=>fmt(x,4)),'未测得',fmt(data.err[index][k],4)]));
   $text('count0','原图局部');for(let k=1;k<4;k++)$text('count'+k,fmt(data.err[index][k-1],3)+' px');
   $text('precision','平面假设下 Z 固定为 0，独立深度未知');
   $text('caption','角点、圆心和散斑指定点在同一张原图。局部图标注与 MAT 参考的距离。采集时间来自原始文件名 '+data.stamp[index]+'。')
 }
}
function checks(){
 if(air){
   const q=data.q,keys=['v5_all','v4_all','v1_semi_all','v1_contour_all','v5_holdout','v4_holdout'];
   const heads=['四点 · v5','右翼 · v4','右翼 · v1 半人工模型点','右翼 · v1 原图轮廓中心','留出四点 · v5','留出右翼 · v4'];
   displayTable('checks',['对照范围','历史有效点','当前有效点','点数比例','相同帧与点','保留率','≤ 1 px','中位 / px','P95 / px','最大 / px'],keys.map((key,i)=>{const z=q[key];return [heads[i],num(z.reference),num(z.accepted),pct(z.count_ratio),num(z.overlap),pct(z.retained_fraction),num(z.within_1),fmt(z.median_px),fmt(z.p95_px),fmt(z.maximum_px)]}));
   $text('scope','按相机、帧号、物理身份逐一对应');
   $('acceptNote').innerHTML='点数比例用当前总数除以历史有效数。保留率只计算历史点在相同位置索引的重合数。旧算法参与训练，表内差值不能代替独立物理真值。v1 模型点与轮廓中心取自相同记录。<br><strong>'+data.warning+'</strong>'
 }else{
   displayTable('checks',['图案','历史有效点','当前有效点','保留率','≤ 1 px','中位 / px','P95 / px','最大 / px','位移 RMSE / px'],marks.map((name,i)=>{let q=data.q[name],z=q.absolute_px;return [name,num(data.t.length),num(z.valid),pct(z.valid/data.t.length),num(z.within_1),fmt(z.median,4),fmt(z.p95,4),fmt(z.maximum,4),fmt(q.displacement_px.rmse,4)]}));
   $text('scope','按原始帧序与三个 MAT 文件比较');
   $text('acceptNote','棋盘角点原参考坐标从一基换算为零基。圆环和散斑沿用零基。位移误差由当前坐标与参考坐标分别减去各自首帧，再计算两组位移之差。')
 }
}
function frame(i,force=false){
 i=clamp(Math.round(i),0,data.t.length-1);
 if(!Number.isFinite(i)||(!force&&i===index))return;
 const changed=force||index!==i;
 index=i;lastIndex[air?0:1]=i;$('seek').value=i;$('frame').value=data.start+i;
 $text('ts',fmt(data.t[i],3)+' s');
 if(air){
  const n=data.views[i],k=data.xy[i].flat().filter(Boolean).length,ok=!!data.center[i];
  $('status').className=ok?'tag':'tag miss';
  $('status').innerHTML=data.outline[i]&&ok?'<em style="color:'+violet+'">'+data.edgeViews[i]+' 机轮廓</em> '+k+' 个白点':ok?'<em>'+(n>1?n+' 机联合拟合':'单机已知构型')+'</em> '+k+' 个图像点':(k?'有 '+k+' 个图像点 · 姿态未定':'无可靠姿态');
  $text('scale','网格 0.5 m');
 }else{
  $('status').className='tag';$('status').innerHTML='<em>单机实测</em> 3 / 3 点';
  $text('scale',mode==='capture'?'400 × 540 px':'网格 0.5 格')
 }
 if(changed){rowDetails();updatePhoto()}
 graph(0);graph(1);drawScene()
}
function setView(v){
 mode=v;shift=1;
 angles=v==='top'?[0,Math.PI/2]:v==='side'?[0,0]:v==='plane'?[0,Math.PI/2]:[1.08,.54];
 $('view').querySelectorAll('button').forEach(b=>btn(b,b.dataset.view===v));
 frame(index,true)
}
function selection(){
 const d=D.air;
 if($('outline').checked||!d.outline.some(Boolean))return d;
 const v={...d,poses:d.poses-d.outline.filter(Boolean).length};
 for(const key of ['center','R','euler'])v[key]=d[key].map((a,i)=>d.outline[i]?null:a);
 v.fit=d.fit.map((a,i)=>d.outline[i]?[null,null,null,null]:a);
 v.outline=d.outline.map(()=>false);
 return v
}
$('outline').addEventListener('change',()=>{if(air)selectData(true)});
function selectData(useAir){
 stop();air=useAir;data=air?selection():D.board;index=lastIndex[air?0:1];
 btn($('airTab'),air);btn($('boardTab'),!air);
 $text('title',air?'飞机轨迹与姿态':'三种标记点运动');
 $text('sub',air?num(data.t.length*4)+' 张原图　·　'+num(data.count)+' 个实测点　·　'+data.poses+' / '+data.t.length+' 帧姿态':num(data.t.length)+' 张原图　·　'+num(data.t.length*3)+' 个实测点　·　单相机');
 $text('sceneLabel',air?'地面世界坐标系':'靶面坐标');
 $('view').innerHTML=(air?[['space','三维'],['top','俯视'],['side','侧视']]:[['plane','平面'],['capture','实拍']]).map(([k,l])=>'<button data-view="'+k+'">'+l+'</button>').join('');
 $('outlineToggle').hidden=!air||!D.air.outline.some(Boolean);
 $('camToggle').hidden=!air;$('cams').checked=false;
 $('trackKey').innerHTML=air?'<span><i class="segment" style="--color:'+cyan+'"></i>多机</span><span>'+dot(orange)+'单机</span>'+(data.outline?.some(Boolean)?'<span>'+dot(violet)+'轮廓</span>' :''):'<span>单位为首帧棋盘格边长</span>';
 $('pointKey').innerHTML=(air?labels:marks).map((v,k)=>'<span>'+dot(mcols[k])+v+'</span>').join('');
 $text('evTitle',air?'同步实拍':'标记点实拍');$text('detailTitle',air?'当前帧空间测量':'当前帧位置与位移');
 const headings=air?['主翼中点位置','飞机姿态角']:['水平位移 · 向右为正','竖直位移 · 向上为正'];
 const names=air?[['X','Y','Z'],['横滚','俯仰','偏航']]:[marks,marks];
 vars=air?[data.center,data.euler]:[0,1].map(k=>data.xy.map(e=>e.map((p,j)=>(p[k]-data.xy[0][j][k])*(k?-1:1))));
 extent=vars.map(limits);
 shown=[[true,true,true],[true,true,true]];
 for(let i=0;i<2;i++){
  $text('n'+i,headings[i]);$text('unit'+i,air?(i===0?'m · 估计尺度':'° · ZYX'):'px');
  $('l'+i).innerHTML=names[i].map((n,j)=>'<button type="button" style="--color:'+rgb[j]+'" data-chan="'+j+'" aria-pressed="true">'+dot(rgb[j])+n+'<b id="val'+i+j+'"></b></button>').join('')
 }
 $('seek').max=data.t.length-1;$('frame').min=data.start;$('frame').max=data.start+data.t.length-1;
 $text('first','0.000 s');$text('last',fmt(data.t.at(-1))+' s');
 $text('foot',(air?data.version+'　·　'+(data.tracker===data.version?'':data.tracker+' ')+'白点识别 ':data.version+'　·　处理 ')+fmt(data.seconds,2)+' s　·　'+fmt(data.fps,1)+' 张/秒　·　采集与处理时间分列');
 sketch();checks();ribbon();setView(air?'space':'plane')
}

function stop(){
 playing=false;cancelAnimationFrame(request);
 $('play').innerHTML='<svg viewBox="0 0 20 20"><path d="m6 3 12 7-12 7z"/></svg>';
 $('play').setAttribute('aria-label','播放')
}
function play(){
 if(playing){stop();return}
 if(index===data.t.length-1)frame(0);
 playing=true;referenceTime=performance.now();origin=data.t[index];
 $('play').innerHTML='<svg viewBox="0 0 20 20"><path d="M5 4h4v12H5zm7 0h4v12h-4z"/></svg>';
 $('play').setAttribute('aria-label','暂停');
 const step=tm=>{
  if(!playing)return;
  const t=origin+(tm-referenceTime)*Number($('rate').value)/1000;
  let n=index;
  while(n+1<data.t.length&&data.t[n+1]<=t)n++;
  frame(n);
  if(n===data.t.length-1){stop();return}
  request=requestAnimationFrame(step)
 };
 request=requestAnimationFrame(step)
}
function explain(){
 const notes=air?[
 ['原点与方向','地面胶带内框中心是原点。X 沿内框从第一个角到第二个角，Z 竖直向上，Y 由右手规则确定。位置指两主翼白点的中点。取首对相机历史间距 '+fmt(data.baseline,5)+' m 作为比例尺，米制读数依赖该间距未变。'],
 ['姿态','机体轴分别朝机头、右翼和机腹。相对世界系的 X、−Y、−Z 使用 ZYX 顺序。正横滚为右翼下沉，正俯仰为机头抬起，正偏航转向世界的 −Y。曲线在缺测和角度跨过 ±180° 时断开。'],
 ['轨迹颜色','蓝绿色是多机白点拟合，橙色是单机已知构型定位，紫色是机体边线测量，灰色为缺测。空心圈是至少两台相机拍到的白点。示意机身按姿态转动。开关只控制显示，导出始终保留全部来源。'],
 ['交互','拖动旋转，滚轮缩放。单击图例可以隐藏分量。进度条按帧排列，曲线横轴和播放采用真实相对时间。初步识别后跨帧核验身份，记录的是离线处理速度。']
 ]:[
 ['位移和坐标','原图从左上角开始计数，下方为正。位移图向右、向上分别为正，均相对各自第一帧。首帧棋盘角点为平面原点，X 朝右，Y 朝上，单位为首帧棋盘的一格。'],
 ['深度限制','一个固定相机只拍到一个滑动靶面。假定平行于像面运动，才可将坐标投影到 Z = 0。这里没有独立测得的 Z，也没有可以换算为米的尺寸标尺。'],
 ['采样','帧号 414–2432，从原图文件名读取毫秒时间。采集间隔不恒定，播放和曲线按实际采集时间。三个图案的运动相近时，曲线会重叠，可以单击图例分别查看。']
 ];
 modal('坐标与读图说明',notes.map(([h,t])=>'<h3>'+h+'</h3><p>'+t+'</p>').join(''))
}
async function download(file){
 const a=document.createElement('a');
 const b=Uint8Array.from(atob(file.gz),x=>x.charCodeAt(0));
 const stream=new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'));
 const blob=await new Response(stream).blob();
 if(blob.size!==file.length)throw new Error('文件长度不一致');
 const u=URL.createObjectURL(blob);a.href=u;a.download=file.name;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),30000)
}
function saveMenu(){
 const files=air?F.a:F.b;
 modal('导出数据',files.map((file,i)=>'<button data-id="'+i+'"><span>'+file.name+'</span><span>'+Math.ceil(file.length/1024)+' KB　↓</span></button>').join('')+'<p class="note" id="dlstate">保存全部来源和原始精度，空白表示缺测。时间戳请以文本或 64 位整数读入。</p>');
 $('modBody').querySelectorAll('button').forEach(b=>b.onclick=async()=>{
  const file=files[Number(b.dataset.id)];
  try{await download(file);$text('dlstate','已请求下载 '+file.name)}
  catch(e){$text('dlstate','导出失败，'+e.message)}
 })
}
$('airTab').onclick=()=>{if(!air)selectData(true)};
$('boardTab').onclick=()=>{if(air)selectData(false)};
$('help').onclick=explain;$('save').onclick=saveMenu;
$('close').onclick=()=>$('modal').close();
$('play').onclick=play;
$('prev').onclick=()=>{stop();frame(index-1)};$('next').onclick=()=>{stop();frame(index+1)};
$('rate').onchange=()=>{if(playing){stop();play()}};
$('seek').oninput=e=>{stop();frame(Number(e.target.value))};
$('frame').onchange=e=>{stop();let n=Number(e.target.value)-data.start;frame(Number.isFinite(n)?n:index,true)};
$('frame').onkeydown=e=>{if(e.key==='Enter')e.currentTarget.blur()};
$('view').onclick=e=>{if(e.target.dataset.view)setView(e.target.dataset.view)};
$('reset').onclick=()=>setView(air?'space':'plane');
$('cams').onchange=drawScene;$('traces').onchange=drawScene;
$('showpoints').onchange=()=>{tiles();drawScene()};
let drag;
$('stage').onpointerdown=e=>{
 if(!air||e.button!==0)return;
 e.currentTarget.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,...angles]
};
$('stage').onpointermove=e=>{
 if(!drag)return;
 angles=[drag[2]+(e.clientX-drag[0])*.009,clamp(drag[3]+(e.clientY-drag[1])*.009,-1.56,Math.PI/2)];
 mode='space';$('view').querySelectorAll('button').forEach(b=>btn(b,b.dataset.view==='space'));drawScene()
};
$('stage').onlostpointercapture=()=>{drag=null};
$('stage').addEventListener('wheel',e=>{
 if(!air)return;
 e.preventDefault();shift=clamp(shift*Math.exp(-e.deltaY*.001),.55,4);drawScene()
},{passive:false});
for(let j=0;j<2;j++){
 $('l'+j).onclick=e=>{const b=e.target.closest('button');if(!b)return;const k=+b.dataset.chan;shown[j][k]=!shown[j][k];btn(b,shown[j][k]);graph(j)};
 const seek=e=>{
  const [l,r]=chartAreas[j],box=e.currentTarget.getBoundingClientRect();
  const v=clamp((e.clientX-box.left-l)/(r-l),0,1);
  frame(nearest(data.t,v*data.t.at(-1)))
 };
 $('c'+j).onpointerdown=e=>{stop();e.currentTarget.setPointerCapture(e.pointerId);seek(e)};
 $('c'+j).onpointermove=e=>{if(e.currentTarget.hasPointerCapture(e.pointerId))seek(e)}
}
document.addEventListener('keydown',e=>{
 if($('modal').open||['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){stop();e.preventDefault();frame(index+(e.key==='ArrowRight'?1:-1))}
 else if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();play()}
});
window.addEventListener('resize',()=>{graph(0);graph(1);drawScene();ribbon()});
selectData(true);
