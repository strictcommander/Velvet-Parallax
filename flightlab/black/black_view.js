'use strict'
// 回放仅显示归档测量。时间切换不计算平滑值，也不为未解帧生成位姿。
const rec = JSON.parse(document.getElementById('records').textContent)
const $ = s => document.getElementById(s)
const ink = '#17354a', teal = '#036d6e', accent = '#ab4c28', grid = '#d4e2e8', sea = '#24739c'
const rows = rec.rows, n = rows.length, K = rec.ids.length
const cameras = rec.cameras.map((name, i) => {
  const box = document.createElement('figure')
  const cap = document.createElement('figcaption')
  const stat = document.createElement('span')
  const canvas = document.createElement('canvas')
  cap.append(name, stat)
  box.append(cap, canvas)
  $('cameras').append(box)
  canvas.setAttribute('aria-label',name+' 实测黑点')
  canvas.onclick = ev => {
    const r = canvas.getBoundingClientRect()
    const scores = rows[index].uv[i].map(([k,x,y]) =>
      [Math.hypot(x*r.width/rec.size[0]-ev.clientX+r.left, y*r.height/rec.size[1]-ev.clientY+r.top), k])
    scores.sort((a,b)=>a[0]-b[0])
    if(scores.length && scores[0][0]<16){$('track').value=String(scores[0][1]); updateTrack()}
  }
  return {canvas,stat}
})
const readouts = ['X','横滚','Y','俯仰','Z','偏航'].map((a,i) => {
  const div=document.createElement('div'), name=document.createElement('span'), out=document.createElement('strong')
  name.textContent=a+' '+(i%2?'°':rec.unit)
  div.className='metric'
  div.append(name,out)
  $('values').append(div)
  return out
})
$('definition').textContent=rec.definition
$('scope').textContent=rec.scope
$('progress').textContent='位姿有解 '+rows.filter(a=>a.h).length+' / '+n
$('seek').min=rows[0].frame
$('seek').max=rows[n-1].frame
$('slide').max=n-1
$('track').add(new Option('结构原点', '-1'))
rec.ids.forEach((s,k)=>$('track').add(new Option('黑点 '+s,k)))
const sub=(x,y)=>x.map((a,i)=>a-y[i])
const add=(x,y)=>x.map((a,i)=>a+y[i])
const mul=(x,t)=>x.map(a=>a*t)
const norm=x=>Math.hypot(...x)
const dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0)
const point=(h,b)=>h.map(a=>dot(b,a)+a[3])
const origin=a=>a.h?a.h.map(r=>r[3]):null
function at(a,k) {
  if(k<0)return origin(a)
  const p=a.xyz.find(q=>q[0]===k)
  return p?p.slice(1):null
}
let index=0, active=-1, tick=null, initial=0, offset=0
let theta=.72, phi=.48, zoom=1, drag=null, trajectory=[]
let counts=rows.map(a=>a.uv.reduce((s,b)=>s+b.length,0))
const maximum=Math.max(1,...counts)
const extents=rows.map(origin).filter(Boolean)
for(const row of rows)for(const p of row.xyz)extents.push(p.slice(1))
function bounds(list){
  if(!list.length)return {mid:[0,0,0],range:1}
  const lo=list[0].slice(),hi=list[0].slice()
  for(const p of list)for(let j=0;j<3;j++){lo[j]=Math.min(lo[j],p[j]);hi[j]=Math.max(hi[j],p[j])}
  return {mid:mul(add(lo,hi),.5),range:norm(sub(hi,lo))||1}
}
const all=bounds(extents), model=bounds(rec.body)
function surface(canvas){
  const rect=canvas.getBoundingClientRect()
  const ratio=Math.min(2,window.devicePixelRatio||1), w=rect.width,h=rect.height
  const W=Math.round(w*ratio), H=Math.round(h*ratio)
  if(canvas.width!==W || canvas.height!==H){canvas.width=W;canvas.height=H}
  const c=canvas.getContext('2d')
  c.setTransform(ratio,0,0,ratio,0,0)
  c.clearRect(0,0,w,h)
  c.lineJoin='round';c.lineCap='round'
  c.font='12px "Segoe UI","Microsoft YaHei UI",sans-serif'
  return {c,w,h}
}
function line(c,p,q,tint,width=1){
  c.beginPath()
  c.moveTo(...p);c.lineTo(...q);c.strokeStyle=tint;c.lineWidth=width;c.stroke()
}
function disk(c,p,d,tint,solid=true){
  c.beginPath();c.arc(...p,d,0,2*Math.PI)
  if(solid){c.fillStyle=tint;c.fill()}else{c.lineWidth=1.4;c.strokeStyle=tint;c.stroke()}
}
function message(c,w,h,s){
  c.fillStyle='#4c697a';c.textAlign='center';c.fillText(s,w/2,h/2);c.textAlign='left'
}
function basis(a=theta,p=phi){
  const ca=Math.cos(a),sa=Math.sin(a),cp=Math.cos(p),sp=Math.sin(p)
  return [[ca,sa,0],[sa*sp,-ca*sp,-cp]]
}
function axis(c,uv,O,len,R,label){
  const p=uv(O)
  const tints=['#a34831','#00796b','#2469a1']
  R.forEach((r,k)=>{
    const q=uv(add(O,mul(r,len)))
    line(c,p,q,tints[k],2)
    if(Math.hypot(q[0]-p[0],q[1]-p[1])>9){
      c.fillStyle=tints[k];c.fillText(label[k],q[0]+3,q[1]-3)
    }
  })
}
const unit=[[1,0,0],[0,1,0],[0,0,1]]
function plot(canvas,detail){
  const {c,w,h}=surface(canvas)
  if(w<2||h<2)return
  const a=rows[index]
  if(!extents.length){message(c,w,h,'没有可显示的三维观测');return}
  if(detail&&!a.h&&!a.xyz.length){message(c,w,h,'本帧无三维实测');return}
  const b=basis()
  const center=detail?(a.h?point(a.h,model.mid):bounds(a.xyz.map(p=>p.slice(1))).mid):all.mid
  const range=detail?model.range:all.range
  const scale=detail ? .84*Math.min(w,h)/range : .81*zoom*Math.min(w,h)/range
  const uv=x=>{
    const d=sub(x,center)
    return [w/2+dot(d,b[0])*scale,h/2+dot(d,b[1])*scale]
  }
  if(!detail){
    const q=range/2
    const bottom=[center[0],center[1],center[2]-q]
    const tile=q/5
    for(let k=-5;k<=5;k++) {
      for(let m=0;m<2;m++) {
        let p=bottom.slice(),r=bottom.slice()
        p[m]+=tile*k;r[m]+=tile*k;p[1-m]-=q;r[1-m]+=q
        line(c,uv(p),uv(r),grid)
      }
    }
    for(let i=1;i<n;i++){
      const p=trajectory[i-1],r=trajectory[i]
      if(p&&r&&rows[i].frame===rows[i-1].frame+1)
        line(c,uv(p),uv(r),i<=index?sea:'#a1bac9',i<=index?2.2:1.4)
    }
    for(let i=0;i<n;i++){
      const pt=trajectory[i]
      if(pt&&(!trajectory[i-1]||!trajectory[i+1]))disk(c,uv(pt),2.5,i<=index?sea:'#89a7b6')
    }
    const corner=[56,h-49]
    axis(c,x=>[corner[0]+dot(b[0],x)*30,corner[1]+dot(b[1],x)*30],[0,0,0],1,unit,'XYZ')
    const p10=Math.pow(10,Math.floor(Math.log10(Math.min(w/5,110)/scale)))
    const bar=[5,2,1].map(k=>k*p10).find(t=>t*scale<=Math.min(w/5,110))
    if(bar){
      const end=w-24,start=end-bar*scale
      line(c,[start,h-25],[end,h-25],ink,1.7)
      for(const x of [start,end])line(c,[x,h-29],[x,h-21],ink)
      c.textAlign='right';c.fillStyle=ink;c.fillText(Number(bar.toPrecision(4))+' '+rec.unit,end,h-34);c.textAlign='left'
    }
  }
  if(a.h){
    const R=unit.map(p=>a.h.map(r=>dot(p,r)))
    axis(c,uv,origin(a),model.range*.26,R,['x','y','z'])
    for(let k=0;k<K;k++){
      const p=uv(point(a.h,rec.body[k]))
      disk(c,p,detail?4:3,k===active?accent:'#547a91',false)
    }
  }
  for(const [k,...x] of a.xyz)disk(c,uv(x),detail?3:2.8,k===active?accent:teal)
  if(trajectory[index]){
    const v=uv(trajectory[index])
    disk(c,v,7,accent,false);disk(c,v,3,accent)
  }
  if(!detail&&!a.h&&!a.xyz.length)message(c,w,h-30,'该帧没有独立三维测量')
}
function timeline(){
  const {c,w,h}=surface($('strip'))
  const bin=w/n,top=8,base=h-27
  for(let i=0;i<n;i++) {
    if(rows[i].held){c.fillStyle='#e6f2fb';c.fillRect(i*bin,0,bin+.3,base)}
    const len=(base-top)*counts[i]/maximum
    c.fillStyle=rows[i].h?teal:'#8ba6b7'
    c.fillRect(i*bin,base-len,Math.max(bin*.85,.6),len)
    c.fillStyle=rows[i].h?teal:'#c87750'
    c.fillRect(i*bin,base+3,bin+.3,5)
  }
  const x=(index+.5)*bin
  line(c,[x,0],[x,base+10],ink,2)
  const nticks=Math.max(2,Math.floor(w/130))
  for(let j=0;j<=nticks;j++){
    const i=Math.round(j*(n-1)/nticks)
    c.textAlign=j===0?'left':j===nticks?'right':'center'
    c.fillStyle=ink;c.fillText(String(rows[i].frame),j*w/nticks,h-3)
  }
}
function cameraPanels(a){
  cameras.forEach(({canvas,stat},k)=>{
    const {c,w,h}=surface(canvas)
    c.fillStyle='#f1f6f8';c.fillRect(0,0,w,h)
    const list=a.uv[k]
    stat.textContent=list.length+' 点'
    if(!list.length){message(c,w,h,'无已匹配黑点');return}
    for(const [id,x,y] of list){
      let p=[x*w/rec.size[0],y*h/rec.size[1]]
      disk(c,p,id===active?4:2.4,id===active?accent:ink)
      if(id===active)disk(c,p,8,accent,false)
    }
  })
}
function draw(){
  const a=rows[index]
  $('frame').textContent=a.frame
  $('time').textContent=a.t.toFixed(3)
  $('slide').value=index
  $('seek').value=a.frame
  $('prev').disabled=index===0
  $('next').disabled=index===n-1
  $('status').textContent=a.h?'黑点位姿有解':'位姿未解'
  $('status').style.color=a.h?teal:accent
  $('reason').textContent=a.reason
  const p=trajectory[index]||[null,null,null]
  const val=[p[0],a.euler[0],p[1],a.euler[1],p[2],a.euler[2]]
  $('valueTitle').textContent=(active<0?'结构原点坐标':'黑点 '+rec.ids[active]+' 实测坐标')+'　·　黑点结构姿态'
  readouts.forEach((el,i)=>el.textContent=val[i]==null?'—':val[i].toFixed(i%2?2:4))
  $('counts').textContent=counts[index]+' 个图像观测，'+a.xyz.length+' 个直接三维点'
  $('hint').textContent=(a.held?'留出时段':'开发时段')+'　'+(active<0?'结构原点':('黑点 '+rec.ids[active]+(trajectory[index]?' 已三角测量':' 本帧无直接三维位置')))
  plot($('scene'),false);plot($('detail'),true);timeline();cameraPanels(a)
}
function updateTrack(){
  active=Number($('track').value)
  trajectory=rows.map(a=>at(a,active))
  draw()
}
function stop(){
  if(tick!==null)cancelAnimationFrame(tick)
  tick=null;$('play').textContent='播放'
}
function jump(i){
  stop();index=Math.max(0,Math.min(n-1,i));draw()
}
function play(){
  if(tick!==null){stop();return}
  if(index===n-1)index=0
  initial=performance.now();offset=rows[index].t
  $('play').textContent='暂停'
  function advance(ms){
    const t=offset+(ms-initial)*Number($('pace').value)/1000
    const start=index
    while(index<n-1&&rows[index+1].t<=t)index++
    if(index!==start)draw()
    if(index===n-1)stop()
    else tick=requestAnimationFrame(advance)
  }
  draw()
  tick=requestAnimationFrame(advance)
}
$('play').onclick=play
$('pace').onchange=()=>{if(tick!==null){stop();play()}}
$('track').onchange=updateTrack
$('slide').oninput=ev=>jump(Number(ev.target.value))
$('seek').onchange=ev=>{
  const frame=Number(ev.target.value)
  const i=rows.findIndex(a=>a.frame===frame)
  if(i>=0)jump(i)
  else ev.target.value=rows[index].frame
}
$('strip').onclick=ev=>jump(Math.floor(ev.offsetX*n/ev.target.clientWidth))
$('prev').onclick=()=>jump(index-1)
$('next').onclick=()=>jump(index+1)
window.addEventListener('keydown',ev=>{
  if(/INPUT|SELECT|BUTTON/.test(ev.target.tagName))return
  if(ev.key==='ArrowLeft')jump(index-1)
  else if(ev.key==='ArrowRight')jump(index+1)
  else if(ev.code==='Space')play()
  else return
  ev.preventDefault()
})
const scene=$('scene')
function markView(view){
  document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===view)))
}
function preset(view){
  ;[theta,phi]=({iso:[.72,.48],xy:[0,Math.PI/2],xz:[0,0]})[view]
  zoom=1;markView(view);draw()
}
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>preset(b.dataset.view))
$('reset').onclick=()=>preset('iso')
scene.onpointerdown=ev=>{scene.setPointerCapture(ev.pointerId);drag=[ev.clientX,ev.clientY,theta,phi]}
scene.onpointermove=ev=>{
  if(!drag)return
  theta=drag[2]-(ev.clientX-drag[0])*.009
  phi=Math.max(-Math.PI/2,Math.min(Math.PI/2,drag[3]+(ev.clientY-drag[1])*.009))
  markView('free')
  plot(scene,false);plot($('detail'),true)
}
scene.onlostpointercapture=()=>{drag=null}
scene.onwheel=ev=>{
  ev.preventDefault()
  zoom=Math.max(.2,Math.min(12,zoom*Math.exp(-ev.deltaY*.001)))
  plot(scene,false)
}
window.addEventListener('resize',draw)
updateTrack()
