'use strict'
const $ = name => document.getElementById(name)
const data = JSON.parse($('records').textContent)
$('records').remove()
const rows = data.rows, labels = data.ids
const [width,height] = data.size
const selected = '#ffad45', disputed = '#eb99ff', plain = '#59f6e1'
let index = 0, mode = 0, id = -1, pending = 0, automatic = true
let flags = []

const cameraCards = data.cameras.map((name,c) => {
  const figure = document.createElement('figure'), cap = document.createElement('figcaption')
  const counts = document.createElement('span'), card = document.createElement('div')
  const field = document.createElement('canvas'), crop = document.createElement('canvas')
  const side = document.createElement('aside'), info = document.createElement('div')
  card.className = 'card'
  field.className = 'field'
  field.setAttribute('aria-label',name+' 全视场原片及实测点')
  crop.className = 'crop'
  crop.width = crop.height = 164
  crop.setAttribute('aria-label',name+' 选中黑点原像素')
  info.className = 'readout'
  cap.append(name,counts)
  side.append(crop,info)
  card.append(field,side)
  figure.append(cap,card)
  $('grid').append(figure)
  field.onclick = event => {
    const r = field.getBoundingClientRect()
    let best = 16, hit = -1
    for(const p of points(c)){
      const d = Math.hypot((p.xy[0]+.5)*r.width/width-event.clientX+r.left,
                           (p.xy[1]+.5)*r.height/height-event.clientY+r.top)
      if(d < best){ best=d; hit=p.k }
    }
    if(hit>=0) choose(hit)
  }
  return {field,crop,counts,info,images:null}
})

function points(c){ return rows[index].views[c].points[mode ? 1 : 0] }
function conflict(p){ return p.other>=0 && p.other!==p.k }
function hasFlag(p){ return p.ambiguous || conflict(p) }
function number(x){ return x.toFixed(3) }
function position(p){ return p ? number(p[0])+'，'+number(p[1]) : '无' }
function image(src){
  return new Promise((resolve,reject)=>{
    if(!src){resolve(null);return}
    const im = new Image()
    im.onload = ()=>resolve(im)
    im.onerror = ()=>reject(new Error('内嵌图像解码失败'))
    im.src = src
  })
}

function line(parent,text,type='div',style=''){
  const item = document.createElement(type)
  item.textContent = text
  item.className = style
  parent.append(item)
}
function stroke(ctx,color,weight){
  ctx.strokeStyle='#102631'
  ctx.lineWidth=weight+1.8
  ctx.stroke()
  ctx.strokeStyle=color
  ctx.lineWidth=weight
  ctx.stroke()
}
function spot(ctx,x,y,highlight,flag,crop){
  const r = crop ? 6 : highlight ? 6.5 : 3
  if($('marks').checked){
    ctx.beginPath()
    ctx.arc(x,y,r,0,2*Math.PI)
    stroke(ctx,highlight ? selected : plain,highlight ? 1.9 : 1.3)
  }
  if(flag && $('flags').checked){
    const w = r+3
    ctx.beginPath()
    ctx.moveTo(x-w,y)
    ctx.lineTo(x,y-w)
    ctx.lineTo(x+w,y)
    ctx.lineTo(x,y+w)
    ctx.closePath()
    stroke(ctx,disputed,1.6)
  }
}
function cross(ctx,x,y){
  if(!$('predict').checked) return
  ctx.beginPath()
  ctx.moveTo(x-5,y);ctx.lineTo(x+5,y)
  ctx.moveTo(x,y-5);ctx.lineTo(x,y+5)
  stroke(ctx,'#ff9042',1.6)
}
function label(ctx,x,y,text,w,h,highlight){
  ctx.font=(highlight?'bold 13px':'11px')+' "Segoe UI", sans-serif'
  const tw=ctx.measureText(text).width
  const left=Math.min(x+7,w-tw-2), base=Math.min(h-3,Math.max(13,y-5))
  ctx.strokeStyle='#142733'
  ctx.lineWidth=3
  ctx.strokeText(text,left,base)
  ctx.fillStyle=highlight?selected:'#fff'
  ctx.fillText(text,left,base)
}
function fieldView(el,c,p,model){
  const canvas=el.field, r=canvas.getBoundingClientRect()
  const dpi=Math.max(1,Math.min(2,window.devicePixelRatio || 1))
  const w=r.width,h=r.height
  if(!w || !h) return
  canvas.width=Math.round(w*dpi)
  canvas.height=Math.round(h*dpi)
  const ctx=canvas.getContext('2d')
  ctx.setTransform(canvas.width/w,0,0,canvas.height/h,0,0)
  if(!el.images)return
  ctx.drawImage(el.images[0],0,0,w,h)
  const at=z=>[(z[0]+.5)*w/width,(z[1]+.5)*h/height]
  for(const q of points(c)){
    if(q===p)continue
    const [x,y]=at(q.xy)
    spot(ctx,x,y,false,hasFlag(q),false)
    if($('labels').checked)label(ctx,x,y,labels[q.k],w,h,false)
  }
  if(p){
    const [x,y]=at(p.xy)
    spot(ctx,x,y,true,hasFlag(p),false)
    if($('marks').checked || $('labels').checked)label(ctx,x,y,labels[p.k],w,h,true)
  }
  if(model)cross(ctx,...at(model))
}

function cropView(el,v,p,model){
  const canvas=el.crop, ctx=canvas.getContext('2d'), w=canvas.width
  ctx.clearRect(0,0,w,w)
  if(!p || !el.images){
    ctx.textAlign='center'
    ctx.font='14px sans-serif'
    ctx.fillStyle='#4c697a'
    ctx.fillText(p?'载入原像素…':'本机无实测',w/2,w/2)
    return
  }
  const [u,v0,x0,y0]=v.tiles[p.tile]
  const scale=Number($('zoom').value), side=data.tile*scale
  const adjust=x=>side<=w?Math.floor((w-side)/2):Math.min(0,Math.max(w-side,Math.round(w/2-scale*(x+.5))))
  const a=adjust(p.xy[0]-x0),b=adjust(p.xy[1]-y0)
  ctx.imageSmoothingEnabled=false
  ctx.drawImage(el.images[1],u,v0,data.tile,data.tile,a,b,side,side)
  if($('clean').checked)return
  ctx.save()
  ctx.beginPath();ctx.rect(a,b,side,side);ctx.clip()
  const at=q=>[a+(q[0]-x0+.5)*scale,b+(q[1]-y0+.5)*scale]
  spot(ctx,...at(p.xy),true,hasFlag(p),true)
  if(model)cross(ctx,...at(model))
  ctx.restore()
}

function redraw(){
  $('track').value=String(id)
  cameraCards.forEach((el,c)=>{
    const v=rows[index].views[c], list=points(c)
    const p=list.find(q=>q.k===id), model=id>=0?v.predictions[mode][id]:null
    el.counts.textContent='实测 '+list.length+'　争议 '+list.filter(hasFlag).length
    fieldView(el,c,p,model)
    cropView(el,v,p,model)
    const info=el.info
    info.replaceChildren()
    line(info,id>=0?labels[id]+' · '+(p?'原峰 '+p.raw:'缺测'):'无可选实测','strong',p?'teal':'empty')
    line(info,'实测 '+position(p?.xy))
    line(info,'投影 '+position(model))
    if(p && model){
      const error=Math.hypot(p.xy[0]-model[0],p.xy[1]-model[1])
      line(info,'相差 '+number(error)+' px','b','amber')
    }else line(info,'无法比较','div','empty')
    if(p){
      if(p.support!==null)line(info,'其余 '+p.support+' 机有同号实测')
      if(p.ambiguous)line(info,'全机解有歧义','div','violet')
      if(conflict(p))line(info,(mode?'全机':'单机')+'将此峰记为 '+labels[p.other],'div','violet')
      if(p.other<0)line(info,(mode?'全机':'单机')+'未指派此峰','div','empty')
    }
  })
}
function choose(k){id=k;automatic=false;redraw()}
function refresh(){
  const row=rows[index]
  $('seek').value=String(index)
  $('mode').value=String(mode)
  $('frame').textContent=row.frame
  $('state').textContent=(row.held?'留出':'开发')+' · 全机位姿'+(row.solved?'有解':'未解')
  $('prev').disabled=index===0
  $('next').disabled=index===rows.length-1
  const seen=Array(labels.length).fill(0), marked=new Set()
  cameraCards.forEach((el,c)=>points(c).forEach(p=>{
    seen[p.k]++
    if(hasFlag(p))marked.add(p.k)
  }))
  flags=Array.from(marked).sort((a,b)=>a-b)
  $('disputes').disabled=!flags.length
  $('disputes').textContent='争议轮看 · '+flags.length
  const order=seen.map((_,k)=>k).sort((a,b)=>(seen[b]>0)-(seen[a]>0)||a-b)
  if(automatic)id=seen.some(Boolean)?seen.indexOf(Math.max(...seen)):-1
  $('track').replaceChildren()
  if(id<0)$('track').add(new Option('无实测','-1'))
  for(const k of order)$('track').add(new Option(labels[k]+' · '+seen[k]+' 机'+(marked.has(k)?' ◇':''),k))
  const notes=[]
  if(data.fixed.includes(row.frame))notes.push('固定抽样')
  if(data.first_missing===row.frame)notes.push('首个全机位姿未解时刻')
  for(const e of data.peaks)if(e.frame===row.frame)notes.push(e.camera+' '+(e.mode===1?'交会':'刚体')+'最大 '+e.label+' '+number(e.error)+' px')
  $('notice').textContent=notes.join('　·　')+'　｜　'+(mode?'实测只使用本机画面，投影来自其余相机。':'实测与投影均使用全机求解，投影差含本机观测。')
  redraw()
}

async function openFrame(i){
  index=i
  const token=++pending
  $('failure').hidden=true
  for(const el of cameraCards)el.images=null
  refresh()
  try{
    const images=await Promise.all(rows[i].views.map(v=>Promise.all([image(v.preview),image(v.atlas)])))
    if(token!==pending)return
    cameraCards.forEach((el,c)=>{el.images=images[c]})
    redraw()
  }catch(error){
    if(token===pending){
      $('failure').hidden=false
      $('failure').textContent='第 '+rows[i].frame+' 帧无法展示。'+error.message
    }
  }
}

$('scope').textContent='封存后抽查 '+rows.length+' / '+data.total+' 组　·　'+rows.length*cameraCards.length+' 张原片　·　全段位姿有解 '+data.solved+' 组'
rows.forEach((r,i)=>{
  const peak=data.peaks.some(p=>p.frame===r.frame)
  $('seek').add(new Option('第 '+r.frame+' 帧'+(peak?' · 峰值':'')+(r.solved?'':' · 未解'),i))
})
for(const e of data.peaks){
  const button=document.createElement('button')
  const title=e.camera+' · '+(e.mode===1?'交会':'刚体')
  button.textContent=title+(e.frame===null?' 无可核对项':'　'+e.frame+' 帧　'+number(e.error)+' px')
  button.disabled=e.frame===null
  button.onclick=()=>{
    mode=e.mode
    id=e.k
    automatic=false
    openFrame(rows.findIndex(row=>row.frame===e.frame))
  }
  $('peaks').append(button)
}
$('prev').onclick=()=>openFrame(index-1)
$('next').onclick=()=>openFrame(index+1)
$('seek').onchange=()=>openFrame(Number($('seek').value))
$('track').onchange=()=>choose(Number($('track').value))
$('mode').onchange=()=>{mode=Number($('mode').value);refresh()}
$('disputes').onclick=()=>choose(flags.find(k=>k>id)??flags[0])
for(const key of ['marks','labels','flags','predict','clean','zoom'])$(key).onchange=redraw
window.addEventListener('resize',redraw)
openFrame(0)
