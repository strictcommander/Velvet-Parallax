"""整理历次已发布的浏览器回放。只变更资源装载和导航，不重新估算任何运动。"""
import argparse
import base64
import gzip
import json
import re
from pathlib import Path


def require(ok, text):
    if not ok:
        raise ValueError(text)


def put(path, text):
    data = text.encode('utf8')
    require(path.absolute() == path.resolve(), '输出路径不能是链接')
    if path.exists():
        require(path.read_bytes() == data, '已有不同文件 '+str(path))
    else:
        with path.open('xb') as f:
            f.write(data)


def js(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',',':')).replace('</','<\\/')


def replace(t, token, value):
    require(t.count(token)==1, '历史页面结构变化 '+token[:64])
    return t.replace(token,value)


def read_html(folder, key):
    with gzip.open(folder/(key+'.ziphtml'), 'rt', encoding='utf8') as f:
        t=f.read()
    require('<html' in t and t.strip().endswith('</html>'),key+' 不完整')
    require(not re.search(r'(?:src|href)=[\'"](?:https?:|//|file:|/)',t,re.I),'存在外部链接')
    return t


def linkbar(t, title, alt, extra=''):
    # 给原回放加上批次说明，避免与另一套标定的独立验收混用。
    top = f"""<div class="vp-return"><div><a href="../轨迹回放馆.html">‹ 回放馆</a>
        <b>{title}</b><span>{alt}</span>{extra}<a href="误差分析.html" id="errorView">本版误差分析 ↗</a></div></div>"""
    styles = """<style>
.vp-return{background:#132932;color:#c7dbe2;font:14px/1.55 "Microsoft YaHei UI",sans-serif;border-bottom:1px solid #28535c}
.vp-return>div{display:flex;align-items:center;flex-wrap:wrap;width:min(1550px,95%);margin:auto;gap:8px 23px;padding:9px 0}
.vp-return a{color:#98eed8;text-decoration:none}.vp-return a:hover{text-decoration:underline}
.vp-return a:last-child{margin-left:auto}.vp-return b{color:#fff}.vp-return span{font-size:13px;color:#cad8e1}
</style>"""
    return replace(replace(t,'</head>',styles+'</head>'),'<body>','<body>'+top)


def split_media(folder, text):
    # 预览来自已经压缩过的同一批图像。保持二进制内容，不对图片二次采样。
    data=json.loads(text)
    require(data['mime']=='image/webp' and len(data['a'])==736 and len(data['b'])==2019,'预览不完整')
    for k in 'ab':
        for j in range(0,len(data[k]),64):
            batch=data[k][j:j+64]
            for pic in batch:
                a=base64.b64decode(pic,validate=True)
                require(a[:4]==b'RIFF' and a[8:12]==b'WEBP' and len(a)==int.from_bytes(a[4:8],'little')+8,'预览封装异常')
            put(folder/f'{k}{j//64:02}.js', f'window.VPmedia.{k}.splice({j},{len(batch)},...{js(batch)});\n')


def tags(names):
    return ''.join('<script src="../回放资源/'+name+'"></script>\n' for name in names)


def white(folder, home):
    tags0 = '<script>window.VPmedia={mime:"image/webp",a:Array(736),b:Array(2019)};</script>\n'
    names = [f'{k}{j:02}.js' for k,n in [('a',12),('b',32)] for j in range(n)]
    for name in names:
        require((home/'回放资源'/name).is_file(),name)
    meta={}
    for v in ('v8.1','v8.2','v8.3','v10','v10.1','v10.2'):
        t = read_html(folder,v)
        a = json.loads(t.split('<script>const D=')[1].split(';const M=')[0])
        plane, board = a['air'], a['board']
        require(plane['version']==v and len(plane['t'])==736 and board['version'].endswith('v7.5') and len(board['t'])==2019, v)
        require(sum(p is not None for p in plane['center'])==plane['poses'],v+' 姿态')
        # 历史 v8.1 整帧无回投时，原始误差行是 null。使用页面原有的空缺显示规则。
        if v=='v8.1':
            t=replace(t,'fmt(data.err[index][k],3)','fmt(at(data.err[index],k),3)')
        t=replace(t,"$('cams').checked=false;","$('cams').checked=air;")
        meta[v] = dict(count=plane['count'],poses=plane['poses'],tracker=plane.get('tracker',v))
        t = replace(t,'<script>const D=',tags0+tags(names)+'<script>const D=')
        t = replace(t,'const M=/*MEDIA*/null;', 'const M=window.VPmedia;')
        t = t.replace("M?'data:image/jpeg;base64,'+M[kind][id]", "M?'data:'+M.mime+';base64,'+M[kind][id]")
        require("M?'data:'+M.mime+';base64,'+M[kind][id]" in t,v+' 预览解码')
        t = replace(t,'<title>轨迹复核 · Velvet Parallax</title>',f'<title>{v} · 历史轨迹复核</title>')
        t = linkbar(t, v+' · 历史回放', '本页使用历史标定。三种标记点来自 v7.5。')
        t = replace(t,'\nselectData(true);\n',"""
const ref=new URLSearchParams(location.search);
selectData(ref.get('set')!=='markers');
const wanted=Number(ref.get('f'));
if(Number.isInteger(wanted)&&wanted>=data.start&&wanted<data.start+data.t.length)frame(wanted-data.start,true);
const reportLink=document.getElementById('errorView');
function followFrame(){reportLink.href=(air?'误差分析.html':'../v7.5/误差分析.html')+'?f='+(index+data.start)}
reportLink.onpointerdown=followFrame;
reportLink.onclick=followFrame;
""")
        put(home/v/'历史轨迹回放.html',t)
    return meta


def black(folder,home):
    jsdir=home/'回放资源'
    token='<script id="records" type="application/json">'
    for kind in ('black','inspect'):
        # v11.1 与 v11 分别读取，只有完全相同的整行才共用。
        base=None
        prefix='track' if kind=='black' else 'sample'
        for v in ('v11','v11.1'):
            t=read_html(folder,v+kind)
            before, middle=t.split(token)
            raw,after=middle.split('</script>',1)
            data=json.loads(raw)
            rows=data.pop('rows')
            require(len(rows)==(736 if kind=='black' else 24),v+kind)
            chunk=42 if kind=='black' else 2
            names=[]
            if base is None:
                base=rows
            for i in range(0,len(rows),chunk):
                part=rows[i:i+chunk]
                same=part==base[i:i+chunk]
                name=prefix+str(i//chunk).zfill(2)+('' if same else 'r')+'.js'
                put(jsdir/name, 'window.VProws.push(...'+js(part)+');\n')
                names.append(name)
            head = '<script>window.VProws=[];window.VPbase='+js(data)+';</script>\n'
            prefixname=v+'_'+kind+'_loader.js'
            put(jsdir/prefixname, 'window.VPfiles='+js(names)+';window.VPbase='+js(data)+';\n')
            t=before+head+tags(names)+after
            if kind=='black':
                name='黑点轨迹回放.html'
                t=replace(t,"const rec = JSON.parse(document.getElementById('records').textContent)",'const rec = {...window.VPbase,rows:window.VProws}')
                t=linkbar(t,v+' · 黑点空间轨迹','实测像点在空白坐标图上显示。','<a href="黑点实拍抽查.html">实拍抽查</a>')
                t=replace(t,'\nupdateTrack()\n</script>',"""
const target=Number(new URLSearchParams(location.search).get('f'));
if(Number.isInteger(target)&&target>=135&&target<=870)index=target-135;
updateTrack()
</script>""")
            else:
                name='黑点实拍抽查.html'
                t=replace(t,"$('records').remove()","")
                t=replace(t,"const data = JSON.parse($('records').textContent)",'const data = {...window.VPbase,rows:window.VProws}')
                t=replace(t,"script-src 'unsafe-inline'", "script-src 'self' 'unsafe-inline'")
                t=linkbar(t,v+' · 黑点实拍抽查','24 个抽样时刻，共 96 张机位预览。','<a href="黑点轨迹回放.html">空间轨迹</a>')
                t=replace(t,'\nopenFrame(0)\n',"""
const target=Number(new URLSearchParams(location.search).get('f'));
openFrame(Math.max(0,rows.findIndex(r=>r.frame===target)))
""")
            t=replace(t,'</body>',"""<script>
const link=document.getElementById('errorView');
function followFrame(){link.href='误差分析.html?f='+rows[index].frame}
link.onpointerdown=followFrame;
link.onclick=followFrame;
</script></body>""")
            put(home/v/name,t)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path,help='压缩回放源页')
    p.add_argument('home',type=Path,help='已有的各版本独立目录')
    p.add_argument('--media',type=Path,help='同批压缩预览 media.json')
    a=p.parse_args()
    if a.media:
        (a.home/'回放资源').mkdir(exist_ok=True)
        split_media(a.home/'回放资源',a.media.read_bytes())
    print(white(a.folder,a.home))
    black(a.folder,a.home)


if __name__=='__main__':
    main()
