"""打包离线版本图表。统计输入、原理说明、误差证据均为外部文件，不写入程序仓库。"""
from argparse import ArgumentParser
from pathlib import Path
from html import escape
import json
import gzip
import zipfile
import re
from replays import js, put, require, tags
import averages


APP = Path(__file__).resolve().parent
REPLAYS = ('v8.1','v8.2','v8.3','v10','v10.1','v10.2')
ROUTES = {'co':'CoTracker3','boots':'BootsTAPIR','next':'TAPNext++','.':''}
METRICS = {
    'self':('直接三维回投','px'), 'rigid':('整机刚体回投','px'),
    'hold':('直接交会留机','px'), 'test':('留段＋留机 · 直接交会','px'),
    'poseHold':('整机刚体留机','px'), 'poseTest':('留段＋留机 · 刚体','px'),
    'delta':('首帧归零后位移差','px'), 'absolute':('同名位置差','px'),
    'pair':('双机分组空间差','mm'), 'dist':('中心位置差','mm'), 'ang':('总旋转角差','°'),
    'roll':('横滚角差','°'), 'pitch':('俯仰角差','°'), 'yaw':('偏航角差','°'),
    'outPos':('轮廓双向中心差','mm'), 'outAng':('轮廓双向旋转差','°')
}
BRAND = """<svg viewBox="0 0 44 38" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" aria-hidden="true"><path d="M2 15 40 2 27 35l-6-14zM21 21 40 2M17 25l-7 7M12 22l-6 6"/></svg>"""


def read_page(path):
    s = path.read_text('utf8')
    found = re.search(r'<script[^>]*type="application/json"[^>]*>(.*?)</script>',s,flags=re.S)
    require(found is not None, str(path))
    return json.loads(found[1])


def order(v):
    return tuple(int(n) for n in v[1:].split('.'))


def fixed(a):
    return '—' if a is None else f'{a:,.3f}'


def label(q):
    branch = (' · '+ROUTES[q['route']]) if q['v']=='v7.3' else ''
    return q['v']+branch+(' · 近帧' if q['extra'] else '')


def table(rows, *, overview=False):
    tr = []
    for q in rows:
        for k,m in q['metrics'].items():
            title,unit = METRICS[k]
            n, avg, med, hi, maximum, passed, rms = m['stats']
            folder=q['v']+'/' if overview else ''
            route=q['route']+('_near' if q['extra'] else '')
            link=f'{folder}误差分析.html?r={route}&amp;m={k}'
            tr.append(f'<tr><td><a href="{link}">{label(q)}</a></td><td>{title} ({unit})</td>'
                      f'<td>{n:,}</td><td>{fixed(avg)}</td><td>{fixed(med)}</td><td>{fixed(hi)}</td><td>{fixed(maximum)}</td></tr>')
    return '<div class="scroll"><table><thead><tr><th>版本</th><th>指标</th><th>可核</th><th>平均</th><th>中位</th><th>P95</th><th>最大</th></tr></thead><tbody>'+''.join(tr)+'</tbody></table></div>'


def method(note):
    return ('<h3>'+escape(note['name'])+'</h3><ol>'+''.join('<li>'+escape(x)+'</li>' for x in note['steps'])
            +'</ol><p>'+escape(note['limit'])+'</p>')


def wrap(title,kind,contents,body='',plain='',resources='',select='',section=''):
    prefix='../' if kind in ('detail','archive') else ''
    paths=[('overview','误差分析总览.html','误差总览'),('gallery','轨迹回放馆.html','轨迹回放'),('old','打开总对比.html','测量总表')]
    nav=''.join(f'<a href="{prefix}{loc}"'+(' aria-current="page"' if kind==key else '')+f'>{cap}</a>' for key,loc,cap in paths)
    extras=('<button type="button" id="save" class="primary">导出统计</button>' if kind in ('overview','detail')
            else '<a class="ghost" href="'+prefix+'同点轨迹叠加.html">轨迹叠加</a>')
    scripts=['review.js']
    if kind=='overview':
        scripts.append('compare.js')
    elif kind=='detail':
        scripts.append('studio.js')
    assets=''.join(f'<script src="{prefix}回放资源/{file}"></script>' for file in scripts)
    return f'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' data:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="color-scheme" content="dark">
<title>{escape(title)} · Velvet Parallax</title><link rel="stylesheet" href="{prefix}回放资源/review.css"></head>
<body data-kind="{kind}"><a class="skip" href="#main">跳到正文</a>
<header class="top"><div class="shell"><a class="brand" href="{prefix}误差分析总览.html">{BRAND}<span>{'轨迹复核' if kind=='gallery' else '误差复核'}<small>Velvet Parallax</small></span></a><nav>{nav}</nav><div class="tools">{select}{extras}</div></div></header>
<main class="shell" id="main" tabindex="-1">{body}<noscript>{plain}</noscript></main>{section}
<div class="shell bottomnote"><span>飞机运动测量　/　{escape(title)}</span><a href="#main">回到顶部 ↑</a></div>
<script id="vp" type="application/json">{js(dict(contents, defs=METRICS))}</script>
{resources}{assets}</body></html>'''


def check(q,p):
    if q['extra']:
        return
    require(q['n']==p['last']-p['first']+1 and q['first']==p['first'],q['v'])
    ref=next(r['summary'] for r in p['routes'] if r['summary']['k']==q['route'])
    require(ref['measured']==q['count'] and ref['direct']==q['direct'] and ref['slots']==q['slots'],q['v']+' 数量')
    for k,tag in [('self','self'),('held','test' if q['mode']=='black' else 'hold'),
                  ('rigid','rigid'),('rigidHeld','poseTest')]:
        if k not in ref:
            continue
        b=ref[k]
        if tag not in q['metrics']:
            require(b['n']==0,k)
            continue
        t=q['metrics'][tag]['stats']
        require(t[0]==b['n'] and t[5]==b.get('within',0),tag+' 分母')
        if t[0]:
            require(all(abs(t[i]-b[j])<1.e-9 for i,j in [(2,'median'),(3,'p95'),(4,'maximum')]),tag+' 分位数')
    if p['pose'] is not None:
        require(all(bool(kind)==bool(pose) for kind,pose in zip(q['poseSource'],p['pose'])),q['v']+' 姿态')


def compact(q):
    small={k:q[k] for k in ('v','n','first','mode','count','direct','slots','extra','route','title','solved')}
    small['metrics'] = {}
    for key,m in q['metrics'].items():
        small['metrics'][key] = dict(stats=m['stats'],bins=m['bins'],expected=m['expected'],peak=m['top'][:1],
                                    series=[[x[0],round(x[2],8),round(x[3],8),x[1]] if x else None for x in m['series']])
    return small


def historical(row, notes):
    old={k:row.get(k) for k in ('B','C','D','E','F','G','H','I','J','O','P','Q','R','T')}
    v=old['B']
    r=[('旧版有效点',old['E']),('可核项',old['H']),('平均误差',None),
       ('中位 · px',fixed(float(old['Q'])) if old['Q'] else None),
       ('P95 · px',fixed(float(old['I'])) if old['I'] else None),
       ('最大值 · px',fixed(float(old['J'])) if old['J'] else None)]
    values=''.join(f'<div><dt>{k}</dt><dd>{x or "—"}</dd></div>' for k,x in r)
    text=('<p>这版只完成扫描，没有可计算跟踪误差的结果。</p>' if not old['H'] else
          '<p>历史表只记录中位数、95 分位和最大差，缺少逐点误差，无法还原算术平均值。相机、时段和点数按当时统计。</p>')
    hist=''
    if old['H']:
        n=int(old['H'])
        good=n-int(old['R'])
        hist=f'<h3>回投在 1 像素内的观测　{good:,} / {n:,}</h3><div class="meter"><i style="width:{100*good/n:.5f}%"></i></div>'
    body=f'''<section class="lead"><div><h1>{v}　{escape(old['D'])}</h1><p>历史摘要　/　{old['C']}　/　{old['P']}</p></div></section>
<dl class="stats">{values}</dl><div class="paper two"><article><h2>算法原理</h2>{method(notes[v])}</article><article>{hist}{text}<p>{escape(old['O'])}</p>
<a href="../误差分析总览.html#past">返回历史对照</a></article></div>'''
    return old, wrap(v+' 历史摘要','archive',{},body)


def extend_result(raw, rows, evidence, special=False):
    """在原程序生成的 HTML 副本上增加分析与导航，原图表数据块保持逐字不变。"""
    def swap(s, old, new):
        require(s.count(old)==1, '旧图表模板版本不符 '+old)
        return s.replace(old,new)
    p=raw
    if not rows:
        p=swap(p,"main.innerHTML=nav(actions)+intro('逐帧跟踪总对比'",
               """main.innerHTML=nav(tabs('误差分析总览','误差分析总览.html',true)+tabs('轨迹回放馆','轨迹回放馆.html')+actions)+intro('逐帧跟踪总对比'""")
    else:
        def article(q):
            m={'mono':'delta','white':'self','black':'rigid'}[q['mode']]
            mt=q['metrics'][m]['stats']
            mu=f"{mt[1]:.3f}"
            query=q['route']+('_near' if q['extra'] else '')
            link='误差分析.html?r='+query
            return (f'<section class="sheet vp-explain"><h2>结果分析　·　{escape(q["method"]["name"])}</h2>'
                    f'<p><strong>{METRICS[m][0]}平均 {mu} px</strong>　可核 {mt[0]:,} 项　中位 {mt[2]:.3f} px　最大 {mt[4]:.3f} px　'
                    f'<a href="{link}">查看误差分布和同步实拍 ↗</a></p>'
                    f'<p><b>算法原理　</b>{"".join(escape(s) for s in q["method"]["steps"])}</p>'
                    f'<p><b>误差来源　</b>{escape(evidence["fact"])}{escape(evidence["analysis"])}</p></section>')
        if special:
            p=swap(p,"nav(tabs('返回正式 v7.3'","nav(tabs('近帧误差分析','误差分析.html?r=co_near',true)+tabs('返回正式 v7.3'")
            note=rows[0]['method']
            block='<section class="sheet"><h2>算法原理</h2>'+method(note)+'<p>'+escape(evidence["near"]["fact"]+evidence["near"]["analysis"])+'</p></section>'
            p=swap(p,"group('起点覆盖',stats(",js(block)+"+group('起点覆盖',stats(")
        else:
            p=swap(p,"nav(tabs('总对比','../打开总对比.html')",
                   """nav(tabs('误差与回放','误差分析.html?r='+s.k,true)+tabs('总对比','../打开总对比.html')""")
            by_route={q['route']:article(q) for q in rows if not q['extra']}
            p=swap(p,"intro(data.v+'　'+source,heading)+raw+","intro(data.v+'　'+source,heading)+raw+("+js(by_route)+")[s.k]+")
    payload=lambda s:s.split('<script id="data" type="application/json">')[1].split('</script>')[0]
    require(payload(p)==payload(raw),'源图表数据块变化')
    return p

def main():
    p=ArgumentParser()
    for name in ('home','input','methods','evidence','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--common',type=Path,required=True)
    p.add_argument('--cross',type=Path,required=True)
    p.add_argument('--pairs',type=Path,required=True)
    p.add_argument('--baseline', type=Path, help='首次发布前保留的结果页模板压缩包')
    a=p.parse_args()
    def original(rel):
        if a.baseline:
            with zipfile.ZipFile(a.baseline) as z:
                return z.read(rel).decode('utf8')
        return (a.home/rel).read_text('utf8')
    out=a.output
    require(not out.exists(),'输出目录必须为空且未创建')
    notes=json.loads(a.methods.read_text('utf8'))
    evidence=json.loads(a.evidence.read_text('utf8'))
    groups={}
    for path in a.input.glob('*.json.gz'):
        with gzip.open(path,'rt',encoding='utf8') as f:
            q=json.load(f)
        q['title']=label(q)
        groups.setdefault(q['v'],[]).append(q)
    orderv=sorted(groups,key=order)
    require(len(orderv)==27 and len({(r['v'],r['route'],r['extra']) for z in groups.values() for r in z})==32,'版本或路线不齐')
    out.mkdir()
    asset=out/'回放资源'
    asset.mkdir()
    for file in ['review.js','review.css','compare.js','studio.js']:
        put(asset/file,(APP/file).read_text('utf8'))
    oldmaster=read_page(a.home/'打开总对比.html')
    archive=read_page(a.home/oldmaster['history'])
    old=[]
    initial=extend_result(original('打开总对比.html'),[],None)
    put(out/'打开总对比.html',averages.master(initial,oldmaster,groups))
    aux=json.loads(a.cross.read_text('utf8'))
    hist=oldmaster['history']
    require(Path(hist).name==hist and hist.endswith('.html'),'历史文件名非法')
    previous=averages.previous_metrics(archive,groups,json.loads(a.prior.read_text('utf8')),json.loads(a.common.read_text('utf8')))
    put(out/hist,averages.history(original(hist),archive,groups,aux,ROUTES,previous))
    (out/'历史摘要').mkdir()
    for row in archive['old']:
        v=row['B']
        if v not in groups and re.fullmatch(r'v[1-6](?:\.[0-9]+)?',v):
            part, page=historical(row,notes)
            put(out/'历史摘要'/(v+'.html'),page)
            old.append(part)
    require(len(old)==10,'历史表有变动')
    compacted=[]
    catalog=[]
    replay={}
    for v in REPLAYS:
        t=(a.home/v/'历史轨迹回放.html').read_text('utf8')
        value=json.loads(t.split('const D=')[1].split(';const M=')[0])
        r=value['air']
        require(r['version']==v,'回放批次不一致')
        replay[v]={k:r[k] for k in ['count','poses','version']}
        replay[v]['tracker']=r.get('tracker',v)
    for v in orderv:
        (out/v).mkdir()
        page=read_page(a.home/v/'测量结果.html')
        batch=sorted(groups[v], key=lambda x:(x['extra'],list(ROUTES).index(x['route'])))
        black=page['mode']=='black'
        for q in batch:
            check(q,page)
            q['pose']=page['pose']
            q['solved']=sum(bool(p) for p in page['pose']) if page['pose'] else None
            q['method']=notes['v7.3/'+('近帧' if q['extra'] else q['route'])] if v=='v7.3' else notes[v]
            compacted.append(compact(q))
        elem=batch[0]
        put(out/v/'测量结果.html',extend_result(original(v+'/测量结果.html'), batch, evidence[v]))
        if v=='v7.3':
            near=[q for q in batch if q['extra']]
            put(out/v/'近帧查询专项.html',extend_result(original(v+'/近帧查询专项.html'), near, evidence[v], True))
        select='<select id="version" aria-label="切换版本">'+''.join('<option'+(' selected' if i==v else '')+'>'+i+'</option>' for i in orderv)+'</select>'
        content=dict(v=v,rows=batch,evidence=evidence[v],note=notes[v],archive=page['archive'],replay=replay.get(v),
                     time=value['board' if page['mode']=='mono' else 'air']['t'],axes=page.get('axes'))
        require(len(content['time'])==elem['n'],'预览帧数不同')
        if black:
            loader=v+'_black_loader.js'
            names=json.loads((a.home/'回放资源'/loader).read_text('utf8').split('window.VPfiles=')[1].split(';window.VPbase')[0])
            extras='<script>window.VProws=[];</script>'+tags([loader]+names)
        else:
            extras=''
        last=''.join('<p>'+escape(evidence[v][k])+'</p>' for k in ['fact','analysis'])
        put(out/v/'误差分析.html',wrap(v+' 误差分析','detail',content,
            plain=f'<h1>{v} 误差分析</h1>'+table(batch)+method(notes[v])+last,resources=extras,select=select))
        catalog.append(dict(v=v,name=notes[v]['name'],n=elem['n'],count=elem['count'],mode=page['mode'],
                            pose=elem['solved'],direct=elem['direct']))
    pairs=json.loads(a.pairs.read_text('utf8'))
    whites=[r for r in compacted if r['mode']=='white']
    names={r['v']+'/'+r['route']+('_near' if r['extra'] else ''):r for r in whites}
    require(len(pairs)==len(names)*(len(names)-1)//2,'配对数不完整')
    seen=set()
    for key, checks in pairs.items():
        x,y=key.split('|')
        require(x!=y and (y,x) not in seen and 'self' in checks,'配对重复或缺失')
        seen.add((x,y))
        for k,t in checks.items():
            require(0<=t['n']<=t['common']<=min(names[z]['metrics'][k]['stats'][0] for z in [x,y]),'交集大小异常')
    camera_study={r['v']:r['cameraStudy'] for batch in groups.values() for r in batch if 'cameraStudy' in r}
    summary=dict(cameraStudy=camera_study,pairs=pairs,examples=evidence['_cases'],rows=compacted,old=old,history=oldmaster['history'],catalog=catalog)
    put(out/'误差分析总览.html',wrap('各版本误差总览','overview',summary,plain=table(compacted,overview=True)))
    put(out/'轨迹回放馆.html',wrap('轨迹回放馆','gallery',dict(replays=replay,catalog=catalog),
                  plain='<p>请启用 JavaScript 查看交互回放。</p>'))
    print('版本',len(groups),'历史',len(old),'路线',len(compacted),'网页',len(list(out.rglob('*.html'))))


if __name__=='__main__':
    main()
