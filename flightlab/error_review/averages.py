"""为既有两张总表增加按观测数加权的算术平均数，原始 JSON 数据块保持不变。"""
import math
from replays import js, require


def change(s, start, after):
    require(s.count(start) == 1, '总表模板不符 '+start[:50])
    return s.replace(start, after)


def observations(block, mark=None):
    return block['stats'] if mark is None else block['points'][mark]


def checked(stat, count, median=None, high=None, maximum=None, passed=None):
    require(int(count)==stat[0], f'可核数量不同 {count} / {stat[0]}')
    for a,b in zip(stat[2:],(median,high,maximum,passed)):
        if b is not None:
            require(math.isclose(a,float(b),abs_tol=1e-8,rel_tol=1e-8),'均值与原表覆盖范围不一致')
    return stat[1]


def time_slice(q,m,span):
    if span in q['cams']:
        return m['cams'][q['cams'].index(span)]
    if span=='全段':
        return m['stats']
    require(span in ['开发时段','留出时段'] and len(m['series'])==len(q['test']),'时段定义有变动')
    # 帧内的测量数不等，不能直接平均各帧均值。
    rows=[r for r,held in zip(m['series'],q['test']) if r and bool(held)==(span=='留出时段')]
    n=sum(r[0] for r in rows)
    return [n,math.fsum(r[2]*r[0] for r in rows)/n if n else None]


def lookup(groups):
    return {(v,q['route']):q for v,batch in groups.items() for q in batch if not q['extra']}


def master(raw,previous,groups):
    table={}
    routes=lookup(groups)
    for item in previous['pages']:
        for record in item['routes']:
            s=record['summary']
            v=item['v']
            q=routes[v,s['k']]
            data=q['metrics']
            require(q['count']==s['measured'],'主表观测数有变动')
            if q['mode']=='mono':
                means=[data['delta']['stats'][1],data['absolute']['stats'][1]]
            else:
                means=[]
                for key,old in [('self','self'),('test' if q['mode']=='black' else 'hold','held')]:
                    check=s[old]
                    means.append(checked(data[key]['stats'],check['n'],check.get('median'),check.get('p95'),
                                         check.get('maximum'),check.get('within')))
            table[v+'/'+s['k']]=means
    require(len(routes)==len(table),'总表覆盖不齐')
    raw=change(raw,'const versions={','const vpMean='+js(table)+';\nconst versions={')
    raw=change(raw,'   if(!mono)row.push(fmt(s.direct),shade(s.self.median)',
               "   const [avg,heldAvg]=vpMean[p.v+'/'+s.k];\n"
               "   if(!mono)row.push(fmt(s.direct),shade(avg)+small('中位　'+num(s.self.median))")
    raw=change(raw,"shade(s.held.median)+small('可核 '+fmt(s.held.n))",
               "shade(heldAvg)+small('中位　'+num(s.held.median??null))+small('可核 '+fmt(s.held.n))")
    raw=change(raw,"headers.push('直接三维','回投中位 px'","headers.push('直接三维','回投平均 px'")
    raw=change(raw,"black?'留出留机 px':'留机中位 px'","black?'留段留机平均 px':'留机平均 px'")
    raw=change(raw,"else row.push('仅二维',fmt(s.empty));",
               "else row.push('仅二维',fmt(s.empty),shade(avg),shade(heldAvg));")
    raw=change(raw,"else headers.push('观测范围','全缺帧');",
               "else headers.push('观测范围','全缺帧','位移差平均 px','同名位置差平均 px');")
    return raw


def previous_metrics(archive,groups,prior,common):
    """核对历史版本原有的各个统计量，均值仅在同一采样口径下补入。"""
    entries=[]
    lookup_map=lookup(groups)
    require(set(common)<=set(prior),'统一相机记录超出历史版本')
    for r in archive['old']:
        v=r['B']
        if v not in groups:
            entries.append({})
            continue
        name=v+'/'+r['D'].split()[0] if v=='v7.3' else v
        same=lookup_map.get((v,'.'))
        if name in common:
            stat=common[name]['stats']
            own=prior[name]['stats']
            require(own[0]==stat[0],'两组历史平均数的分母不同')
        elif name in prior:
            stat=prior[name]['stats']
            own=None
        else:
            require(same and same['mode']=='black','缺少历史路线')
            stat=same['metrics']['self']['stats']
            own=None
        count=int(r['H'])
        avg=checked(stat,count,r['Q'],r['I'],r['J'],count-int(r['R']))
        entries.append(dict(avg=avg,ownAvg=own[1] if own else None))
        if own:
            same['cameraStudy']=dict(n=count,own=own[1],standard=avg)
    return entries


def history(raw,previous,groups,cross,route_names,entries):
    records=lookup(groups)
    keys={v+(' · '+route_names[r] if r!='.' else ''):q for (v,r),q in records.items()}
    out={'new':[],'markers':[],'black':[],'old':entries}
    for row in previous['new']:
        if row['B'] not in keys:
            require(row['B'].split('.')[0] in {f'v{i}' for i in range(1,7)},'版本找不到')
            out['new'].append({})
            continue
        q=keys[row['B']]
        d=q['metrics']
        if q['mode']=='mono':
            out['new'].append({'deltaAvg':d['delta']['stats'][1]})
            continue
        mark=q['ids'].index('main_right') if row['C']=='右主翼' else None
        value=checked(observations(d['self'],mark),row['H'],row['Q'],row['I'],row['J'])
        held=checked(observations(d['hold'],mark),row['paired'])
        out['new'].append({'avg':value,'heldAvg':held})
    sign={'棋盘角点':'saddle','圆环中心':'ring','散斑同名':'speckle'}
    for row in previous['markers']:
        q=keys[row['B']]
        m=q['metrics'][{'位移差':'delta','位置差':'absolute'}[row['metric']]]
        if row['C']=='棋盘与圆环':
            pts=[m['points'][q['ids'].index(k)] for k in ('saddle','ring')]
            n=sum(r[0] for r in pts)
            require(sum(r[5] for r in pts)==row['within'],'标记点数值不一致')
            stat=[n,math.fsum(r[0]*r[1] for r in pts)/n]
        else:
            mark=None if row['C']=='全部同名' else q['ids'].index(sign[row['C']])
            stat=observations(m,mark)
        out['markers'].append({'avg':checked(stat,row['E'],row['Q'],row['I'],row['J'],row['within'])})
    methods={'直接三维点回投':'self','构型与姿态回投':'rigid',
             '独立留机 · 直接交会':'hold','独立留机 · 刚体预测':'poseHold'}
    for row in previous['black']:
        kind=row['test']
        q=keys[row['B']]
        if kind=='两两互投 · 12 次均达标':
            out['black'].append({})
            continue
        if kind=='两两互投 · 逐次预测':
            stat=cross[row['B']][row['C']]
        else:
            stat=time_slice(q,q['metrics'][methods[kind]],row['C'])
        out['black'].append({'avg':checked(stat,row['H'],row['Q'],row['I'],row['J'],row['pass'])})
    key="data=JSON.parse($('payload').textContent)"
    raw=change(raw,key,key+"\nconst averages="+js(out)+";\nfor(const [table,rows] of Object.entries(averages))"
               "rows.forEach((v,i)=>Object.assign(data[table][i],v));")
    raw=change(raw,'← 总对比</a>','← 总对比</a>　<a style="color:inherit" href="./误差分析总览.html">误差分析与回放</a>')
    raw=change(raw,"n('H','可核对'),pct('ok','≤1 px'),","n('H','可核对'),px('avg','平均 px'),pct('ok','≤1 px'),")
    raw=change(raw,"px('J','最大 px'),['K','用时 s','sec']","px('J','最大 px'),px('ownAvg','原机参数另算 px'),['K','用时 s','sec']")
    raw=change(raw,'原版使用的图像与标定不同。','均值按每项等权计算。v1 至 v6 沿用旧表，没有逐项均值。v8、v8.1、v9、v9.1 的旧表指标均能用 v8.2 的相机参数复现，原机参数结果另列。原版使用的图像与标定不同。')
    raw=change(raw,"n('H','回投数'),","n('H','回投数'),px('avg','回投平均 px'),")
    raw=change(raw,"n('paired','留机数'),","n('paired','留机数'),px('heldAvg','留机平均 px'),px('deltaAvg','单机平均位移差 px'),")
    raw=change(raw,"pct('whole','占全部'),","pct('whole','占全部'),px('avg','平均 px'),")
    raw=change(raw,"pct('ok','比例'),px('Q','中位 px')","pct('ok','比例'),px('avg','平均 px'),px('Q','中位 px')")
    return raw
