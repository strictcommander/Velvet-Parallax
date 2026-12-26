"""在只读归档中计算误差，保留每个版本的相机、时间、身份和缺失状态。"""
import argparse
import csv
import gzip
import io
import json
import zipfile
from pathlib import Path
import numpy as np


# 所有区间均为左开右闭，第一组包含零。
BINS = np.array([.25, .5, 1., 2., 5., 10., 25., 100., 500.])
CAMERAS = ['BC-PC01-C0', 'BC-PC01-C1', 'BC-PC08-C0', 'BC-PC08-C1']
BRANCHES = ['co', 'boots', 'next']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def one(folder, pat):
    paths = list(folder.glob(pat))
    require(len(paths) == 1, f'{folder} 下 {pat} 匹配 {len(paths)} 项')
    p = paths[0]
    require(p.resolve() == p.absolute(), f'拒绝跟随链接 {p}')
    return p


def table(path):
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def clean(arr, precision=6):
    a = np.round(arr, precision)
    require(not np.isinf(a).any(), '含无穷值')
    return np.where(np.isnan(a), None, a).tolist()


def source(path):
    return str(path.relative_to(Path.cwd()) if path.is_absolute() else path)


def summary(x):
    if not x.size:
        return [0, None, None, None, None, 0, None]
    # 使用逐项欧氏距离的算术平均。统计之前不作舍入。
    med, high = np.percentile(x, [50., 95.])
    return [int(x.size), float(x.mean()), float(med), float(high), float(x.max()),
            int(np.sum(x <= 1)), float(np.sqrt(np.mean(x*x)))]


def measure(q, key, values, opportunities, *, xy=None, pred=None, scope=None,
            groups=None, labels=None, ids=None, ambiguity=None):
    """三个维度依次为时刻、机位或配对、物点。全空帧用 null 单独保留。"""
    v = np.asarray(values, float)
    if v.ndim == 1:
        v = v[:, None, None]
    require(v.ndim == 3 and v.shape[0] == q['n'], key)
    valid = np.isfinite(v)
    require(not np.isinf(v).any() and not np.any(v[valid] < 0), key + ' 非距离')
    if scope is not None:
        valid &= scope[:, None, None]
    f, c, k = np.nonzero(valid)
    a = v[valid]
    st = summary(a)
    require(0 <= len(a) <= opportunities, f'{key} {len(a)} / {opportunities}')
    series = [None] * len(v)
    bounds = np.searchsorted(f, np.arange(len(v) + 1))
    peaks = []
    for frame, (i, j) in enumerate(zip(bounds[:-1], bounds[1:])):
        if i == j:
            continue
        z = a[i:j]
        m = int(i + np.argmax(z))
        # 每帧的最大值只用于定位。所有均值和分布始终使用原测量。
        row = [int(j - i), int(np.sum(z <= 1)), float(np.mean(z)), float(a[m]),
               int(c[m]), int(k[m])]
        if xy is not None:
            pt = xy[frame, c[m], k[m]]
            require(np.isfinite(pt).all(), key + ' 峰值缺失坐标')
            row += np.round(pt, 4).tolist()
        if pred is not None:
            pt = pred[frame, c[m], k[m]]
            require(np.isfinite(pt).all(), key + ' 峰值预测无效')
            row += np.round(pt, 4).tolist()
        series[frame] = row
        peaks.append(frame)
    top = sorted(peaks, key=lambda i: -series[i][3])[:12]
    def by(index, size):
        # 每一项只分配给一个组，核对分组前后总数及总距离。
        order = np.argsort(index, kind='stable')
        limits = np.searchsorted(index[order], np.arange(size + 1))
        stats = [summary(a[order[l:r]]) for l, r in zip(limits, limits[1:])]
        require(sum(s[0] for s in stats) == st[0], '分组遗漏')
        require(abs(sum(s[0]*(s[1] or 0) for s in stats) - a.sum()) <= max(1., a.sum())*1e-11, '总和变化')
        return stats
    bins = np.bincount(np.searchsorted(BINS, a, side='left'), minlength=len(BINS)+1)
    require(bins.sum() == st[0] and bins[:3].sum() == st[5], '区间边界不一致')
    item = dict(stats=st, expected=int(opportunities), bins=bins.tolist(), series=series,
                top=top, cams=by(c,v.shape[1]), points=by(k,v.shape[2]))
    if labels is not None:
        item['labels'] = labels
    if ids is not None:
        item['ids'] = ids
    if groups:
        item['parts'] = {label:summary(a[mask[f]]) for label, mask in groups.items()}
    if ambiguity is not None:
        conflict = ambiguity[valid]
        item['parts'] = {'记录有争议':summary(a[conflict]), '未记录争议':summary(a[~conflict])}
    require(sum(t[0] for t in series if t) == len(a), key + ' 时序遗漏')
    q['metrics'][key] = item


def cameras(T):
    return clean(-np.einsum('cji,cj->ci', T[:, :, :3], T[:, :, 3]), 8)


def scalar(q, key, val, total, groups=None):
    measure(q, key, val, total, labels=['整机'], ids=['整机'], groups=groups)


def mono(q, root, obs, rows):
    shape = obs.shape[:3]
    reference = np.full_like(obs, np.nan)
    fields = [np.full(shape, np.nan) for _ in range(2)]
    for r in rows:
        if r['版本'] != q['v']:
            continue
        i = int(r['帧号']) - q['first']
        j = q['ids'].index(r['标记'])
        require(0<=i<q['n'] and np.isnan(fields[0][i,0,j]), '单机索引重复')
        a = np.array([float(r['实测x']),float(r['实测y'])])
        require(np.max(np.abs(a - obs[i,0,j])) < 1e-8, '单机与原表不同')
        reference[i,0,j] = [float(r['参考零基x']),float(r['参考零基y'])]
        fields[0][i,0,j] = float(r['位移差px'])
        fields[1][i,0,j] = float(r['绝对坐标差px'])
    ref_delta = reference - reference[:1] + obs[:1]
    for key, pred, value in zip(('delta','absolute'),(ref_delta,reference),fields):
        require(np.isfinite(value).all(), key + ' 单机缺测')
        require(np.allclose(np.linalg.norm(obs-pred,axis=-1),value,rtol=0,atol=1.e-9), '单机距离不一致')
        measure(q,key,value,value.size,xy=obs,pred=pred)


def paircheck(q, zf, filename):
    # 原复核分三种两两组合。同一物点可出现三次，不可当作三次独立实验。
    data = np.full((q['n'],3,len(q['ids'])), np.nan)
    full = 0
    with zf.open(filename) as f:
        for r in csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig', newline='')):
            if r['四机同号'] != '1':
                continue
            full += 1
            if r['两对都解出'] != '1':
                continue
            a,b,c = int(r['帧号'])-q['first'],int(r['配对号'])-1,q['ids'].index(r['编号'])
            require(0<=a<q['n'] and 0<=b<3 and np.isnan(data[a,b,c]), filename)
            data[a,b,c] = float(r['交会差mm'])
    measure(q,'pair',data,full,labels=['01 对 23','02 对 13','03 对 12'])


def white(v, base, route, zf, singles, extra=False):
    d = base if route=='.' else base / route
    file = d / 'measurements.npz'
    with np.load(file,allow_pickle=False) as a:
        obs, xyz, err = a['obs'],a['xyz'],a['error_px']
        frames, cams, ids = a['frames'],a['cameras'].tolist(),a['identities'].tolist()
        T = a['T']
    single = cams == ['single']
    n, nc, nk, dims = obs.shape
    require(np.array_equal(frames,np.arange(414,2433) if single else np.arange(135,871)), '帧号不连续')
    require(dims == 2 and (single or cams==CAMERAS) and xyz.shape==(n,nk,3), '轴错误')
    measured = np.isfinite(obs[...,0])
    require(np.array_equal(measured,np.isfinite(obs[...,1])), '单坐标缺失')
    direct = np.isfinite(xyz[...,0])
    q = dict(v=v, route=route, extra=extra, first=int(frames[0]), n=n, cams=cams, ids=ids,
             source=source(file), count=int(measured.sum()), direct=int(direct.sum()),
             slots=int(measured.size), mode='mono' if single else 'white', metrics={},
             obsCount=measured.sum((1,2)).tolist(), xyzCount=direct.sum(1).tolist())
    if not single:
        q['camPos'] = cameras(T)
        q['xyz'] = clean(xyz, 7)
    if single:
        mono(q, base, obs, singles)
    else:
        require(not (np.isfinite(err)&~measured).any(),'残差缺点')
        measure(q,'self',err,q['count'],xy=obs)
        if not extra:
            name = 'single' if route=='.' else route
            held = np.full(err.shape,np.nan)
            seen = np.zeros(err.shape,dtype=bool)
            for r in table(base / '核验' / (name+'_固定对应留机.csv')):
                f = int(r['帧'])-q['first']
                slot = f,cams.index(r['留出机']),ids.index(r['身份'])
                require(0<=f<n and not seen[slot] and measured[slot], '留机键有误')
                seen[slot] = True
                if r['预测偏差_px']:
                    held[slot] = float(r['预测偏差_px'])
            require(np.array_equal(seen,measured), '留机缺行')
            measure(q,'hold',held,q['count'],xy=obs)
            paircheck(q,zf,v+('' if route=='.' else '_'+route)+'.csv')
    q['uv'] = [[[int(c),int(j),round(float(obs[i,c,j,0]),4),round(float(obs[i,c,j,1]),4)]
                for c,j in zip(*np.nonzero(measured[i]))] for i in range(n)]
    if (d/'poses.npz').is_file():
        with np.load(d/'poses.npz',allow_pickle=False) as ref, np.load(d/'marker_poses.npz', allow_pickle=False) as mark:
            mask = ref['marker_pose'].astype(int) + 2*ref['outline'].astype(int)
            require(np.array_equal(np.isfinite(ref['poses'][:,0,0]),mask>0) and mask.max()<=2,'姿态状态有误')
            q['poseSource'] = mask.tolist()
            q['shape'] = clean(mark['body'],8)
            q['fit'] = clean(np.einsum('tij,kj->tki',ref['poses'], np.c_[mark['body'],np.ones(nk)]),7)
        if (d/'outline/analysis.npz').is_file():
            with np.load(d/'outline/analysis.npz',allow_pickle=False) as out:
                target=out['target'].astype(bool)
                for key,field in [('outPos','position_difference_mm'),('outAng','angle_difference_deg')]:
                    a=out[field]
                    require(not np.isfinite(a[~target]).any(),'轮廓段不符')
                    scalar(q,key,a,int(target.sum()),{'最终使用':mask==2, '未采用':(mask==0)&target})
    return q

def black(v, base, review, cross):
    root = base / '纯黑点成果'
    file = root / '全段世界坐标.npz'
    with np.load(file,allow_pickle=False) as z:
        ids = z['ids'].tolist()
        cams = z['cameras'].tolist()
        obs = z['obs']
        test = z['holdout']
        frames = z['frames']
        centers = cameras(z['T'])
        disputed = z['ambiguous']
    n, nc, nk, _ = obs.shape
    require(cams==CAMERAS and np.array_equal(frames,np.arange(135,871)), '黑点坐标轴')
    known = np.isfinite(obs[...,0])
    q = dict(v=v,mode='black',route='.',extra=False,first=135,n=n,cams=cams,ids=ids,
             count=int(known.sum()),slots=int(known.size),source=source(file),
             metrics={},camPos=centers,obsCount=known.sum((1,2)).tolist(),test=test.astype(int).tolist())
    tri = np.full(known.shape,np.nan)
    rigid = np.full(known.shape,np.nan)
    used = np.zeros_like(known)
    ik = {k:i for i,k in enumerate(ids)}
    ic = {c:i for i,c in enumerate(cams)}
    with (root/'逐点回放/各机像素.csv').open(encoding='utf-8-sig',newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        require(header[7:9]==['三角重投影_px','刚体重投影_px'], '字段顺序')
        for count, r in enumerate(reader,1):
            if r[4]=='0':
                continue
            key = int(r[0])-135, ic[r[1]], ik[r[3]]
            require(not used[key] and 0<=key[0]<n, '黑点重复键')
            used[key] = True
            if r[7]:
                tri[key] = float(r[7])
            if r[8]:
                rigid[key] = float(r[8])
    require(count==known.size and np.array_equal(used,known), '黑点归档不完整')
    dc = np.isfinite(tri).any(1).sum(1)
    q['xyzCount'] = dc.tolist()
    q['direct'] = int(dc.sum())
    q['poseSource'] = np.where(dc>=3,1,3).tolist()
    measure(q,'self',tri,q['count'],xy=obs,ambiguity=disputed)
    measure(q,'rigid',rigid,q['count'],xy=obs,ambiguity=disputed)
    with np.load(root/'独立留机/留机独立观测.npz',allow_pickle=False) as z:
        require(np.array_equal(z['frames'],frames), '留机帧序')
        uv = z['observed']
        count = np.isfinite(uv[...,0])
        disagree = z['conflict']
        for mode, long, short in [('direct','hold','test'),('rigid','poseHold','poseTest')]:
            pred = z['projected_'+mode]
            field = z['error_'+mode]
            require(np.allclose(field,np.linalg.norm(pred-uv,axis=-1),equal_nan=True), '独立留机距离不一致')
            measure(q,long,field,count.sum(),xy=uv,pred=pred,ambiguity=disagree)
            measure(q,short,field,count[test].sum(),xy=uv,pred=pred,scope=test,ambiguity=disagree)
    rows = list(table(review/'原版单向对照/逐帧对照.csv'))
    require(np.array_equal([int(r['帧号']) for r in rows], frames), '位姿对照帧序')
    groups = {label:np.array([r[k]=='1' for r in rows]) for label,k in
              [('留出时段','留出'),('原参考无白点','原无白点'),('原参考靠轮廓','原轮廓')]}
    require(np.array_equal(groups['留出时段'],test), '留出范围不一致')
    for key, field in [('dist','位置差_mm'),('ang','旋转距离_deg'),('roll','横滚差_deg'),
                       ('pitch','俯仰差_deg'),('yaw','偏航差_deg')]:
        a = np.abs([float(r[field]) if r[field] else np.nan for r in rows])
        scalar(q,key,a,n,groups)
    if cross is not None:
        with np.load(cross,allow_pickle=False) as z:
            gap = np.full((n,3,nk), np.nan)
            f = z['frame']-135
            k = z['identity_zero']
            require(len(set(zip(f.tolist(),k.tolist())))==len(f), '双机互投重复')
            gap[f,:,k] = z['gap_mm']
            require(np.array_equal(test[f],z['holdout']), '双机分段不一致')
            measure(q,'pair',gap,len(f)*3,labels=['01 对 23','02 对 13','03 对 12'],groups={'留出时段':test})
    return q


def save(dest,q):
    path = dest/(q['v']+'_'+q['route'].replace('.','full')+('_near' if q['extra'] else '')+'.json.gz')
    encoded = json.dumps(q,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()
    with path.open('xb') as f:
        f.write(gzip.compress(encoded,compresslevel=4,mtime=0))
    print(path.name, path.stat().st_size, q['count'], {k:v['stats'][0] for k,v in q['metrics'].items()},flush=True)


def main():
    parser = argparse.ArgumentParser(description='读取归档提取对照误差。只在新的输出目录生成可视化数据。')
    parser.add_argument('context',type=Path,help='包含归档目录索引的 JSON')
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    dest = args.output
    require(dest.resolve().is_relative_to(Path.cwd().resolve()) and not dest.exists(),'需要项目内新目录')
    manifest = json.loads(args.context.read_text('utf8'))
    dest.mkdir()
    rows = list(table(Path(manifest['single'])))
    with zipfile.ZipFile(manifest['pairs']) as zf:
        for v, root in manifest['versions'].items():
            base = Path(root)
            require(base.is_dir() and base.resolve()==base.absolute() and base.resolve().is_relative_to(Path.cwd()),'归档目录无效')
            if v in manifest['reports']:
                cross = manifest.get('black_pairs',{}).get(v)
                save(dest,black(v,base,Path(manifest['reports'][v]),cross))
            else:
                routes = [k for k in BRANCHES if (base/k/'measurements.npz').exists()]
                require(bool(routes)!=(base/'measurements.npz').exists(),'路线有歧义')
                for route in routes or ['.']:
                    save(dest,white(v,base,route,zf,rows))
        if 'near' in manifest:
            for route in BRANCHES:
                base = Path(manifest['near'])/route/'after'
                q = white('v7.3',base,'.',zf,rows,True)
                q['route'] = route
                save(dest,q)
    with (dest/'完成.json').open('x',encoding='utf8') as f:
        json.dump({p.name:p.stat().st_size for p in sorted(dest.glob('*.json.gz'))},f,ensure_ascii=False)


if __name__ == '__main__':
    main()
