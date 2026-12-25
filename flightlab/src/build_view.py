"""从正式运行目录构建轨迹回放，测量表用原始精度导出。"""
from recording import *
from geometry import centers
import gzip,base64
from pathlib import Path
SRC=Path(__file__).resolve().parent
def getj(f):return json.loads(f.read_text())
def complete(v):
    # 以时间戳排序，版本号字符串的顺序不代表发布时间。
    results=sorted((LAB/v/'results').glob('*/pipeline_complete.json'),key=lambda p:p.parent.name[-22:])
    if not results:raise FileNotFoundError(v)
    folder=results[-1].parent
    if not getj(results[-1])['completed']:raise ValueError(v)
    return folder
def convert(arr,n=6):
    # 保留空缺。只有单条向量全部缺失时才编码为 null。
    b=np.round(arr,n)
    def node(a):
        if isinstance(a,list):
            if a and not isinstance(a[0],list) and not np.isfinite(a).any():return None
            return [node(x) for x in a]
        return a if np.isfinite(a) else None
    return node(b.tolist())
def compressed(path):
    b=path.read_bytes()
    return dict(name=path.name,length=len(b),gz=base64.b64encode(gzip.compress(b,6,mtime=0)).decode('ascii'))
def data(air,board,inspection,warning):
    config=getj(air/'configuration.json')
    y=np.load(air/'association.npz')
    wd=np.load(air/'artifacts/world.npz')
    raw=getj(air/'recognition_complete.json')
    T=y['T']
    C=centers(T)
    A=y['poses'];obs=y['obs']
    ncam=np.isfinite(obs[...,0]).any(2).sum(1)
    count=np.isfinite(obs[...,0]).sum((1,2))
    group=np.isfinite(A[:,0,0])
    assert (len(FRAMES),4,4,2)==obs.shape
    assert np.isfinite(wd['euler'][:,0]).tolist()==group.tolist()
    tri=wd['xyz'];err=wd['reprojection']
    peak=np.max(np.where(np.isfinite(err),err,-np.inf),axis=2)
    peak[~np.isfinite(peak)]=np.nan
    boarddata=np.load(board/'artifacts/target.npz')
    bq=getj(board/'quality.json')['current']
    bs=getj(board/'recognition_complete.json')
    md=getj(inspection/'artifacts/media.json')
    assert md['cameras']==CAMS and md['frames']==FRAMES.tolist()
    np.testing.assert_array_equal(md['ticks'],wd['stamp'])
    np.testing.assert_array_equal(md['target_frames'],boarddata['frame'])
    with (board/'artifacts/逐帧参考偏差.csv').open(encoding='utf-8-sig') as f:
        be=np.array([float(r['距离_px']) for r in csv.DictReader(f)]).reshape(-1,3)
    v=getj(air/'pipeline_complete.json')['version']
    calib=ROOT/config['calibration']
    assert calib.resolve().is_relative_to(LAB)
    foot=np.load(calib)['ground']
    # 用四路白点覆盖最多、离像面边缘最远的实测帧作为初始图。
    margins=np.minimum(obs,[4095,2999]-obs)
    margin=np.min(np.where(np.isfinite(margins),margins,0),axis=(1,2,3))
    pick=int(np.argmax(np.where(group,count+margin/5000,-1)))
    outline=wd['outline'] if 'outline' in wd.files else np.zeros(len(group),bool)
    geometry=config.get('geometry')
    if geometry:
        b=np.load(ROOT/geometry)
        np.testing.assert_array_equal(b['valid'].astype(bool),outline)
        nc=np.asarray(b['camera_line_count'])
        if nc.shape!=(len(FRAMES),4):raise ValueError('轮廓统计长度异常')
        support=np.where(outline,np.count_nonzero(nc,axis=1),0)
    else:
        if outline.any():raise ValueError('缺少轮廓数据')
        support=np.zeros(len(FRAMES),int)
    output=dict(names=CAMS,air=dict(version=v,start=FIRST,outline=outline.tolist(),edgeViews=support.tolist(),
       tracker=config.get('recognition_version',v),count=int(count.sum()),poses=int(group.sum()),pick=pick,
       center=convert(A[:,:,3]),R=convert(A[:,:,:3]),body=convert(y['body']),fit=convert(wd['fitted']),tri=convert(tri),
       err=convert(peak,5),euler=convert(wd['euler'],5),xy=convert(obs,4),views=ncam.tolist(),cams=convert(C),ground=convert(foot),
       t=convert(wd['t'],9),stamp=wd['stamp'].astype(str).tolist(),q=getj(air/'quality.json'),baseline=float(np.linalg.norm(C[0]-C[1])),
       seconds=raw['wall_seconds'],fps=raw['aggregate_images_per_second'],warning=warning),
       board=dict(version='CoTracker3 · v7.5',start=int(boarddata['frame'][0]),t=convert(boarddata['t'],6),
       xy=convert(boarddata['pos']),plane=convert(boarddata['plane']),err=convert(be),stamp=md['raw_names'],q=bq,
       seconds=bs['total_seconds'],fps=bs['aggregate_fps']))
    paths={'a':[air/'artifacts'/name for name in ['飞机位置与姿态.csv','飞机四点三维坐标.csv','四点坐标明细.csv','相机内外参.json','采集时间.csv','分阶段计时.csv','模型运行时间.csv']],
           'b':[board/'artifacts'/name for name in ['三种标记点坐标明细.csv','逐帧参考偏差.csv','坐标系.json','原图测量时间.csv']]}
    if geometry:
        paths['a'].extend([air/'artifacts'/name for name in ['机体到世界变换.csv','轮廓姿态证据.csv']])
    paths['b'].append((board.parents[2]/'v7.4_CoTracker3/results'/getj(board/'configuration.json')['initializer']/'artifacts/采集与处理时间.csv'))
    return output,paths
def serialize(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
def build(log,version,warning):
    a=complete(version)
    b=complete('v7.5')
    ins=complete('inspection')
    with log.stage('load'):
        d,files=data(a,b,ins,warning)
        sizes={p.name:p.stat().st_size for f in files.values() for p in f}
        packs={key:[compressed(p) for p in f] for key,f in files.items()}
        for v in packs.values():
            for file in v:
                if file['length']!=len(gzip.decompress(base64.b64decode(file['gz']))):raise ArithmeticError(file['name'])
    with log.stage('publish'):
        output=log.art
        html=(SRC/'view.html').read_text()
        values={'/*STYLE*/':(SRC/'view.css').read_text(),'/*DATA*/null':serialize(d),'/*FILES*/null':serialize(packs),
                '/*SCRIPT*/':(SRC/'scene.js').read_text()+'\n'+(SRC/'view.js').read_text()}
        for token,v in values.items():
            assert html.count(token)==1
            html=html.replace(token,v)
        assert html.count('/*MEDIA*/null')==1
        with (output/'index.html').open('x') as f:f.write(html)
        (output/'media').symlink_to(ins/'artifacts/media')
        for f in files.values():
            for p in f:(output/p.name).symlink_to(p)
        save(log.out/'sources.json',dict(air=a.name,board=b.name,photos=ins.name,version=version,bytes=sizes))
        log.update(completed_images=4963,export_complete=True)
        print(version,'frames',len(d['air']['t']),len(d['board']['t']),'pick',d['air']['pick']+FIRST,'bytes',len(html.encode()))
    with log.stage('verification'):
        assert len(list((output/'media').glob('a*.jpg')))==736 and len(list((output/'media').glob('b*.jpg')))==2019
        for key,block in [('air',d['air']),('board',d['board'])]:
            assert np.all(np.diff(block['t'])>0)
            assert len(block['xy'])==len(block['stamp'])==len(block['t'])
        assert np.array_equal(np.array([v is None for v in d['air']['center']]),np.array([v is None for v in d['air']['euler']]))
        save(log.out/'verification_complete.json',dict(passed=6+len(sizes),failed=0))
if __name__=='__main__':
    with Session('viewer','轨迹复核',4963,'combined') as log:build(log,sys.argv[1],sys.argv[2])
