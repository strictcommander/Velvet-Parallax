"""在完整帧序上比较识别覆盖、共同观测的偏差和独立人工粗标注。"""
from geometry import *
from collections import Counter
def human():
    y=np.full((len(FRAMES),4,4,2),np.nan)
    for f in ROOT.glob('v6/datasets/pilot_review_*/annotations/*.json'):
        cam,n,*_=f.stem.split('_')
        review=json.loads(f.read_text())
        for i,key in enumerate(MARKS):
            if review['points'][key]['state']=='measurable':
                y[int(n)-FIRST,CAMS.index(cam),i]=review['points'][key]['xy']
    assert np.isfinite(y[...,0]).sum()==106
    return y
def six():
    y=np.full((len(FRAMES),4,4,2),np.nan)
    for a in csv.DictReader(one('v6/results/*/*坐标明细.csv').open(encoding='utf-8-sig')):
        if a['identified']=='True':
            y[int(a['frame'])-FIRST,CAMS.index(a['camera']),MARKS.index(a['identity'])]=float(a['x_top']),float(a['y_top'])
    return y
def compare(obs,ref,mask):
    z=ref[mask];p=obs[mask]
    d=np.linalg.norm(p-z,axis=-1)
    q=d[np.isfinite(d)]
    return dict(accepted=int(np.isfinite(p[...,0]).sum()),reference=int(np.isfinite(z[...,0]).sum()),
                overlap=len(q),median_px=float(np.median(q)) if len(q) else None,
                p95_px=float(np.percentile(q,95)) if len(q) else None,maximum_px=float(np.max(q)) if len(q) else None,
                rmse_px=float(np.sqrt(np.mean(q**2))) if len(q) else None,
                within_1=int((q<=1).sum()),within_20=int((q<=20).sum()),outside_20=int((q>20).sum()))
def validation(obs):
    val=validation_frames()
    r={'v4':legacy('v4'),'v5':legacy(),'v6':six(),'current':obs}
    out={}
    for k,ref in list(r.items())[:2]:
        a=obs;b=ref
        if k=='v4':a=obs[:,:,1:2];b=ref[:,:,1:2]
        for n,t in [('all',np.ones(len(FRAMES),bool)),('holdout',val)]:
            out[k+'_'+n]=compare(a,b,t)
    h=human()
    for k,v in r.items():
        out['visual_'+k]=compare(v,h,np.ones(len(FRAMES),bool))
        if k=='v4':out['visual_'+k]=compare(v[:,:,1:2],h[:,:,1:2],np.ones(len(FRAMES),bool))
    return out
if __name__=='__main__':
    import sys
    obs=np.load(sys.argv[1])['obs']
    for name,a in validation(obs).items():print(name,a)
