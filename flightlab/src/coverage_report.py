from tracks import *
from eval_marks import human,validation,compare
def right_manual():
    z=np.full((len(FRAMES),4,1,2),np.nan)
    contour=np.full_like(z,np.nan)
    r=one('v1/results/*坐标明细.csv')
    for a in csv.DictReader(r.open(encoding='utf-8-sig')):
        if a['识别状态']!='1':continue
        idx=int(a['图片名'][6:12])-FIRST,CAMS.index(a['相机']),0
        assert np.isnan(z[idx]).all()
        z[idx]=float(a['x_像素']),2999-float(a['y_像素'])
        if a['轮廓中心x_像素']:contour[idx]=float(a['轮廓中心x_像素']),2999-float(a['轮廓中心y_像素'])
    return z,contour
def score(obs):
    report=validation(obs)
    right=obs[:,:,1:2]
    for title,sample in zip(['v1_semi','v1_contour'],right_manual()):
        for tag,mask in (('all',np.ones(len(FRAMES),bool)),('holdout',validation_frames())):
            report[title+'_'+tag]=compare(right,sample,mask)
    for k,r in report.items():
        r.update(count_ratio=r['accepted']/r['reference'],retained_fraction=r['overlap']/r['reference'],within_one_fraction=r['within_1']/r['reference'])
    return report
