"""同帧两组跨度对相对深度的分辨能力。无法独立于焦距和运动模型测出米制深度。"""
from build_view import complete
from recording import *

def fit(p):
    q=p-p.mean(1,keepdims=True)
    x=q[:,:,0]+1j*q[:,:,1]
    z=x@x[0].conj()/(abs(x[0])**2).sum()
    if not np.isfinite(z).all() or not np.all(abs(z)>0):raise ValueError('平面匹配退化')
    return abs(z),np.angle(z,deg=True),np.abs(x-z[:,None]*x[0])

def main():
    g=np.load(LAB/'work/target/corners.npz')
    r=complete('v7.5')
    d=np.load(r/'artifacts/target.npz')
    np.testing.assert_array_equal(g['frame'],d['frame'])
    np.testing.assert_array_equal(g['t'],d['t'])
    with Session('target_depth','比例观测性复核',len(d['t']),'frame_000414-frame_002432') as log:
        with log.stage('measure'):
            corners,angle1,err1=fit(g['xy'])
            marks,angle2,err2=fit(d['pos'])
            spread=abs(corners-marks)
            table(log.art/'标记尺度交叉核验.csv','帧号,相对采集_秒,棋盘七角尺度比,三点尺度比,两种比值绝对差,棋盘平面角_deg,三点平面角_deg,角点最大残差_px,标记最大残差_px'.split(','),
                  zip(d['frame'],d['t'],corners,marks,spread,angle1,angle2,err1.max(1),err2.max(1),strict=True))
            def summary(v):return dict(zip(['median','p95','maximum'],np.percentile(v,[50,95,100]).tolist()))
            diag=dict(source=r.name,frames=len(marks),scale_disagreement=summary(spread),maximum_relative_change=float(abs(marks-1).max()),
                       markers_px=summary(err2),corners_px=summary(err1),interpretation='仅当目标平行于像面且刚性平移或平面内转动时，像上尺度比才等于相机深度反比。两组尺度相互不符，不能从细小变化换算独立深度。')
            save(log.out/'observability.json',diag)
            log.update(completed_images=len(marks),export_complete=True)
        print(diag['scale_disagreement'],diag['maximum_relative_change'])
if __name__=='__main__':main()
