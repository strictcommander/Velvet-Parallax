"""逐个身份公开可观测范围、争议、缺失和重获，不把无观测的构型投影算作实测。"""
import numpy as np
from scipy.spatial.transform import Rotation
from black_data import CAMERAS, FRAMES, holdout, report
from black_audit import tracks
from black_export import output
from black_replay import diagnostics
from verify_geometry import distribution


def summarize(result, folder):
    f = result['frames']
    np.testing.assert_array_equal(f,FRAMES)
    found = result['ids']>=0
    multi = found.sum(axis=1)
    seen = multi>0
    duplicate = result['ambiguous'] & found
    err = diagnostics(result)
    delta = tracks(f,seen)
    held = holdout(f)
    summary = {}
    columns = ('范围,身份,首次帧,末次帧,时刻总数,测得时刻,未测时刻,单机时刻,多机时刻,实测观测,'
               '争议观测,分段首见,相邻延续,消失重获,重获前最长空缺,刚体中位_px,刚体P95_px,'
               '刚体最大_px,一像素内,一像素内比例,机位观测数按相机顺序')
    with output(folder,'逐身份统计.csv',columns) as write:
        for key,desc,part in [('all','全段',np.ones(len(f),bool)),('development','开发',~held),
                               ('holdout','留出',held)]:
            counts = seen[part].sum(0)
            support = (multi[part]>=2).sum(0)
            summary[key] = dict(identities=int(len(counts)), observed=int((counts>0).sum()),
                                multiple_views=int((support>0).sum()), unobserved=int((counts==0).sum()),
                                observed_frames=distribution(counts), stereo_frames=distribution(support),
                                cameras=CAMERAS)
            for k, label in enumerate(counts):
                mask = seen[:,k]&part
                frames = f[mask]
                loc = found[:,:,k]&part[:,None]
                e = distribution(err[:,:,k][loc],pixels=True)
                gaps = delta[mask,k]
                again = gaps[gaps>0]
                write([desc,f'K{k+1:04d}',frames[0] if label else None,frames[-1] if label else None,
                       part.sum(),label,part.sum()-label,label-support[k],support[k],loc.sum(),
                       (loc & duplicate[:,:,k]).sum(),(gaps<0).sum(),(gaps==0).sum(),len(again),
                       again.max() if len(again) else None,e['median'],e['p95'],e['maximum'],
                       e['within_one'],e['within_one_of_expected'],' / '.join(map(str,loc.sum(0)))])
    h = result['pose']
    good = np.isfinite(h).all((1,2))
    both = good[1:] & good[:-1]
    border = held[1:] != held[:-1]
    distance = np.linalg.norm(np.diff(h[:,:,3],axis=0),axis=1)*1000
    angle = np.full(len(both),np.nan)
    if both.any():
        rot = h[1:][both,:,:3]@h[:-1][both,:,:3].transpose(0,2,1)
        angle[both] = np.degrees(Rotation.from_matrix(rot).magnitude())
    common = (seen[1:]&seen[:-1]).sum(1)
    common_cam = (found[1:]&found[:-1]).sum((1,2))
    with output(folder,'相邻时刻.csv','起始帧,终止帧,跨分段,两帧有解,同编号数,同机同编号数,原点距离_mm,旋转距离_deg') as write:
        for i in range(len(both)):
            write([f[i],f[i+1],int(border[i]),int(both[i]),common[i],common_cam[i],distance[i],angle[i]])
    summary['transitions'] = {name:dict(distance_mm=distribution(distance[sel]),
                                       rotation_deg=distribution(angle[sel]))
                              for name,sel in [('all',np.ones(len(both),bool)),('boundary',border),
                                               ('inside',~border)]}
    summary['meaning'] = ('跨段只检查冻结结果，不传递跟踪状态。逐身份多机时刻按同时实测机数计算，'
                          '直接三维仍以三角测量的可解标志为准。')
    report(folder/'编号与分段统计.json',summary)
    return summary
