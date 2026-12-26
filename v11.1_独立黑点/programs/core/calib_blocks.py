"""在独立场景基准上用不重叠的开发时段留段标定，所有原图对应保留，禁止外层留出参与。"""
from pathlib import Path
import argparse
from itertools import combinations
import numpy as np
from scipy.spatial.transform import Rotation
from calib_scene import CAMS,session,save,centers,now,update,write_table,points
from calib_optics import camera_frame,triangulate,project
from calib_anchor import world
from calib_ties import report,summary,assemble
from calib_match import stats
from calib_identify import CameraBundle,read_blocks,station,joined,LENSES

def evaluate(x,T,P):
    xyz,e,d=report(x,T,P)
    seen=np.isfinite(x[...,0]);count=seen.sum(-1,keepdims=True)
    np.testing.assert_array_equal(np.isfinite(e),seen&(count>=2))
    np.testing.assert_array_equal(np.isfinite(d),seen&(count>=3))
    meta=summary(e,d)
    meta.update(measured=int(seen.sum()),triangulated=int(np.isfinite(xyz[...,0]).sum()),
                single=int(np.count_nonzero(count==1)))
    return e,d,meta

def calibrate(args,base,train,out,name):
    T,P,names,markers,repeat=base
    started=now()
    x=joined(markers,train)
    model=CameraBundle(T,P,x,args.method,args.fixed_centers,args.fit_focal,markers=len(markers),static_weight=args.static_weight)
    grad=model.verify()
    trace=[]
    t,p,_=model.fit(trace)
    camera_frame(t,p)
    # 记录整幅传感器的射线范围，在四角与各边中点检验反畸变可逆性。
    border=np.array([[i,j] for i in (0.,2047.5,4095.) for j in (0.,1499.5,2999.)])
    radii=[float(np.linalg.norm(points(border,q),axis=-1).max()) for q in p]
    X,e=triangulate(markers,t,p)
    tb,A=world(X,names,t)
    camera_frame(tb,p)
    pred=project(X,t,p)[0]
    delta=np.linalg.norm(pred-repeat,axis=-1)
    np.testing.assert_array_equal(np.isfinite(e),np.isfinite(delta))
    change=np.degrees(Rotation.from_matrix(t[:,:,:3]@T[:,:,:3].transpose(0,2,1)).magnitude())
    C=centers(t)
    baselines={f'{i}_{j}':float(np.linalg.norm(C[i]-C[j])) for i,j in combinations(range(len(t)),2)}
    truth=dict(name=name,started=started,finished=now(),gradient_error=grad,iterations=len(trace),
        station_A=stats(e[np.isfinite(e)]),station_B=stats(delta[np.isfinite(delta)]),max_normalized_radius=radii,
        orientation_change_deg=change.tolist(),center_movement_mm=(1000*np.linalg.norm(C-centers(T),axis=1)).tolist(),
        baselines_m=baselines,lens_change=(p-P).tolist(),training_frames=[f.tolist() for f,_,_ in train])
    update(out/'阶段日志.jsonl',truth)
    write_table(out/(name+'_优化过程.csv'),'迭代,试探,阻尼,改前平方和,改后平方和,接受',trace)
    np.savez(out/(name+'.npz'),T=t,P=p,T_base=tb,external_from_base=A,cameras=np.array(CAMS),
        coordinate_system='external_survey',anchors=np.array(names),xyz=X,obs_A=markers,obs_B=repeat,
        frames=np.concatenate([f for f,_,_ in train]),static_A_error=e,static_B_error=delta)
    return t,p,truth

def run(args,out):
    base=station(args.initial)
    T,P,names,markers,repeat=base
    with np.load(args.initial,allow_pickle=False) as seed:
        if 'frames' in seed or 'T_initial' not in seed:raise ValueError('初值必须来自独立固定场景，不能来自黑点拟合')
    blocks=read_blocks(args.blocks)
    if len(blocks)<2:raise ValueError('至少需要两个不重叠的开发时段，每段独立存为一份原始对应')
    save(out/'configuration.json',dict(initial=str(args.initial.resolve()),method=args.method,fixed_centers=args.fixed_centers,
        fit_focal=args.fit_focal,static_weight=args.static_weight,blocks=[dict(source=path,frames=f.tolist(),identities=x.shape[1]) for f,x,path in blocks],
        notes='整段不参与其折标定，物点按本时刻本段编号。不更换原匹配，不借用跨段姿态。单机观测保留但无法独立交会。'))
    folds=[];reference=[];validation=[];row=[]
    for j,(f,x,path) in enumerate(blocks):
        train=blocks[:j]+blocks[j+1:]
        key=f'fold_{j:03d}'
        a,b,model=calibrate(args,base,train,out,key)
        e,d,before=evaluate(x,T,P)
        v,w,after=evaluate(x,a,b)
        np.testing.assert_array_equal(np.isfinite(e),np.isfinite(v))
        np.testing.assert_array_equal(np.isfinite(d),np.isfinite(w))
        np.savez(out/(key+'_observations.npz'),frames=f,cameras=np.array(CAMS),obs=x.transpose(0,2,1,3),
            reference=e.transpose(0,2,1),reference_held=d.transpose(0,2,1),validation=v.transpose(0,2,1),validation_held=w.transpose(0,2,1))
        folds.append(dict(calibration=model,held_frames=f.tolist(),reference=before,validation=after))
        reference.append((e.ravel(),d.ravel()));validation.append((v.ravel(),w.ravel()))
        for i,frame in enumerate(f):
            row.append([j,int(frame),int(np.isfinite(x[i,...,0]).sum()),int(np.isfinite(v[i]).sum()),
                        int(np.sum(v[i]<=1)),int(np.sum(v[i]>1)),int(np.isfinite(w[i]).sum()),int(np.sum(w[i]<=1)),int(np.sum(w[i]>1))])
        print(key,f[0],f[-1],after,flush=True)
    def total(values):
        return summary(*(np.concatenate(q) for q in zip(*values)))
    t,p,all_model=calibrate(args,base,blocks,out,'cameras')
    X=triangulate(markers,t,p)[0]
    colmap=assemble(out,t,p,X[None],markers[None],[-1])
    result=dict(reference=total(reference),validation=total(validation),folds=folds,full=all_model,static_colmap=colmap,
        observed=sum(q['validation']['measured'] for q in folds),single=sum(q['validation']['single'] for q in folds))
    write_table(out/'逐帧留段复核.csv','折号,帧号,原始观测,多机交会,多机1px内,多机过1px,固定对应留机,留机1px内,留机过1px',row)
    save(out/'留段标定.json',result)
    print('全部留段',result['validation'],flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('initial',type=Path)
    cli.add_argument('blocks',nargs='+',type=Path)
    cli.add_argument('--method',choices=LENSES,default='k1')
    cli.add_argument('--fixed-centers',action='store_true')
    cli.add_argument('--fit-focal',action='store_true')
    cli.add_argument('--static-weight',type=float,default=1.,help='固定点相对于运动点的逆方差权重，必须为正')
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    with session('开发段独立标定',args.output) as out:run(args,out)
