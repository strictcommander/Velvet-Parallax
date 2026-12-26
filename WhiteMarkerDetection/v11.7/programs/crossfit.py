"""整段五折独立验收。只复用本次单帧的无身份候选，按时间折隔离其他所有估计量。"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter
import json
import numpy as np
from tracks import AIR,FRAMES,FOUR,ROOT,validation_frames
from candidates import extract,initialize_worker
from field_calibration import current
from four_points import calibrate
from matcher import strict_check
from reconstruction import save,summarize,table,now
from recording import addline


def support(state,other,error):
    single=state>=2
    enough=other>=2
    compared=state==4
    if not np.array_equal(compared,np.isfinite(error)):
        raise ArithmeticError('评分状态与有效误差不匹配')
    return dict(slots=int(state.size),single=int(single.sum()),not_single=int((~single).sum()),
                other_pair=int(enough.sum()),other_pair_but_not_single=int((enough&~single).sum()),
                single_but_no_pair=int((state==2).sum()),unobservable=int((state==3).sum()),
                compared=int(compared.sum()),score=summarize(error))


def report(out,folds,points):
    # 按原始帧号合并。每一帧仅允许在自己所属的验证折中出现一次。
    seen=np.zeros(len(FRAMES),bool)
    groups=np.full(len(FRAMES),-1,dtype=np.int8)
    merged={}
    keys=('observed','others','n_other_views','projected_direct','error_direct','state')
    cameras=np.asarray(AIR)
    names=np.asarray(FOUR)
    for j in range(5):
        held=validation_frames(j)
        folder=out/f'fold_{j}'
        if np.any(seen&held):
            raise ArithmeticError('五折时间区间重复')
        with np.load(folder/'strict_view.npz') as data:
            for k,value in [('held',held),('frames',FRAMES),('cameras',cameras),('identities',names)]:
                np.testing.assert_array_equal(data[k],value)
            if j==0:
                labels=data['state_labels']
            np.testing.assert_array_equal(data['state_labels'],labels)
            if np.any(data['state'][~held]) or np.any(data['state'][held]==0):
                raise ArithmeticError('分折状态异常')
            for key in keys:
                a=data[key]
                if j==0:
                    merged[key]=np.empty_like(a)
                merged[key][held]=a[held]
        seen|=held
        groups[held]=j
    if not seen.all():
        raise ArithmeticError('有时间段未接受检验')
    candidates=np.asarray([[len(a)for a in row]for row in points],np.int32)
    state=merged['state']
    other=merged['n_other_views']
    err=merged['error_direct']
    xy=merged['observed']
    pred=merged['projected_direct']
    np.testing.assert_array_equal(np.isfinite(xy[...,0]),state>=2)
    np.testing.assert_allclose(np.linalg.norm(xy-pred,axis=3),err,rtol=0.,atol=1.e-9,equal_nan=True)
    with (out/'strict_view.npz').open('xb')as fp:
        np.savez(fp,frames=FRAMES,cameras=cameras,identities=names,held=seen,fold=groups,
                 candidates=candidates,state_labels=labels,**merged)
    def pair(v):
        return v.tolist() if np.isfinite(v).all() else ['','']
    def observations():
        for i,c,k in np.ndindex(state.shape):
            yield [int(FRAMES[i]),int(groups[i]),AIR[c],FOUR[k],int(candidates[i,c]),
                   int(other[i,c,k]),str(labels[state[i,c,k]]),*pair(xy[i,c,k]),*pair(pred[i,c,k]),
                   float(err[i,c,k])if np.isfinite(err[i,c,k])else '']
    table(out/'全部留机状态.csv',['帧号','检验折','相机','标记','本机候选数','其余同名机数','状态',
                                   '本机x_px','本机y_px','预测x_px','预测y_px','误差_px'],observations())
    blocks=[]
    for start in range(0,len(FRAMES),16):
        s=slice(start,start+16)
        blocks.append(dict(first=int(FRAMES[s][0]),last=int(FRAMES[s][-1]),fold=int(groups[start]),
                           **support(state[s],other[s],err[s])))
    detail=dict(**support(state,other,err),frames=len(FRAMES),folds=folds,blocks=blocks,
                cameras={name:support(state[:,c],other[:,c],err[:,c])for c,name in enumerate(AIR)},
                identities={name:support(state[:,:,k],other[:,:,k],err[:,:,k])for k,name in enumerate(FOUR)},
                counts={str(label):int((state==i).sum())for i,label in enumerate(labels)},
                note='名义槽位含真实遮挡和不可见标记。无身份、视角不足或未解单独计数。五折共用本次无身份候选，网络权重曾接触同批影像。')
    save(out/'strict_view.json',detail)
    return detail


def validate(job,out,frames):
    if not np.array_equal(FRAMES,frames):
        raise ValueError('需要完整四机同步帧')
    folds=[]
    with ProcessPoolExecutor(job['workers'],mp_context=get_context('spawn'),initializer=initialize_worker)as pool:
        points=extract(frames,out,pool,job['workers'],crossfit=True)
        for j in range(5):
            folder=out/f'fold_{j}'
            folder.mkdir()
            held=validation_frames(j)
            start=perf_counter()
            def timing(name):
                addline(folder/'stages.jsonl',dict(stage=name,elapsed_s=perf_counter()-start,at=now()))
            calib=current(ROOT/'input',job['camera_source'],ROOT/'station_landmarks.json',folder,fold=j)
            data=json.loads((folder/'field/configuration.json').read_text())
            exposure=data['subset_A']+data['subset_B']
            if len(set(exposure))!=46 or not np.isin(exposure,FRAMES[~held]).all():
                raise ArithmeticError('场地标定不是本折的46张独立开发曝光')
            timing('本折场地标定')
            _,body,T,P,photo,limit=calibrate(folder,frames,points,pool,calib,held,timing)
            with np.load(folder/'camera_models.npz')as models:
                if not np.isin(models['training_frames'],FRAMES[~held]).all():
                    raise ArithmeticError('留段身份参与了相机估计')
            proof=strict_check(folder,pool,points,photo,body,T,P,limit,held)
            from shape_export import solve as shape_review
            shape_review(folder,body,T,P,held,pool)
            timing('本折检验结束')
            with np.load(folder/'strict_view.npz')as test:
                metrics=support(test['state'][held],test['n_other_views'][held],test['error_direct'][held])
            if metrics['compared']!=proof['score']['n']:
                raise ArithmeticError('本折检验数不匹配')
            result=dict(fold=j,seconds=perf_counter()-start,develop=int((~held).sum()),held=int(held.sum()),**metrics)
            folds.append(result)
            save(folder/'summary.json',result)
            print('五折独立验收',j,'检验数',metrics['compared'],'误差',metrics['score'],flush=True)
    result=report(out,folds,points)
    from shape_validation import combine
    combine(out)
    print('全段独立验收',result['score'],flush=True)
    return result
