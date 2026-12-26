"""单独归档形状模型。原始白孔、独立交会、固定模板和轮廓结果不被回写。"""
import numpy as np
from scipy.spatial.transform import Rotation
from field_calibration import project
from tracks import FRAMES,FOUR,AIR
from body import angles
from reconstruction import summarize,save,table
from shape_basis import train,measure,STATES


def batch(layout,rows,pool):
    arrays=dict(state=np.zeros(layout,np.int8),directions=np.zeros(layout,np.int8))
    for name,tail in [('rigid',(3,4)),('pose',(3,4)),('body',(4,3)),('coefficients',(6,)),
                      ('pose_covariance',(6,6)),('singular_values',(6,))]:
        arrays[name]=np.full((*layout,*tail),np.nan)
    for index,state,seed,solution in pool.map(measure,rows,chunksize=5):
        if arrays['state'][index]!=0:
            raise ArithmeticError('姿态模型收到重复任务')
        arrays['state'][index]=state
        if seed is not None:
            arrays['rigid'][index]=seed
        if solution is None:
            continue
        A,body,z,cov,sv=solution
        arrays['pose'][index]=A
        arrays['body'][index]=body
        arrays['coefficients'][index][:len(z)]=z
        arrays['directions'][index]=len(z)
        arrays['pose_covariance'][index]=cov
        arrays['singular_values'][index][:len(z)]=sv
    return arrays


def frame_estimates(folder,model,data,pool):
    # 对应原有逐帧标记姿态，仅增加平行输出。轮廓帧不参与拟合，不生成模型坐标。
    reference,T,P,_,_=model
    with np.load(data)as src:
        np.testing.assert_array_equal(src['body'],reference)
        np.testing.assert_array_equal(src['T'],T)
        np.testing.assert_array_equal(src['P'],P)
        obs=src['obs']
        poses=src['poses']
    active=np.isfinite(poses).all((1,2))
    jobs=((i,model,obs[i],poses[i])for i in np.flatnonzero(active))
    result=batch((len(FRAMES),),jobs,pool)
    ok=result['state']==5
    if not np.array_equal(result['state']>0,active):
        raise ArithmeticError('附加位姿的任务范围异常')
    q=result['pose']
    internal=result['body']
    displacement=np.linalg.norm(internal-reference,axis=2)*1000.
    position=np.linalg.norm(q[:,:,3]-poses[:,:,3],axis=1)*1000.
    arc=np.full(len(FRAMES),np.nan)
    if ok.any():
        arc[ok]=np.rad2deg(Rotation.from_matrix(q[ok,:,:3]@poses[ok,:,:3].transpose(0,2,1)).magnitude())
    world=internal@q[:,:,:3].transpose(0,2,1)+q[:,None,:,3]
    rigid=reference@poses[:,:,:3].transpose(0,2,1)+poses[:,None,:,3]
    e=project(world,T,P)[0].transpose(0,2,1,3)-obs
    e0=project(rigid,T,P)[0].transpose(0,2,1,3)-obs
    delta=np.linalg.norm(e,axis=3)
    before=np.linalg.norm(e0,axis=3)
    support=np.isfinite(obs[...,0]).sum(1)
    full=(support>=2).all(1)
    if not np.array_equal(np.isfinite(delta),np.isfinite(obs[...,0])&ok[:,None,None]):
        raise ArithmeticError('附加模型改变了原有像点范围')
    with (folder/'marker_fit.npz').open('xb')as fp:
        np.savez(fp,frames=FRAMES,state_labels=STATES,active=active,support=support,reference=reference,
                 residual_xy=e,rigid_px=before,model_px=delta,displacement_mm=displacement,
                 position_change_mm=position,angle_change_deg=arc,**result)
    def stats(mask):
        v=mask&ok
        return dict(requested=int((active&mask).sum()),solved=int(v.sum()),rigid=summarize(before[v]),
                    model=summarize(delta[v]),body_delta_mm=summarize(displacement[v]),
                    position_change_mm=summarize(position[v]),angle_change_deg=summarize(arc[v]))
    def record(i):
        a=[int(FRAMES[i]),str(STATES[result['state'][i]]),int(result['directions'][i]),int(full[i])]
        return a+([*q[i,:,3],*angles(q[i]),position[i],arc[i]]if ok[i]else['']*8)
    table(folder/'附加标记姿态.csv',
          ['帧号','状态','原图可辨形状维数','四孔均有双机','X_m','Y_m','Z_m','横滚角_deg','俯仰角_deg','偏航角_deg','相对刚体位移_mm','相对刚体转角_deg'],
          (record(i)for i in range(len(FRAMES))))
    table(folder/'模型内相对变化.csv',['帧号','标记','本帧实测机数','形状维数','模型机体系偏移X_mm','模型机体系偏移Y_mm','模型机体系偏移Z_mm'],
          ([int(FRAMES[i]),FOUR[k],int(support[i,k]),int(result['directions'][i]),
            *(((internal[i,k]-reference[k])*1000.).tolist()if ok[i]else['']*3)]
           for i in np.flatnonzero(active)for k in range(4)))
    detail=dict(all=stats(active),four_multiview=stats(full),partial=stats(~full),
                dimensions=np.bincount(result['directions'][ok],minlength=7).tolist(),
                states={str(label):int((result['state']==j).sum())for j,label in enumerate(STATES)},
                note='本表误差为同一原图的拟合残差，仅比较两种模型均可解的帧。名义刚体坐标系固定，模型内相对变化不能当作实测形变。')
    save(folder/'marker_fit.json',detail)
    print('附加标记姿态',detail['all'],flush=True)


def independent(folder,model,source,held,pool):
    # 严格按相机拆分。初值与求解只看已屏蔽目标相机后的独立三机结果。
    reference,T,P,_,_=model
    with np.load(source)as data:
        np.testing.assert_array_equal(held,data['held'])
        other=data['others']
    n=len(FRAMES)
    cams=len(AIR)
    if np.isfinite(other[~held]).any() or np.isfinite(other[:,np.arange(cams),np.arange(cams)]).any():
        raise ArithmeticError('附加模型的独立相机数据越界')
    jobs=(((i,c),model,other[i,c],None)for i in np.flatnonzero(held)for c in range(cams))
    res=batch((n,cams),jobs,pool)
    if not np.array_equal(res['state']>0,np.broadcast_to(held[:,None],(n,cams))):
        raise ArithmeticError('留段测量范围有遗漏')
    def image(A,X):
        y=X@A[...,:3].swapaxes(-1,-2)+A[...,None,:,3]
        uv,z=project(y,T,P)
        i,c=np.indices((n,cams))
        target=uv[i,c,:,c]
        depth=z[i,c,:,c]
        if np.any(np.isfinite(depth)&(depth<=0)):
            raise ArithmeticError('独立模型投影在被检相机后方')
        return target
    labels=np.isfinite(other[...,0]).sum(2)
    rigid=image(res['rigid'],reference)
    joint=image(res['pose'],res['body'])
    with (folder/'strict_sources.npz').open('xb')as fp:
        np.savez(fp,frames=FRAMES,held=held,cameras=AIR,identities=FOUR,
                 n_other_views=labels,projected_rigid=rigid,projected_shape=joint,state_labels=STATES,**res)


def solve(out,model_body,T,P,held,pool,marker_path=None):
    folder=out/'shape'
    folder.mkdir()
    model=train(out,folder,model_body,T,P,held)
    independent(folder,model,out/'strict_view.npz',held,pool)
    from shape_validation import score
    score(out,folder,held)
    if marker_path is not None:
        frame_estimates(folder,model,marker_path,pool)
