"""用同一批原图亮边同时解算十五条边线和一个全机共用的表观半厚度。"""
import numpy as np
from back_edges import peak_data,intensity_slope,strongest
from back_geometry import LINES,CAMS,FRAMES,blind_mask,validation_frames
from reconstruction import save,table


def coefficients(line,mat,weight,observation,length):
    # 逐条边累计法方程。每条边的四个端点法向参数相互独立，唯一共享量是半厚度。
    blocks=np.empty((length,5,6))
    for j in range(length):
        take=line==j
        A=mat[take]
        blocks[j]=(A.T*weight[take])@np.column_stack((A,observation[take]))
    return blocks


def estimate(blocks):
    H=blocks[:,:4,:4]
    if np.linalg.matrix_rank(H).min()!=4:
        raise ArithmeticError('至少一条边缺少四个独立法向约束')
    U=np.linalg.solve(H,blocks[:,:4,4:])
    residual=blocks[:,4,4:]-(blocks[:,4:5,:4]@U)[:,0]
    k,b=residual.sum(0)
    if not np.isfinite([k,b]).all() or k<=np.finfo(float).eps*blocks[:,4,4].sum()*len(H):
        raise ArithmeticError('边线位移和投影厚度不可分离')
    # 非负一元二次规划的解析最优解。
    h=float(max(0.,b/k))
    return U[:,:,1]-U[:,:,0]*h,h,residual[:,0]


def uncertainty(blocks,keys,ids,n,l,line,mat,w,u):
    # 固定入选的原图梯度峰与最后一次权重，整段或整机移出，重新消去每条边的空间参数。
    exposure=ids//(l*n)
    f,c=keys[exposure].T
    report={}
    for name,group in [('time_blocks',(f-int(FRAMES[0]))//16),('cameras',c)]:
        values=[]
        records=[]
        for tag in np.unique(group):
            remove=group==tag
            sample=coefficients(line[remove],mat[remove],w[remove],u[remove],l)
            row=dict(group=int(tag),excluded=int(remove.sum()))
            if name=='cameras':
                row['camera']=CAMS[int(tag)]
            try:
                _,h,_=estimate(blocks-sample)
            except ArithmeticError as exc:
                row.update(observable=False,reason=str(exc))
            else:
                values.append(h*1000.)
                row.update(observable=True,half_mm=h*1000.)
            records.append(row)
        count=len(values)
        info=dict(groups=len(records),observed=count,details=records)
        if count:
            info.update(min_mm=min(values),max_mm=max(values))
        if count==len(records) and count>1:
            info['jackknife_se_mm']=float(np.sqrt(count-1.)*np.std(values))
        report[name]=info
    return report


def calibrate_depth(dest,data,thin):
    pair,ref,B,keys=(data[k]for k in ('pairs','inside','basis','keys'))
    if np.any((blind_mask()|validation_frames())[keys[:,0]-FRAMES[0]]):
        raise ArithmeticError('轮廓建模包含隔离区间')
    z,grad,valid=data['profiles'],data['grad'],data['valid'].ravel()
    N,l,n,_=z.shape
    alpha=(np.arange(n)+.5)/n
    G=grad@B.transpose(0,2,1)
    H=np.concatenate((G*(1-alpha[:,None]),G*alpha[:,None]),axis=3).reshape(-1,4)
    # 两个表面沿机体 z 轴等距偏离中心线。沿图像内法线测量时，最外缘是两个投影法向偏移的较小者。
    depth=-np.abs(grad[...,2]).reshape(-1)
    M=np.column_stack((H,depth))
    group=np.tile(np.repeat(np.arange(l),n),N)
    peaks=peak_data(intensity_slope(z,1.))
    q=((thin-pair)@B.transpose(0,2,1)).reshape(l,4)
    h=0.
    trace=[]
    for step in range(80):
        expected=np.einsum('ij,ij->i',H,q[group])+depth*h
        ids,u,amplitude=strongest(peaks,len(group),expected,2.5)
        take=valid[ids]
        ids,u,amplitude=ids[take],u[take],amplitude[take]
        line=group[ids]
        r=u-expected[ids]
        w=amplitude/(1.+(r/2.5)**2)
        blocks=coefficients(line,M[ids],w,u,l)
        updated,half,info=estimate(blocks)
        dx=float(max(abs(updated-q).max(),abs(half-h)))
        q,h=updated,half
        trace.append((step,len(ids),h*1000.,dx*1000.))
        if dx<1.e-6:
            break
    else:
        raise ArithmeticError('亮边中心线和半厚度未收敛')
    solution=pair+q.reshape(l,2,2)@B
    repeated=uncertainty(blocks,keys,ids,n,l,line,M[ids],w,u)
    area=info/info.sum()
    details=dict(half_mm=h*1000.,effective_width_mm=h*2000.,at_boundary=h==0.,
                 frames=int(len(np.unique(keys[:,0]))),images=N,iterations=len(trace),
                 rows=len(ids),unusable=int(len(group)-len(ids)),uncertainty=repeated,
                 note='翼缘投影的共同表观半厚度，不作为实物厚度。移出检验固定标定、标记姿态、峰值同名关系与末次权重，不能代表完整测量的不确定度。')
    save(dest/'thickness.json',details)
    table(dest/'翼缘厚度迭代.csv',['轮次','剖面计数','表观半厚度_mm','最大步长_mm'],trace)
    table(dest/'轮廓中心线.csv',['边号','名称','起点x_m','起点y_m','起点z_m','终点x_m','终点y_m','终点z_m','支持剖面数','厚度信息占比'],
          ([k,name,*solution[k].ravel(),int((line==k).sum()),area[k]]for k,(name,_,_)in enumerate(LINES)))
    with (dest/'lines.npz').open('xb')as fp:
        np.savez(fp,lines=solution,inner=ref,keys=keys,half_depth=h,thin_lines=thin,
                 information=area,observations=ids,amplitude=amplitude,offset=u,weight=w)
    print('轮廓表观半厚度毫米',round(1000.*h,4),'支持剖面',len(ids),'时间删组',repeated['time_blocks']['observed'],flush=True)
