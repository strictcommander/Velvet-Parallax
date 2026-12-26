"""在固定的原图对应上分析相机参数的局部可辨识性。只用开发段与独立静态场景。"""
from itertools import combinations
import argparse
from pathlib import Path
import numpy as np
from calib_scene import CAMS,session,save,centers
from calib_optics import Bundle,project,camera_frame,tangent,sum_groups,extrinsics
from calib_ties import measurements,check_file

LENSES={'none':(),'k1':(4,),'radial':(4,5)}

class CameraBundle(Bundle):
    """可选地为各机加入一个对数焦距变量。保持像素纵横比、主点不变。"""
    def __init__(self,T,P,x,lens='none',fixed_centers=False,focal=False,*,markers=0,static_weight=1.):
        super().__init__(T,P,x,LENSES[lens],fixed_centers)
        if not np.isfinite(static_weight) or static_weight<=0:raise ValueError('固定点信息权重必须为正数')
        if not 0<=markers<=len(x):raise ValueError('固定参考点数量越界')
        # 预先声明两类量测的方差比。按原物点行号区分，不用残差选择观测。
        self.scales=np.where(self.index[self.i]<markers,np.sqrt(static_weight),1.)
        self.focal=focal
        self.base=self.d
        if focal:self.d+=self.cameras
        if len(self.y)*2<self.d+self.n*3:raise ValueError('独立相机约束数不足')

    def residual(self,state,jac=False):
        result=super().residual(state,jac)
        if jac and self.focal:
            e,G,Y=result
            p=state[2]
            G[np.arange(len(self.c)),:,self.base+self.c]=e+self.y-p[self.c,2:4]
        if jac:
            e,G,Y=result
            return e*self.scales[:,None],G*self.scales[:,None,None],Y*self.scales[:,None,None]
        return result*self.scales[:,None]

    def advance(self,state,g,u):
        R,C,P,X=super().advance(state,g[:self.base],u)
        if self.focal:P[:,:2]*=np.exp(g[self.base:,None])
        return R,C,P,X

def read_blocks(files):
    # 各文件允许不同数量或编号的物点，只在本文件的同一时刻使用跨相机同名对应。
    blocks=[]
    for path in files:
        f,x=measurements(path)
        blocks.append((f,x,str(check_file(path))))
    blocks.sort(key=lambda a:a[0][0])
    for (f,_,_),(g,_,_) in zip(blocks,blocks[1:]):
        if f[-1]>=g[0]:raise ValueError('不同标定段不得重叠或相互穿插')
    return blocks

def station(filename):
    with np.load(check_file(filename),allow_pickle=False) as data:
        T,P=data['T'],data['P']
        if data['cameras'].tolist()!=list(CAMS):raise ValueError('场地机位顺序不符')
        names=data['anchors'].tolist()
        markers=data['obs_A'];repeat=data['obs_B']
    camera_frame(T,P)
    if markers.shape!=(len(names),len(CAMS),2) or markers.shape!=repeat.shape:raise ValueError('场地固定点形状不符')
    if not np.array_equal(np.isfinite(markers),np.isfinite(repeat)):raise ValueError('场地固定点复测可见性不符')
    if np.any(np.isfinite(markers[...,0]).sum(axis=1)<2):raise ValueError('缺少双机固定点')
    return T,P,names,markers,repeat

def joined(markers,blocks):
    return np.concatenate([markers]+[x.reshape(-1,len(CAMS),2) for f,x,p in blocks])

def geometry(model):
    # 独立未知的逐时三维点经过舒尔消元，仅保留与相机参数有关的信息量。
    R,C,P,X=model.initial
    _,G,Y=model.residual(model.initial,True)
    W=sum_groups(Y.transpose(0,2,1)@G,model.i,model.n)
    L=sum_groups(Y.transpose(0,2,1)@Y,model.i,model.n)
    J=G.reshape(-1,model.d)
    H=J.T@J-W.reshape(-1,model.d).T@np.linalg.solve(L,W).reshape(-1,model.d)
    H=.5*(H+H.T)
    scale=np.sqrt(np.diag(H))
    if not np.all(scale>0):raise ArithmeticError('存在完全未受约束的参数')
    normalized=H/scale[:,None]/scale[None,:]
    spectrum=np.linalg.eigvalsh(normalized)
    rank=int(np.sum(spectrum>spectrum[-1]*len(H)*np.finfo(float).eps))
    result=dict(rank=rank,unknowns=len(H),eigenvalues=spectrum.tolist(),dof=2*len(model.y)-3*len(X)-len(H))
    if rank!=len(H):return result
    cov=np.linalg.solve(normalized,np.eye(model.d))/scale[:,None]/scale[None,:]
    std=np.sqrt(np.diag(cov));corr=cov/std[:,None]/std[None,:]
    result['scaled_jacobian_condition']=float(np.sqrt(spectrum[-1]/spectrum[0]))
    result['max_correlation']=float(np.max(np.abs(corr-np.eye(model.d))))
    A=np.zeros((len(C),3,model.d));B=np.zeros_like(A)
    for j in range(len(C)):
        if model.fixed_centers:A[j,:,3*j:3*j+3]=np.eye(3)
        elif j>0:
            A[j,:,3*j-3:3*j]=np.eye(3)
            if j==1:B[j,:,model.rot:model.rot+2]=tangent(C[1]-C[0])
            else:B[j,:,model.rot+2+3*(j-2):model.rot+5+3*(j-2)]=np.eye(3)
    def sigma(g):
        return float(np.sqrt(np.trace(g@cov@g.T)))
    result['camera']={}
    for j,key in enumerate(CAMS):
        a=model.pose+j*len(model.lens)
        lens=np.arange(a,a+len(model.lens))
        k=dict(rotation_deg=float(np.degrees(sigma(A[j]))),center_mm=1000*sigma(B[j]),distortion_std=std[lens].tolist())
        if len(lens)>1:k['k1_k2_correlation']=float(corr[a,a+1])
        if model.focal:
            b=model.base+j
            k.update(focal_std_px=float(std[b]*P[j,0]),relative_focal_std=float(std[b]),focal_distortion_correlation=corr[b,lens].tolist())
        result['camera'][key]=k
    result['pairs']={}
    for j,k in combinations(range(len(C)),2):
        dc=C[k]-C[j]
        length=np.linalg.norm(dc)
        g=(dc/length)[None]@(B[k]-B[j])
        rotation=A[k]-(R[k]@R[j].T)@A[j]
        relative=dict(cameras=[CAMS[j],CAMS[k]],baseline_m=float(length),baseline_std_mm=1000*sigma(g),
                      relative_rotation_std_deg=float(np.degrees(sigma(rotation))))
        if model.focal:
            variation=np.eye(model.d)[model.base+k]-np.eye(model.d)[model.base+j]
            relative['relative_focal_ratio_std']=sigma(variation[None])
        result['pairs'][f'{j}_{k}']=relative
    return result

def gauge(T,P,X):
    # 同时等比缩放所有光心和物点。像素严格不变，米制尺度不能由重投影本身确定。
    C=centers(T)
    new=extrinsics(T[:,:,:3],C[0]+2*(C-C[0]))
    a=project(X,T,P)[0]
    b=project(C[0]+2*(X-C[0]),new,P)[0]
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-7)
    return float(np.max(abs(a-b)))

def evaluate(args,out):
    T,P,names,markers,_=station(args.initial)
    blocks=read_blocks(args.observations)
    x=joined(markers,blocks)
    result=dict(initial=str(args.initial.resolve()),static_weight=args.static_weight,blocks=[p for f,z,p in blocks],measurements=int(np.isfinite(x[...,0]).sum()),
                coordinates='静态光心模式锁定全部光心。释放外参模式固定首机位姿和首对基线长度。',
                units='黑点坐标独立标准差 1 px，参考点标准差为 1/√权重 px，传播的局部灵敏度。未计误配、镜头模型误差与时序相关，不能视为实测误差。',
                models={})
    for fixed in [True,False]:
        for lens,focal in [('none',False),('k1',False),('radial',False),('radial',True)]:
            m=CameraBundle(T,P,x,lens,fixed,focal,markers=len(markers),static_weight=args.static_weight)
            name=('rot_' if fixed else 'pose_')+lens+('_focal' if focal else '')
            if not result['models']:
                result['double_scale_max_pixel_change']=gauge(T,P,m.initial[3])
                result['usable_points']=m.n
            rec=geometry(m);rec['jacobian_error']=m.verify()
            result['models'][name]=rec
            print(name,rec['rank'],rec['unknowns'],rec.get('scaled_jacobian_condition'),flush=True)
    save(out/'参数可辨识性.json',result)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('initial',type=Path)
    parser.add_argument('observations',nargs='+',type=Path)
    parser.add_argument('--static-weight',type=float,default=1.)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    with session('标定参数可辨识性',args.output) as out:evaluate(args,out)
