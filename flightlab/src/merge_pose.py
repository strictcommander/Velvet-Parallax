"""把独立轮廓位姿与可见标记位姿按来源编入同一时序。两者均保留原始测量，不插值。"""
from deliver import *
from build_view import complete,getj

def check_rigid(m):
    if not np.isfinite(m).all():raise ValueError('无效的刚体变换')
    R=m[:,:,:3]
    np.testing.assert_allclose(R@R.transpose(0,2,1),np.broadcast_to(np.eye(3),R.shape),atol=1.e-6)
    np.testing.assert_allclose(np.linalg.det(R),1.,atol=1.e-6)

def copy_ref(src,dst):
    if not src.is_file() or not src.resolve().is_relative_to(LAB):
        raise ValueError(src)
    dst.symlink_to(os.path.relpath(src,dst.parent))

def build(log,version,geometry):
    src=complete(version)
    with log.stage('inputs'):
        if not geometry.resolve().is_relative_to(LAB):raise ValueError(geometry)
        a=np.load(src/'association.npz')
        b=np.load(geometry)
        for k in ['body','T','P']:np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(FRAMES,b['frames'])
        old=a['poses']; y=a['obs']
        front=np.isfinite(old[:,0,0])
        active=b['valid'].astype(bool)
        np.testing.assert_array_equal(~front,b['target'])
        new=b['poses']
        if new.shape!=old.shape or active.shape!=front.shape or np.any(active&front):raise ValueError('姿态来源重叠或长度不一致')
        if not np.array_equal(np.isfinite(new).all((1,2)),active):raise ValueError('轮廓结果与状态不同')
        if not active.any():raise ValueError('无独立轮廓测量')
        check_rigid(old[front]);check_rigid(new[active])
        poses=old.copy()
        poses[active]=new[active]
        sensitivity=a['sensitivity'].copy()
        sensitivity[active]=np.nan
        cfg=getj(src/'configuration.json')
        cfg.update(version=log.version,recognition_version=version,tracker=src.name,geometry=str(geometry.resolve().relative_to(ROOT)),
           note='跟踪阶段按原始测量计时，轮廓求解与本次归并均另计。轮廓解不产生白点，原有观测和原始三角测量不变。')
        save(log.out/'configuration.json',cfg)
        for f in ['recognition_complete.json','quality.json','timings.json',log.prefix+'_运行时间.csv']:
            copy_ref(src/f,log.out/f)
        for f in ['模型运行时间.csv','分阶段计时.csv']:copy_ref(src/'artifacts'/f,log.art/f)
        np.savez(log.out/'association.npz',obs=y,poses=poses,sensitivity=sensitivity,body=a['body'],T=a['T'],P=a['P'],seconds=a['seconds'],
                 marker_pose=front,outline=active)
    with log.stage('reconstruction'):
        export(log,y,poses,sensitivity,a['body'],a['T'],a['P'],active)
        trajectory=[]
        for n,t,A,i,j in zip(FRAMES,timing(),poses,front,active):
            source='机翼标记' if i else ('机体轮廓' if j else '缺失')
            q=Rotation.from_matrix(A[:,:3]).as_quat(canonical=True) if i or j else np.full(4,np.nan)
            trajectory.append([n,t,source,*validrow(A[:,3]),*validrow(q[[3,0,1,2]]),*validrow(A[:,:3].reshape(-1))])
        table(log.art/'机体到世界变换.csv',['帧号','相对时间_秒','来源','X_m','Y_m','Z_m','qw','qx','qy','qz',*[f'R{i+1}{j+1}' for i in range(3) for j in range(3)]],trajectory)
        arrows=np.stack([b['position_difference_mm'],b['angle_difference_deg']],axis=1)
        counts=b['camera_line_count'];inliers=b['inlier_count']
        if arrows.shape!=(len(FRAMES),2) or counts.shape!=(len(FRAMES),4) or inliers.shape!=(len(FRAMES),):
            raise ValueError('逐机证据维度异常')
        if np.any(~np.isfinite(arrows[active])) or np.any(np.count_nonzero(counts[active],axis=1)<2):
            raise ValueError('需要双向复核且至少两台相机有观测')
        table(log.art/'轮廓姿态证据.csv',['帧号','相对时间_秒','轮廓姿态已采用','双向位置差_mm','双向转角差_deg',*[c+'_边线数量' for c in CAMS],'轮廓内点数','轮廓法向残差中位数_px'],
              [[n,t,int(active[i]),*validrow(arrows[i]),*counts[i].tolist(),int(inliers[i]),*validrow(b['candidate_normal_error_px'][i:i+1])] for i,(n,t) in enumerate(zip(FRAMES,timing()))])
        log.update(completed_images=len(FRAMES)*4,export_complete=True)
    with log.stage('verification'):
        prior=np.load(src/'artifacts/world.npz')
        world=np.load(log.art/'world.npz')
        for k in ['stamp','t','xyz','reprojection']:np.testing.assert_array_equal(prior[k],world[k])
        for k in ['euler','fitted','pose_error']:np.testing.assert_array_equal(prior[k][~active],world[k][~active])
        if np.isfinite(world['pose_error'][active]).any():raise AssertionError('不得把轮廓转换为白点观测')
        np.testing.assert_array_equal(np.load(log.out/'association.npz')['obs'],y)
        verify(log,y,poses)
        print('marker',front.sum(),'outline',active.sum(),'missing',(~(front|active)).sum())
if __name__=='__main__':
    if len(sys.argv) not in (3,4):raise ValueError('请指定白点版本、轮廓测量文件、可选的合并版本')
    name=sys.argv[3] if len(sys.argv)==4 else 'v10'
    if name not in ['v10','v10.1']:raise ValueError('未知重建版本')
    with Session(name,'轮廓与白点分列重建',2944) as log:build(log,sys.argv[1],Path(sys.argv[2]))
