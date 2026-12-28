"""原始连通分量只测一次。同支撑由整幅图上的首像素和最低灰度决定。"""
import math
import cv2
import numpy as np
import edge
import symmetry

def cc(gray,seed,level,low,high,neighbor):
    binary=np.ascontiguousarray(gray[low[1]:high[1],low[0]:high[0]]>level,np.uint8)
    x,y=seed-low
    if binary[y,x]!=1:raise ArithmeticError('边界初值不在亮区')
    n,labels,_,box=cv2.floodFill(binary,None,(int(x),int(y)),2,flags=neighbor)
    # floodFill 给出的矩形包含整块已标记像素。在矩形内按行读出，顺序与全窗一致。
    x0,y0,bw,bh=box
    t,s=np.nonzero(labels[y0:y0+bh,x0:x0+bw]==2)
    if n!=len(t):raise ArithmeticError('连通分量计数不一致')
    xx=s+(x0+low[0])
    yy=t+(y0+low[1])
    clip=bool((x0==0 and low[0]>0) or (y0==0 and low[1]>0)
              or (x0+bw==labels.shape[1] and high[0]<gray.shape[1])
              or (y0+bh==labels.shape[0] and high[1]<gray.shape[0]))
    return xx+gray.shape[1]*yy,clip

def original_entity(gray,seed,z,low,high):
    # 小窗只加速连通域搜索。触边时在整图阈值下重新求完整支撑，未触边的集合与全图相同。
    level=math.floor(z)
    ids,cut=cc(gray,seed,level,low,high,8)
    h,w=gray.shape
    count=len(ids)
    y,x=np.divmod(ids,w)
    x0,x1,y0,y1=int(x.min()),int(x.max()),int(y.min()),int(y.max())
    initial=count
    if cut:
        full=np.ascontiguousarray(gray>level,np.uint8)
        count,labels,_,(x0,y0,bw,bh)=cv2.floodFill(full,None,tuple(map(int,seed)),2,flags=8)
        x1,y1=x0+bw-1,y0+bh-1
        region=labels[y0:y1+1,x0:x1+1]==2
        first=y0*w+x0+int(np.argmax(region[0]))
        floor=int(np.min(gray[y0:y1+1,x0:x1+1][region]))
        if bw<=145 and bh<=145:
            yy,xx=np.nonzero(region)
            ids=(yy+y0)*w+xx+x0
            if len(ids)!=count:raise ArithmeticError('原像素分量计数错误')
        else:
            # 整个分量放不进当前测量模型的窗口。保留计数、完整界和唯一编号。
            ids=np.empty(0,int)
    else:
        first=int(ids[0])
        floor=int(np.min(gray[y,x]))
    if count<initial or floor<=level:raise ArithmeticError('原像素亮分量不闭合')
    # 若分量最低灰度为 m，则它恰是 {I>=m} 中包含其首像素的连通分量。
    # 反过来，首像素和 m 相同就必然是完全相同的集合，与起始阈值和窗口无关。
    contact=x0==0 or y0==0 or x1==w-1 or y1==h-1
    reason='原像素连通域触及传感器边界' if contact else ('分量范围超出原模型' if not len(ids) else '')
    spec=dict(closure=count,box=[x0,y0,x1,y1],key=[first,floor],reason=reason)
    observe=dict(cut=cut,local=initial)
    return ids,spec,observe

def seed_identity(gray,record):
    # 与原版相同的五级搜索。若目标同分且支撑不同，保留歧义。
    p=np.array(record['p'])
    center=np.rint(p).astype(int)
    low=np.maximum(0,center-72)
    high=np.minimum(gray.shape[::-1],center+73)
    patch=np.ascontiguousarray(gray[low[1]:high[1],low[0]:high[0]])
    if min(patch.shape)<75:return [],'原图窗口不足'
    fits=list(edge._regions(patch,p-low,with_pixels=True))
    if not fits:return [],'无原图轮廓'
    best=min(item[-1] for item,_,_ in fits)
    winners=[]
    for model,z,line in fits:
        if model[-1]!=best:continue
        ids,spec,observed=original_entity(gray,line[0]+low,z,low,high)
        winners.append((ids,spec,observed,float(z)))
    return winners,''

def fitonce(gray,ids):
    h,w=gray.shape
    yy=ids//w
    xx=ids%w
    # 由分量的整数外接矩形唯一确定中心和坐标原点。轮廓从分量重新提取，不读取峰号或其位置。
    ref=np.array([(xx.min()+xx.max())//2,(yy.min()+yy.max())//2])
    lo=np.maximum(0,ref-72)
    hi=np.minimum((w,h),ref+73)
    info=dict(window=[lo.tolist(),hi.tolist()])
    def stop(reason):return dict(**info,status=reason)
    if np.any(xx<lo[0])or np.any(xx>=hi[0])or np.any(yy<lo[1])or np.any(yy>=hi[1]):return stop('分量范围超出原模型')
    img=np.ascontiguousarray(gray[lo[1]:hi[1],lo[0]:hi[0]])
    if min(img.shape)<75:return stop('实体窗口不足')
    mask=np.zeros(img.shape,np.uint8)
    mask[yy-lo[1],xx-lo[0]]=255
    lines,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if len(lines)!=1:return stop('分量外轮廓不唯一')
    start=edge._ellipse(lines[0][:,0])
    if start is None or start[-1]>.20:return stop('实体轮廓不可拟合')
    sigma=max(.7,min(start[1])*.075)
    radius=math.ceil(sigma*3)
    n=2*radius+1
    img=cv2.GaussianBlur(img.astype('f'),(n,n),sigma)
    gx=cv2.Scharr(img,cv2.CV_32F,1,0,scale=1/32)
    gy=cv2.Scharr(img,cv2.CV_32F,0,1,scale=1/32)
    done=edge._gradient(gx,gy,img,start,radius+3)
    if done is None:return stop('无独立边缘解')
    c,r,R,deg,rms,contrast,count=done
    if not(0<=c[0]<img.shape[1] and 0<=c[1]<img.shape[0]):return stop('边缘中心越界')
    e=c+lo
    info.update(edge=list(map(float,[*e,*(2*r),deg,rms,contrast])),sigma=float(sigma))
    low=np.maximum(0,(e//64).astype(int)*64-64)
    high=np.minimum((w,h),(e//64).astype(int)*64+128)
    region=gray[low[1]:high[1],low[0]:high[0]]
    try:
        point,quality,information,precision=symmetry.fit(region,e-low,2*r,deg)
    except ArithmeticError as ex:
        return stop(str(ex))
    world=point+low
    info.update(point=world.tolist(),quality=list(map(float,quality)),information=information.tolist(),precision=precision.tolist())
    return stop('已拟合')

def reconstruct(gray,proposals):
    """先固定离散支撑，再求光度中心。粗提点只检验关联，不参与分量的位置求解。"""
    by_key={}
    groups=[]
    support=[]
    for j,record in enumerate(proposals):
        options,reason=seed_identity(gray,record)
        members={}
        for ids,spec,note,level in options:
            key=tuple(spec['key'])
            if key not in by_key:
                by_key[key]=len(groups)
                groups.append(dict(component=spec,origins=[]))
                support.append(ids)
            i=by_key[key]
            if groups[i]['component']!=spec or not np.array_equal(support[i],ids):
                raise ArithmeticError('亮分量的首像素和灰度下界不唯一')
            members.setdefault(i,[]).append(level)
        record['component_options']=[dict(index=i,levels=h) for i,h in members.items()]
        if not members:
            record['status']=reason
        elif len(members)>1:
            record['status']='等分轮廓指向不同原图分量'
        else:
            i,=members
            groups[i]['origins'].append(j)
            record['status']='原始亮分量已确定'
    for group,ids in zip(groups,support,strict=True):
        if group['component']['reason']:
            group['status']=group['component']['reason']
            continue
        if not group['origins']:
            group['status']='没有唯一来源'
            continue
        group.update(fitonce(gray,ids))
        if group['status']!='已拟合':
            continue
        accepted=[]
        center=np.asarray(group['point'])
        boundary=np.asarray(group['edge'][:2])
        for j in group['origins']:
            q=proposals[j]
            d=center-q['p']
            delta=float(np.linalg.norm(boundary-q['p']))
            radius=float(d@np.linalg.solve(q['moments'],d))
            q.update(edge_distance=delta,radial2=radius)
            # 要求同一个来源峰同时满足既有的边缘距离和二阶矩限制。
            if delta<=22 and radius<=1:
                accepted.append(j)
        group['accepted_origins']=accepted
        group['status']='实测' if accepted else '没有同时通过边缘距离和矩椭圆检验的来源峰'
    return groups
