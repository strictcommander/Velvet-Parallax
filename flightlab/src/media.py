"""实拍帧的缩略图和可逐帧复核的元数据。索引与原始图像一一对应。"""
from recording import *
from concurrent.futures import ThreadPoolExecutor
from board import inputs
import cv2
cv2.setNumThreads(1)
def jpeg(path,gray,quality):
    ok,buf=cv2.imencode('.jpg',gray,[cv2.IMWRITE_JPEG_QUALITY,quality,cv2.IMWRITE_JPEG_OPTIMIZE,1])
    if not ok:raise IOError(path)
    with path.open('xb') as f:f.write(buf)
    return len(buf)
def camera_preview(file):
    gray=cv2.imread(str(file),0)
    if gray.shape!=(3000,4096):raise ValueError(file)
    return cv2.resize(gray,(512,375),interpolation=cv2.INTER_AREA)
def target_preview(job):
    i,file,folder=job
    g=cv2.imread(str(file),0)
    if g.shape!=(1080,1440):raise ValueError(file)
    crop=g[416:956,330:730]
    return jpeg(folder/f'b{i:04d}.jpg',crop,90)
def media(log):
    folder=log.art/'media'
    folder.mkdir()
    stamps,t=ticks()
    with log.stage('aircraft'):
        total=0
        with ThreadPoolExecutor(4) as pool:
            for i,n in enumerate(FRAMES):
                cams=list(pool.map(camera_preview,[files(c,n) for c in CAMS]))
                gray=np.vstack((np.hstack(cams[:2]),np.hstack(cams[2:])))
                total+=jpeg(folder/f'a{i:04d}.jpg',gray,82)
                if i%40==0:
                    log.update(completed_images=(i+1)*4,frame=int(n))
                    print(now(),n,total)
    with log.stage('targets'):
        pics,ids,ts,_,_=inputs()
        with ThreadPoolExecutor(3) as pool:
            for i,amount in enumerate(pool.map(target_preview,((j,p,folder) for j,p in enumerate(pics)))):
                total+=amount
                if i%64==0:log.update(completed_images=2944+i+1,frame=int(ids[i]))
        log.update(completed_images=2944+len(ids))
        save(log.art/'media.json',dict(cameras=CAMS,frames=FRAMES.tolist(),ticks=stamps.tolist(),tiles=[512,375],target_frames=ids.tolist(),
                raw_names=[p.name for p in pics],crop=[330,416,400,540],bytes=total,recorded_at=now()))
        print(total)
    with log.stage('verification'):
        assert len(list(folder.glob('*.jpg')))==len(FRAMES)+len(ids)
        for a,i in [('a',len(FRAMES)),('b',len(ids))]:
            for j in range(i):
                p=folder/f'{a}{j:04d}.jpg'
                if p.stat().st_size<100 or not cv2.haveImageReader(str(p)):raise IOError(p)
        save(log.out/'verification_complete.json',dict(passed=len(FRAMES)+len(ids),failed=0,bytes=total))
if __name__=='__main__':
    with Session('inspection','两组实拍预览',4963,'raw') as log:media(log)
