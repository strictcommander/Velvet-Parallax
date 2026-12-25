"""完整回放文件。原始 JPG 留在服务器，便携版将预览压为 WebP 并把原精度 CSV 内嵌。"""
from build_view import *
import cv2
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
def encode(p):
    x=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
    if x is None:raise IOError(p)
    ok,b=cv2.imencode('.webp',x,[cv2.IMWRITE_WEBP_QUALITY,58])
    if not ok:raise ValueError('缺少 WebP 编码器')
    q=cv2.imdecode(b,0)
    if q.shape!=x.shape:raise ValueError(p)
    return base64.b64encode(b).decode('ascii')
def encode_all():
    src=complete('inspection')/'artifacts/media'
    with Session('compact','实拍压缩预览',2755,'media') as log:
        index={'mime':'image/webp'}
        done=0
        with ThreadPoolExecutor(5) as pool:
            for key,N in [('a',736),('b',2019)]:
                with log.stage('encode_'+key):
                    parts=[]
                    for i,part in enumerate(pool.map(encode,[src/f'{key}{j:04d}.jpg' for j in range(N)])):
                        parts.append(part)
                        done+=1
                        if (i+1)%100==0 or i==N-1:
                            print(now(),done)
                            log.update(completed_images=done)
                    index[key]=parts
        with log.stage('archive'):
            with (log.art/'media.json').open('x') as f:f.write(serialize(index))
            save(log.out/'verification_complete.json',dict(passed=done,failed=0,preview_bytes=(log.art/'media.json').stat().st_size))
def assemble(v):
    pack=complete('compact')
    source=complete('viewer')
    meta=getj(source/'sources.json')
    if meta['version']!=v:raise ValueError('请选择最新已构建版本')
    with Session('release','独立离线回放',2755,v) as log:
        with log.stage('pack'):
            html=(source/'artifacts/index.html').read_text()
            assert html.count('/*MEDIA*/null')==1 and 'M.mime' in html
            media=(pack/'artifacts/media.json').read_text()
            index=json.loads(media)
            assert len(index['a'])==736 and len(index['b'])==2019
            out=log.art/'轨迹回放.html'
            with out.open('x') as fp:
                l,r=html.split('/*MEDIA*/null')
                fp.write(l);fp.write(media);fp.write(r)
            save(log.out/'verification_complete.json',dict(passed=2755,failed=0,source=source.name,media=pack.name,bytes=out.stat().st_size))
            log.update(completed_images=2755,export_complete=True)
            print(out,out.stat().st_size)
if __name__=='__main__':
    if sys.argv[1:]==['encode']:encode_all()
    elif sys.argv[1:2]==['pack']:assemble(sys.argv[2])
    else:raise ValueError('请明确选择 encode 或 pack 版本号')
