"""逐帧展示白点核验证据。复核所用无损灰度图与标记图层分开保存。"""
import base64
import collections
import struct
from build_view import complete,getj,SRC
from recording import CAMS,MARKS,LAB,ROOT,Session,save,FRAMES
import numpy as np
import sys,json
from pathlib import Path

def build(source,version):
    source=source.resolve(strict=True)
    if not source.is_relative_to(LAB):raise ValueError('路径超出项目区')
    accepted=complete(version)
    report=getj(source/'report.json')
    second=complete(report['versions'][1])
    reference=np.load(second/'association.npz')['obs']
    points=np.load(accepted/'association.npz')['obs']
    np.testing.assert_array_equal(reference,points)
    info=report['groups']['全部']['raw'][1]
    if int(np.isfinite(points[...,0]).sum())!=info['n']:raise ValueError('版本不匹配')
    folder=source/'artifacts/evidence'
    images=getj(folder/'evidence.json')
    if not images or len(images)!=report['evidence_count']:raise ValueError('证据缺失')
    result=[]
    counts=collections.Counter()
    with Session('details','原图疑点复核',len(images),'observations') as log:
        with log.stage('inputs'):
            for obj in images:
                img=folder/obj['file']
                if img.resolve().parent!=folder.resolve():raise ValueError('图片路径')
                content=img.read_bytes()
                if not content.startswith(b'\x89PNG\r\n\x1a\n') or list(struct.unpack_from('>II',content,16))!=obj['size']:
                    raise ValueError(img.name)
                px=obj['target'][1]
                independent=obj['independent']
                dist=obj['distances'][1]
                line=points[obj['frame']-int(FRAMES[0]),CAMS.index(obj['camera']),MARKS.index(obj['marker'])]
                if px is None:
                    if np.isfinite(line).any():raise ValueError('遗漏有效点')
                    kind='旧版独有'
                else:
                    np.testing.assert_allclose(line,px,atol=1.e-10,rtol=0)
                    if independent is None:kind='独立未解'
                    else:
                        if abs(np.linalg.norm(np.subtract(px,independent))-dist)>1.e-7:raise ValueError('距离错位')
                        if obj['category']!='指定格内':kind='中心格外'
                        elif dist>1:kind='格内超过 1 px'
                        else:kind='补充对照'
                counts[kind]+=1
                result.append(dict(**{k:obj[k] for k in ['index','camera','frame','marker','category','agreement','size','origin','cell','file','raw_image']},
                                   kind=kind,point=px,old=obj['target'][0],ref=independent,dist=dist,image=base64.b64encode(content).decode('ascii')))
            if len({x['index'] for x in result})!=len(images):raise ValueError('证据编号重复')
            result.sort(key=lambda q:(q['frame'],q['camera'],q['marker']))
            save(log.out/'sources.json',dict(version=version,source=str(source.relative_to(ROOT)),tracker=accepted.name,counts=counts))
        with log.stage('publish'):
            payload=dict(source=version,old=report['versions'][0],n=info['n'],images=result)
            data=json.dumps(payload,allow_nan=False,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
            tpl=(SRC/'point_review.html').read_text()
            if tpl.count('/*ROWS*/null')!=1:raise ValueError('数据入口不唯一')
            dest=log.art/'白点原图复核.html'
            with dest.open('x',encoding='utf-8') as f:f.write(tpl.replace('/*ROWS*/null',data))
            log.update(completed_images=len(images),export_complete=True)
        with log.stage('verification'):
            raw=dest.read_text().split('const pack=',1)[1].split(';\n',1)[0]
            proof=json.loads(raw)
            for q in proof['images']:
                if base64.b64decode(q['image'],validate=True)!=(folder/q['file']).read_bytes():raise ValueError('图像损坏')
            if proof!=payload:raise ValueError('页面数据不符')
            save(log.out/'verification_complete.json',dict(passed=len(images),failed=0,counts=counts))
            print(counts)

if __name__=='__main__':build(Path(sys.argv[1]),sys.argv[2])
