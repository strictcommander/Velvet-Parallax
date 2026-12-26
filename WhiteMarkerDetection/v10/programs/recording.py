"""与已有 v5、v6 运行目录兼容的北京时间日志。实验时间只由采集记录给出。"""
import csv,json,sys,os,threading,time,subprocess,traceback,contextlib,io
from datetime import datetime,timezone,timedelta
from tracks import *
TZ=timezone(timedelta(hours=8))
def now():
    return datetime.now(TZ).isoformat(timespec='microseconds')
def save(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2)
def table(p,cols,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
def ticks():
    stamps=np.stack([np.loadtxt(ROOT/'input'/cam/'frames.csv',delimiter=',',skiprows=1,usecols=1,dtype=np.int64)[FRAMES] for cam in CAMS],1)
    return stamps,(stamps-stamps[0])*1e-9
def addline(p,data):
    with p.open('a',encoding='utf8') as fp:fp.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
