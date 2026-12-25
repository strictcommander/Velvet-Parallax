"""与已有 v5、v6 运行目录兼容的北京时间日志。实验时间只由采集记录给出。"""
import csv,json,sys,os,threading,time,subprocess,traceback,contextlib,io
from datetime import datetime,timezone,timedelta
from tracks import *
TZ=timezone(timedelta(hours=8))
def now():
    return datetime.now(TZ).isoformat(timespec='microseconds')
def save(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2)
def latest(p,x):
    # 仅更新此程序创建的当前状态指针，历史运行目录永久独立。
    tmp=p.with_name('.status-'+str(os.getpid())+'-'+str(time.monotonic_ns()))
    save(tmp,x)
    tmp.replace(p)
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
class Session:
    def __init__(self,version,label,expected,prefix='frame_000135-frame_000870',quality='experimental'):
        self.version=version
        self.stamp=datetime.now(TZ).strftime('%Y%m%d_%H%M%S_%f')
        self.name=f'{prefix}_{version}_{label}_{self.stamp}'
        self.base=LAB/version
        self.out=self.base/'results'/self.name
        self.bg=self.out/'background'
        self.bg.mkdir(parents=True)
        self.art=self.out/'artifacts'
        self.art.mkdir()
        self.prefix=prefix
        self.tmp=self.base/'tmp'/self.name
        self.tmp.mkdir(parents=True)
        (self.tmp/'background').symlink_to(self.bg)
        self.pid=os.getpid()
        self.ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
        self.t0=time.perf_counter()
        self.status=dict(version=version,phase='starting',stage='starting',status='running',
                         completed_images=0,expected_images=int(expected),started=now(),pid=self.pid,
                         run_dir=str(self.out),completed=False,mode=label,model_quality=quality,
                         live_capture_latency_measured=False,frame_skipping=False)
        self.status['started_at']=self.status['started']
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.watch,daemon=True)
        self.stages=[]
        self.calls=[]
        self.times=[]
    def update(self,**kv):
        self.status.update(kv)
        self.status['updated_at']=now()
        latest(self.bg/'status.json',self.status)
    def sample(self):
        proc=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True)
        row=dict(time=now(),pid=self.pid,start_ticks=self.ticks,process_alive=True,
                 stage=self.status['stage'],completed_images=self.status['completed_images'],
                 gpu=proc.stdout.strip(),gpu_query_error=proc.stderr.strip() if proc.returncode else None,
                 exported_images=self.status.get('exported_images'))
        addline(self.bg/'monitor.jsonl',row)
        latest(self.bg/'monitor_status.json',row)
    def watch(self):
        while not self.stop.wait(5.):self.sample()
    def __enter__(self):
        self.update()
        latest(self.base/'当前运行.json',dict(version=self.version,name=self.name,run=self.name,run_dir=str(self.out),status_path=str(self.bg/'status.json')))
        (self.bg/'monitor.log').touch(exist_ok=False)
        self.sample()
        self.thread.start()
        return self
    def event(self,kind,**kv):
        addline(self.bg/'events.jsonl',dict(event=kind,at=now(),stage=self.status['stage'],**kv))
    @contextlib.contextmanager
    def stage(self,key):
        log=self.bg/(key+'.log')
        self.update(phase=key,stage=key)
        self.event('stage_started',command=[sys.executable,*sys.argv],child=dict(pid=self.pid,start_ticks=self.ticks))
        started=now();t0=time.perf_counter()
        rc=0
        try:
            with log.open('x',buffering=1) as fp,contextlib.redirect_stdout(fp),contextlib.redirect_stderr(fp):
                print(started,key,'started')
                yield
                print(now(),key,'complete')
        except BaseException:
            rc=1
            with log.open('a') as fp:traceback.print_exc(file=fp)
            raise
        finally:
            dt=time.perf_counter()-t0
            self.stages.append([key,started,now(),rc,dt,str(log)])
            self.event('stage_finished',exit_code=rc,wall_seconds=dt)
    def call(self,tag,cam,indices,num,read,transfer,forward,elapsed,mem,parts=None):
        # 仅在能按模型结构分段时提供各子模块时间。四路批处理不把一次前向累加四次。
        parts=[None,None,None] if parts is None else list(parts)
        item=dict(feature_seconds=parts[0],joint_seconds=parts[1],head_seconds=parts[2],
                  total_seconds=forward,read_seconds=read,transfer_seconds=transfer,wall_seconds=elapsed,
                  call_id=f'{len(self.calls):06d}_{tag}',purpose=tag,camera=cam,frames=indices,
                  images=len(indices),queries=num,peak_gpu_gib=mem,finished_at=now())
        self.calls.append(item)
        return item
    def flush(self):
        save(self.out/'timings.json',self.calls)
        table(self.art/'模型运行时间.csv','模型调用编号,用途,相机,帧号,图像数,查询标记数,特征提取_秒,联合处理_秒,输出头_秒,模型前向_秒,读图_秒,传输_秒,本次历时_秒,显存峰值_GiB'.split(','),
              ([r['call_id'],r['purpose'],r['camera'],json.dumps(r['frames']),r['images'],r['queries'],r['feature_seconds'],r['joint_seconds'],r['head_seconds'],r['total_seconds'],r['read_seconds'],r['transfer_seconds'],r['wall_seconds'],r['peak_gpu_gib']] for r in self.calls))
        table(self.out/(self.prefix+'_运行时间.csv'),'camera,frame,decode_ms,network_ms,processing_ms,record_ready_ms,target_missed'.split(','),self.times)
    def __exit__(self,kind,error,tb):
        self.stop.set();self.thread.join()
        label='complete' if error is None else 'failed'
        self.update(stage=label,phase=label,status=label,completed=error is None,finished_at=now(),
                    full_wall_seconds=time.perf_counter()-self.t0,error=None if error is None else str(error))
        self.event('pipeline_'+label)
        self.sample()
        table(self.bg/'阶段耗时.csv',['stage','started','finished','exit_code','wall_seconds','log'],self.stages)
        save(self.out/('pipeline_'+label+'.json'),self.status)
        print(label,self.out,flush=True)
