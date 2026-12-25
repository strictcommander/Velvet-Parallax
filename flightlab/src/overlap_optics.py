"""v8.13_并行对称中心。在原始边缘返回后即测量光强对称性，身份仍由原始观测独立确定。"""
import sys
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from recording import table, save, now
from tracks import CAMS, MARKS, files
from low_latency import prepare, warmup
from live_optics import replay, paired_center


def mapped_window(cam, frame, x, y):
    # 读图线程已经核验灰度表及原始尺寸。只映射同一帧的像素页，取与离线测量相同的绝对网格窗口。
    w, h, cell = 4096, 3000, 64
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError('测量中心不在原图内')
    a, b = int(x//cell)*cell, int(y//cell)*cell
    left, top = max(0, a-cell), max(0, b-cell)
    right, bottom = min(w, a+2*cell), min(h, b+2*cell)
    data = np.memmap(files(cam,frame), dtype=np.uint8, mode='r', offset=1078, shape=(h,w))[::-1]
    return np.array(data[top:bottom,left:right]), np.array([left,top], dtype=float)


class Overlap:
    version = 'v8.13_并行对称中心'

    def __init__(self, workers):
        if workers < 1:
            raise ValueError('对称中心进程数必须为正')
        self.workers = workers
        self.jobs = {}
        self.selected = {}

    def __enter__(self):
        ctx = get_context('spawn')
        with ExitStack() as stack:
            self.pool = stack.enter_context(ProcessPoolExecutor(
                self.workers, mp_context=ctx, initializer=prepare,
                initargs=(None,ctx.Barrier(self.workers))))
            if len(set(self.pool.map(warmup,range(self.workers)))) != self.workers:
                raise RuntimeError('并行对称中心进程未全部启动')
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def submit(self, frame, c, j, edge):
        # 仅由原始图像中实际测得的椭圆启动。传入的是本机位候选序号，此时没有物理身份。
        key = frame,c,j
        if key in self.jobs:
            raise ValueError('重复提交椭圆')
        task = frame,c,j,np.asarray(edge, dtype=float)
        self.jobs[key] = (task[-1],now(),self.pool.submit(paired_center, task, reader=mapped_window))

    def collect(self, tasks, points):
        for frame,c,k,edge in tasks:
            j, = np.flatnonzero(np.all(points[c] == edge, axis=1))
            key = frame,c,int(j)
            saved, _, job = self.jobs[key]
            if key in self.selected or not np.array_equal(saved, edge):
                raise ValueError('原始椭圆或身份重复')
            self.selected[key] = k
            # 被选中的窗口求解失败时立即终止，不保留旧中心。
            f, cam, index, *measured = job.result()
            if (f,cam,index) != key:
                raise ValueError('候选帧号或相机不匹配')
            yield frame,c,k,*measured

    def audit(self, log, confirmed):
        rows = []
        failures = 0
        for key,(edge,submitted,job) in sorted(self.jobs.items()):
            f,c,j = key
            k = self.selected.get(key)
            issue = job.exception()
            if issue is None:
                frame, cam, index, center, _, start, end, read, fit = job.result()
                if (frame,cam,index) != key:
                    raise ValueError('候选顺序不符')
                values = [*center,start,end,read,fit,'']
            else:
                # 对身份确定阶段没有选择的候选，保留其求解失败的完整记录，不能影响身份判定。
                if k is not None or not isinstance(issue,ArithmeticError):
                    raise issue
                failures += 1
                values = ['','','','','','',str(issue)]
            rows.append([f,CAMS[c],j,*edge[1:3],submitted,'' if k is None else MARKS[k],*values])
        if len(self.selected) != confirmed:
            raise ValueError('已认定身份数与选中窗口数不符')
        table(log.art/'全部候选光度试算.csv',
              '帧号,相机,候选序号,原始x,原始y,提交北京时间,选中身份,对称x,对称y,开始北京时间,完成北京时间,取窗秒,拟合秒,求解错误'.split(','),rows)
        save(log.out/'candidate_report.json',dict(workers=self.workers,candidates=len(rows),
             selected=confirmed,failed_selected=0,unselected=len(rows)-confirmed,failed_unselected=failures,
             note='未选中的窗口只作计算记录。候选是否获得身份不依赖光度试算的情况。'))


if __name__ == '__main__':
    replay(sys.argv[1],int(sys.argv[2]),overlap=Overlap(int(sys.argv[3])))
