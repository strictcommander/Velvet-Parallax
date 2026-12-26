"""构建本轮四机黑点检测使用的原生极值比较库。"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import os
import subprocess

HERE = Path(__file__).resolve().parent
DEFAULT_NATIVE = HERE.parent/'work'/'black11'/'speed'/'v11.1_原生极值'
NATIVE = Path(os.environ.get('FLIGHTLAB_NATIVE_DIR', DEFAULT_NATIVE)).resolve()
if NATIVE == HERE.parent or not NATIVE.is_relative_to(HERE.parent):
    raise ValueError('原生库目录必须在当前项目的 flightlab 内')
LIBRARY = NATIVE/'peaks.so'


def build():
    # 创建整个专用目录以独占构建权。先保证目录不存在，绝不重新编译已有文件。
    NATIVE.mkdir(parents=True, exist_ok=False)
    args = ['g++','-O3','-ffp-contract=off','-std=c++17','-Wall','-Wextra','-Werror',
            '-fPIC','-shared',str(HERE/'verify_fast_peaks.cpp'),'-o',str(LIBRARY)]
    zone = timezone(timedelta(hours=8))
    start = datetime.now(zone)
    result = subprocess.run(args,capture_output=True,text=True)
    with (NATIVE/'build.json').open('x',encoding='utf8') as fp:
        json.dump(dict(version='v11.1_原生极值',started=start.isoformat(),ended=datetime.now(zone).isoformat(),
                       command=args,returncode=result.returncode,diagnostic=result.stderr),
                  fp,ensure_ascii=False,indent=2)
    result.check_returncode()
    print(LIBRARY)


if __name__=='__main__':
    build()
