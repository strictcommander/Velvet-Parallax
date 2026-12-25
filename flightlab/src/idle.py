"""只在资源闲置时运行一个子任务。只控制本脚本创建的进程组。"""
import os,sys,time,signal,subprocess
from pathlib import Path
def sample():
    out={}
    for p in Path('/proc').glob('[0-9]*/stat'):
        try:
            s=p.read_text()
            i=int(p.parent.name)
            a=s[s.rfind(')')+2:].split()
            out[i]=(int(a[11])+int(a[12]),int(a[2]),s[s.index('(')+1:s.rfind(')')],int(a[1]),a[0])
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
    return out
def occupied(group=None,seconds=1.2):
    a=sample()
    time.sleep(seconds)
    b=sample()
    others=set()
    for i,(ticks,gid,name,ppid,state) in b.items():
        if gid==group or i==os.getpid() or ppid==2 or state=='Z':continue
        if i not in a or ticks==a[i][0]:continue
        # 核对用户计算任务，图形登录器、内核服务、监测命令的短暂唤醒不计作计算作业。
        try:
            uid=Path(f'/proc/{i}').stat().st_uid
            if name in {'ps','sshd-session','sshd','nvidia-smi'}:continue
            if uid<1000 and ticks-a[i][0]<=seconds*os.sysconf('SC_CLK_TCK')*.05 and name not in {'python','python3','matlab','colmap','ffmpeg'}:continue
            if name in {'systemd','dbus-daemon','bash','pulseaudio','pipewire','at-spi-bus-laun','rtkit-daemon','gmain','gvfsd','gvfs-udisks2-vo','wireplumber','Xorg','xfce4-session'} and ticks-a[i][0]<=2:continue
            if Path(f'/proc/{i}/cwd').resolve().is_relative_to(Path(__file__).resolve().parent.parent.parent):
                args=Path(f'/proc/{i}/cmdline').read_bytes().split(bytes(1))
                if b'flightlab/src/idle.py' in args:continue
                if any(v.startswith(b'flightlab/src/') and v.endswith(b'.py') for v in args):continue
        except (FileNotFoundError,ProcessLookupError):continue
        except PermissionError:pass
        others.add((i,name))
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    for s in gpu.split():
        i=int(s)
        if i not in b or b[i][1]!=group:others.add((i,'GPU'))
    return sorted(others)
def run(cmd):
    conflicts=occupied()
    if conflicts:
        print('BUSY',conflicts,flush=True)
        return 75
    child=subprocess.Popen(cmd,start_new_session=True)
    try:
        while child.poll() is None:
            conflicts=occupied(child.pid,3.)
            if not conflicts or child.poll() is not None:continue
            print('PAUSED',conflicts,flush=True)
            os.killpg(child.pid,signal.SIGSTOP)
            while conflicts and child.poll() is None:
                time.sleep(600)
                conflicts=occupied(child.pid)
            if child.poll() is not None:break
            os.killpg(child.pid,signal.SIGCONT)
            print('RESUMED',flush=True)
        return child.wait()
    except BaseException:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGCONT)
            os.killpg(child.pid,signal.SIGTERM)
            child.wait()
        raise
if __name__=='__main__':sys.exit(run(sys.argv[1:]))
