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
        if i==1 or gid==group or i==os.getpid() or ppid==2 or state=='Z':continue
        if name in {'ps','sshd','sshd-session','bash','nvidia-smi'}:continue
        # 过滤仅偶尔唤醒的内核服务，不排除其他用户的低占用作业。
        if i in a and ticks-a[i][0]<=seconds*os.sysconf('SC_CLK_TCK')*.05:
            try:
                if name in {'xdg-document-po','xdg-desktop-por'} and state=='S' and os.path.basename(os.readlink(f'/proc/{i}/exe')).startswith(('xdg-document-portal','xdg-desktop-portal')):continue
                if name=='ssh' and state=='S' and b'-M' in Path(f'/proc/{i}/cmdline').read_bytes().split(bytes(1)) and ticks-a[i][0]<=1:continue
                if name.startswith('code-') and '/.vscode-server/code-' in os.readlink(f'/proc/{i}/exe'):continue
                if name in {'pulseaudio','pipewire','wireplumber','systemd','lightdm-gtk-gre','Xorg','dbus-daemon','at-spi-bus-laun','gvfsd','gmain','dbus-broker'}:continue
                if '/system.slice/' in Path(f'/proc/{i}/cgroup').read_text() and name not in {'python','python3','node','matlab','colmap','ffmpeg'}:continue
            except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if i in a and ticks>a[i][0]:
            if name=='python3':
                try:
                    arg=Path(f'/proc/{i}/cmdline').read_bytes().split(bytes(1))
                    if b'flightlab/src/idle.py' in arg and Path(f'/proc/{i}/cwd').resolve()==Path.cwd():continue
                except (FileNotFoundError,ProcessLookupError,PermissionError):pass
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
                try:child.wait(timeout=600)
                except subprocess.TimeoutExpired:conflicts=occupied(child.pid)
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
