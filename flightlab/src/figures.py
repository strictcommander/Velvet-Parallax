"""论文用静态时间图。采集时刻使用原始时钟。缺失、角度跨界和单机结果分开表达。"""
from recording import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
FONT=Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
if not FONT.is_file():raise FileNotFoundError(FONT)
font_manager.fontManager.addfont(FONT)
zh=font_manager.FontProperties(fname=str(FONT)).get_name()
mpl.rcParams.update({'font.family':['DejaVu Sans',zh],'font.size':11,'axes.unicode_minus':False,'pdf.fonttype':42,
                     'xtick.labelsize':9,'ytick.labelsize':9,'text.color':'#183447','axes.labelcolor':'#183447','axes.edgecolor':'#789199',
                     'xtick.color':'#405E6E','ytick.color':'#405E6E','axes.linewidth':.7,'svg.fonttype':'none','path.simplify':False})
INK='#162F40'
SOFT='#58717F'
GRID='#CFDCE0'
COLORS=['#006C74','#A34421','#454FA8']
LABELS=['棋盘角点','圆环中心','灰度散斑']
def getj(path):return json.loads(path.read_text())
def complete(version):
    p=sorted((LAB/version/'results').glob('*/pipeline_complete.json'))[-1]
    if getj(p)['version']!=version:raise ValueError(p)
    return p.parent
def page(title,subtitle,version,desc):
    fig=plt.figure(figsize=(15.72,10.3),facecolor='white')
    fig.text(.055,.937,title,fontsize=22,color=INK)
    fig.text(.056,.901,subtitle,fontsize=11.5,color=SOFT)
    fig.text(.951,.94,version,fontsize=12,color='#007175',ha='right')
    fig.text(.951,.901,desc,color=SOFT,fontsize=10,ha='right')
    fig.add_artist(Line2D([.055,.95],[.879,.879],color=GRID,lw=1))
    return fig
def chunks(v):
    i=np.flatnonzero(v)
    return [a for a in np.split(i,np.flatnonzero(np.diff(i)>1)+1) if a.size]
def clean(ax,t,axis,axisbottom):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(color=GRID,lw=.55,alpha=.94,zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(0,t[-1])
    ax.xaxis.set_major_locator(MaxNLocator(8,steps=[1,2,2.5,4,5,10]))
    ax.yaxis.set_major_locator(MaxNLocator(4,min_n_ticks=3))
    ax.set_ylabel(axis,labelpad=7)
    if axisbottom:ax.set_xlabel('相对采集时间 / s')
    else:ax.tick_params(labelbottom=False)
    ax.margins(y=.13)
def split_curve(ax,t,y,c,mono,wrap,outline):
    valid=np.isfinite(y)
    for ids in chunks(valid):
        cuts=np.flatnonzero(abs(np.diff(y[ids]))>180)+1 if wrap else []
        for part in np.split(ids,cuts):
            if len(part)>1:ax.plot(t[part],y[part],color=c,lw=1.55)
            elif len(part):ax.scatter(t[part],y[part],s=6,color=c)
    ax.scatter(t[mono],y[mono],s=8,marker='o',color='#D37810',edgecolors='none',zorder=4)
    for ids in chunks(outline):
        ax.axvspan(t[ids[0]]-.02,t[ids[-1]]+.02,color='#F0EAF9',zorder=0)
    for ids in chunks(~valid):
        if len(ids)>2:ax.axvspan(t[ids[0]],t[ids[-1]],color='#EDF2F3',zorder=0)
def aircraft(v):
    s=complete(v);a=np.load(s/'association.npz')
    w=np.load(s/'artifacts/world.npz')
    t=w['t'];z=a['poses'][:,:,3]
    stat=getj(s/'export_complete.json')
    views=np.isfinite(a['obs'][...,0]).any(-1).sum(-1)
    outline=w['outline'] if 'outline' in w.files else np.zeros(len(t),bool)
    ok=np.isfinite(z[:,0]);mono=ok&~outline&(views==1)
    fig=page('飞机在地面坐标系中的轨迹与姿态',
         f'四机同步采集   ·   第 135–870 帧   ·   {t[-1]:.3f} s   ·   {stat["identified"]:,} 个图像观测',
         v,f'{int(ok.sum())} 帧有姿态   ·   单机 {int(mono.sum())}   ·   轮廓 {int(outline.sum())}')
    fig.text(.055,.834,'主翼中点的空间轨迹',fontsize=14)
    ax=fig.add_axes([.024,.308,.422,.517],projection='3d')
    ax.set_proj_type('ortho')
    g=np.load(ROOT/getj(s/'configuration.json')['calibration'])['ground']
    ax.add_collection3d(Poly3DCollection([g],facecolor='#E7F1F0',edgecolor='#51878A',linewidth=1.05))
    for ids in chunks(ok):
        if len(ids)>1:ax.plot(*z[ids].T,color=COLORS[0],lw=1.7)
        elif len(ids):ax.scatter(*z[ids].T,s=5,c=COLORS[0])
    for ids in chunks(outline):
        if len(ids)>1:ax.plot(*z[ids].T,color='#8955BF',lw=1.85)
        elif len(ids):ax.scatter(*z[ids].T,s=5,c='#8955BF')
    ax.scatter(*z[mono].T,s=11,c='#D37810',depthshade=False,edgecolors='none')
    for k,name in [(0,'起点'),(-1,'终点')]:
        p=z[np.flatnonzero(ok)[k]];ax.scatter(*p,s=23,c=INK);ax.text(*(p+[0,0,.09]),name,color=INK,ha='center',fontsize=10)
    ax.set(xlim=(-1.5,1.5),ylim=(-1.5,1.5),zlim=(0,1.9),xlabel='X / m',ylabel='Y / m',zlabel='Z / m')
    ax.set_box_aspect((3,3,1.9));ax.view_init(24,-59)
    for d in [ax.xaxis,ax.yaxis,ax.zaxis]:
        d.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]));d.set_pane_color((.97,.98,.98,.95))
    ax.tick_params(pad=0,labelsize=8.5)
    ax=fig.add_axes([.063,.217,.35,.042])
    for ids in chunks(~ok):ax.axvspan(t[ids[0]],t[ids[-1]],color='#E2E8E9')
    for m,c in [(ok&~mono&~outline,COLORS[0]),(mono,'#D37810'),(outline,'#8955BF')]:
        ax.vlines(t[m],0,1,color=c,lw=1.8)
    ax.set(xlim=(0,t[-1]),ylim=(0,1),yticks=[],xlabel='相对采集时间 / s')
    ax.spines[:].set_visible(False);ax.tick_params(length=0)
    ax.legend(handles=[Line2D([0],[0],color=c,lw=5,label=l) for l,c in [('多机',COLORS[0]),('单机','#D37810'),('轮廓','#8955BF'),('缺测','#DCE5E7')]],ncol=4,columnspacing=1.35,handlelength=1.6,
              loc='lower center',bbox_to_anchor=(.5,1.17),frameon=False,fontsize=10)
    for x0,title in [(.483,'位置分量'),(.745,'姿态角')]:fig.text(x0,.834,title,fontsize=14)
    for group,(arr,names) in enumerate([(z,['X / m','Y / m','Z / m']),(w['euler'],['横滚角 / °','俯仰角 / °','偏航角 / °'])]):
        for k in range(3):
            a0=fig.add_axes([.485+group*.262,.630-.225*k,.202,.161])
            split_curve(a0,t,arr[:,k],COLORS[k],mono,group==1,outline)
            clean(a0,t,names[k],k==2)
    fig.text(.055,.084,'坐标原点为地面胶带内框中心，Z 轴向上。长度以首对相机的历史间距为尺度参照，依赖本次安装间距未改变。',color=SOFT,fontsize=10)
    fig.text(.055,.052,'紫色阴影表示机体轮廓测量。姿态采用 ZYX 顺序，正横滚为右翼下沉，正俯仰为机头抬起。缺测与跨越 ±180° 的角度不连线。',color=SOFT,fontsize=10)
    return fig
def board():
    path=complete('v7.5')
    d=np.load(path/'artifacts/target.npz')
    pos=d['pos'];t=d['t']
    delta=(pos-pos[:1])*np.array([1.,-1.])
    with (path/'artifacts/逐帧参考偏差.csv').open(encoding='utf-8-sig') as f:err=np.array([float(r['距离_px']) for r in csv.DictReader(f)]).reshape(-1,3)
    fig=page('三种标记点的位移与逐帧偏差',f'单机采集   ·   第 414–2432 帧   ·   {t[-1]:.3f} s   ·   6,057 / 6,057 个参考观测',
             'CoTracker3  ·  v7.5','与原始 MAT 坐标逐帧比较')
    for k,(data,label,unit) in enumerate([(delta[...,0],'水平位移 · 向右为正','Δx / px'),(delta[...,1],'竖直位移 · 向上为正','Δy / px')]):
        bottom=.556-.36*k
        ax=fig.add_axes([.089,bottom,.46,.233]);fig.text(.059,bottom+.262,label,fontsize=14)
        for j in range(3):ax.plot(t,data[:,j],lw=[2.45,1.55,1.1][j],color=COLORS[j],label=LABELS[j],ls=['-','--',':'][j])
        clean(ax,t,unit,k==1)
        if k==0:ax.legend(loc='lower left',frameon=False,fontsize=10,handlelength=3)
    fig.text(.628,.814,'与参考点的距离',fontsize=14)
    ymax=np.max(err)*1.12
    for j in range(3):
        bottom=.649-.225*j
        ax=fig.add_axes([.667,bottom,.275,.115]);ax.plot(t,err[:,j],lw=.68,color=COLORS[j]);clean(ax,t,'像素',j==2)
        ax.set_ylim(0,ymax);ax.yaxis.set_major_locator(MaxNLocator(3))
        fig.text(.643,bottom+.128,LABELS[j],fontsize=11,color=COLORS[j])
        fig.text(.937,bottom+.128,'最大 %.3f px'%np.max(err[:,j]),ha='right',fontsize=10,color=SOFT)
    fig.text(.055,.084,'三个图案在同一块滑动靶上，水平位移曲线彼此接近。每个点以各自首帧为零位，横轴按文件名中的采集时间绘制。',color=SOFT,fontsize=10)
    fig.text(.055,.052,'单机未独立测得深度。平面坐标表按平行于像面运动的条件给出，Z 固定为 0，格长未换算为米。',color=SOFT,fontsize=10)
    return fig
def render(v,log):
    with PdfPages(log.art/'轨迹与姿态图.pdf',metadata={'Title':'多视角飞机与三种标记点'}) as pdf:
        for key,name,fn in [('aircraft','飞机空间轨迹与姿态',lambda:aircraft(v)),('target','三种标记位移与误差',board)]:
            with log.stage(key):
                with __import__('warnings').catch_warnings():
                    __import__('warnings').filterwarnings('error',message='Glyph.*missing.*')
                    fig=fn()
                    fig.savefig(log.art/(name+'.png'),dpi=185)
                    fig.savefig(log.art/(name+'.svg'))
                    pdf.savefig(fig)
                    plt.close(fig)
                log.update(completed_images=2944 if key=='aircraft' else 4963)
if __name__=='__main__':
    with Session('figures','静态图',4963,sys.argv[1]) as log:render(sys.argv[1],log)
