"""根据全量表绘图。用缺测值将线段截断，标记只画在实测位置。"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fonts
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import CAMERAS, POINTS, SIZE, read_frame


INK = "#142A3D"
MUTED = "#4C6375"
LIGHT = "#DFE6EB"
COLORS = ("#1260AB", "#C84B09", "#007B67", "#904B9E")
OVERLAY = ("#43D5FF", "#FFAE57", "#51F0AA", "#FF8FF1")
SYMBOLS = ("o", "s", "^", "D")


def records(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def settings(family):
    file = fonts.findfont(fonts.FontProperties(family=[family]), fallback_to_default=False)
    plt.rcParams.update({"font.family": family, "axes.unicode_minus":False, "font.size":10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left":False, "axes.edgecolor": LIGHT, "axes.labelcolor": MUTED,
                         "axes.titlecolor":INK, "text.color":INK, "xtick.color":MUTED, "ytick.color":MUTED,
                         "xtick.major.size":0, "ytick.major.size":0,
                         "figure.facecolor":"white", "axes.facecolor":"white"})
    return file


def grid(a, n, labels=False):
    a.set_xlim(-2, n+1)
    a.set_xticks(np.arange(0,n,100))
    a.grid(axis="y", color=LIGHT, lw=.68)
    a.grid(axis="x", color=LIGHT, lw=.5, alpha=.8)
    a.tick_params(labelbottom=labels, pad=6)
    a.set_axisbelow(True)


def path_data(result):
    rows = records(result/"四点轨迹.csv")
    n = len(rows)//4
    if any(int(r["point"]) != j%4+1 or int(r["frame"]) != j//4 for j,r in enumerate(rows)):
        raise ValueError("轨迹表行序错误")
    def read(key):
        return np.array([float(row[key]) if row[key] else np.nan for row in rows]).reshape(n,4)
    summary = json.loads((result/"汇总.json").read_text(encoding="utf-8"))
    return n, read, summary


def trajectories(result):
    n, read, desc = path_data(result)
    ref = desc["reference_frame"]
    t = np.arange(n)
    fig = plt.figure(figsize=(13.2,10.9))
    fig.text(.078,.946,"手持飞机四点轨迹",size=21,weight="bold")
    fig.text(.078,.91,"相机 0 坐标系  /  右为 +X，下为 +Y，前为 +Z      1 U 为定尺组主翼两白圆心的距离中位数",
             color=MUTED, size=10.5)
    for p in range(4):
        x = .565+.1*p
        fig.text(x,.951, str(p+1), color="white", size=10,ha="center",va="center",
                 bbox=dict(boxstyle="circle,pad=.23",fc=COLORS[p],ec="none"))
        fig.text(x+.017,.951,POINTS[p], size=11,va="center",color=COLORS[p])
    spec = fig.add_gridspec(5, 1, height_ratios=[1,1,1,1,.52],
                            left=.08, right=.968, top=.875, bottom=.118, hspace=.36)
    for j,(key,title) in enumerate(zip(("X_U","Y_U","Z_U","displacement_U"),
                                       ("X 坐标","Y 坐标","Z 坐标","位移模长"))):
        a=fig.add_subplot(spec[j])
        grid(a,n)
        a.set_ylabel(title+"  /  U",labelpad=10)
        a.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
        v=read(key)
        for p in range(4):
            if not np.array_equal(np.isfinite(v[:,p]),read("valid")[:,p]==1):
                raise ValueError("存在未标明的坐标")
            a.plot(t,v[:,p], color=COLORS[p],lw=1.35, marker=SYMBOLS[p],ms=1.45, mew=0)
        a.axvline(ref,color=INK,lw=.85,ls="--",alpha=.72)
        if j==0:
            a.text(ref+6,.94,f"第 {ref} 帧",transform=a.get_xaxis_transform(),size=9,va="top",color=MUTED)
        if j==3:
            a.set_ylim(bottom=-.03*a.get_ylim()[1])
    a=fig.add_subplot(spec[4])
    valid=read("valid")==1
    count=read("n_views")
    states=np.select([valid,count>=2,count==1],[3,2,1],default=0)
    palette=["#F1F4F6","#BCCBDA","#A12722","#13785F"]
    a.imshow(states.T, aspect="auto",interpolation="nearest",cmap=matplotlib.colors.ListedColormap(palette),
             vmin=-.5,vmax=3.5,extent=(-.5,n-.5,4.5,.5))
    a.set_xticks(np.arange(0,n,100))
    a.set_yticks([1,2,3,4],[f"{p+1}  {name}" for p,name in enumerate(POINTS)])
    a.set_xlabel("同步帧号", labelpad=6)
    a.tick_params(labelsize=9,pad=5)
    a.set_xlim(-2,n+1)
    for y in [1.5,2.5,3.5]:
        a.axhline(y,color="white",lw=1.5)
    patches = [Patch(fc=palette[k],label=v) for k,v in ((3,"三维有效"),(2,"多机超差"),(1,"仅单机"),(0,"未确认"))]
    fig.legend(handles=patches,ncol=4,loc="lower left",bbox_to_anchor=(.071,.025),
               frameon=False,handlelength=1.05,handleheight=.85,fontsize=9)
    fig.text(.965,.042,f"各点相对本点第 {ref} 帧的位置计算位移。空白处无有效三维测量。",ha="right",color=MUTED,size=9.5)
    with (result/"四点轨迹.png").open("xb") as f:
        fig.savefig(f,format="png",dpi=190)
    plt.close(fig)


def diagnostics(result):
    n,read,desc=path_data(result)
    good=read("valid")==1
    peak=read("peak_px")
    count=read("n_views")
    frame=np.arange(n)
    fig=plt.figure(figsize=(13.2,7.25))
    spec=fig.add_gridspec(3,1,left=.085,right=.96,top=.835,bottom=.145,hspace=.55,
                          height_ratios=[.76,1.55,.85])
    fig.text(.08,.915,"四机观测与误差",weight="bold",size=21)
    fig.text(.96,.92,"圆心重投影误差以原图像素计  /  无外部真值",ha="right",size=10.5,color=MUTED)
    a=fig.add_subplot(spec[0])
    grid(a,n)
    a.fill_between(frame,(count>=2).sum(axis=1),step="mid",facecolor="#B5C8D6",label="至少两机可见")
    a.fill_between(frame,good.sum(axis=1),step="mid",facecolor="#126B7C",label="三维有效")
    a.set_yticks(range(5))
    a.set_ylabel("点数",labelpad=9)
    a.set_ylim(-.08,4.4)
    a.legend(loc="upper left",ncol=2,frameon=False,bbox_to_anchor=(-.012,1.48),fontsize=9)
    b=fig.add_subplot(spec[1])
    grid(b,n)
    for p in range(4):
        b.scatter(frame,peak[:,p],color=COLORS[p],marker=SYMBOLS[p],s=7,
                  linewidths=0,alpha=.82,label=f"{p+1}  {POINTS[p]}")
    limit=2.
    b.axhline(limit,color="#A12722",ls="--",lw=1)
    b.text(4,limit+.05,"2 px 判据",color="#A12722",size=9,va="bottom")
    b.set_ylim(0, max(2.5,1.12*np.nanmax(peak)))
    b.set_ylabel("单点最大残差  /  px",labelpad=10)
    b.legend(ncol=4,frameon=False,bbox_to_anchor=(-.015,1.22),loc="upper left",
             markerscale=2,columnspacing=1.4,handletextpad=.25,fontsize=9)
    c=fig.add_subplot(spec[2])
    grid(c,n,True)
    ref=records(result/"主翼定尺"/"主翼定尺.csv")
    x=np.array([int(r["frame"]) for r in ref])
    y=np.array([float(r["raw_length_U"])-1 if r["raw_length_U"] else np.nan for r in ref])
    used=np.array([r["used"]=="1" for r in ref])
    c.axhline(0,color=MUTED,lw=.9)
    for flag,color in [(True,"#126B7C"),(False,"#A12722")]:
        select=(used==flag)&np.isfinite(y)
        c.scatter(x[select],y[select]*100,color=color,s=12,lw=0)
    c.set_ylabel("主翼间距偏差  /  %",labelpad=8)
    c.set_xlabel("同步帧号",labelpad=8)
    c.yaxis.set_major_locator(MaxNLocator(4))
    fig.text(.08,.038,"主翼间距偏差按 (间距 / 1 U − 1) × 100% 计算。下图仅标出定尺组有量测的帧。",color=MUTED,size=9.5)
    with (result/"观测与误差.png").open("xb") as f:
        fig.savefig(f,format="png",dpi=190)
    plt.close(fig)


def annotate(root,result,font,frame=530):
    obs=records(result/"二维观测.csv")
    vis={(int(r["c"]),int(r["point"])-1): r for r in obs if int(r["frame"])==frame and r["confirmed"]=="1"}
    if len(vis) != 16:
        raise ValueError("示例应有四机四点")
    face=ImageFont.truetype(font, 23)
    title=ImageFont.truetype(font, 30)
    numbers=ImageFont.truetype(font, 22)
    w,h=1072,742
    img=Image.new("RGB",(2*w+60,2*h+160),"#101D29")
    out=ImageDraw.Draw(img)
    out.text((22,24),f"第 {frame} 帧   /   手持飞机白点",font=title,fill="white")
    for p,(name,color) in enumerate(zip(POINTS,OVERLAY)):
        out.text((2*w-729+195*p,30),f"{p+1}   {name}",font=face,fill=color)
    for c in range(4):
        centers=np.array([[float(vis[c,p][k]) for k in ("u_px","v_px")] for p in range(4)])
        span=np.maximum(np.ptp(centers,axis=0),1.)
        scale=min(w/(span[0]+480),h/(span[1]+480))
        rw,rh=np.round(np.array([w,h])/scale).astype(int)
        start=np.round((centers.min(axis=0)+centers.max(axis=0)-[rw,rh])*.5).astype(int)
        first=np.maximum(0,np.minimum(start,np.array(SIZE)-[rw,rh]))
        box=(*first,*(first+[rw,rh]))
        panel=Image.fromarray(read_frame(root,c,frame)).crop(box).resize((w,h),Image.Resampling.LANCZOS).convert("RGB")
        draw=ImageDraw.Draw(panel)
        for p,xy in enumerate(centers):
            r=vis[c,p]
            u,v=((xy-first+.5)*[w/rw,h/rh]-.5)
            diameter=float(r["major_px"])
            radius=max(17,diameter*.67*w/rw)
            color=OVERLAY[p]
            circle=(u-radius,v-radius,u+radius,v+radius)
            draw.ellipse(circle,outline="#0F1B24",width=5)
            draw.ellipse(circle,outline=color,width=3)
            draw.line((u-4,v,u+4,v),fill=INK,width=2)
            draw.line((u,v-4,u,v+4),fill=INK,width=2)
            a=u+(radius+14)*(1 if u<w-95 else -1)
            b=v-(radius+14)*(1 if v>75 else -1)
            draw.ellipse((a-17,b-17,a+17,b+17),fill=color,outline=INK,width=2)
            draw.text((a,b-1),str(p+1),font=numbers,fill=INK,anchor="mm")
        x=20+(w+20)*(c%2)
        y=82+(h+40)*(c//2)
        img.paste(panel,(x,y))
        out.text((x+2,y+h+2),f"C{c}   {CAMERAS[c]}     ·     原图裁切",font=face,fill="#CDDBE4")
    with (result/"四机标点.png").open("xb") as f:
        img.save(f,format="PNG")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("result",type=Path)
    parser.add_argument("--font",default="Microsoft YaHei")
    args=parser.parse_args()
    font=settings(args.font)
    trajectories(args.result)
    diagnostics(args.result)
    annotate(args.root,args.result,font)
