"""原片局部证据。轨段编号和失败记录均按原始候选号映射，图片不参与计算。"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from common import POINTS, read_frame, SIZE
from figures import OVERLAY, records, settings


def tile(root, row, font):
    t, c, p = (int(row[k]) for k in ("frame","c","point"))
    u, v = float(row["u_px"]),float(row["v_px"])
    color=OVERLAY[p-1]
    gray=Image.fromarray(read_frame(root,c,t))
    tile=Image.new("RGB",(460,220),"#101E2B")
    draw=ImageDraw.Draw(tile)
    small=gray.resize((246,180),Image.Resampling.LANCZOS)
    tile.paste(small,(4,4))
    x=(u+.5)*246/SIZE[0]+3.5
    y=(v+.5)*180/SIZE[1]+3.5
    draw.ellipse((x-7,y-7,x+7,y+7),outline=color,width=2)
    left,top=round(u)-89,round(v)-89
    # 左侧为整幅原图，右侧以整数像素裁切。超出原始边界留出带色底。
    x0,y0,x1,y1=max(0,left),max(0,top),min(SIZE[0],left+180),min(SIZE[1],top+180)
    tile.paste(gray.crop((x0,y0,x1,y1)),(264+x0-left,4+y0-top))
    x,y=264+u-left,4+v-top
    r=.5*float(row["major_px"])+6
    draw.ellipse((x-r,y-r,x+r,y+r),outline=color,width=2)
    draw.line((x-4,y,x+4,y),fill="#0060A0",width=1)
    draw.line((x,y-4,x,y+4),fill="#0060A0",width=1)
    draw.text((6,189),f"C{c}  第 {t} 帧    {p}  {POINTS[p-1]}",fill=color,font=font)
    return tile


def generate(root, observations, result, family):
    folder=result/"原图核查"
    folder.mkdir(exist_ok=False)
    fontpath=settings(family)
    font=ImageFont.truetype(fontpath,17)
    title=ImageFont.truetype(fontpath,23)
    rows=records(result/"二维观测.csv")
    centers={(int(r["c"]),int(r["frame"]),int(r["point"])):r for r in rows if r["confirmed"]=="1"}
    anchors=records(observations/"anchors.csv")
    count=18
    for page,start in enumerate(range(0,len(anchors),count),1):
        part=anchors[start:start+count]
        canvas=Image.new("RGB",(1436,226*((len(part)+2)//3)+80),"#0A131D")
        draw=ImageDraw.Draw(canvas)
        draw.text((20,15),f"轨段编号  /  {start+1} 至 {start+len(part)}      左为全图位置，右为原像素裁切",
                  fill="white",font=title)
        for j,rec in enumerate(part):
            c,t,p=(int(rec[k]) for k in ("c","frame","point"))
            row=centers[c,t,p]
            if int(row["candidate"])!=int(rec["idx"]):
                raise ValueError("轨段与圆心候选不一致")
            im=tile(root,row,font)
            dr=ImageDraw.Draw(im)
            dr.text((239,189),f"轨段 {rec['segment']}    {rec['first']} 至 {rec['last']}",fill="#B7C9DB",font=font)
            canvas.paste(im,(20+j%3*468,64+j//3*226))
        with (folder/f"轨段编号_{page}.jpg").open("xb") as f:
            canvas.save(f,format="JPEG",quality=94,subsampling=0)
    rejected=records(result/"多机未通过.csv")
    if rejected:
        canvas=Image.new("RGB",(1902,227*len(rejected)+80),"#0A131D")
        draw=ImageDraw.Draw(canvas)
        draw.text((20,15),"多机未通过记录  /  右侧数字为本机的重投影误差，灰框表示本机无确认圆心",
                  font=title,fill="white")
        for j,rec in enumerate(rejected):
            t,p=int(rec["frame"]),int(rec["point"])
            for c in range(4):
                loc=20+c*467,64+j*227
                if (c,t,p) in centers:
                    row=centers[c,t,p]
                    im=tile(root,row,font)
                    dr=ImageDraw.Draw(im)
                    err=float(row["err_px"]) if row["err_px"] else None
                    if err is not None:
                        dr.text((275,189),f"{err:.3f} px",font=font,fill="#FFBA9F" if err>2 else "#D7E5EF")
                    canvas.paste(im,loc)
                else:
                    x,y=loc
                    draw.rectangle((x,y,x+459,y+219),outline="#34475A")
                    draw.text((x+124,y+90),f"C{c}   无确认圆心",font=font,fill="#AABACB")
        with (folder/"超差原图.jpg").open("xb") as f:
            canvas.save(f,format="JPEG",quality=94,subsampling=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("root","observations","result"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--family",default="Microsoft YaHei")
    generate(**vars(parser.parse_args()))
