"""CPU replay of saved fusion boxes. Run from repository root."""
from pathlib import Path
import csv, json, subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from data import annotations

ROOT=Path('datasets/VisDrone2019-MOT-val')
OUT=Path('outputs/density_demo')
OUT.mkdir(exist_ok=True)
W,H=960,540
cv2.setNumThreads(2)


def measure(boxes,scale,mask):
    boxes=np.asarray(boxes).reshape(-1,4)*np.tile(scale,2)
    centers=np.clip(((boxes[:,:2]+boxes[:,2:])/2).astype(int),0,[W-1,H-1])
    valid=mask[centers[:,1],centers[:,0]]>0
    grid=np.bincount(centers[valid,0]//320+3*(centers[valid,1]//180),minlength=9)
    area=np.zeros_like(mask)
    for x,y,X,Y in np.clip(np.rint(boxes).astype(int),0,[W,H,W,H]):
        area[y:Y,x:X]=1
    return grid,100*(area & mask).sum()/mask.sum(),boxes[valid]


def road(frame):
    # Approximate road boundaries on the stable overhead portion, in 400x225 coordinates.
    p=np.array([[0,65],[130,65],[146,52],[146,0],[231,0],[231,52],[246,69],
                [400,69],[400,138],[250,138],[237,152],[237,225],[160,225],
                [160,150],[143,131],[0,131]],float)
    p[:,1]-=np.clip((frame-1)/143,0,1)*13
    p[:,0]+=np.clip((frame-1)/143,0,1)*(p[:,0]-200)*.05
    return np.rint(p*2.4).astype(np.int32)


def analyze():
    groups={}
    for line in Path('outputs/mot_fusion/full_boxes.jsonl').open():
        r=json.loads(line)
        groups.setdefault(r['sequence'],[]).append(r)
    rows,clip=[],[]
    for seq,items in groups.items():
        gt=annotations(ROOT/'annotations'/(seq+'.txt'),mot=True)
        folder=ROOT/'sequences'/seq
        with Image.open(next(folder.glob('*.jpg'))) as im:
            scale=np.array([W,H])/im.size
        for i,r in enumerate(items,1):
            assert r['frame']==i
            boxes=[b[:4] for b in r['xyxy_score_source']]
            truth=[[*p.min(0),*p.max(0)] for p in gt.get(i,([],[]))[0]]
            for roi in range(1+int(seq[6:10]=='0305' and i<=144)):
                mask=np.ones((H,W),np.uint8)
                if roi:
                    mask.fill(0)
                    cv2.fillPoly(mask,[road(i)],1)
                g,a,_=measure(truth,scale,mask)
                b,c,bb=measure(boxes,scale,mask)
                if not roi:
                    assert sum(g)==sum(r['gt']) and sum(b)==sum(r['fusion'])
                    g,b=np.array(r['gt']),np.array(r['fusion'])
                row=dict(seq=seq[6:10],scope='road' if roi else 'frame',frame=i,
                         count=b.sum(),gt=g.sum(),coverage=c,gt_coverage=a,
                         count_error=abs(b.sum()-g.sum()),area_error_pp=abs(c-a),
                         grid_mae=abs(b-g).mean())
                for name,v in [('pred',b),('gt',g)]:
                    row.update({f'{name}_{j}':n for j,n in enumerate(v)})
                rows.append(row)
                if roi:
                    clip.append((folder/f'{i:07}.jpg',bb,b,row))
    summary=[]
    for code in [s[6:10] for s in groups]+['all','road']:
        selected=[r for r in rows if (r['scope']=='road' if code=='road' else
                  r['scope']=='frame' and code in ('all',r['seq']))]
        summary.append(dict(sequence=code,frames=len(selected),**{k:round(np.mean([r[k] for r in selected]),4)
            for k in list(rows[0])[3:10]}))
    assert len(clip)==144 and summary[-2]['frames']==2382
    for name,data in [('summary',summary),('frames',rows)]:
        with (OUT/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    print(summary,flush=True)
    return clip


from functools import lru_cache
BG='#091622'
PANEL='#122636'
WHITE='#f2f8ff'
GRAY='#abc1d0'
MINT='#48efc2'
GOLD='#ffd479'

@lru_cache(None)
def font(sz,bold):
    return ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquare'+('B' if bold else 'R')+'.ttf',sz)


def render(clip,n,end=False):
    path,boxes,counts,r=clip[n]
    img=Image.new('RGB',(1280,720),BG)
    d=ImageDraw.Draw(img)
    def text(x,y,s,size=18,col=WHITE,anchor='lm',bold=True):
        d.text((x,y),str(s),font=font(size,bold),fill=col,anchor=anchor)
    def panel(coords,fill=PANEL):
        d.rounded_rectangle(coords,12,fill=fill)
    d.rectangle((24,22,30,63),fill=MINT)
    text(45,42,'교차로 차량 밀집도',31)
    text(324,44,'VisDrone  /  0305     •     YOLO26m + YOLO26n-OBB',18,GRAY)
    text(1253,43,f'분석 결과 재생     {n+1:03}  /  144',19,MINT,'rm')
    with Image.open(path) as im:
        im.draft('RGB',(896,504))
        photo=im.convert('RGB').resize((896,504))
    p=ImageDraw.Draw(photo,'RGBA')
    poly=[tuple(x) for x in np.rint(road(n+1)*896/960).astype(int)]
    shade=Image.new('L',photo.size,112)
    ImageDraw.Draw(shade).polygon(poly,0)
    photo.paste((3,12,27),(0,0,896,504),shade)
    p.line(poly+[poly[0]],fill=GOLD,width=2)
    for j in (1,2):
        x=round(j*896/3)
        p.line((x,0,x,504),(255,255,255,110),2)
        p.line((0,j*168,896,j*168),(255,255,255,110),2)
    for box in boxes:
        p.rectangle(tuple(np.rint(box*896/960).astype(int)),outline=MINT,width=2)
    img.paste(photo,(24,82))
    panel((940,82,1256,264))
    text(960,110,'도로 영역',20)
    text(1110,110,'예측',17,MINT,'mm')
    text(1210,110,'정답',17,WHITE,'mm')
    d.line((958,133,1238,133),'#355165')
    for y,label,a,b in [(168,'차량 수',str(r['count']),str(r['gt'])),(221,'점유율',f"{r['coverage']:.1f}%",f"{r['gt_coverage']:.1f}%")]:
        text(960,y,label,19,GRAY)
        text(1110,y,a,25,MINT,'mm')
        text(1210,y,b,25,WHITE,'mm')
    panel((940,280,1256,586))
    text(960,310,'구역별 예측 차량 수',20)
    text(1236,310,'단위  대',15,GRAY,'rm')
    for j,count in enumerate(counts):
        x,y=959+(j%3)*94,337+(j//3)*67
        fill=['#233b4d','#15605e','#148575','#f1b450','#fb815e'][min(4,(int(count)+1)//2)]
        d.rounded_rectangle((x,y,x+88,y+61),7,fill)
        text(x+44,y+31,count,25,BG if count>=5 else WHITE,'mm')
    text(1098,560,'진한 남색  0     ·     초록  1–4     ·     주황  5+',15,GRAY,'mm')
    panel((24,603,920,699))
    text(44,632,'차량 수 변화',19)
    text(44,670,'예측',16,MINT)
    text(99,670,'정답',16)
    for val in (0,15,30):
        y=687-val*2.4
        text(202,y,val,13,GRAY,'rm')
        d.line((215,y,899,y),'#2b4253')
    for key,color in [('gt',WHITE),('count',MINT)]:
        points=[(215+684*i/143,687-2.4*item[3][key]) for i,item in enumerate(clip[:n+1])]
        if len(points)>1:
            d.line(points,color,2)
        x,y=points[-1]
        d.ellipse((x-3,y-3,x+3,y+3),fill=color)
    text(944,619,'노란 경계   도로 분석 영역',17,GOLD)
    text(944,651,'민트 박스   차량 중심이 영역 안',17,MINT)
    text(944,683,'점유율은 영역 내 박스의 면적 비율',16,GRAY)
    if end:
        panel((113,180,831,483),BG)
        text(152,226,'시연 구간  /  144프레임 평균 절대 오차',24,WHITE)
        for j,(key,label,unit) in enumerate([('count_error','차량 수','대'),('grid_mae','구역별 차량 수','대'),('area_error_pp','점유율','%p')]):
            x=242+230*j
            text(x,307,label,20,GRAY,'mm')
            text(x,363,f'{np.mean([i[3][key] for i in clip]):.2f} {unit}',34,MINT,'mm')
        text(472,440,'VisDrone 정답 박스 기준   •   3 × 3 구역',18,GRAY,'mm')
    return img


def video(clip):
    args=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
          '-r','12','-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','18',
          '-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'traffic_0305.mp4')]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for i in range(len(clip)):
            im=render(clip,i)
            if i==32:
                im.save(OUT/'preview.jpg',quality=94)
            proc.stdin.write(im.tobytes())
        last=render(clip,len(clip)-1,True).tobytes()
        for _ in range(36):
            proc.stdin.write(last)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')


if __name__=='__main__':
    video(analyze())
