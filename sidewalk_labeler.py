#!/usr/bin/env python3
"""Manual sidewalk and vehicle ground-truth editor for raw VisDrone DET data.
Run from DroneTraffic-NPU: python3 sidewalk_labeler.py --start 30
Only loopback is exposed. No model, network download, or third-party package needed.
"""
import argparse
import csv
import json
import math
import mimetypes
import os
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

VEHICLES = {4: 'Car', 5: 'Van', 6: 'Truck', 9: 'Bus'}
LABELS = {'normal', 'intrusion', 'uncertain'}
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def read_vehicles(path):
    vehicles = []
    with path.open(encoding='utf-8-sig', newline='') as f:
        for line, row in enumerate(csv.reader(f), 1):
            if len(row) < 6:
                continue
            try:
                x, y, w, h, score, cls = map(float, row[:6])
            except ValueError:
                continue
            if not all(math.isfinite(v) for v in (x, y, w, h, score, cls)):
                continue
            if score <= 0 or cls not in VEHICLES or w <= 0 or h <= 0:
                continue
            vehicles.append({'gt_index': line, 'class_id': int(cls),
                             'class_name': VEHICLES[int(cls)],
                             'bbox_xywh': [x, y, w, h]})
    return vehicles


def convex_quad(points):
    if not isinstance(points, list) or len(points) != 4:
        raise ValueError('인도 꼭짓점을 순서대로 4개 찍어 주세요.')
    p = []
    for point in points:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError('Invalid ROI coordinate')
        if any(not isinstance(v, (float, int)) or isinstance(v, bool) or
               not math.isfinite(v) or not 0 <= v <= 1 for v in point):
            raise ValueError('ROI 좌표는 0~1 사이여야 합니다.')
        p.append([round(float(v), 7) for v in point])
    cross = []
    for i in range(4):
        a, b, c = p[i], p[(i+1)%4], p[(i+2)%4]
        cross.append((b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0]))
    if not (all(v > 1e-8 for v in cross) or all(v < -1e-8 for v in cross)):
        raise ValueError('꼭짓점을 둘레 순서대로 찍어 겹치지 않는 볼록 사각형을 만들어 주세요.')
    area = abs(sum(p[i][0]*p[(i+1)%4][1]-p[(i+1)%4][0]*p[i][1] for i in range(4)))/2
    if area < 0.00005:
        raise ValueError('인도 영역이 너무 작습니다.')
    return p


class Dataset:
    def __init__(self, root, out, start=0, limit=0):
        self.root = root.resolve()
        self.out = out.resolve()
        self.images = sorted(p for p in (self.root/'images').iterdir()
                             if p.is_file() and p.suffix.lower() in EXTENSIONS
                             and (self.root/'annotations'/(p.stem+'.txt')).is_file())
        if not self.images:
            raise SystemExit('No images with annotations in '+str(root))
        self.start = start
        self.images = self.images[start: start+limit if limit else None]
        if not self.images:
            raise SystemExit('No images in the selected range')
        self.by_name = {p.name: p for p in self.images}
        self.lock = threading.RLock()
        if self.out.exists():
            self.data = json.loads(self.out.read_text(encoding='utf-8'))
            if self.data.get('schema_version') != 1 or not isinstance(self.data.get('images'), dict):
                raise SystemExit('Existing output has unknown format; choose another --out.')
        else:
            self.data = {'schema_version': 1, 'dataset': self.root.name,
                'coordinate_space': 'normalized_xy_0_1',
                'roi_type': 'ordered_convex_quadrilateral',
                'label_policy': 'manual visual assessment relative to marked ROI; uncertain excluded from binary metrics; no model prediction used',
                'images': {}}

    def vehicles(self, name):
        p = self.by_name[name]
        return read_vehicles(self.root/'annotations'/(p.stem+'.txt'))

    def listing(self):
        with self.lock:
            return {'start': self.start, 'images': [
                {'name':p.name,'status':self.data['images'].get(p.name,{}).get('status','new')}
                for p in self.images]}

    def item(self, name):
        if name not in self.by_name:
            raise KeyError(name)
        with self.lock:
            return {'name':name, 'vehicles':self.vehicles(name),
                    'saved':self.data['images'].get(name)}

    def save(self, payload):
        name = payload.get('image')
        if name not in self.by_name:
            raise ValueError('Unknown image')
        status = payload.get('status')
        if status not in {'labeled', 'skipped'}:
            raise ValueError('Invalid status')
        notes = str(payload.get('notes', ''))[:2000]
        record = {'status':status,'notes':notes,
                  'updated_at': datetime.now(timezone.utc).isoformat()}
        if status == 'labeled':
            roi = convex_quad(payload.get('roi'))
            labels = payload.get('labels')
            if not isinstance(labels, dict):
                raise ValueError('Missing vehicle labels')
            vehicles = self.vehicles(name)
            ids = {str(v['gt_index']) for v in vehicles}
            if set(labels) != ids or any(v not in LABELS for v in labels.values()):
                raise ValueError('모든 차량을 정상·침범·판단 불가 중 하나로 분류해 주세요.')
            width, height = payload.get('width'), payload.get('height')
            if not all(isinstance(v,int) and not isinstance(v,bool) and 0 < v < 50000 for v in (width,height)):
                raise ValueError('Invalid image dimensions')
            record.update(width=width,height=height,roi=roi,
                          vehicles=[dict(v, label=labels[str(v['gt_index'])]) for v in vehicles])
        with self.lock:
            self.data['images'][name] = record
            self.out.parent.mkdir(parents=True,exist_ok=True)
            temp = self.out.with_suffix(self.out.suffix+'.tmp')
            temp.write_text(json.dumps(self.data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            os.replace(temp,self.out)
        return record


HTML = r'''<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AeroGuard — Sidewalk Labeler</title>
<style>
:root{color-scheme:dark;--bg:#0c111b;--panel:#151d2a;--line:#2b3748;--muted:#9cacc0;--text:#eef3f9;--accent:#44d3ac;--red:#fb7185;--orange:#fbbf24}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}header{padding:18px 24px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}h1{font-size:20px;margin:0;letter-spacing:-.04em}h2{font-size:15px;margin:0 0 10px}.muted{color:var(--muted);font-size:12px}.progress{display:flex;gap:12px;color:var(--muted);align-items:center}.progress strong{color:#fff}main{max-width:1700px;margin:auto;padding:16px 20px}.bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:12px}.bar .filename{font-size:13px;font-family:monospace;overflow-wrap:anywhere;flex:1;min-width:160px}button,input,textarea{font:inherit}button{cursor:pointer;background:#263345;color:var(--text);border:1px solid var(--line);border-radius:7px;padding:8px 12px;font-weight:600}button:hover{background:#35465a}button:disabled{opacity:.4;cursor:not-allowed}button.active{background:#194737;border-color:var(--accent);color:var(--accent)}button.primary{background:#40caa5;color:#062921;border-color:#40caa5}button.danger{color:var(--red)}input,textarea{background:#0d1521;color:var(--text);border:1px solid var(--line);border-radius:7px;padding:7px}input[type=number]{width:70px}textarea{width:100%;resize:vertical;min-height:44px}.layout{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:14px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden}.viewer{padding:12px}.tools{display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin-bottom:10px}.tools label{color:var(--muted);font-size:12px;margin-left:auto}.stage{background:#080c12;border:1px solid var(--line);border-radius:8px;display:flex;align-items:center;justify-content:center;min-height:200px;overflow:auto}.stage canvas{display:block;max-width:100%;max-height:68vh;width:auto;height:auto;cursor:crosshair}.hint{margin-top:10px;min-height:22px;color:var(--muted)}.side{padding:14px;display:flex;flex-direction:column;gap:13px}.section{border-bottom:1px solid var(--line);padding-bottom:12px}.section:last-child{border:0;padding:0}.actions{display:flex;gap:6px;flex-wrap:wrap}.actions button{flex:1;padding:7px 8px}.normal{color:#6ee7b7}.intrusion{color:var(--red)}.uncertain{color:var(--orange)}.count{display:grid;grid-template-columns:repeat(4,1fr);gap:5px}.count div{background:#111927;border:1px solid var(--line);padding:6px;text-align:center;border-radius:6px;font-size:11px}.count b{display:block;font-size:17px}.list{max-height:250px;overflow:auto;border:1px solid var(--line);border-radius:7px;margin-top:8px}.vehicle{display:flex;align-items:center;gap:7px;width:100%;border:0;border-bottom:1px solid var(--line);border-radius:0;background:#111927;text-align:left;font-weight:500;padding:7px}.vehicle:last-child{border-bottom:0}.vehicle.selected{background:#294659;outline:1px solid #70cbdc;outline-offset:-1px}.vehicle .id{width:36px;font:12px monospace;color:#a7bdd5}.vehicle .kind{flex:1}.vehicle .tag{font-size:11px}.legend{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:var(--muted)}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px}.message{font-size:12px;color:var(--accent);min-height:18px;margin-top:5px}.error{color:var(--red)}.readonly{opacity:.6}.key{font:11px monospace;background:#0d1521;border:1px solid var(--line);padding:1px 4px;border-radius:4px}#save{width:100%;margin-bottom:6px}#skip{width:100%}@media(max-width:850px){.layout{grid-template-columns:1fr}.stage canvas{max-height:60vh}.side{display:grid;grid-template-columns:1fr 1fr}.side .section{border:0}.tools label{margin-left:0}}@media(max-width:500px){main{padding:10px}header{padding:12px}.side{display:flex}.stage canvas{max-height:55vh}.bar{gap:5px}}
</style></head><body>
<header><div><h1>AeroGuard · 인도 침범 정답 라벨링</h1><div class="muted">VisDrone 차량 GT 기반 · 모델 예측과 독립된 수동 판정</div></div><div class="progress"><span>완료 <strong id="done">0</strong></span><span>건너뜀 <strong id="skipped">0</strong></span><span><strong id="total">0</strong>장</span></div></header>
<main><div class="bar"><button id="prev">← 이전</button><button id="next">다음 →</button><button id="random">미라벨 랜덤</button><input id="jump" type="number" min="1" aria-label="이미지 번호"><button id="go">이동</button><span id="position" class="muted"></span><span id="filename" class="filename"></span></div>
<div class="layout"><section class="panel viewer"><div class="tools"><button id="roiMode" class="active">인도 영역 지정</button><button id="vehicleMode">차량 라벨링</button><button id="undo">꼭짓점 취소</button><button id="clear">ROI 초기화</button><label><input type="checkbox" id="boxes" checked> GT 박스 표시</label></div><div class="stage"><canvas id="image"></canvas></div><div class="hint" id="hint">이미지 로딩 중…</div><div class="legend"><span><i class="dot" style="background:#38bdf8"></i>인도 ROI</span><span><i class="dot" style="background:#6ee7b7"></i>정상</span><span><i class="dot" style="background:#fb7185"></i>침범 의심</span><span><i class="dot" style="background:#fbbf24"></i>판단 불가</span><span><i class="dot" style="background:#cbd5e1"></i>미분류</span></div></section>
<aside class="panel side"><div class="section"><h2>1. 인도 영역</h2><div class="muted">실제 보행구역의 볼록 사각형 꼭짓점 4개를 둘레 순서대로 클릭한다. 좁거나 명확하지 않은 장면은 건너뛴다.</div><div id="roiStatus" class="message"></div></div>
<div class="section"><h2>2. 차량별 정답</h2><div class="count"><div><b id="normalCount" class="normal">0</b>정상</div><div><b id="intrusionCount" class="intrusion">0</b>침범</div><div><b id="uncertainCount" class="uncertain">0</b>불명확</div><div><b id="pendingCount">0</b>미분류</div></div><div class="muted" style="margin-top:8px">GT 박스 또는 목록을 클릭해 차량을 선택하고 상태를 지정한다. 박스 겹침만 보지 말고 실제 차량이 보행구역을 점유하는지 육안으로 판단한다.</div><div class="actions" style="margin-top:8px"><button class="normal" data-label="normal">1 정상</button><button class="intrusion" data-label="intrusion">2 침범</button><button class="uncertain" data-label="uncertain">3 불명확</button></div><div class="actions" style="margin-top:6px"><button id="unset">0 선택 해제</button><button id="allNormal">나머지 정상으로</button></div><div id="vehicleList" class="list"></div></div>
<div class="section"><h2>3. 검증 기록</h2><textarea id="notes" placeholder="선정 이유, 가림, 경계 근접, 물리 판단의 한계 등"></textarea><button id="save" class="primary" style="margin-top:8px">저장하고 다음 미라벨</button><button id="skip">인도 불명확 — 건너뛰기</button><div id="message" class="message" role="status"></div><div class="muted">저장 결과: JSON에 즉시 기록 · <span class="key">1</span>/<span class="key">2</span>/<span class="key">3</span> 라벨 단축키</div></div></aside></div></main>
<script>
const $=id=>document.getElementById(id),canvas=$('image'),ctx=canvas.getContext('2d');
let listing=[],index=0,item=null,photo=null,roi=[],labels={},selected=null,mode='roi',dirty=false,busy=false,requestId=0;
const labelInfo={normal:['정상','#6ee7b7'],intrusion:['침범','#fb7185'],uncertain:['불명확','#fbbf24'],pending:['미분류','#cbd5e1']};
async function api(url,options){const r=await fetch(url,options);const j=await r.json();if(!r.ok)throw Error(j.error||'요청 실패');return j}
function message(t,error=false){$('message').textContent=t;$('message').classList.toggle('error',error)}
function setMode(m){mode=m;$('roiMode').classList.toggle('active',m==='roi');$('vehicleMode').classList.toggle('active',m==='vehicle');update()}
function progress(){const c=listing.reduce((a,v)=>(a[v.status]=(a[v.status]||0)+1,a),{});$('done').textContent=c.labeled||0;$('skipped').textContent=c.skipped||0;$('total').textContent=listing.length}
function isConvex(){if(roi.length!==4)return false;const c=roi.map((a,i)=>{const b=roi[(i+1)%4],d=roi[(i+2)%4];return(b[0]-a[0])*(d[1]-b[1])-(b[1]-a[1])*(d[0]-b[0])});return c.every(x=>x>1e-8)||c.every(x=>x< -1e-8)}
function render(){if(!photo||!item)return;const w=canvas.width,h=canvas.height,s=w/Math.max(canvas.clientWidth,1);ctx.clearRect(0,0,w,h);ctx.drawImage(photo,0,0);const pts=roi.map(([x,y])=>[x*w,y*h]);if(pts.length){ctx.beginPath();ctx.moveTo(...pts[0]);pts.slice(1).forEach(p=>ctx.lineTo(...p));if(pts.length===4){ctx.closePath();ctx.fillStyle='rgba(56,189,248,.22)';ctx.fill()}ctx.strokeStyle='#38bdf8';ctx.lineWidth=2.7*s;ctx.stroke();pts.forEach(([x,y],i)=>{ctx.beginPath();ctx.arc(x,y,5.2*s,0,Math.PI*2);ctx.fillStyle='#38bdf8';ctx.fill();ctx.font=`bold ${13*s}px sans-serif`;ctx.fillStyle='#fff';ctx.fillText(i+1,x+7*s,y-7*s)})}
if($('boxes').checked||mode==='vehicle'){item.vehicles.forEach(v=>{const id=String(v.gt_index),[x,y,bw,bh]=v.bbox_xywh,active=selected===id,info=labelInfo[labels[id]||'pending'];ctx.strokeStyle=active?'#38bdf8':info[1];ctx.lineWidth=(active?3:1.8)*s;ctx.strokeRect(x,y,bw,bh);if(active){ctx.fillStyle='rgba(56,189,248,.17)';ctx.fillRect(x,y,bw,bh)}if(active||labels[id]){ctx.font=`bold ${11*s}px sans-serif`;const t='#'+id+' '+info[0],tw=ctx.measureText(t).width;ctx.fillStyle=active?'#083344':'rgba(0,0,0,.78)';ctx.fillRect(x,Math.max(0,y-16*s),tw+6*s,16*s);ctx.fillStyle=active?'#7dd3fc':info[1];ctx.fillText(t,x+3*s,Math.max(12*s,y-3*s))}})}}
function update(){if(!item)return;const counts={normal:0,intrusion:0,uncertain:0,pending:0};for(const v of item.vehicles)counts[labels[v.gt_index]||'pending']++;for(const k of Object.keys(counts))$(k+'Count').textContent=counts[k];$('roiStatus').textContent=roi.length===4?(isConvex()?'ROI 지정 완료':'꼭짓점 순서를 확인하세요'):`${roi.length}/4 꼭짓점`;const valid=isConvex();$('hint').textContent=mode==='roi'?(roi.length===4?'인도 영역 지정 완료. 차량 라벨링으로 전환하세요.':'인도의 모서리를 둘레 순서로 클릭하세요.'): (selected?'선택 차량 #'+selected+' · 상태를 지정하세요.':'사진 속 GT 박스를 클릭하거나 목록에서 차량을 선택하세요.');$('save').disabled=busy||!valid||counts.pending>0;$('skip').disabled=busy;document.querySelectorAll('[data-label]').forEach(b=>b.disabled=!selected||busy);$('unset').disabled=!selected||busy;$('allNormal').disabled=busy||!counts.pending;$('undo').disabled=busy||!roi.length;$('clear').disabled=busy||!roi.length;$('prev').disabled=busy||index===0;$('next').disabled=busy||index===listing.length-1;const list=$('vehicleList');const scroll=list.scrollTop;list.replaceChildren();for(const v of item.vehicles){const id=String(v.gt_index),key=labels[id]||'pending',info=labelInfo[key];const b=document.createElement('button');b.className='vehicle'+(selected===id?' selected':'');b.type='button';for(const [cls,text] of [['id','#'+id],['kind',v.class_name],['tag '+key,info[0]]]){const el=document.createElement('span');el.className=cls;el.textContent=text;b.append(el)}b.addEventListener('click',()=>{selected=id;setMode('vehicle')});list.append(b)}list.scrollTop=scroll;render()}
async function load(i,force=false){if(busy||i<0||i>=listing.length)return;if(dirty&&!force&&!confirm('저장하지 않은 수정사항을 버리고 이동할까요?'))return;busy=true;const token=++requestId;message('이미지 로딩 중…');try{const obj=await api('/api/item?name='+encodeURIComponent(listing[i].name));const img=new Image();img.src='/image?name='+encodeURIComponent(obj.name);await img.decode();if(token!==requestId)return;index=i;item=obj;photo=img;canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;roi=obj.saved?.roi?obj.saved.roi.map(p=>[...p]):[];labels={};for(const v of obj.saved?.vehicles||[])labels[String(v.gt_index)]=v.label;$('notes').value=obj.saved?.notes||'';selected=null;dirty=false;$('filename').textContent=obj.name+(obj.saved?' · '+(obj.saved.status==='labeled'?'저장됨':'건너뜀'):'');$('position').textContent=`${index+1} / ${listing.length}`;$('jump').value=index+1;mode=roi.length===4?'vehicle':'roi';message('');}catch(e){message(e.message,true)}finally{busy=false;setMode(mode)}}
function nextUnlabeled(){for(let n=1;n<=listing.length;n++){const i=(index+n)%listing.length;if(listing[i].status==='new')return i}return -1}
function choose(id){selected=String(id);setMode('vehicle');const node=$('vehicleList').querySelector('.selected');node?.scrollIntoView({block:'nearest'})}
canvas.addEventListener('click',e=>{if(!item||busy)return;const r=canvas.getBoundingClientRect(),nx=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),ny=Math.max(0,Math.min(1,(e.clientY-r.top)/r.height));if(mode==='roi'){if(roi.length===4){message('ROI 초기화 또는 꼭짓점 취소를 먼저 누르세요.');return}roi.push([nx,ny]);dirty=true;update();if(roi.length===4&&isConvex())setMode('vehicle');return}const x=nx*canvas.width,y=ny*canvas.height;const found=item.vehicles.filter(v=>{const [vx,vy,w,h]=v.bbox_xywh;return x>=vx&&x<=vx+w&&y>=vy&&y<=vy+h}).sort((a,b)=>a.bbox_xywh[2]*a.bbox_xywh[3]-b.bbox_xywh[2]*b.bbox_xywh[3]);if(found.length){const pos=found.findIndex(v=>String(v.gt_index)===selected);choose(found[(pos+1)%found.length].gt_index)}else{selected=null;update();message('GT 박스 위를 클릭하거나 차량 목록을 사용하세요.')}});
function assign(value){if(!selected||busy)return;if(value)labels[selected]=value;else delete labels[selected];dirty=true;message('');const ids=item.vehicles.map(v=>String(v.gt_index));const at=ids.indexOf(selected);const next=ids.slice(at+1).find(id=>!labels[id])||ids.slice(0,at).find(id=>!labels[id]);if(value&&next)selected=next;update();$('vehicleList').querySelector('.selected')?.scrollIntoView({block:'nearest'})}
document.querySelectorAll('[data-label]').forEach(b=>b.onclick=()=>assign(b.dataset.label));$('unset').onclick=()=>assign(null);$('allNormal').onclick=()=>{if(!confirm('남은 미분류 차량을 육안으로 모두 확인했나요? 모두 정상으로 기록합니다.'))return;item.vehicles.forEach(v=>{if(!labels[v.gt_index])labels[v.gt_index]='normal'});dirty=true;update()};
$('roiMode').onclick=()=>setMode('roi');$('vehicleMode').onclick=()=>setMode('vehicle');$('undo').onclick=()=>{roi.pop();dirty=true;setMode('roi')};$('clear').onclick=()=>{roi=[];dirty=true;setMode('roi')};$('boxes').onchange=render;$('notes').oninput=()=>dirty=true;
$('prev').onclick=()=>load(index-1);$('next').onclick=()=>load(index+1);$('go').onclick=()=>load(Number($('jump').value)-1);$('jump').onkeydown=e=>{if(e.key==='Enter')$('go').click()};$('random').onclick=()=>{const ids=listing.map((x,i)=>x.status==='new'&&i!==index?i:-1).filter(x=>x>=0);if(ids.length)load(ids[Math.floor(Math.random()*ids.length)]);else message('남은 미라벨 이미지가 없습니다.')};
async function save(status){if(!item||busy)return;if(status==='skipped'&&(dirty||item.saved?.status==='labeled')&&!confirm('이 이미지의 라벨을 건너뜀 상태로 저장할까요?'))return;busy=true;update();message('저장 중…');try{await api('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:item.name,status,roi,labels,width:canvas.width,height:canvas.height,notes:$('notes').value})});listing[index].status=status;dirty=false;progress();const n=nextUnlabeled();busy=false;if(n>=0){await load(n,true);message('이전 이미지 저장 완료.')}else{await load(index,true);message('선택 범위의 모든 이미지 처리가 끝났습니다.')}}catch(e){busy=false;message(e.message,true);update()}}
$('save').onclick=()=>save('labeled');$('skip').onclick=()=>save('skipped');document.addEventListener('keydown',e=>{if(e.target.matches('input,textarea,button')||e.ctrlKey||e.metaKey||e.altKey)return;const map={'1':'normal','2':'intrusion','3':'uncertain','0':null};if(e.key in map){e.preventDefault();assign(map[e.key])}});window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=''}});window.addEventListener('resize',render);
(async()=>{try{const data=await api('/api/images');listing=data.images;progress();$('jump').max=listing.length;const first=listing.findIndex(v=>v.status==='new');await load(first<0?0:first,true)}catch(e){message(e.message,true);$('hint').textContent=e.message}})();
</script></html>'''


def make_handler(dataset):
    class Handler(BaseHTTPRequestHandler):
        def response(self, code, data, content_type):
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def json_response(self, code, obj):
            self.response(code, json.dumps(obj,ensure_ascii=False).encode(), 'application/json; charset=utf-8')

        def do_GET(self):
            u = urlsplit(self.path)
            q = parse_qs(u.query)
            name = q.get('name',[''])[0]
            try:
                if u.path == '/':
                    self.response(200, HTML.encode(), 'text/html; charset=utf-8')
                elif u.path == '/api/images':
                    self.json_response(200, dataset.listing())
                elif u.path == '/api/item' and name in dataset.by_name:
                    self.json_response(200, dataset.item(name))
                elif u.path == '/image' and name in dataset.by_name:
                    p = dataset.by_name[name]
                    self.response(200,p.read_bytes(),mimetypes.guess_type(p.name)[0] or 'application/octet-stream')
                else:
                    self.json_response(404,{'error':'Not found'})
            except Exception as exc:
                self.json_response(500,{'error':str(exc)})

        def do_POST(self):
            if urlsplit(self.path).path != '/api/save':
                self.json_response(404,{'error':'Not found'})
                return
            try:
                length = int(self.headers.get('Content-Length','0'))
                if not 0 < length <= 2_000_000:
                    raise ValueError('Invalid body length')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload,dict):
                    raise ValueError('Invalid payload')
                self.json_response(200, {'ok':True,'saved':dataset.save(payload)})
            except (ValueError, KeyError, TypeError) as exc:
                self.json_response(400,{'error':str(exc)})
            except OSError as exc:
                self.json_response(500,{'error':str(exc)})
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path('datasets/VisDrone2019-DET-val'))
    p.add_argument('--out', type=Path, default=Path('datasets/sidewalk_gt.json'))
    p.add_argument('--start', type=int, default=30, help='Skip first N sorted images (model tuning set)')
    p.add_argument('--limit', type=int, default=0, help='0 = all remaining images')
    p.add_argument('--port', type=int, default=8765)
    args = p.parse_args()
    if min(args.start,args.limit) < 0 or not 1 <= args.port <= 65535:
        p.error('Invalid start, limit or port')
    if not (args.dataset/'images').is_dir() or not (args.dataset/'annotations').is_dir():
        p.error('Expected VisDrone dataset with images/ and annotations/ directories')
    ds = Dataset(args.dataset,args.out,args.start,args.limit)
    print(f'Labeling {len(ds.images)} images from {ds.root}', flush=True)
    print(f'Output: {ds.out}', flush=True)
    print(f'Open http://127.0.0.1:{args.port} (VS Code port forward {args.port})',flush=True)
    with ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(ds)) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\nStopped. Saved labels remain on disk.')

if __name__ == '__main__':
    main()
