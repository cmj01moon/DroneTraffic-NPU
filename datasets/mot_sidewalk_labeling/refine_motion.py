"""Refine motion residuals between visual ROI anchors using sampled-image matches.

Reproduces refined JSON from anchors.json, mot_sidewalk_rois_interpolated.json,
and motion.jsonl (camera-motion estimates generated on Mac from sampled frames).
Validation is leave-one-anchor-out development comparison, not independent GT.
"""
import bisect, collections, json, math, statistics, argparse
from pathlib import Path

IDENT=(1.,0.,0.,0.,1.,0.)

def compose(a,b):
    u,v,x,w,z,y=a; A,B,X,C,D,Y=b
    return (u*A+v*C,u*B+v*D,u*X+v*Y+x,w*A+z*C,w*B+z*D,w*X+z*Y+y)
def inverse(m):
    a,b,x,c,d,y=m;det=a*d-b*c
    if abs(det)<1e-8:raise ValueError("Singular pose")
    return (d/det,-b/det,(b*y-d*x)/det,-c/det,a/det,(c*x-a*y)/det)
def transform(poly,m):
    a,b,x,c,d,y=m
    return [[a*u+b*v+x,c*u+d*v+y] for u,v in poly]
def blend(p,q,t):
    return [[x+(X-x)*t,y+(Y-y)*t] for (x,y),(X,Y) in zip(p,q)]
def name(n):return f"{n:07d}.jpg"
def num(n):return int(Path(n).stem)
def area(p):
    return abs(sum(x*Y-X*y for (x,y),(X,Y) in zip(p,p[1:]+p[:1])))*.5
def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
def valid(p):
    if len(p)<3 or area(p)<.00025:return False
    for i in range(len(p)):
        for j in range(i+2,len(p)):
            if (j+1)%len(p)==i:continue
            a,b,c,d=p[i],p[(i+1)%len(p)],p[j],p[(j+1)%len(p)]
            if cross(a,b,c)*cross(a,b,d)<-1e-12 and cross(c,d,a)*cross(c,d,b)<-1e-12:return False
    return True
def clip(p):
    for axis,bound,sign in [(0,0,1),(0,1,-1),(1,0,1),(1,1,-1)]:
        if len(p)<3:return []
        out=[]
        for a,b in zip(p,p[1:]+p[:1]):
            ai=sign*(a[axis]-bound)>=0;bi=sign*(b[axis]-bound)>=0
            if ai:out.append(a)
            if ai!=bi:
                t=(bound-a[axis])/(b[axis]-a[axis])
                out.append([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])])
        p=out
    p=[list(x) for x in dict.fromkeys(tuple(round(min(1,max(0,z)),6) for z in v) for v in p)]
    return p if valid(p) else []
def poses(rows):
    result={};i=0;last=None;pose=IDENT
    for r in rows:
        f,t=num(r["from"]),num(r["to"])
        if f!=last:
            i+=1;pose=IDENT;result[f]=(i,pose)
        if "m" not in r or t-f>8:
            i+=1;pose=IDENT;result[t]=(i,pose)
        else:
            m=r["m"];w,h=r["width"],r["height"]
            # Position normalized relative to full image dimensions.
            e=(m[0][0],m[0][1]*h/w,m[0][2]/w,m[1][0]*w/h,m[1][1],m[1][2]/h)
            for n in range(f+1,t+1):
                a=(n-f)/(t-f)
                step=tuple(u+(v-u)*a for u,v in zip(IDENT,e))
                result[n]=(i,compose(step,pose))
            pose=result[t][1]
        last=t
    return result
def warp(p,a,n,pose):
    if a==n:return p
    if a not in pose or n not in pose or pose[a][0]!=pose[n][0]:return None
    M=compose(pose[n][1],inverse(pose[a][1]))
    if not .6<=math.hypot(M[0],M[3])<=1.6:return None
    return transform(p,M)
def predict(s,n,anchors,ps,use_motion):
    ids=sorted(anchors);i=bisect.bisect_left(ids,n)
    if i<len(ids) and ids[i]==n:return anchors[n],False
    lo,hi=ids[max(i-1,0)],ids[min(i,len(ids)-1)]
    t=(n-lo)/max(1,hi-lo);near=lo if t<=.5 else hi
    L={r["id"]:r["polygon"] for r in anchors[lo]};H={r["id"]:r["polygon"] for r in anchors[hi]}
    regs=[];updated=False
    rotating=s=="uav0000305_00000_v" and hi>=148
    for r in anchors[near]:
        k=r["id"];p=L.get(k);q=H.get(k)
        canblend=not rotating and p is not None and q is not None and len(p)==len(q) and max(math.dist(u,v) for u,v in zip(p,q))<.24
        basic=blend(p,q,t) if canblend else r["polygon"]
        if not valid(basic):basic=r["polygon"];canblend=False
        pts=basic;src="linear_interpolation" if canblend else "nearest_reference"
        if use_motion:
            pred=None
            if canblend:
                left,right=warp(p,lo,n,ps),warp(q,hi,n,ps)
                # Both links must be independently available; avoid drift near missing links.
                if left is not None and right is not None:pred=blend(left,right,t)
            else:
                pred=warp(r["polygon"],near,n,ps)
            if pred is not None:
                # Reject large excursions from visual anchor interpolation,
                # even with plausible camera registration; ROI vertices may
                # represent clipped/occluded edges rather than fixed ground points.
                if max(math.dist(a,b) for a,b in zip(basic,pred))<.09:
                    # Conservative 75% residual correction; retain visual anchor continuity.
                    pp=clip(blend(basic,pred,.75))
                    if pp and .40*area(basic)<=area(pp)<=2.1*area(basic):
                        pts=pp;updated |= pp!=clip(basic);src="motion_residual"
        regs.append(dict(id=k,polygon=clip(pts) or clip(basic),source=src))
    return regs,updated
def mask(regs,w=256,h=144):
    rows=[0]*h
    for r in regs:
        p=r["polygon"]
        for y in range(max(0,int(min(v[1] for v in p)*h)),min(h,math.ceil(max(v[1] for v in p)*h))):
            yy=(y+.5)/h;xs=[]
            for (x0,y0),(x1,y1) in zip(p,p[1:]+p[:1]):
                if (y0<=yy<y1) or (y1<=yy<y0):
                    xs.append(x0+(x1-x0)*(yy-y0)/(y1-y0))
            xs.sort()
            for a,b in zip(xs[::2],xs[1::2]):
                i=max(0,math.ceil(a*w-.5));j=min(w,math.ceil(b*w-.5))
                if j>i:rows[y]|=((1<<(j-i))-1)<<i
    return rows
def iou(a,b):
    A,B=mask(a),mask(b)
    intersection=sum((x&y).bit_count() for x,y in zip(A,B))
    union=sum((x|y).bit_count() for x,y in zip(A,B))
    return intersection/max(1,union)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dir",type=Path,default=Path(__file__).parent)
    args=ap.parse_args();root=args.dir
    raw=json.loads((root/"anchors.json").read_text())
    base=json.loads((root/"mot_sidewalk_rois_interpolated.json").read_text())
    groups=collections.defaultdict(list)
    for r in map(json.loads,(root/"motion.jsonl").read_text().splitlines()):groups[r["sequence"]].append(r)
    validation={"note":"Internal leave-one-visual-anchor-out mask IoU at 256x144. Sequence selection uses these same held-out checks; NOT independent test and NOT physical sidewalk GT.", "sequences":{}}
    summary={};overall=[]
    for s,seq in raw["sequences"].items():
        anchors={num(n):r for n,r in seq.items()};ps=poses(groups[s]);ids=sorted(anchors)
        records=[]
        for n in ids[1:-1]:
            subset={i:r for i,r in anchors.items() if i!=n}
            p,_=predict(s,n,subset,ps,False)
            q,changed=predict(s,n,subset,ps,True)
            records.append(dict(frame=n,interpolation_iou=iou(p,anchors[n]),motion_iou=iou(q,anchors[n]),changed=changed))
        old=statistics.mean(r["interpolation_iou"] for r in records)
        new=statistics.mean(r["motion_iou"] for r in records)
        # Use a conservative sequence-level selection threshold. No independent accuracy claim.
        use=new-old>.003
        report=dict(anchors=len(ids),held_out=len(records),interpolation_iou=old,motion_iou=new,
                    selected="motion" if use else "interpolation",selected_iou=new if use else old,
                    reliable_image_pairs=sum("m" in x for x in groups[s]),sample_pairs=len(groups[s]),
                    records=records)
        validation["sequences"][s]=report
        print(s,round(old,4),round(new,4),report["selected"],flush=True)
        overall.extend([(r["interpolation_iou"],r["motion_iou"] if use else r["interpolation_iou"]) for r in records])
        stats=collections.Counter()
        for fn,entry in base["sequences"][s].items():
            n=num(fn)
            if n not in anchors and use:
                p,changed=predict(s,n,anchors,ps,True)
                if changed:
                    entry=dict(entry,source="motion_residual_refinement",rois=p)
                    base["sequences"][s][fn]=entry
            for r in entry["rois"]:
                if not valid(r["polygon"]) or any(not 0<=v<=1 for p in r["polygon"] for v in p):
                    raise ValueError((s,fn,r))
            stats[entry["source"]]+=1
        summary[s]=dict(frames=len(base["sequences"][s]),**stats)
    validation["overall"]=dict(held_out=len(overall),interpolation_iou=statistics.mean(x for x,y in overall),
                                selected_iou=statistics.mean(y for x,y in overall))
    base["description"]="Provisional sidewalk polygons for all 2,382 traffic frames. Preserve 90 visual keyframes; selected sequences use robust sampled-image camera-motion residual refinement; others keep interpolation. All require independent review. Not violation GT."
    base["summary"]=summary; base["refinement_validation"]="refinement_validation.json"
    assert sum(len(v) for v in base["sequences"].values())==2382
    (root/"refinement_validation.json").write_text(json.dumps(validation,indent=2))
    (root/"mot_sidewalk_rois_refined.json").write_text(json.dumps(base,separators=(",",":")))
    print(validation["overall"]);print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
