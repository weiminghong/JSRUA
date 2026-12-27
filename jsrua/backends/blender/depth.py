"""Sparse Blender depth validation. Use only public RGB-D and calibration.
No rendered pixels or source-camera agreement count as new measurements.
"""
from pathlib import Path
import hashlib, json, os, subprocess, time
import numpy as np
from binding7.evidence import _view
from binding7.register4 import CAMS
from binding7.shared_v3 import select, geometry
import jsrua.perception.fit as fit

DIR=Path(__file__).resolve().parents[3]
# RoboTwin's camera.load_camera specifies the same clip interval for all three cameras.
# Only this adapter assumes these bounds. A new sensor must specify its own range.
from binding7.clip import CLIP
def anchor_vote(m,v):
    q=v['e']@np.r_[m['anchor'],1.]
    z=q[2]
    tol=3*max(m['scale'],z/v['k'][0,0],z/v['k'][1,1])
    if not CLIP[0]+tol<z<CLIP[1]-tol:return 'clipped'
    col,row=np.rint((v['k']@q)[:2]/z).astype(int)
    h,w=v['valid'].shape
    if not (1<=row<h-1 and 1<=col<w-1):return 'outside'
    sl=np.s_[row-1:row+2,col-1:col+2]
    ok=v['valid'][sl]
    delta=v['depth'][sl]-z
    if ok.sum()<5:return 'unknown'
    hit=ok & (abs(delta)<=tol)
    if hit[1,1] and hit.sum()>=5:return 'agrees'
    if not hit.any() and (ok & (delta>tol)).sum()>=7:return 'contradicts'
    if (ok & (delta<-tol)).sum()>=5:return 'occluded'
    return 'unknown'

def cast(frames,meshes):
    cams={}
    for k,(w,_,K,E) in frames.items():
        if k not in CAMS or K[0,1] or K[1,0] or not np.allclose(K[2],[0,0,1]):
            raise ValueError('unsupported camera')
        if not np.allclose(E[:,:3]@E[:,:3].T,np.eye(3),atol=1e-5) or np.linalg.det(E[:,:3])<0:
            raise ValueError('extrinsic')
        cams[k]=[*w.shape[:2][::-1],K.tolist(),E.tolist()]
    payload=json.dumps(dict(cameras=cams,patches=meshes,clip=CLIP),allow_nan=False,separators=(',',':')).encode()
    env=dict(PATH='/usr/bin:/bin',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    env.update({k:os.environ[k] for k in ('JSRUA_BLENDER','TMPDIR') if k in os.environ})
    proc=subprocess.run(['/usr/bin/nice','-n','10','bash','blender.sh','-t','1','--disable-autoexec','-P',str(Path(__file__).with_name('worker.py').resolve())],
                         cwd=DIR,env=env,input=payload,capture_output=True,check=True,timeout=15)
    row,=[l for l in proc.stdout.splitlines() if l.startswith(b'DEPTH7 ')]
    r=json.loads(row[7:])
    if len(r['rays'])!=len(meshes):raise ValueError('missing renders')
    return r['rays'],dict(engine=r['version'],scene_sha=hashlib.sha256(payload).hexdigest(),
                          depth_sha=hashlib.sha256(row).hexdigest())

def center(v):return -v['e'][:,:3].T@v['e'][:,3]
def measure(mesh,src,depths,views):
    # At least a 3x3 equivalent support area. Free space = expected
    # surface in front of the observed surface. A closer surface occludes.
    estimates={}
    bad=set()
    for cam,pixels in depths.items():
        v=views[cam]
        fresh=(cam!=src and np.linalg.norm(center(views[src])-center(v))>4*mesh['scale'])
        anchor=anchor_vote(mesh,v)
        if not pixels:
            estimates[cam]=dict(status='outside_or_edge',n=0,anchor=anchor,independent=bool(fresh))
            continue
        rr,cc,z,face=np.array(pixels).T
        ij=rr.astype(int),cc.astype(int)
        ok=v['valid'][ij].copy()
        unit=np.maximum(mesh['scale'],v['scale'][ij])
        tol=3*unit
        ok &= (z>CLIP[0]+tol)&(z<CLIP[1]-tol)
        d=v['depth'][ij]-z
        hit=ok & (abs(d)<=tol)
        free=ok & (d>tol)
        n=int(ok.sum());m=int(hit.sum());b=int(free.sum())
        status='unknown'
        if n>=9 and m>=.75*n:status='agrees'
        if n>=9 and b>=.5*n:status='contradicts'
        if n>=9 and n-m-b>=.5*n:status='occluded'
        if fresh and anchor not in ('outside','clipped'):bad.update(map(int,face[free]))
        estimates[cam]=dict(status=status,anchor=anchor,n=n,hit=m,free=b,independent=bool(fresh),
                            p90_mm=round(float(np.quantile(abs(d[ok]),.9)*1000),3) if n else None)
    origin=estimates[src]['status']
    others={c:q['status'] for c,q in estimates.items() if q.get('independent') and q['anchor']==q['status']}
    support=[c for c,s in others.items() if s=='agrees']
    conflicts=[c for c,q in estimates.items() if q['independent'] and q['anchor']=='contradicts']
    state='unverified'
    if origin!='agrees' or estimates[src].get('anchor')!='agrees':state='source_mismatch'
    elif conflicts:state='conflict'
    elif support and not any(q['independent'] and q['status']=='contradicts' and q['anchor']=='agrees' for q in estimates.values()):state='corroborated'
    return dict(status=state,support=support,conflicts=conflicts,views=estimates),bad

def trim(m,bad):
    # Remove contradicted faces, then keep only the region connected
    # by edges to the original anchor. Never move the anchor to earn agreement.
    v=np.asarray(m['vertices'])
    root=int(np.linalg.norm(v-m['anchor'],axis=1).argmin())
    edges={}
    todo=[]
    for i,t in enumerate(m['faces']):
        if i in bad:continue
        if root in t:todo.append(i)
        for u,b in zip(t,t[1:]+t[:1]):edges.setdefault(tuple(sorted((u,b))),[]).append(i)
    reached=set()
    while todo:
        i=todo.pop()
        if i in reached:continue
        reached.add(i)
        t=m['faces'][i]
        for u,b in zip(t,t[1:]+t[:1]):todo.extend(edges[tuple(sorted((u,b)))])
    if not reached:return None
    return dict(m,faces=[m['faces'][i] for i in sorted(reached)])

def process(frames,requests):
    start=time.perf_counter()
    views={c:_view(f) for c,f in frames.items()}
    jobs=[];reports=[];receipts=[]
    for i,(cam,rc) in enumerate(requests):
        m=fit.build(frames[cam],rc)
        row=dict(camera=cam,rc=list(map(int,rc)),status='unknown',support=[],conflicts=[],identity_verified=False)
        if m:
            jobs.append((i,cam,m))
            row.update(anchor=m['anchor'],rgb=m['rgb'],scale=m['scale'],faces=len(m['faces']))
        reports.append(row)
    for phase in ('original','trimmed'):
        if not jobs:break
        rays,receipt=cast(frames,[m for _,_,m in jobs]);receipts.append(receipt)
        todo=[]
        for (i,cam,m),depths in zip(jobs,rays,strict=True):
            row=reports[i]
            score,bad=measure(m,cam,depths,views)
            row[phase]=dict(score,triangles=len(m['faces']),disputed=len(bad))
            if phase=='original':
                row.update({k:score[k] for k in ('status','support','conflicts')})
                if bad and score['status']!='source_mismatch':
                    q=trim(m,bad)
                    if q:todo.append((i,cam,q))
                    else:row['status']='unverified' if not row['conflicts'] else 'conflict'
            elif score['status']!='corroborated' or bad or not set(score['support']).intersection(row['support']):
                if row['status']=='corroborated':row['status']='unverified'
            # Deliberately no upgrade after fitting to a witness.
        jobs=todo
    return reports,dict(receipts=receipts,elapsed_s=time.perf_counter()-start)

def initial(frames):
    proposals=select(geometry(frames,0)[0])
    out,log=process(frames,[(i['camera'],i['rc']) for i in proposals])
    for a,b in zip(out,proposals,strict=True):a.update(id=b['id'],kind=b['kind'])
    return out,log

