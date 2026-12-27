"""Decision audit. Coordinates in metres, quaternions wxyz, pixels row,column.
No task names, success signals, simulator assets or policy-specific positions.
"""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from .evidence import _view, _plane, _ray

def rot(q):
    return Rotation.from_quat(np.roll(np.asarray(q),-1)).as_matrix()

def rounded(x):
    return np.round(np.asarray(x,dtype=float),5).tolist()

def geometry(frames,step):
    views={k:_view(v) for k,v in frames.items()}
    plane=_plane(views['head'])
    z0=plane['z_m']
    objects={}
    if z0 is None:
        return objects, None
    for camera,v in views.items():
        w=v['w']
        d=np.where(v['valid'],v['depth'],0)
        kernel=np.ones((3,3),np.uint8)
        spread=cv2.dilate(d,kernel)-cv2.erode(d,kernel)
        valid=v['valid']&(spread<9*v['scale'])
        for sign,layer in [(1,'above'),(-1,'below')]:
            mask=(valid&((w[...,2]-z0)*sign>3*v['scale'])).astype(np.uint8)
            n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
            for j in np.argsort(-stats[1:,4])+1:
                x,y,b,h,count=map(int,stats[j])
                if count<kernel.size:break
                area=labels[y:y+h,x:x+b]==j
                dt=cv2.distanceTransform(np.pad(area.astype('uint8'),1),cv2.DIST_L2,5)[1:-1,1:-1]
                if dt.max()<2:continue
                r,c=np.unravel_index(dt.argmax(),dt.shape)
                r,c=int(r+y),int(c+x)
                point=w[r,c]
                s=float(v['scale'][r,c])
                votes={k:_ray(point,u,s) if k!=camera else 'measured' for k,u in views.items()}
                pts=w[y:y+h,x:x+b][area]
                lo,hi=np.quantile(pts,[.025,.975],axis=0)
                clipped=min(x,y,mask.shape[0]-y-h,mask.shape[1]-x-b)==0
                # Vertical relief in opposing directions around a low patch.
                # A partial rim can also be a clutter boundary or a concave tool.
                low=pts[pts[:,2]<=lo[2]+3*s]
                center=np.median(low,axis=0)
                high=pts[pts[:,2]>=hi[2]-3*s]
                delta=high[:,:2]-center[:2]
                sectors=0
                if hi[2]-lo[2]>9*s and len(high)>=kernel.size:
                    angles=np.arctan2(delta[:,1],delta[:,0])
                    sectors=int(sum(np.histogram(angles,bins=8,range=(-np.pi,np.pi))[0]>=3))
                axes=np.sort(hi[:2]-lo[:2])
                shape='surface'
                if sectors>=4 and axes[0]>9*s and hi[2]-lo[2]<axes[1]:shape='rim_candidate'
                elif layer=='below' and clipped:shape='partial_boundary'
                elif hi[2]-lo[2]>axes[1] and axes[0]>3*s:shape='upright_candidate'
                rgb=frames[camera][1][r,c].astype(int)
                tone='neutral' if max(rgb)-min(rgb)<=np.sqrt(max(rgb)+1)*3 else 'chromatic'
                label=f'{camera}/{layer}/{shape}/{j}@{step}'
                objects[label]=dict(id=label,camera=camera,rc=[r,c],bbox=[y,x,y+h,x+b],
                    xyz=rounded(point),rgb=rgb.tolist(),tone=tone,
                    lo=rounded(lo),hi=rounded(hi),scale=round(3*s,6),votes=votes,
                    area=count,layer=layer,kind=shape,clipped=clipped,
                    floor_sample=rounded(center),rim_sectors=sectors,relief=round(float(hi[2]-lo[2]),4),
                    consistent='free' not in votes.values(),semantic='unknown')
    return objects,z0

def related(u,v):
    # Group compatible fragments, never assert physical identity.
    if u['camera']!=v['camera']:return False
    a,b,c,d=u['bbox'];e,f,g,h=v['bbox']
    if max(a,e)>=min(c,g) or max(b,f)>=min(d,h):return False
    gap=np.maximum(0,np.maximum(np.subtract(u['lo'],v['hi']),np.subtract(v['lo'],u['hi'])))
    extent=min(np.linalg.norm(np.subtract(t['hi'],t['lo'])) for t in (u,v))
    ambiguity=sum(1/np.sqrt(max(1,sum(t['rgb']))) for t in (u,v))
    return (np.linalg.norm(gap)<=extent+u['scale']+v['scale']
            and np.linalg.norm(chroma(u['rgb'])-chroma(v['rgb']))<=ambiguity)

def select(G,limit=6):
    """Limit shown references, not internal evidence. Keep diversity by geometry."""
    rows=[t for t in G.values() if t['consistent']]
    def key(t):
        return (t['camera']!='head',-t['area'],t['id'])
    out=[]
    for kind in ('rim_candidate','partial_boundary','upright_candidate'):
        picks=sorted([t for t in rows if t['kind']==kind],key=key)
        if picks:out.append(picks[0])
    # Prefer new source appearances over repeated surfaces of one item.
    for t in sorted(rows,key=lambda v:(v['tone']!='chromatic',*key(v))):
        if t in out or any(related(t,p) for p in out):continue
        if any(np.linalg.norm(np.subtract(t['xyz'],p['xyz']))<=t['scale']+p['scale'] for p in out):continue
        out.append(t)
        if len(out)>=limit:break
    return out[:limit]

def chroma(rgb):
    a=np.asarray(rgb,float)
    return a/np.maximum(1.,a.sum(-1,keepdims=True))
