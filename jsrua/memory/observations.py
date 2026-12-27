"""Object tracks for world9. Metres, TCP quaternions wxyz.

Associate partial visible geometry by measurements, never by semantics. Like
WorldRUA's fuse/held, separate free-space from occlusion and recheck hand-relative
hypotheses. Depth voting and samples come from our RoboTwin adapter carry6.
"""
from copy import deepcopy
from dataclasses import dataclass
import re
import numpy as np
from binding7 import carry6 as rgbd, kin4
from functools import lru_cache

_ARMS = ('left','right')
_REACH = .08  # Gripper envelope from the camera adapter.
_VALID = ('corroborated','unverified')
@lru_cache(None)
def _sweep(arm):
    """Finger positions are commanded. Exclude their full possible stroke."""
    balls=[]
    for g in (0.,1.):
        f=kin4.sample(arm,np.zeros((1,6)),g)
        mask=np.array([s.endswith(('link6','link7','link8','camera')) for s in f['names']])
        balls.append(((f['centers'][0,mask]-f['tcp'][0])@f['rot'][0],f['radii'][mask]))
    return balls[0][0],balls[1][0],balls[0][1]


@lru_cache(None)
def _robot_hulls():
    """Pinned Aloha visual meshes in TCP frame, including the entire jaw stroke.

    A positive match says "possibly part of the robot", not that an external
    object is absent. This is for identifying material motion, not collision.
    """
    import hashlib
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from scipy.spatial import ConvexHull
    folder=kin4.ASSETS/'urdf'
    def read(rel,digest):
        data=(folder/rel).read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('Aloha observation geometry changed')
        return data
    model=ET.fromstring(read('arx5_description_isaac.urdf','097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a'))
    # The controller's command endpoints need not equal physical joint limits.
    limits=[j.find('limit') for j in model.findall('joint')
            if j.find('child').get('link') in {'fl_link7','fl_link8','fr_link7','fr_link8'}]
    stroke=(min(kin4._GRIP[0],min(float(g.get('lower')) for g in limits)),
            max(kin4._GRIP[1],max(float(g.get('upper')) for g in limits)))
    pins=('e0c0f316065921fdab8704e5301baaa2b8c50867846a19c489393bc4ab83cbfa',
          'cf87ef550d6ab5d71058e7da63ba6ac4c492a9385b3ca0eed37eee0fd0cab97e',
          'e58e8cbc674bb7465ec81a2db6c4b1d08ccf1d63352e245739aa6418d62b0fd7')
    out=[]
    for i,pin in enumerate(pins,6):
        # These three pinned metric, Z-up geometry files have identity nodes.
        tree=ET.fromstring(read('aloha_maniskill_sim/meshes/link%d.dae'%i,pin))
        pos,=[node for node in tree.findall('.//{*}float_array')
              if node.get('id','').endswith('positions-array')]
        v=np.fromstring(pos.text,sep=' ').reshape(-1,3)
        if i>6:
            t,R,axis=kin4._JOINTS[i-1]
            v=np.vstack([(v+axis*g)@R.T+t for g in stroke])
        v[:,0]-=kin4._BIAS
        eq=ConvexHull(v).equations
        out.append((v.min(0),v.max(0),eq[:,:3].T.copy(),eq[:,3].copy()))
    # TCP-frame AABB measured from the original D435 visual, rounded outward
    # to whole mm. Avoid reparsing a half-million vertices during a motion.
    read('aloha_maniskill_sim/meshes/d435.dae','552a84a19ffbce76329911860095f1b16e5f837cc4228d35d6481b178a721f8e')
    out.append((np.array([-.077,-.046,.056]),np.array([-.046,.046,.085]),None,None))
    return tuple(out)


def _external(x,arm,unit):
    start,end,r=_sweep(arm)
    d=end-start
    a=x[:,None,:]-start
    u=np.clip(np.sum(a*d,axis=2)/np.maximum(np.sum(d*d,axis=1),1e-12),0.,1.)
    margin=np.linalg.norm(a-u[:,:,None]*d,axis=2)-r
    shell=(x[:,0]>.030)|(abs(x[:,2])>.016)|(abs(x[:,1])>.026)
    external=shell&(margin.min(1)>unit)
    # Two projected pixels cover edge mixing in the sensor fit. A point
    # discarded here can still be part of a target, but cannot prove motion.
    tol=2*unit
    for lo,hi,n,d in _robot_hulls():
        rows=np.flatnonzero(external & ((x>=lo-tol)&(x<=hi+tol)).all(1))
        if n is None:
            external[rows]=False
            continue
        for i in range(0,len(rows),256):
            q=rows[i:i+256]
            external[q]&=(x[q]@n+d).max(1)>tol
    return external


def _array(x):
    return rgbd._xyz(x).copy()

def _distance(x,y):
    return float(np.linalg.norm(_array(x)-_array(y)))

def _validate(obj, views):
    if obj.get('status') not in _VALID:
        return None
    center,size,anchor,color=map(_array,(obj['center'],obj['size'],obj['anchor'],obj['color']))
    sigma=float(obj['sigma'])
    if not np.isfinite(sigma) or sigma<=0 or np.any(size<0) or np.any((color<0)|(color>255)):
        return None
    cam=obj['camera']
    if cam not in views:
        return None
    frame=views[cam]
    r,c=map(int,obj['rc'])
    if not (0<=r<frame[0].shape[0] and 0<=c<frame[0].shape[1]):
        return None
    uv,z,u=rgbd._project(anchor,frame)
    if (not rgbd.visible(z,0) or np.linalg.norm(uv-[c,r],np.inf)>1.5
            or _distance(frame[0][r,c],anchor)>3*u
            or np.any(abs(anchor-center)>size/2+sigma)):
        return None
    row=dict(center=center.tolist(),size=size.tolist(),anchor=anchor.tolist(),color=color.tolist(),
                sigma=sigma,camera=cam,rc=[r,c],status=obj['status'],at_build=obj['status'],views=list(obj['views']),
                identity_verified=False,partial=True,upper_face=deepcopy(obj.get('upper_face')),
                normal=deepcopy(obj.get('normal')),revised=bool(obj.get('revised',False)),
                geometry='partial_surface',thickness='unknown',origin_pitch=float(u))
    # Old records may lack a source pixel footprint. Do not infer it from
    # residual statistics or use those statistics to enlarge a ray vote.
    if 'scale' in obj:
        x=obj['scale']
        # Explicit invalid metadata must not take the old-record fallback.
        row['scale']=None
        if (not isinstance(x,(bool,np.bool_)) and isinstance(x,(float,int,np.floating,np.integer))
            and 0<x<=sigma and np.isfinite(float(x))):
            row['scale']=float(x)
            if x>u and not np.isclose(x,u,rtol=1.e-6,atol=0.):
                row['reported_scale']=float(x)
                row['scale']=float(u)
    for k in ('depth_quality','raw_p90_mm','p90_mm'):
        if k in obj:row[k]=deepcopy(obj[k])
    return row

def _shape(row):
    return np.maximum(_array(row['size']),2*row['sigma'])

def _match(a,b):
    if not rgbd._similar(_array(a['color']),_array(b['color'])):
        return None
    scale=max(a['sigma'],b['sigma'])
    half=(_shape(a)+_shape(b))/2
    delta=np.abs(_array(a['center'])-_array(b['center']))
    # After a measured release allow the object to settle by up to its own
    # visible scale. Require a unique shape/colour match both ways below.
    bound=.6*half+scale
    if a.get('state')=='released':
        bound[2]=max(bound[2],_shape(a)[2]+scale)
    if (delta>bound).any():
        return None
    ratio=np.minimum(_shape(a),_shape(b))/np.maximum(_shape(a),_shape(b))
    if (ratio<.3).sum()>=2:
        return None
    return float(np.linalg.norm(delta/(half+scale))+.25*np.mean(1-ratio))

def _unique(scores):
    if not scores:
        return None
    xs=sorted(scores)
    return xs[0][1] if len(xs)==1 or xs[1][0]-xs[0][0]>.25 else None

def _face_samples(mesh,frame,color,unit):
    # Keep only real source samples inside a retained triangle, never
    # rasterized depths or neighbor pixels outside the validated mesh.
    w,rgb,_,_=frame
    v=np.array(mesh['vertices'],float)
    faces=np.asarray(mesh['faces'],int)
    uv,z,_=rgbd._project(v,frame)
    if (not np.isfinite(uv).all() or not (z>0).all() or
        np.max(abs(uv-np.rint(uv)))>.01):return None
    uv=np.rint(uv).astype(int)
    a,b,c=uv[faces].transpose(1,0,2)
    lo=uv[faces].min(1);hi=uv[faces].max(1)
    stride=int((hi-lo).max())
    if not 1<stride<=6:return None
    dx=np.indices((stride+1,stride+1)).reshape(2,-1).T
    p=lo[:,None,:]+dx[None,:,:]
    u,r=p.transpose(2,0,1)
    def cross(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    den=cross(b-a,c-a)
    if (den==0).any():return None
    s=cross(p-a[:,None],(c-a)[:,None])/den[:,None]
    t=cross((b-a)[:,None],p-a[:,None])/den[:,None]
    ok=(s>=0)&(t>=0)&(s+t<=1)&(r>=0)&(u>=0)&(r<w.shape[0])&(u<w.shape[1])
    xyz=w[r[ok],u[ok]].astype(float)
    cols=rgb[r[ok],u[ok]].astype(float)
    q,d,_=rgbd._project(xyz,frame)
    inv=(np.stack((1-s-t,s,t),-1)[ok]/z[faces][np.where(ok)[0]]).sum(-1)
    keep=(np.isfinite(xyz).all(1)&np.any(xyz!=0,axis=1)&rgbd.visible(d,0)
          &(abs(d-1/inv)<=.6*unit)&(abs(p[ok]-q).max(1)<=.5)&rgbd._similar(cols,np.asarray(color)))
    pts,ix=np.unique(xyz[keep],axis=0,return_index=True)
    return pts,cols[keep][ix]
    
def _patch(row,frames,mesh=None,*,dense=None):
    x=_array(row['anchor'])
    frame=frames[row['camera']]
    u=float(rgbd._project(x,frame)[2])
    if mesh is not None:
        # Identity references use retained vertices of the validated mesh.
        # Spread witnesses over the measured surface with distance sampling.
        pts=np.asarray(mesh['vertices'])[np.unique(mesh['faces'])]
        pix,z,_=rgbd._project(pts,frame)
        pixels=np.rint(pix).astype(int)
        h,w=frame[0].shape[:2]
        ok=(pixels[:,0]>=0)&(pixels[:,0]<w)&(pixels[:,1]>=0)&(pixels[:,1]<h)&rgbd.visible(z,0)
        pts=pts[ok]
        colors=frame[1][pixels[ok,1],pixels[ok,0]].astype(float)
        ok=rgbd._similar(colors,_array(row['color']))
        pts,colors=pts[ok],colors[ok]
        if len(pts):
            seen,_,bad,_=rgbd._rays(pts,colors,u,frames)
            pts,colors=pts[seen&~bad],colors[seen&~bad]
        if len(pts) and rgbd._span(pts,u):
            if dense is not None:
                # Preserve actual observed pixels inside retained triangles.
                # Association and fixed identity references stay vertex-only.
                dense.extend((pts.copy(),colors.copy()))
            chosen=[int(np.linalg.norm(pts-x,axis=1).argmin())]
            distance=np.full(len(pts),np.inf)
            while len(chosen)<64:
                distance=np.minimum(distance,np.linalg.norm(pts-pts[chosen[-1]],axis=1))
                if distance.max()<1.8*u:break
                chosen.append(int(distance.argmax()))
            return u,pts[chosen],colors[chosen]
    return u,x[None],_array(row['color'])[None]


def _multi(frames, sources, valid, unit):
    cameras=sorted(sources)
    for i,cam in enumerate(cameras):
        e=frames[cam][3]
        for other in cameras[:i]:
            z=frames[other][3]
            if (valid & sources[cam] & sources[other]).sum()>=3 and _distance(
                    -e[:,:3].T@e[:,3],-z[:,:3].T@z[:,3])>4*unit:
                return True
    return False


def _foreground(xs,unit,frames):
    # A nearer measured surface on the SAME ray is positive evidence of
    # occlusion. Out-of-frame, clipped, invalid or absent data do not count.
    cameras=[]
    for cam,f in frames.items():
        w,_,k,e=f
        uv,z,scale=rgbd._project(xs,f)
        h,width=w.shape[:2]
        tol=3*np.maximum(unit,scale)
        valid=(rgbd.visible(z,tol)&(uv[:,0]>=1)&(uv[:,0]<width-1)
               &(uv[:,1]>=1)&(uv[:,1]<h-1))
        if not np.any(valid):
            continue
        pix=np.rint(uv[valid]).astype(int)
        u=pix[:,0,None]+np.tile([-1,0,1],3)
        v=pix[:,1,None]+np.repeat([-1,0,1],3)
        xyz=w[np.clip(v,0,h-1),np.clip(u,0,width-1)]
        q,dep,_=rgbd._project(xyz,f)
        hit=((u>=0)&(v>=0)&(u<width)&(v<h)&np.isfinite(xyz).all(-1)
             &np.any(xyz!=0,axis=2)&rgbd.visible(dep,0)
             &(abs(q[...,0]-u)<=1.5)&(abs(q[...,1]-v)<=1.5)
             &(dep<z[valid,None]-tol[valid,None]))
        if (hit.sum(1)>=5).sum()>=min(3,len(xs)):
            cameras.append(cam)
    return cameras

@dataclass
class _Track:
    row: dict
    unit: float
    xyz: np.ndarray
    colors: np.ndarray
    initial: dict
    free: np.ndarray = None
    contact: dict = None
    witness: tuple = None
    confirmed: bool = False
    # Once the *same* identity has two incompatible spatial explanations,
    # keep its name unresolved. A fresh measurement can still supply a new
    # physical obstacle; matching the old colour alone cannot transfer a name.
    ambiguous: bool = False
    last_contact_arm: str = None
    surface_samples: tuple = ()
    deferred: tuple = None
    reference_step: int = None
    face_samples: tuple = ()
    initial_step: int = None

    def change(self,step,state,reason,evidence=None,**changes):
        r=self.row
        # Peak is relative to the contact-time measured surface. A prediction,
        # missed frame, contact loss or new grasp cannot carry this evidence.
        if state=='held':
            consecutive=(r.get('state')=='held' and r.get('arm')==changes['arm']
                         and r['step']+1==step)
            prior=r.get('peak_lift_m',0.) if consecutive else 0.
            changes['peak_lift_m']=max(0.,prior,changes['lift_m'])
        else:
            r.pop('peak_lift_m',None)
        for k in ('offset','offset_local','measured','lift_m'):
            r.pop(k,None)
        r.update(version=r['version']+1,step=step,state=state,reason=reason,
                 evidence=evidence or {},**changes)
        if state in ('visible','held'):
            r['last_seen']=step
        if state not in ('held','visible'):
            r['views']=[]
            r['status']='unverified'

    def static(self,step,frames):
        hit,free,bad,src=rgbd._rays(self.xyz,self.colors,self.unit,frames)
        n=len(hit)
        notes=dict(matches=int(hit.sum()),vacant=int(free.sum()),conflict=int(bad.sum()),n=n)
        self.row['views']=[k for k,m in src.items() if (m&hit).sum()>=min(3,n)]
        enough=hit.sum()>=min(3,n) and (n==1 or rgbd._span(self.xyz[hit],self.unit))
        if free.sum()>=n/2:
            self.initial={}
            self.change(step,'contradicted','observed_free_space',notes)
        elif bad[0] or bad.sum()>=n/2:
            self.change(step,'unknown','conflicting_surface',notes)
        elif enough and free.sum() < n/3 and bad.sum() < n/3:
            status='corroborated' if _multi(frames,src,hit,self.unit) else 'unverified'
            self.change(step,'visible','static_surface_supported',notes,status=status)
        elif self.row['state'] in ('visible','occluded') and not free.any() and not bad.any():
            notes['occluding_views']=_foreground(self.xyz,self.unit,frames)
            if notes['occluding_views']:
                self.change(step,'occluded','foreground_depth',notes)
            else:
                self.change(step,'unknown','no_observation',notes)
        else:
            self.change(step,'unknown','insufficient_support',notes)

    def _resolve_fixed(self,step,frames,fixed,rival):
        """End the contact hypothesis, separately reassess the static surface."""
        # A vacated source that is occupied again is not a continuous static
        # track. Nor can one name be certified at two sites at the same time.
        moved=self.contact.get('moved',False) or self.free.sum()>len(fixed)/3
        self.contact=self.witness=self.free=None
        self.confirmed=False
        self.row['arm']=None
        if moved or rival:
            self.initial={}
            self.ambiguous=True
            self.change(step,'unknown','source_reoccupied' if moved else 'multiple_surfaces',
                        dict(fixed=int(fixed.sum()),displaced=bool(moved),rival=bool(rival)))
            return
        # static() uses its own colour, depth, spatial support and camera
        # independence tests. It never copies the cached pre-grasp certainty.
        self.static(step,frames)
        if self.row['state']=='visible':
            self.row['reason']='stationary_evidence'

    def _peer_clear(self,tcp,center,size,peer):
        # A peer close to either footprint is a current contact ambiguity
        # regardless of which side of the historical origin it occupies.
        r=self.row
        limit=_REACH+r['sigma']
        if _distance(peer,tcp)<=limit:return False
        def clear(p,b):
            return np.linalg.norm(np.maximum(np.abs(p-peer)-b/2,0.))>limit
        if not clear(center,size):return False
        return not r.get('measured') or clear(_array(r['center']),_array(r['size']))

    def _clear_of_source(self,step,center,size,peer,prior_peer_grip):
        """Only a continuing measured lift can outlive a visit to the old TCP."""
        r,c=self.row,self.contact
        sigma=r['sigma']
        if (not self.confirmed or not c.get('moved') or not r.get('measured')
                or r['state']!='held' or r['step']!=step-1
                or r.get('peak_lift_m',0.)<=max(2*sigma,r['size'][2]/2,size[2]/2)
                or prior_peer_grip<.5 or peer[2]<prior_peer_grip or not self.free.all()):
            return False
        origin=c['p']
        source=origin+c['rot']@c['center']
        def gap(delta,extent):
            return np.linalg.norm(np.maximum(np.abs(delta)-extent/2,0.))
        # Include the last measured and the predicted footprint. Centre or
        # nearest-anchor distance alone misses contact on the opposite edge.
        for p,b in ((center,size),(_array(r['center']),_array(r['size']))):
            if (gap(p-source,b+c['size'])<=2*sigma
                    or gap(p-origin,b)<=_REACH+sigma):
                return False
        return True

    def _peer_rays(self,frames,witnesses,colors):
        """Check individual source and current rays without cross-view voting.

        Only an attributed pixel counts, as in compiler9.center_free.
        A nearer occluder, boundary tie or missing return casts no vote.
        """
        n=len(self.xyz)
        points=np.vstack((self.xyz,witnesses))
        clear=np.zeros(n,bool)
        for f in frames.values():
            xyz,rgb=f[:2]
            uv,z,pixel=rgbd._project(points,f)
            u,v=np.rint(uv).T
            h,w=xyz.shape[:2]
            limit=.5-4*np.finfo(np.float32).eps*max(h,w)
            ok=(rgbd.visible(z,0.)&(u>=0)&(u<w)&(v>=0)&(v<h)
                &(np.max(np.abs(uv-np.rint(uv)),axis=1)<limit))
            ids=np.flatnonzero(ok)
            if not len(ids):continue
            col,row=u[ids].astype(int),v[ids].astype(int)
            actual=xyz[row,col].astype(float)
            pos,depth,_=rgbd._project(actual,f)
            live=(np.isfinite(actual).all(1)&np.any(actual!=0,axis=1)
                  &rgbd.visible(depth,0.)&(np.max(np.abs(pos-np.c_[col,row]),axis=1)<limit))
            delta=depth-z[ids]
            tol=3*np.maximum(self.unit,pixel[ids])
            surface=live&(np.abs(delta)<=tol)
            through=live&(delta>tol)
            old=ids<n
            # Any material at a source sample, irrespective of colour,
            # contradicts vacancy. Seeing through a measured patch disputes it.
            if (surface&old).any() or (through&~old).any():return False
            clear[ids[through&old]]=True
            same=surface&~old
            if same.any() and not rgbd._similar(rgb[row[same],col[same]].astype(float),
                                                colors[ids[same]-n]).all():return False
        return bool(clear.all())

    def _vacant_source_anchor(self,frames):
        # Mesh sampling need not include the original centre. Require a
        # direct clear ray and abstain on any in-view contradiction or gap.
        from jsrua.scene.compiler import center_free
        c=self.contact
        source=c['p']+c['rot']@c['anchor']
        observed=False
        for f in frames.values():
            uv,z,_=rgbd._project(source,f)
            h,w=f[0].shape[:2]
            if not rgbd.visible(z,0.) or not np.all(np.isfinite(uv)):continue
            u,v=np.rint(uv)
            if not (0<=u<w and 0<=v<h):continue
            if not center_free(source,self.unit,f):return False
            observed=True
        return observed

    def update_carry(self,step,hand,other,frames,*,prior_peer_grip=0.):
        c=self.contact
        arm=self.row['arm']
        tcp,rot,g=hand
        origin,ori=c['p'],c['rot']
        unit=self.unit
        local=(self.xyz-origin)@ori
        pred=local@rot.T+tcp
        center=tcp+rot@c['center']
        anchor=tcp+rot@c['anchor']
        size=abs(rot@ori.T)@c['size']
        peer_at_source=_distance(origin,other[0])<_REACH
        def separated(p):
            return (self._peer_clear(tcp,p,size,other[0]) and (not peer_at_source or
                    self._clear_of_source(step,p,size,other,prior_peer_grip)))
        if _distance(pred[0],other[0])<_REACH or not separated(center):
            self.witness=None
            self.confirmed=False
            self.change(step,'unknown','other_hand_nearby')
            return
        fixed,vacant,_,_=rgbd._rays(self.xyz,self.colors,unit,frames)
        if _distance(pred[0],self.xyz[0])<6*unit:
            if fixed.sum()>len(fixed)/3 and (c.get('moved',False) or self.free.sum()>len(fixed)/3):
                # A return to the original location is not a failed pick.
                self._resolve_fixed(step,frames,fixed,False)
                return
            self.confirmed=False
            self.witness=None
            self.change(step,'pending','insufficient_displacement')
            return
        hit,empty,bad,sources,seen,conflict=rgbd._rays(pred,self.colors,unit,frames,measure=True)
        old=rgbd._rays(pred,self.colors,unit,self.initial)[1]
        at_close,clear,clash,_=rgbd._rays(pred,self.colors,unit,c['frames'])
        if fixed.sum()>len(fixed)/3:
            # Distinguish a newly occupied, matching patch near the fingers
            # from the very same static surface reprojected at a small offset.
            alternate=hit&old&~(at_close|clash)
            rival=alternate.sum()>=4 and rgbd._span(seen[alternate],unit)
            self._resolve_fixed(step,frames,fixed,rival)
            return
        # When the peer revisits the old contact, historical free space
        # cannot stand in for now-hidden, occupied or disputed source rays.
        if peer_at_source and (not vacant.all() or not self._vacant_source_anchor(frames)):
            self.witness=None
            self.confirmed=False
            self.change(step,'unknown','other_hand_nearby')
            return
        # A later blocked view does not erase a demonstrated vacancy.
        self.free=(self.free|vacant)&~fixed
        valid=hit&self.free&old&~(at_close|clash)
        # Use the surface actually measured in this frame for self exclusion.
        # The predicted surface is just the search centre, not sensor evidence.
        # Missing rays hold zero placeholders. Only test actual surface points.
        external=np.zeros(len(valid),bool)
        live=valid&np.isfinite(seen).all(1)&np.any(seen!=0,axis=1)
        if live.any():external[live]=_external((seen[live]-tcp)@rot,arm,unit)
        info=dict(n=len(pred),current=int(hit.sum()),valid=int(valid.sum()),
                  original_free=int(vacant.sum()),history_free=int(self.free.sum()),
                  outside_fingers=int((valid&external).sum()),conflict=int(bad.sum()))
        self.row['views']=[k for k,m in sources.items() if (m&valid).sum()>=3]
        if conflict.any() or (bad|empty).sum()>len(pred)/2:
            self.witness=None
            self.confirmed=False
            self.change(step,'unknown','inconsistent_grasp',info)
            return
        # Require at least three non-collinear samples for a hand-relative
        # estimate and a redundant fourth to establish a new association.
        if (valid.sum()<(3 if self.confirmed else 4) or
            (valid&external).sum()<1 or not rgbd._span(local[valid],unit)
            or not rgbd._span(seen[valid],unit)):
            self.confirmed=False
            self.witness=None
            self.change(step,'unknown','insufficient_co_motion',info)
            return
        # A second, similar item may now match the prediction while the
        # previously followed one stayed put. Compare only disjoint patches.
        # A rotation or slide over partly shared pixels alone is not a rival.
        prior=c.get('last_surface')
        if peer_at_source:
            peer='right' if arm=='left' else 'left'
            if (bad.any() or empty.any() or prior is None or prior[2]!=step-1
                    or (valid&prior[1]).sum()<3 or (valid&external).sum()<2
                    or not _external((seen[valid]-other[0])@other[1],peer,unit).all()
                    or not self._peer_rays(frames,seen[valid],self.colors[valid])):
                self.witness=None
                self.confirmed=False
                self.change(step,'unknown','other_hand_nearby',info)
                return
        if prior is not None:
            old_pts,old_valid,prior_step=prior
            if old_valid.any():
                from scipy.spatial import cKDTree
                separation=cKDTree(pred).query(old_pts[old_valid])[0]
                dist=np.zeros(len(valid),bool)
                dist[old_valid]=separation>6*unit
                if dist.sum()>=4 and dist.sum()>old_valid.sum()/2:
                    prior_hit,_,_,_=rgbd._rays(old_pts[dist],self.colors[dist],unit,frames)
                    matched=old_pts[dist][prior_hit]
                    info.update(prior_step=prior_step,prior_still_seen=int(prior_hit.sum()))
                    if len(matched)>old_valid.sum()/2 and rgbd._span(matched,unit):
                        self.confirmed=False
                        self.witness=self.contact=self.free=None
                        self.initial={}
                        self.ambiguous=True
                        self.change(step,'unknown','competing_prior_surface',info,arm=None)
                        return
        measured_surface=(seen.copy(),valid.copy(),step)
        multi=_multi(frames,sources,valid,unit)
        stereo=multi and _multi(frames,sources,valid&clear,unit)
        repeated=(self.witness is not None and _distance(self.witness[0],pred[0])>6*unit
                  and (self.witness[1]&valid).sum()>=3
                  and (self.witness[2]|external).sum()>=2)
        if not self.confirmed and not (repeated or (stereo and (valid&external).sum()>=2)):
            if self.witness is None or _distance(self.witness[0],pred[0])>6*unit:
                self.witness=(pred[0].copy(),valid.copy(),external.copy())
            c['last_surface']=measured_surface
            self.change(step,'pending','one_pose_only',info)
            return
        # Estimate residual translation; rotation is kinematic, not an
        # independent 6-DoF pose measurement.
        residual=seen[valid]-pred[valid]
        shift=np.median(residual,axis=0)
        err=np.linalg.norm(residual-shift,axis=1)
        info['residual_m']=float(np.sqrt(np.mean(err**2)))
        if np.linalg.norm(shift)>3*unit or err.max()>3*unit:
            self.confirmed=False
            self.witness=None
            self.change(step,'unknown','unreliable_fit',info)
            return
        center+=shift
        anchor+=shift
        if not separated(center):
            self.witness=None
            self.confirmed=False
            self.change(step,'unknown','other_hand_nearby',info)
            return
        if peer_at_source:info['open_peer_at_vacant_source']=True
        c['last_surface']=measured_surface
        offset=center-tcp
        why='observed_follow' if self.confirmed else ('stereo' if stereo else 'repeated_displacement')
        self.confirmed=True
        c['moved']=True
        self.change(step,'held',why,info,arm=arm,center=center.tolist(),anchor=anchor.tolist(),
                    lift_m=float(center[2]-c['close_z']),status='corroborated' if multi else 'unverified',
                    size=size.tolist(),measured=True,offset=offset.tolist(),offset_local=(rot.T@offset).tolist())

def _eye(frame):
    e=frame[3]
    return -e[:,:3].T@e[:,3]


def anchor_pixel(point,color,sigma,unit,frame):
    """A direct ray to one observed site. Neighbours cannot fill this pixel.

    A missing centre abstains, even if the patch around it is still tracked.
    The caller checks neighbourhood support and conflicts independently.
    """
    xyz,rgb,_,_=frame
    uv,z,pixel=rgbd._project(point,frame)
    if not np.isfinite(uv).all() or not rgbd.visible(z,0.):return None
    c,r=np.rint(uv).astype(int)
    if not (0<=r<xyz.shape[0] and 0<=c<xyz.shape[1]):return None
    sample=xyz[r,c]
    if not np.isfinite(sample).all() or not sample.any():return None
    pos,depth,_=rgbd._project(sample,frame)
    if not np.isfinite(pos).all() or not rgbd.visible(depth,0.) or np.max(np.abs(pos-[c,r]))>=.5:return None
    if abs(depth-z)>min(sigma,3*max(pixel,unit)) or _distance(sample,point)>sigma:return None
    if not rgbd._similar(rgb[r,c].astype(float),color):return None
    return sample,dict(rc=[int(r),int(c)],depth_gap_mm=round(1000*float(depth-z),1))


# Absolute bound in metres for representing the same calibrated XYZ samples.
# This is not a matching radius. No relative tolerance or voxel rounding.
_XYZ_ROUNDOFF=1.e-9


def _sees_through_surface(points,unit,frame):
    """A single calibrated background return can contradict a whole-mesh copy."""
    from jsrua.scene.compiler import center_free
    xyz=frame[0]
    uv,z,_=rgbd._project(points,frame)
    u,v=np.rint(uv).T
    live=(rgbd.visible(z,0.) & (u>=0) & (u<xyz.shape[1]) & (v>=0) & (v<xyz.shape[0]))
    if not live.any():return False
    p=points[live]
    measured=xyz[v[live].astype(int),u[live].astype(int)]
    # Cheap candidate selection only. The shared calibrated centre-ray test
    # owns all boundary, attribution, clipping and depth tolerance decisions.
    possible=(np.isfinite(measured).all(1) & np.any(measured!=0.,axis=1)
              & ((measured-p)@frame[3][2,:3]>unit))
    return any(center_free(x,unit,frame) for x in p[possible])


def _same_views(group,rows,objects,views):
    """Strict equality of whole calibrated surfaces, never a proximity join.

    Only called for new, simultaneous registrations with identical geometry
    metadata. A partial overlap or missing vertex cannot remove an obstacle.
    """
    cams=[rows[j]['camera'] for j in group]
    if len(set(cams))!=len(cams):return False
    eyes=[]
    surfaces=[]
    reference=None
    for i in group:
        o,r=objects[i],rows[i]
        if (r['status']!='corroborated' or r.get('scale') is None or
            not set(cams).issubset(r['views']) or
            any(o.get(k) for k in ('name','id','uid','aliases','label','arm','identity_verified'))):
            return False
        frame=views[r['camera']]
        eye=_eye(frame)
        unit=rgbd._project(_array(r['anchor']),frame)[2]
        if any(_distance(eye,p)<=4*max(old,unit) for p,old in eyes):
            return False
        eyes.append((eye,unit))
        mesh=o['mesh']
        points=np.asarray(mesh['vertices'],float)
        faces=np.asarray(mesh['faces'])
        if (points.ndim!=2 or points.shape[1]!=3 or len(points)<4 or
            faces.ndim!=2 or faces.shape[1]!=3 or not np.issubdtype(faces.dtype,np.integer)
            or not np.array_equal(np.unique(faces),np.arange(len(points)))
            or not np.isfinite(points).all() or not rgbd._span(points,unit)):
            return False
        if reference is None:
            # The compiler's own edge connectivity test. No geometry is
            # modified or rendered; disconnected copies are not one patch.
            from jsrua.backends.blender.depth import trim
            part=trim(dict(vertices=points,faces=faces.tolist(),anchor=r['anchor']),set())
            if part is None or len(part['faces'])!=len(faces):return False
        elif not np.array_equal(faces,reference[1]):
            return False
        # Compare every pair, not just the preceding observation. Floating
        # equality is not transitive and must not chain across three cameras.
        if any(p.shape!=points.shape or not np.allclose(p,points,atol=_XYZ_ROUNDOFF,rtol=0.)
               for p in surfaces):return False
        surfaces.append(points)
        a=_array(r['anchor'])
        direct=anchor_pixel(a,_array(r['color']),r['sigma'],r['scale'],frame)
        if (not direct or direct[1]['rc']!=r['rc'] or
            np.linalg.norm(points-a,axis=1).min()>_XYZ_ROUNDOFF):return False
        # Each and every mesh vertex must correspond to a distinct, matching
        # real pixel in each camera. Never let neighbouring rays fill holes.
        xyz,rgb,_,_=frame
        uv,z,_=rgbd._project(points,frame)
        if not rgbd.visible(z,0.).all():return False
        pix=np.rint(uv).astype(int)
        u,v=pix.T
        if ((pix<0).any() or (u>=xyz.shape[1]).any() or (v>=xyz.shape[0]).any()
            or len(np.unique(pix,axis=0))!=len(points)
            or not np.allclose(xyz[v,u],points,rtol=0.,atol=_XYZ_ROUNDOFF)):
            return False
        tri=points[faces]
        normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        side=np.sign(np.sum(normals*(eye-tri[:,0]),axis=1))
        if (side==0).any() or (reference is not None and not np.array_equal(side,reference[3])):
            return False
        colors=rgb[v,u]
        if (not rgbd._similar(colors.astype(float),_array(r['color'])).all()
            or (reference is not None and not np.array_equal(colors,reference[2]))):
            return False
        reference=points,faces,colors,side
    # Unused views may abstain, but a free-space or colour contradiction in
    # any such view rules out the proposed shared registration.
    others={name:f for name,f in views.items() if name not in cams}
    if others:
        scale=min(rows[j]['scale'] for j in group)
        if any(_sees_through_surface(p,scale,f) for f in others.values() for p in surfaces):
            return False
        for start in range(0,len(points),512):
            sl=slice(start,start+512)
            _,empty,conflict,_=rgbd._rays(points[sl],colors[sl].astype(float),scale,others)
            if empty.any() or conflict.any():return False
    return True


def _first_copies(rows,objects,views,hands):
    bounds={i:np.asarray(r['center']+r['size'],float) for i,r in enumerate(rows)
            if r is not None and objects[i].get('mesh')}
    # Avoid rounding bins, which split adjacent representable coordinates.
    # A group is considered only if every member has exactly the same peers.
    peers={i:tuple(j for j,y in bounds.items() if rows[i]['color']==rows[j]['color']
                   and np.all(np.abs(x-y)<=_XYZ_ROUNDOFF)) for i,x in bounds.items()}
    copies={}
    for i,group in peers.items():
        if len(group)<2 or group[0]!=i or any(peers[j]!=group for j in group):continue
        if any(_distance(h[0],rows[i]['anchor'])<_REACH for i in group for h in hands.values()):
            continue
        if _same_views(group,rows,objects,views):
            for j in group[1:]:copies[j]=group[0]
    return copies


def _reference_views(t,frames):
    """Supporting eyes for the unchanged anchor AND a common local patch.

    Use only mesh witnesses frozen at registration. Each eligible camera
    must see the actual anchor, not a different point on the same object.
    A nearer occluder abstains in _rays; absence is not positive evidence.
    """
    r=t.row
    x,c=t.surface_samples
    a=_array(r['anchor'])
    sigma=float(r['sigma'])
    local=np.linalg.norm(x-a,axis=1)<=2*min(sigma,3*t.unit)
    if local.sum()<4:return {}
    # Test each view before pooling. In the pooled vote a measured
    # vacancy and a positive hit can cancel into a mere colour conflict.
    sites=np.vstack((a,x))
    colors=np.vstack((_array(r['color']),c))
    eyes={}
    clash=np.zeros(len(x),bool)
    for name,f in frames.items():
        hit,free,bad,_,measured,_=rgbd._rays(sites,colors,t.unit,{name:f},measure=True)
        clash|=bad[1:]
        if free.any() or bad[0] or clash[local].any():return {}
        if not hit[0]:continue
        site=anchor_pixel(a,colors[0],sigma,t.unit,f)
        if site is None:continue
        good=local&hit[1:]&(np.linalg.norm(measured[1:]-x,axis=1)<=sigma)
        if good.sum()>=4 and rgbd._span(measured[1:][good],t.unit):
            eyes[name]=(_eye(f),good,measured[1:],site[0])
    # Preserve isolated peripheral colour noise in row.evidence. A rival
    # non-collinear patch has the same evidentiary weight as a new fit.
    if clash.sum()>=4 and rgbd._span(x[clash],t.unit):return {}
    return eyes


def _reference_pair(t,eyes,previous):
    for name,(eye,valid,samples,anchor) in eyes.items():
        # A copied frame, renamed camera or repeated view cannot count as
        # a fresh withdrawal. At least one supporting eye must have moved.
        if any(_distance(eye,p)<=4*t.unit for p in previous):continue
        for other,(point,ok,seen,other_anchor) in eyes.items():
            if name==other or _distance(eye,point)<=4*t.unit:continue
            if _distance(anchor,other_anchor)>t.row['sigma']:continue
            same=valid&ok&(np.linalg.norm(samples-seen,axis=1)<=t.row['sigma'])
            if (same.sum()>=4 and rgbd._span(samples[same],t.unit)
                    and rgbd._span(seen[same],t.unit)):return True
    return False


class Memory:
    """One registry for observations, semantic aliases and held geometry."""
    def __init__(self):
        self._tracks={}
        self._names={}
        self._pending={}
        self._watch={}
        self._step=-1
        self._ended=False
        self._hands={}
        self._frame_archive=None
        self._seen_close=False
        self._reserved=0

    def _retain(self,step,frames):
        # Protect pre-contact evidence from backends reusing frame buffers.
        if self._frame_archive is None or self._frame_archive[0]!=step:
            self._frame_archive=(step,{k:tuple(a.copy() for a in f) for k,f in frames.items()})
        return self._frame_archive[1]

    def get(self,name_or_id):
        t=self._tracks.get(self._names.get(name_or_id,name_or_id))
        return deepcopy(t.row) if t else None

    def surface(self,uid,frames,step):
        """Current independent measurements for contact checks only."""
        return self._surface_samples(uid,frames,step,stereo=True)

    def survey_samples(self,uid,frames,step):
        """Visible mesh returns for choosing a view. Never contact evidence."""
        pts=self._surface_samples(uid,frames,step,stereo=False)
        extra=getattr(self._tracks.get(uid),'survey_patch',None)
        if extra and len(pts):
            from jsrua.scene.compiler import _frame_key
            if extra[0]==(step,self._tracks[uid].row['version'],_frame_key(frames)):
                return np.unique(np.vstack((pts,extra[1])),axis=0)
        return pts

    def local_stereo(self,uid,frames,step):
        """Patch support for inspection only. Cannot upgrade the track or identity."""
        return self._surface_samples(uid,frames,step,stereo=True,local=True)

    def _surface_samples(self,uid,frames,step,*,stereo,local=False):
        t=self._tracks.get(uid)
        empty=np.empty((0,3),float)
        if (self._ended or step!=self._step or t is None or not frames
            or not getattr(t,"surface_samples",()) or t.ambiguous or t.contact
            or t.row["state"]!="visible" or t.row["last_seen"]!=step
            or t.row.get("status") not in _VALID
            or (stereo and not local and t.row["status"]!="corroborated")):return empty
        cameras={k:rgbd._frame(v) for k,v in frames.items()}
        x,c=getattr(t,'face_samples',()) or t.surface_samples
        supported=[]
        for i in range(0,len(x),512):
            hit,vacant,bad,refs,points,_=rgbd._rays(x[i:i+512],c[i:i+512],t.unit,cameras,measure=True)
            independent=np.zeros(len(hit),bool)
            for a,first in cameras.items():
                for b,second in cameras.items():
                    if b>=a:continue
                    r,v=first[3],second[3]
                    if _distance(-r[:,:3].T@r[:,3],-v[:,:3].T@v[:,3])>4*t.unit:
                        independent|=refs[a]&refs[b]
            ok=hit&~vacant&~bad
            if stereo:ok&=independent
            if ok.any():supported.append(points[ok])
        if not supported:return empty
        pts=np.unique(np.concatenate(supported),axis=0)
        if not rgbd._span(pts,t.unit):return empty
        return pts

    def snapshot(self):
        return {k:deepcopy(t.row) for k,t in self._tracks.items()}

    def bind(self,name,object_id):
        if not isinstance(name,str) or not name.strip() or (re.fullmatch(r'e\d+',name) and name!=object_id):
            raise ValueError('invalid or reserved alias')
        row=self.get(object_id)
        if not row or row['state'] not in ('visible','held','occluded'):
            raise ValueError('no live geometric identity')
        oid=row['id']
        if self._names.get(name,oid)!=oid:
            raise ValueError('alias points to another entity')
        self._names[name]=oid
        self._tracks[oid].row['aliases']=sorted(k for k,i in self._names.items() if i==oid)
        return self.get(oid)

    def rebind(self,name,uid,previous_version):
        """Explicit, compare-and-set alias change. Never transfers a grasp."""
        if (self._ended or not isinstance(name,str) or re.fullmatch(r'e\d+',name)
                or name not in self._names or uid not in self._tracks):
            raise ValueError('expected existing semantic label and track')
        old=self._tracks[self._names[name]]
        new=self._tracks[uid]
        if type(previous_version) is not int or previous_version!=old.row['version']:
            raise ValueError('stale binding version')
        if (old.row['state'] in ('visible','held','pending') or old.contact is not None
                or old.row['arm'] or old.row['id'] in self._pending.values()):
            raise ValueError('old binding still active')
        if (new.row['state']!='visible' or new.row['last_seen']!=self._step or
                new.row['step']!=self._step or not new.row['views'] or
                new.row['status'] not in _VALID or new.contact or uid in self._pending.values()):
            raise ValueError('new binding needs current visible evidence')
        self._names[name]=uid
        # Prevent reusing a previous version, even if local counters coincide.
        old.row['version']+=1
        new.row['version']=max(new.row['version'],previous_version)+1
        for t in (old,new):
            t.row['aliases']=sorted(k for k,i in self._names.items() if i==t.row['id'])
        return self.get(uid)

    def held(self,arm):
        rows=[t.row for t in self._tracks.values() if t.row['arm']==arm and t.row['state']=='held'
              and t.row['step']==self._step and t.row.get('measured')]
        return deepcopy(rows[0]) if len(rows)==1 else None

    def _near(self,arm,*,named=False):
        # Only an explicit target may use a post-withdrawal reference.
        # Keep passive watch and unnamed close on their original evidence.
        p=self._hands[arm][0]
        return [k for k,t in self._tracks.items() if t.initial and not t.contact
                and (named or t.reference_step is None)
                and t.row['state'] in ('visible','occluded') and _distance(t.row['anchor'],p)<_REACH]

    def watch(self,arm):
        """Track a possible raw grasp without declaring contact or granting touch.

        Only the next measured open-to-closed transition may start this
        hypothesis. The same visual tests as for explicit grasps then apply.
        """
        self._watch.pop(arm,None)
        if self._ended or arm in self._pending or self._hands[arm][2]<.5:return None
        near=self._near(arm)
        if len(near)!=1:return None
        uid=near[0]
        t=self._tracks[uid]
        if (not self.can_close(arm,uid) or any(a!=arm and _distance(hand[0],t.row['anchor'])<_REACH
               for a,hand in self._hands.items())):return None
        self._watch[arm]=(uid,self._step,t.row['version'])
        return uid

    def can_close(self,arm,uid):
        """Side effect free check. Never use a different nearby object."""
        return (not self._ended and self._hands[arm][2]>=.5 and
                uid in self._near(arm,named=True) and
                not any(a!=arm and v==uid for a,v in self._pending.items()))

    def close(self,arm,name_or_id=None):
        self.cancel(arm)
        if self._ended or self._hands[arm][2]<.5:
            return None
        near=self._near(arm)
        if name_or_id is not None:
            row=self.get(name_or_id)
            k=row['id'] if row else None
        else:
            k=near[0] if len(near)==1 else None
        if not self.can_close(arm,k):
            return None
        self._pending[arm]=k
        return k

    def cancel(self,arm):
        self._pending.pop(arm,None)
        self._watch.pop(arm,None)

    def release(self,arm):
        for t in self._tracks.values():t.deferred=None
        self._release(arm,self._step)

    def _release(self,arm,step):
        self.cancel(arm)
        for t in self._tracks.values():
            if t.row['arm']==arm:
                t.change(step,'released','release_requires_reobservation',arm=None)
                t.contact=t.witness=None
                t.confirmed=False
                t.initial={}

    def _advance(self,step,hands,frames):
        if step!=self._step+1:
            self._pending.clear()
            self._watch.clear()
            for t in self._tracks.values():
                t.change(step,'unknown','observation_gap',arm=None)
                t.contact=t.witness=None
                t.confirmed=False
                t.initial={}
            return
        for arm,(p,rot,g) in hands.items():
            prev=self._hands[arm]
            if g>=.5 or g>prev[2]+1e-4:
                self._release(arm,step)
            elif prev[2]>=.5:
                k=self._pending.pop(arm,None)
                watch=self._watch.pop(arm,None)
                passive=k is None
                if passive:
                    if not watch:continue
                    uid,when,version=watch
                    if (when!=self._step or self._tracks[uid].row['version']!=version or
                        self._near(arm)!=[uid] or uid in self._pending.values() or
                        any(a!=arm and _distance(h[0],self._tracks[uid].row['anchor'])<_REACH
                            for a,h in hands.items())):continue
                    k=uid
                t=self._tracks[k]
                if (_distance(t.row['anchor'],p)>=_REACH or t.contact
                        or any(_distance(h[0],p)<_REACH for a,h in hands.items() if a!=arm)):
                    t.change(step,'unknown','ambiguous_contact')
                    continue
                local=lambda x:rot.T@(_array(x)-p)
                t.last_contact_arm=arm
                t.contact=dict(p=p,rot=rot,frames=self._retain(step,frames),center=local(t.row['center']),
                               anchor=local(t.row['anchor']),size=_array(t.row['size']),close_z=float(t.row['center'][2]))
                t.row.update(upper_face=None,normal=None)
                t.free=np.zeros(len(t.xyz),bool)
                t.change(step,'pending','unverified_raw_close' if passive else 'closure_only',arm=arm)
        self._pending.clear()
        self._watch.clear()
        for t in self._tracks.values():
            r=t.row
            if t.ambiguous or r['step']==step or r['state'] in ('released','contradicted'):
                continue
            if t.contact:
                arm=r['arm']
                other=_ARMS[1-_ARMS.index(arm)]
                t.update_carry(step,hands[arm],hands[other],frames,
                               prior_peer_grip=self._hands[other][2])
            else:
                t.static(step,frames)

    def _reference(self,t,step,hands,frames):
        """One opportunity, on first withdrawal after a hand-blocked birth."""
        arm,origin,anchor,previous=t.deferred
        t.deferred=None
        r=t.row
        other=next(a for a in _ARMS if a!=arm)
        if (t.initial or t.contact or t.confirmed or t.witness or t.ambiguous
            or t.last_contact_arm or r['arm'] or r['state']!='visible'
            or r['step']!=step or r['last_seen']!=step
            or r['reason']!='static_surface_supported' or r['evidence']['vacant']
            or not np.array_equal(anchor,r['anchor'])
            or _distance(hands[other][0],anchor)<_REACH):
            return
        # More than one live explanation of this patch is not a reference.
        for rival in self._tracks.values():
            b=rival.row
            if rival is t or b['state'] not in ('visible','held','pending','occluded'):continue
            if _match(r,b) is not None or _distance(b['anchor'],anchor)<=max(r['sigma'],b['sigma']):
                return
        eyes=_reference_views(t,frames)
        if not eyes:return
        distance=_distance(hands[arm][0],anchor)
        if distance<_REACH:
            # Still nearby. Continuous single-view support can keep the
            # opportunity alive but can never supply the retained frame.
            t.deferred=(arm,origin,anchor,previous+tuple(_eye(f) for f in frames.values()))
            return
        if (r['status']!='corroborated' or distance-_distance(origin,anchor)<=r['sigma']
            or not _reference_pair(t,eyes,previous)):return
        t.initial=self._retain(step,frames)
        t.reference_step=r['reference_step']=step

    def _init(self,obj,frames,hands,oid,version,aliases,mesh):
        dense=[]
        unit,xs,colors=_patch(obj,frames,mesh,dense=dense)
        store=self._retain(self._step,frames) if len(xs)>=4 and all(_distance(h[0],obj['anchor'])>=_REACH for h in hands.values()) else {}
        row=dict(obj,id=oid,step=self._step,version=version,state='visible',arm=None,
                 last_seen=self._step,reason='initial_surface',aliases=aliases,evidence={'samples':len(xs)})
        t=_Track(row,unit,xs,colors,store,surface_samples=tuple(dense),initial_step=self._step)
        if dense and mesh is not None and getattr(self,'use_faces',False):
            extra=_face_samples(mesh,frames[obj['camera']],obj['color'],unit)
            if extra is not None and len(extra[0]):
                # Re-test the source and all contradictory views before
                # registration; a mesh-interior depth is never synthetic.
                hit,free,bad,refs=rgbd._rays(*extra,unit,frames)
                keep=hit&~free&~bad&refs[obj['camera']]
                pts=np.vstack((dense[0],extra[0][keep]))
                colors=np.vstack((dense[1],extra[1][keep]))
                p,j=np.unique(pts,axis=0,return_index=True)
                if len(p)>len(dense[0]):t.face_samples=(p,colors[j])
        # First registration with a good mesh: omit a reference only for
        # the one open hand inside the gripper envelope. A subsequent active
        # rebuild, contact or release cannot manufacture this opportunity.
        if (version==1 and not self._seen_close and not store and len(xs)>=4 and dense and
            all(h[2]>=.5 for h in hands.values()) and not self._pending and not self._watch):
            anchor=_array(row['anchor'])
            near=[a for a,h in hands.items() if _distance(h[0],anchor)<_REACH]
            if len(near)==1 and _reference_views(t,frames):
                t.deferred=(near[0],hands[near[0]][0].copy(),anchor,tuple(_eye(f) for f in frames.values()))
        return t

    def observe(self,st,frames,objects=()):
        step=int(st.step)
        if step<self._step:
            raise ValueError('stale frame')
        views={k:rgbd._frame(v) for k,v in frames.items()}
        hands={a:rgbd._hand(st,a) for a in _ARMS}
        if step==self._step:
            for a in hands:
                if not all(np.allclose(x,y,rtol=0,atol=1e-7) for x,y in zip(hands[a],self._hands[a])):
                    raise ValueError('inconsistent same-step state')
        elif self._step>=0 and not self._ended:
            continuous=(step==self._step+1 and not self._pending and not self._watch
                        and not getattr(st,'terminated',False) and not getattr(st,'truncated',False)
                        and all(h[2]>=.5 and h[2]==self._hands[a][2] for a,h in hands.items()))
            self._advance(step,hands,views)
            for t in self._tracks.values():
                if t.deferred is None:continue
                if not continuous:t.deferred=None
                else:self._reference(t,step,hands,views)
        self._seen_close|=any(h[2]<.5 or (a in self._hands and h[2]<self._hands[a][2]-1e-4)
                              for a,h in hands.items())
        self._step,self._hands=step,hands
        if self._ended or getattr(st,'terminated',False) or getattr(st,'truncated',False):
            self._ended=True
            self._pending.clear()
            self._watch.clear()
            for t in self._tracks.values():
                t.contact=t.witness=None
                t.confirmed=False
                t.initial={}
                t.change(step,'unknown','episode_ended',arm=None)
            return [None for _ in objects]
        objects=list(objects)
        new=[_validate(o,views) for o in objects]
        copies=(_first_copies(new,objects,views,hands)
                if step==0 and not self._tracks and not self._names and len(new)>1
                and all(h[2]>=.5 for h in hands.values()) else {})
        proposals={i:[] for i in range(len(new))}
        reverse={}
        for i,o in enumerate(new):
            if o is None:continue
            for k,t in self._tracks.items():
                if t.ambiguous or t.row['state']=='contradicted' or (t.contact and t.row['state']!='held'):
                    continue
                score=_match(t.row,o)
                if score is not None:
                    proposals[i].append((score,k))
                    reverse.setdefault(k,[]).append((score,i))
        out=[]
        for i,o in enumerate(new):
            if o is None:
                out.append(None)
                continue
            k=_unique(proposals[i])
            if proposals[i] and (not k or _unique(reverse[k])!=i):
                out.append(None)
                continue
            if k is None:
                if i in copies and self._tracks[out[copies[i]]].initial:
                    j=copies[i]
                    k=out[j]
                    r=self._tracks[k].row
                    sources=r.setdefault('sources',[dict(step=step,**deepcopy(new[j]))])
                    sources.append(dict(step=step,**deepcopy(o)))
                    r['views']=list(dict.fromkeys(r['views']+o['views']))
                    self._reserved+=1   # Never shift a later unrelated UID.
                else:
                    k='e'+str(len(self._tracks)+self._reserved+1)
                    self._tracks[k]=self._init(o,views,hands,k,1,[],objects[i].get('mesh'))
            else:
                t=self._tracks[k]
                r=t.row
                # Never overwrite a held object's motion estimate.
                if t.contact:
                    pass
                # Explicit fitting remains authoritative even if the passive
                # observer has just captured a reference for this UID.
                elif (r['state'] in ('released','unknown') or not t.initial or t.reference_step is not None or
                      (o['status']=='corroborated' and r['status']!='corroborated'
                       and all(_distance(h[0],o['anchor'])>=_REACH for h in hands.values()))):
                    fresh=self._init(o,views,hands,k,r['version']+1,r['aliases'],objects[i].get('mesh'))
                    # A same-step mesh refinement must not erase the measured
                    # missed grasp before the controller can act on it.
                    if r['step']==step and r['reason']=='stationary_evidence':
                        fresh.last_contact_arm=t.last_contact_arm
                        fresh.row.update(reason=r['reason'],evidence=deepcopy(r['evidence']))
                    if 'sources' in r:fresh.row['sources']=deepcopy(r['sources'])
                    self._tracks[k]=fresh
                elif r['state']=='occluded':
                    r['reason']='preserve_pre_occlusion_reference'
            out.append(k)
        return out


@lru_cache(maxsize=4)
def _fixed_mesh(link):
    """Pinned, TCP-local visual triangles in spatial batches, never a swept proxy."""
    import hashlib
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    import xml.etree.ElementTree as ET
    folder=kin4.ASSETS/'urdf'
    pins={'link7':'cf87ef550d6ab5d71058e7da63ba6ac4c492a9385b3ca0eed37eee0fd0cab97e',
          'link8':'e58e8cbc674bb7465ec81a2db6c4b1d08ccf1d63352e245739aa6418d62b0fd7',
          'link6':'e0c0f316065921fdab8704e5301baaa2b8c50867846a19c489393bc4ab83cbfa',
          'D435':'552a84a19ffbce76329911860095f1b16e5f837cc4228d35d6481b178a721f8e'}
    def read(path,pin):
        data=(folder/path).read_bytes()
        if hashlib.sha256(data).hexdigest()!=pin:
            raise ValueError('Aloha fixed visual changed')
        return ET.fromstring(data)
    urdf=read('arx5_description_isaac.urdf','097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a')
    def pose(node):
        t=np.fromstring(node.get('xyz'),sep=' ')
        R=Rotation.from_euler('xyz',np.fromstring(node.get('rpy'),sep=' ')).as_matrix()
        return R,t
    def placement(arm):
        name=arm+'_camera' if link=='D435' else 'f'+arm[0]+'_'+link
        visual=urdf.find("link[@name='%s']/visual"%name)
        R,t=pose(visual.find('origin'))
        if link in ('link7','link8'):
            b,M,_=kin4._JOINTS[int(link[-1])-1]
            R,t=M@R,M@t+b  # zero displacement; ray moves at query time
        if link=='D435':
            M,b=pose(urdf.find("joint[@name='%s_joint']/origin"%name))
            R,t=M@R,M@t+b
        return visual.find('geometry/mesh').get('filename'),R,t-[kin4._BIAS,0.,0.]
    path,R,t=placement('left')
    other,M,b=placement('right')
    if path!=other or not np.array_equal(R,M) or not np.array_equal(t,b):
        raise ValueError('asymmetric fixed visuals')
    tree=read(path,pins[link])
    # These pinned Collada meshes use metric, Z-up positions and one node
    # matrix per geometry. Only VERTEX indices address the position arrays.
    nodes={i.get('url'):n for n in tree.findall('.//{*}node')
           for i in n.findall('{*}instance_geometry')}
    parts=[]
    for obj in tree.findall('.//{*}geometry'):
        mat=nodes['#'+obj.get('id')].find('{*}matrix')
        X=np.fromstring(mat.text,sep=' ').reshape(4,4)
        pos,=[a for a in obj.findall('.//{*}float_array') if a.get('id','').endswith('positions-array')]
        v=np.fromstring(pos.text,sep=' ').reshape(-1,3)
        v=(v@X[:3,:3].T+X[:3,3])@R.T+t
        for faces in obj.findall('.//{*}triangles'):
            inputs=faces.findall('{*}input')
            stride=1+max(int(a.get('offset')) for a in inputs)
            offset,=[int(a.get('offset')) for a in inputs if a.get('semantic')=='VERTEX']
            ids=np.fromstring(faces.find('{*}p').text,sep=' ',dtype=np.int32)
            parts.append(v[ids[offset::stride].reshape(-1,3)])
    del tree,nodes
    triangles=np.concatenate(parts)
    del parts
    # Spatial order only accelerates traversal. No decimation or hit by box.
    centers=triangles.mean(1)
    bins=((centers-centers.min(0))/np.ptp(centers,axis=0)*31).astype(np.int32)
    order=np.argsort(bins@np.array([1,32,1024],dtype=np.int32))
    triangles=triangles[order]
    batch=64
    starts=np.arange(0,len(triangles),batch)
    lo=np.minimum.reduceat(triangles.min(1),starts,axis=0)
    hi=np.maximum.reduceat(triangles.max(1),starts,axis=0)
    return lo,hi,triangles,batch


def _fixed_first(link,eye,direction,near,far):
    """First visible triangle along a CV ray parameterized by optical depth."""
    lo,hi,triangles,batch=_fixed_mesh(link)
    # Conservative ray/box test, including axis-parallel rays on a face.
    enter=np.full(len(lo),near,dtype=float)
    leave=np.full(len(lo),far,dtype=float)
    for j,d in enumerate(direction):
        if not d:
            leave[(eye[j]<lo[:,j])|(eye[j]>hi[:,j])]=-np.inf
            continue
        a=(lo[:,j]-eye[j])/d
        b=(hi[:,j]-eye[j])/d
        np.maximum(enter,np.minimum(a,b),out=enter)
        np.minimum(leave,np.maximum(a,b),out=leave)
    hits=np.flatnonzero(enter<=leave)
    if not len(hits):return np.inf
    ids=(hits[:,None]*batch+np.arange(batch)).ravel()
    a,b,c=triangles[ids[ids<len(triangles)]].transpose(1,0,2)
    # Two-sided Moller-Trumbore. A shared edge may be in either triangle.
    def dot(x,y):return np.einsum('ij,ij->i',x,y)
    e,f=b-a,c-a
    p=np.cross(direction,f)
    det=dot(e,p)
    valid=np.abs(det)>np.finfo(float).eps*np.sqrt(dot(e,e)*dot(p,p))
    det=np.where(valid,det,1.)
    s=eye-a
    q=np.cross(s,e)
    u,v=dot(s,p)/det,(q@direction)/det
    z=dot(q,f)/det
    mask=valid&(u>=0)&(v>=0)&(u+v<=1)&(z>near)&(z<far)
    return float(z[mask].min(initial=np.inf))


def fixed_foreground(st,frame,rc,unit):
    return _visual_hit(st,frame,rc,unit,False)

def _visual_hit(st,frame,rc,unit,jaws):
    """Diagnose a foreground return at a current public pixel, never authorize.

    Caller establishes that the sample is nearer than its historical anchor.
    Only the first visible fixed visual on either arm can explain the sample.
    A miss cannot establish free space or exclude fingers or other arm links.
    """
    from binding7.clip import CLIP
    xyz,_,K,E=frame
    idx=np.asarray(rc)
    if (idx.shape!=(2,) or idx.dtype.kind not in 'iu' or np.any(idx<0)
            or np.any(idx>=xyz.shape[:2]) or np.ndim(unit)!=0
            or np.asarray(unit).dtype.kind not in 'fiu' or not np.isfinite(unit) or unit<=0):
        return None
    pt=np.asarray(xyz[tuple(idx)],dtype=float)
    if not np.isfinite(pt).all() or not pt.any():return None
    uv,z,pitch=rgbd._project(pt,frame)
    if not rgbd.visible(z,0.) or np.max(np.abs(uv-idx[::-1]))>.5:return None
    eye=np.linalg.solve(E[:,:3],-E[:,3])
    ray=np.linalg.solve(K,[idx[1],idx[0],1.])
    direction=np.linalg.solve(E[:,:3],ray/ray[2])
    scale=np.linalg.norm(direction)
    # Use half a projected pixel and float32 roundoff in the public map.
    # A supplied unit cannot expand the calibrated pixel footprint.
    rounding=8*np.finfo(np.float32).eps*max(np.linalg.norm(eye),np.linalg.norm(pt),z)
    tol=.5*min(unit,pitch)+rounding
    if np.linalg.norm(eye+z*direction-pt)>tol:return None
    hulls=_robot_hulls()
    parts=(('link6',*hulls[0][:2]),('D435',*hulls[-1][:2]))
    if jaws:parts+=tuple((key,*hulls[i][:2]) for i,key in enumerate(('link7','link8'),1))
    poses=[]
    candidate=False
    for arm in _ARMS:
        tcp,R,_=rgbd._hand(st,arm)
        origin=(eye-tcp)@R
        d=direction@R
        sample=origin+z*d
        poses.append((arm,origin,d))
        for _,lo,hi in parts:
            if np.all((sample>=lo-tol)&(sample<=hi+tol)):candidate=True
    if not candidate:return None
    # Trace *all* potentially closer fixed links, including the opposite arm.
    near=CLIP[0]
    far=min(CLIP[1],z+tol/scale)
    result=None
    for arm,origin,d in poses:
        for link,lo,hi in parts:
            x,y=origin+near*d,origin+far*d
            if np.any((np.maximum(x,y)<lo)|(np.minimum(x,y)>hi)):continue
            shift=0.
            if link in ('link7','link8'):
                grip=st.arm(arm).gripper
                _,rot,axis=kin4._JOINTS[int(link[-1])-1]
                shift=(rot@axis)*(kin4._GRIP[0]+grip*(kin4._GRIP[1]-kin4._GRIP[0]))
            depth=_fixed_first(link,origin-shift,d,near,far)
            if depth<far:
                far=depth
                result=dict(arm=arm,link=link,gap_mm=float(abs(depth-z)*scale*1000))
    return result if result and result['gap_mm']<=tol*1000 else None


def return_evidence(st,frames,track,point):
    """An optical explanation, not an identity label or collision exemption."""
    x=np.asarray(point,float)
    sigma=float(track.row['sigma'])
    if x.shape!=(3,) or not np.isfinite(x).all() or not 0<sigma<np.inf:
        raise ValueError('invalid witness')
    prior=[]
    sources=[]
    near=[]
    for arm in _ARMS:
        tcp,R,_=rgbd._hand(st,arm)
        if not _external(((x-tcp)@R)[None],arm,track.unit)[0]:near.append(arm)
    for name,f in frames.items():
        uv,z,_=rgbd._project(x,f)
        if not rgbd.visible(z,0.):continue
        u,v=np.rint(uv).astype(int)
        if not (0<=v<f[0].shape[0] and 0<=u<f[0].shape[1]):continue
        if (np.linalg.norm(x-f[0][v,u])>sigma or not np.isfinite(f[0][v,u]).all()
                or not np.any(f[0][v,u])):continue
        hit=_visual_hit(st,f,[v,u],track.unit,True)
        sources.append(dict(camera=name,rc=[int(v),int(u)],visual=hit))
    ref=track.reference_step if track.reference_step is not None else track.initial_step
    previous=track.initial if ref is not None and st.step>ref else {}
    for name,f in (previous or {}).items():
        uv,z,pitch=rgbd._project(x,f)
        if not rgbd.visible(z,0.) or not np.isfinite(uv).all():continue
        u,v=np.rint(uv).astype(int)
        n=int(np.ceil(sigma/pitch))+1
        h,w=f[0].shape[:2]
        if not (-n<=v<h+n and -n<=u<w+n):continue
        p=f[0][max(0,v-n):v+n+1,max(0,u-n):u+n+1].reshape(-1,3)
        distances=np.linalg.norm(p-x,axis=1)
        depth=p@f[3][2,:3]+f[3][2,3]
        live=np.isfinite(distances)&np.any(p!=0.,axis=1)&rgbd.visible(depth,0.)
        if live.any() and distances[live].min()<=sigma:
            prior.append(dict(camera=name,gap_mm=float(1000*distances[live].min())))
    hits=[(e['visual']['arm'],e['visual']['link']) for e in sources if e['visual']]
    kind='unresolved'
    if hits:
        if prior or len(hits)!=len(sources) or len(set(hits))!=1:kind='conflicting'
        elif hits[0][1] in ('link7','link8'):kind='commanded_finger_match'
        else:kind='fixed_visual_match'
    elif prior and sources:kind='prior_surface_consistent'
    elif near:kind='stroke_only'
    return dict(kind=kind,sources=sources,prior=prior,envelope=near,
                ownership='unknown',contact_authorized=False)
