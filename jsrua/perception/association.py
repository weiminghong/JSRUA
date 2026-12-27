"""CPU-only association on public RGB-D measurements, without task semantics.

WorldRUA rsr/perception/fuse.py:_recover_names motivates checking both
directions. Here the tracks are partial surfaces, not complete entities:
association licenses local comparison only. No obstacle is erased here.
"""
import numpy as np
from scipy.spatial.distance import cdist
from binding7 import carry6 as rgbd

_ARMS=('left','right')
_EPS=1.e-10

def _out(yes,reason,mode,ev):
    return dict(confirmed=bool(yes),reason=reason,mode=mode,evidence=ev)

def record_pose(memory,st):
    """Record measured TCP frames for later rigid displacement checks."""
    hist=getattr(memory,'_association_poses',{})
    i=int(st.step)
    if hist and i<max(hist):
        raise ValueError('pose history cannot move backwards')
    now={arm:rgbd._hand(st,arm) for arm in _ARMS}
    if i in hist:
        for arm in _ARMS:
            for k,v in enumerate(now[arm]):
                if not np.allclose(hist[i][arm][k],v,rtol=0,atol=1.e-7):
                    raise ValueError('inconsistent measured pose')
        return
    hist[i]=now
    memory._association_poses=hist

def _live(t,index):
    r=t.row
    return (r['state']=='visible' and r['step']==index==r['last_seen']
            and t.contact is None and r['arm'] is None and bool(r['views']))

def _rays(t,views):
    return rgbd._rays(t.xyz,t.colors,t.unit,views,measure=True)

def _span(points,u):
    if len(points)<4:return False
    # Scale-invariant transverse support. Reject a row of matching boundary
    # pixels, even when two nearby surfaces have identical colors.
    d=np.linalg.svd(points-points.mean(0),compute_uv=False)
    return bool(d[1]>u*np.sqrt(len(points)))

def _independent(f,g,u):
    def center(view):
        e=view[3]
        return -e[:,:3].T@e[:,3]
    return bool(np.linalg.norm(center(f)-center(g))>4*u)

def _overlap(a,b,views,ev):
    u=max(a.unit,b.unit)
    ha,_,_,sa,xa,_=_rays(a,views)
    hb,_,_,sb,xb,_=_rays(b,views)
    ev.update(samples=[int(ha.sum()),int(hb.sum())])
    if not _span(xa[ha],u) or not _span(xb[hb],u):
        return 'insufficient_current_support'
    # Only mutually nearest samples, close in the archived geometry AND
    # when measured again. A shared box, name or touching edge is insufficient.
    D=cdist(a.xyz,b.xyz)
    i=np.flatnonzero(ha)
    j=D[i].argmin(1)
    mask=hb[j] & (D[:,j].argmin(0)==i) & (D[i,j]<=3*u)
    mask&=np.linalg.norm(xa[i]-xb[j],axis=1)<=3*u
    mask&=rgbd._similar(a.colors[i],b.colors[j]) & rgbd._similar(b.colors[j],a.colors[i])
    i,j=i[mask],j[mask]
    ev['pairs']=len(i)
    if len(i)<max(6,.25*min(ha.sum(),hb.sum())):
        return 'insufficient_bilateral_overlap'
    mid=(xa[i]+xb[j])/2
    if not (_span(xa[i],u) and _span(xb[j],u) and _span(mid,u)):
        return 'boundary_only'
    # Two coplanar but separated fragments can match along a seam. Check
    # for systematic displacement between the two point sets as well.
    drift=float(np.linalg.norm(np.median(xa[i]-xb[j],axis=0)))
    ev['bias_m']=drift
    if drift>1.5*u:
        return 'separate_surfaces'
    support={k:int((sa[k][i]&sb[k][j]).sum()) for k in views}
    ev['matched_views']=support
    shared=[k for k,n in support.items() if n and (sa[k]&ha).sum()>=3 and (sb[k]&hb).sum()>=3]
    if not any(support[x]>=4 and _independent(views[x],views[y],u) for x in shared for y in shared):
        return 'need_independent_view'
    # Return loci enabling local contact checks instead of blanket permission
    # to touch both entire objects. Never take a transitive closure.
    # Keep measurements and authority separate: a match in one view
    # may help a future inspection, but cannot exempt a local collision.
    provenance=[]
    for x,y in zip(i,j,strict=True):
        both=[k for k in shared if sa[k][x] and sb[k][y]]
        provenance.append(next(([k,v] for k in both for v in both
                               if _independent(views[k],views[v],u)),[]))
    ev.update(sites=mid.tolist(),site_views=provenance,radius_m=3*float(u))
    return None

def associate(memory,frames,first_id,second_id):
    ev=dict(step=int(memory._step),ids=[first_id,second_id])
    def result(error):
        return _out(error is None,error or 'measured_patch_overlap','local_overlap',ev)
    a,b=(memory._tracks.get(k) for k in (first_id,second_id))
    if not a or not b or a is b:return result('different_tracks_required')
    if memory._ended or not all(_live(t,memory._step) for t in (a,b)):
        return result('not_current_visible_surfaces')
    ev['versions']=[int(t.row['version']) for t in (a,b)]
    # Cheap broad phase only; passing it provides no positive evidence.
    gap=np.abs(np.subtract(a.row['center'],b.row['center']))-.5*np.add(a.row['size'],b.row['size'])
    if gap.max()>3*max(a.unit,b.unit):return result('disjoint_extent')
    return result(_overlap(a,b,{k:rgbd._frame(f) for k,f in frames.items()},ev))

def _eligible(t,mem):
    return (t.row['state'] in ('released','unknown','occluded','contradicted')
            and t.contact is None and t.row['arm'] is None
            and t.row['id'] not in mem._pending.values())

def _hand_prediction(t,mem,arm):
    hist=getattr(mem,'_association_poses',{})
    j=t.row['last_seen']
    if not arm or j>=mem._step or j not in hist:return
    sphere=np.linalg.norm(t.row['size'])/2
    p,r,_=hist[j][arm]
    local=(np.array(t.row['center'])-p)@r
    # A hand trajectory is evidence only with sustained closure, no
    # missing frames, nearby contact and no intervening opening.
    if np.linalg.norm(local)>sphere+4*t.row['sigma']:return
    for step in range(j,mem._step+1):
        if step not in hist:return
        x,R,g=hist[step][arm]
        if g>=.5 or (step>j and g>hist[step-1][arm][2]+1.e-4):return
        y,_,_=hist[step][_ARMS[1-_ARMS.index(arm)]]
        if np.linalg.norm(x-y)<2*sphere:return
    return x+local@R.T

def _pair(old,new,mem,arm):
    a,b=old.row,new.row
    sig=max(float(a['sigma']),float(b['sigma']))
    s,t=(np.sort(np.maximum(v['size'],2*sig)) for v in (a,b))
    c,d=(np.array(v['center'],float) for v in (a,b))
    jump=float(np.linalg.norm(d-c))
    evidence=dict(displacement_m=jump,versions=[int(a['version']),int(b['version'])])
    pred=_hand_prediction(old,mem,arm)
    mode='local_reacquisition'
    if pred is not None:
        mode='hand_consistent_reacquisition'
        residual=float(np.linalg.norm(d-pred))
        evidence.update(predicted_center=pred.tolist(),fit_m=residual,arm=arm)
        # Allow a partial surface to change in the hand. Require prediction
        # to improve on the static model for large displacements below.
        limit=.35*min(s[-1],t[-1])+2*sig
        if residual>limit:return None,mode,evidence,'hand_prediction_disagrees'
    else:
        limit=min(s[-1],t[-1])+2*sig
        residual=jump
        if jump>limit:return None,mode,evidence,'jump_without_hand_evidence'
    # Visible thickness often changes with viewpoint, so compare the
    # two long dimensions and chromaticity rather than exact RGB values.
    shape=np.abs(np.log(s[1:]/t[1:]))
    x,y=(np.array(v['color'],float) for v in (a,b))
    color=float(np.linalg.norm(x/max(np.linalg.norm(x),_EPS)-y/max(np.linalg.norm(y),_EPS)))
    evidence.update(chromatic_distance=color,shape_log_ratio=shape.tolist())
    if shape.max()>np.log(2) or color>.20:
        return None,mode,evidence,'inconsistent_shape_or_color'
    score=residual/limit+float(shape.mean())+color
    return score,mode,evidence,None

def rebind_evidence(memory,frames,old_id,new_id,arm,st):
    """A proposal to reassign a name, never a verified hold or safe release.

    Caller rechecks the old version and updates the assigned arm explicitly.
    Bidirectional competition distinguishes identity from mere proximity.
    """
    tracks=memory._tracks
    old,new=(tracks.get(k) for k in (old_id,new_id))
    mode='reacquisition'
    ev=dict(step=int(st.step),ids=[old_id,new_id],requested_arm=arm,transfers_grasp=False)
    def reject(reason):return _out(False,reason,mode,ev)
    if not old or not new or old is new:return reject('different_tracks_required')
    if (arm not in (*_ARMS,None) or memory._ended or st.step!=memory._step
            or getattr(st,'terminated',False) or getattr(st,'truncated',False)):
        return reject('stale_state_or_invalid_arm')
    if not _eligible(old,memory):return reject('binding_still_active')
    if not _live(new,memory._step) or new_id in memory._pending.values():
        return reject('need_current_visible_geometry')
    if arm:
        for a in _ARMS:
            current=rgbd._hand(st,a)
            if a not in memory._hands or not all(np.allclose(x,y,atol=1.e-7,rtol=0)
                                                for x,y in zip(current,memory._hands[a])):
                return reject('pose_mismatch')
    score,mode,features,reason=_pair(old,new,memory,arm)
    ev.update(features)
    if reason:return reject(reason)
    views={k:rgbd._frame(v) for k,v in frames.items()}
    hit,free,bad,sources,points,_=_rays(new,views)
    ev.update(current_samples=int(hit.sum()),sources=[k for k,v in sources.items() if (hit&v).sum()>=3])
    if hit.sum()<max(4,len(hit)/3) or not _span(points[hit],new.unit):
        return reject('insufficient_visible_shape')
    # Persistent old support contradicts a moved identity, even if the
    # proposed destination has ideal geometry.
    if old.row['state']!='released':
        prior=_rays(old,views)[0]
        ev['old_support']=int(prior.sum())
        if prior.sum()>=max(4,len(prior)/3):
            return reject('old_surface_still_observed')
    # Reject when an alternate match in either direction is within the
    # normalized position/shape/appearance ambiguity margin.
    for uid,t in tracks.items():
        if uid in (old_id,new_id):continue
        reverse=_eligible(t,memory) and bool(t.row.get('aliases'))
        if reverse:
            rival=_pair(t,new,memory,arm)[0]
        elif _live(t,memory._step):
            rival=_pair(old,t,memory,arm)[0]
        else:continue
        if rival is not None and rival<=score+.10:
            ev.update(rival=uid,direction='reverse' if reverse else 'forward')
            return reject('non_unique_reacquisition')
    return _out(True,'unique_measured_candidate',mode,ev)


def shared_site(track, candidate, frames):
    """Is the newly selected point already measured on this patch?

    Registration and action authority must be separate. Smaller refits can
    bypass a shape matcher. Do not infer common identity merely from this
    veto, nor extend an arm reservation to an entire nearby bounding box.
    """
    from jsrua.memory.observations import anchor_pixel
    old=track.row
    scale=getattr(track,'unit',old.get('scale'))
    if not scale or not candidate.get('scale') or not frames:return False
    a=np.array(candidate['anchor'],float)
    color=np.array(candidate['color'],float)
    u=min(scale,candidate['scale'])
    if not np.isfinite(u) or u<=0:return False
    pts=getattr(track,'surface_samples',())
    xyz=[old['anchor']]
    cols=[old['color']]
    if pts and old['state']=='visible':
        xyz=np.vstack((xyz,pts[0]))
        cols=np.vstack((cols,pts[1]))
    nearby=np.flatnonzero(np.linalg.norm(np.asarray(xyz)-a,axis=1)<=1.5*u)
    if not len(nearby):return False
    names=set()
    for i in nearby:
        v=np.asarray(xyz[i])
        c=np.asarray(cols[i],float)
        if not (rgbd._similar(color,c) and rgbd._similar(c,color)):continue
        for name,f in frames.items():
            p=anchor_pixel(v,c,3*u,u,f)
            if p is None:continue
            q=anchor_pixel(a,color,3*u,u,f)
            if q is not None and p[1]['rc']==q[1]['rc']:
                names.add(name)
        if names:return True
    return False
