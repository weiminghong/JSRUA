"""Bounded multi-camera survey per measured entity. No contact or motion authority.

Follow WorldRUA's distinction between stale, occluded and contradicted returns.
Only the existing measured registry can own a target or move an attachment.
A new surface enriches inspection on that UID, never the collision exemptions.
"""
from copy import deepcopy
import numpy as np
from scipy.spatial import cKDTree
import jsrua.memory.observations as memory9
from binding7 import carry6 as rgbd


def _empty(uid,step,row,why):
    return dict(uid=uid,step=step,version=row.get('version'),state=row.get('state','unknown'),
                support='uncertain',views=[],samples=0,stereo_samples=0,center_m=None,span_m=None,
                point_m=None,point_paired=False,surface_rc={},normal=None,axis=None,patches=[],
                missing=[why,'contact'],contact_authorized=False)


def _vec(x):
    return np.round(np.asarray(x,float),7).tolist()


def _public(m,x,unit):
    keep=np.ones(len(x),bool)
    for arm in ('left','right'):
        tcp,R,_=rgbd._hand(m.st,arm)
        local=(x-tcp)@R
        keep &= memory9._external(local,arm,unit)
    return keep


def _patch(m,frames,src):
    x,c,u,cam,step=src
    h,free,bad,refs,xyz,_=rgbd._rays(x,c,u,frames,measure=True)
    keep=h&~free&~bad
    keep[keep]=_public(m,xyz[keep],u)
    paired=np.zeros(len(x),bool)
    for a in refs:
        for b in refs:
            if a<b and np.linalg.norm(memory9._eye(frames[a])-memory9._eye(frames[b]))>4*u:
                paired|=refs[a]&refs[b]
    p=xyz[keep]
    good=rgbd._span(p,u)
    views=sorted(k for k in refs if np.count_nonzero(refs[k]&keep)>=3)
    active=good and bool(views)
    status='supported' if active else ('refuted' if free.sum()>len(x)/2 else 'uncertain')
    summary=dict(source=cam,step=step,support=status,samples=len(p),views=views,
                 stereo_samples=int((keep&paired).sum()),free=int(free.sum()),conflict=int(bad.sum()))
    return summary,(p,c[keep],paired[keep],np.full(len(p),u)) if active else None


def _fused(parts):
    xyz,c,pair,u=[np.concatenate(a) for a in zip(*parts)]
    # Keep the best resolved independent measurement per optical-pitch cell.
    keys=np.floor(xyz/u.min()).astype(np.int64)
    order=np.lexsort((u,~pair,*keys.T))
    ids=order[np.r_[True,np.any(np.diff(keys[order],axis=0),axis=1)]]
    return xyz[ids],c[ids],pair[ids],u[ids]


def _uncontested(m,uid,x,u):
    """Never propose refocusing an arm onto a sample claimed by a different track."""
    mask=np.ones(len(x),bool)
    for k,t in m.mem._tracks.items():
        if k==uid or t.row['state'] in ('contradicted','released'):continue
        # Moving predictions must not claim old pixels at the pick site.
        if t.row['state']=='held' or t.contact:continue
        pts=t.surface_samples[0] if t.surface_samples else t.xyz
        if not len(pts):continue
        gate=3*np.maximum(t.unit,u)
        if np.any(pts.min(0)>x.max(0)+gate.max()) or np.any(x.min(0)>pts.max(0)+gate.max()):continue
        mask &= cKDTree(pts).query(x)[0]>gate
    return mask


def _representative(m,uid,frames,cloud,center):
    """Current pixels, stricter than patch support. Never publish a projected-only site."""
    from jsrua.scene.compiler import center_free
    x,c,paired,units=cloud
    order=np.lexsort((np.linalg.norm(x-center,axis=1),~paired))
    best=None
    for i in order[:32]:
        pt,unit=x[i],units[i]
        if any(center_free(pt,unit,f) for f in frames.values()):continue
        hits={}
        hit,free,bad,refs=rgbd._rays(pt[None],c[i:i+1],unit,frames)
        if not hit[0] or free[0] or bad[0]:continue
        for k,f in frames.items():
            if not refs[k][0]:continue
            obs=memory9.anchor_pixel(pt,c[i],3*unit,unit,f)
            if obs is None:continue
            xyz,record=obs
            rc=record['rc']
            if memory9._visual_hit(m.st,f,rc,unit,True):continue
            if not _public(m,xyz[None],unit)[0]:continue
            if not _uncontested(m,uid,xyz[None],np.array([unit]))[0]:continue
            hits[k]=(rc,xyz)
        for a in sorted(hits):
            for b in sorted(hits):
                if (a<b and np.linalg.norm(memory9._eye(frames[a])-memory9._eye(frames[b]))>4*unit
                    and np.linalg.norm(hits[a][1]-hits[b][1])<=3*unit):
                    return dict(point_m=_vec(hits[a][1]),surface_rc={k:hits[k][0] for k in (a,b)},point_paired=True)
        if hits and best is None:
            a=min(hits)
            best=dict(point_m=_vec(hits[a][1]),surface_rc={a:hits[a][0]})
    return best or {}


def _survey(m,uid,t,entry,frames):
    entry.pop('inspection_points',None)
    r=t.row
    step=m.st.step
    out=_empty(uid,step,r,'no_current_surface')
    if t.ambiguous:
        out['missing'][0]='ambiguous'
        return out
    if r['state'] in ('held','released','pending','contradicted') or t.contact:
        entry['extra'].clear()
        out['missing'][0]='free_object_pose'
        if r['state']=='contradicted' and r.get('reason')=='observed_free_space':
            out['support']='refuted'
        if r['state']=='held' and r.get('arm') and r.get('center') is not None:
            out['carried']=dict(arm=r['arm'],predicted_center_m=_vec(r['center']),
                                measured_follow=bool(r.get('measured')),source='hand_transform')
        return out
    if r.get('state')!='visible' or r.get('last_seen')!=step:
        out['missing'][0]=r.get('reason','not_visible')
        return out
    x,c=t.surface_samples or (t.xyz,t.colors)
    sources=[(x,c,t.unit,r.get('camera'),t.initial_step)]
    sources.extend(entry['extra'].values())
    parts=[]
    for src in sources:
        summary,part=_patch(m,frames,src)
        out['patches'].append(summary)
        if part is not None:parts.append(part)
        if summary['support']=='refuted':entry['extra'].pop(src[3],None)
    if not parts:return out
    cloud=_fused(parts)
    x,c,pairs,u=cloud
    keep=_uncontested(m,uid,x,u)
    if not rgbd._span(x[keep],u.min()):
        out['missing'][0]='ambiguous_ownership'
        return out
    cloud=x,c,pairs,u=x[keep],c[keep],pairs[keep],u[keep]
    if entry['extra']:
        entry['inspection_points']=x.copy()
    center=np.median(x,axis=0)
    _,values,axes=np.linalg.svd(x-x.mean(0),full_matrices=False)
    normal=axes[-1]
    views=sorted(set(k for p in out['patches'] if p['support']=='supported' for k in p['views']))
    if normal@(memory9._eye(frames[views[0]])-center)<0:normal=-normal
    out.update(support='supported',samples=len(x),stereo_samples=int(pairs.sum()),views=views,
              center_m=_vec(center),span_m=_vec(np.ptp(x,axis=0)),missing=['hidden_extent','contact'],
              axis=_vec(axes[0]) if values[0]>1.1*values[1] else None,
              normal=_vec(normal) if values[1]>1.5*values[2] else None)
    out.update(_representative(m,uid,frames,cloud,center))
    if not out['point_paired']:out['missing'].append('paired_site')
    return out


def _valid(m):
    return (m.st.step==m.mem._step and m.frames and not m.mem._ended
            and not m.st.terminated and not m.st.truncated)


def _signature(t):
    return (t.initial_step,t.row.get('camera'),tuple(t.row['anchor']),t.unit)


def _token(m,t,key):
    return (m.st.step,t.row['version'],t.row['state'],t.ambiguous,bool(t.contact),
            tuple((k,o.row['version'],o.row['state'],bool(o.contact)) for k,o in m.mem._tracks.items()),
            tuple(tuple(np.r_[p,R.ravel(),g]) for p,R,g in
                  (rgbd._hand(m.st,arm) for arm in ('left','right'))),key)


def _sync_one(m,uid,key=None):
    from jsrua.scene.compiler import _frame_key
    t=m.mem._tracks[uid]
    reg=vars(m).setdefault('_surfaces',{})
    sig=_signature(t)
    token=_token(m,t,key or _frame_key(m.frames))
    if uid not in reg or reg[uid]['signature']!=sig:
        reg[uid]=dict(signature=sig,extra={})
    entry=reg[uid]
    if entry.get('token')!=token:
        frames={k:rgbd._frame(f) for k,f in m.frames.items()}
        entry['summary']=_survey(m,uid,t,entry,frames)
        entry['token']=token
    return entry


def sync(m):
    """Call after each measured action and atomic edit. Repeating a call adds no evidence."""
    if not _valid(m):return
    from jsrua.scene.compiler import _frame_key
    key=_frame_key(m.frames)
    for uid in sorted(set(m.labels.values())):
        if uid in m.mem._tracks:_sync_one(m,uid,key)


def describe(m,name):
    uid=m.labels.get(name)
    t=m.mem._tracks.get(uid)
    if not t or not _valid(m) or t.row.get('step')!=m.st.step:
        return _empty(uid,m.st.step,{} if not t else t.row,'unknown_or_expired')
    return deepcopy(_sync_one(m,uid)['summary'])


def inspection_points(m,uid,base):
    """Current, uncontested supplemental geometry for open viewpoint search only."""
    if (not len(base) or not _valid(m) or getattr(m,'_measurement_step',m.st.step)!=m.st.step
            or not getattr(m,'_surfaces',{}).get(uid,{}).get('extra')):
        return base
    entry=_sync_one(m,uid)
    pts=entry.get('inspection_points')
    if pts is None or entry['summary']['support']!='supported':
        return base
    return np.unique(np.vstack((base,pts)),axis=0)

def _bridge(a,b,frames,unit):
    """A continuous measured strip joins two different sites in at least one view.
    A bridge is only a survey hypothesis, not proof of common semantic identity.
    """
    steps=max(3,int(np.ceil(np.linalg.norm(a-b)/unit))+1)
    if steps>1024:return False
    line=np.linspace(a,b,steps)
    for f in frames.values():
        uv,z,pitch=rgbd._project(line,f)
        if not np.all(rgbd.visible(z,0)):continue
        c,r=np.rint(uv).astype(int).T
        if np.any((c<0)|(r<0)|(r>=len(f[0]))|(c>=f[0].shape[1])):continue
        measured=f[0][r,c]
        if np.all(np.linalg.norm(measured-line,axis=1)<=3*np.maximum(unit,pitch)):return True
    return False


def offer(m,name,obj):
    """Attach a separate survey patch if both object->patch and patch->object agree.
    This never changes a measured contact site, the track's extent or its identity.
    """
    s=getattr(m,'interface',None)
    if not s or len(s._draft)!=1 or name not in s._draft or name not in s._live:return
    draft=s._draft[name]
    uid=m.labels.get(name)
    t=m.mem._tracks.get(uid)
    if (not t or not _valid(m) or draft.get('step')!=m.st.step or draft.get('shape')!='surface'
            or s._live[name].get('role')!='object' or draft.get('role')!='object'
            or draft.get('parent') or draft.get('require_uid') not in (None,uid)
            or name in s._unresolved or t.contact or t.ambiguous or t.row.get('arm')
            or t.row.get('last_seen')!=m.st.step or t.row.get('state')!='visible'
            or t.row['camera']==obj.get('camera') or not obj.get('mesh')
            or getattr(m,'_measurement_step',m.st.step)!=m.st.step
            or any(m.mem.held(a) or m.st.arm(a).gripper<.5 for a in ('left','right'))
            or obj.get('status')!='corroborated' or not t.surface_samples
            or draft.get('views',{}).get(obj['camera'])!=obj['rc']
            or draft.get('arm') not in (None,m.intent.get(name,{}).get('arm'))
            or m.mem._pending or m.mem._watch
            or any(getattr(m,k,None) for k in ('_pinch','_await_touch','_close_issues',
                                              'commitments','lines','_unconfirmed_loads'))):return
    frames={k:rgbd._frame(f) for k,f in m.frames.items()}
    v=memory9._validate(obj,frames)
    if not v or not v.get('scale'):return
    p=np.asarray(v['anchor'])
    old=np.asarray(t.row['anchor'])
    if np.linalg.norm(old-p)<=min(t.row['sigma'],v['sigma']):return
    unit=max(t.unit,v['scale'])
    if not np.all(np.abs(p-t.row['center'])<=np.asarray(t.row['size'])/2+3*unit):return
    dense=[]
    pitch,_,_=memory9._patch(v,frames,obj['mesh'],dense=dense)
    if not dense:return
    fresh=(dense[0],dense[1],pitch,v['camera'],m.st.step)
    _,new=_patch(m,frames,fresh)
    if new is None or np.count_nonzero(new[2])<3:return
    if not any(k!=v['camera'] and np.linalg.norm(
          memory9._eye(frames[k])-memory9._eye(frames[v['camera']]))>4*unit for k in frames):return
    b=new[0]
    if np.min(np.linalg.norm(b-p,axis=1))>3*pitch:return
    if not _bridge(old,p,frames,unit):return
    if not _public(m,p[None],pitch)[0] or memory9._visual_hit(
            m.st,frames[v['camera']],v['rc'],pitch,True):return
    # Both surfaces must occupy a common area at the coarser optical pitch.
    # A distinct nearby entity can veto an association but never inherit the name.
    tree=cKDTree(b)
    for key,other in m.mem._tracks.items():
        if other.row['state'] in ('released','contradicted'):continue
        oc=other.surface_samples or (other.xyz,other.colors)
        a=oc[0]
        tol=3*max(pitch,other.unit)
        if key!=uid:
            if np.min(np.linalg.norm(a-p,axis=1))<=tol or (tree.query(a)[0]<=tol).sum()>=3:return
            continue
        _,prior=_patch(m,frames,(*oc,other.unit,other.row['camera'],other.initial_step))
        if prior is None:return
        a=prior[0]
        # Independently projected centre-to-cell radii add, bounded by both pitches.
        tol=3*(pitch+other.unit)
        left=a[tree.query(a)[0]<=tol]
        right=b[cKDTree(a).query(b)[0]<=tol]
        if not (rgbd._span(left,unit) and rgbd._span(right,unit)):return
    entry=_sync_one(m,uid)
    entry['extra'][v['camera']]=fresh
    entry.pop('token',None)
    _sync_one(m,uid)
    draft['_survey_only']=(uid,t.row['version'],m.st.step)
    return uid
