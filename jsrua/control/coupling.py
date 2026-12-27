"""After closure, recover local surface motion with no semantic/grasp permission."""
from copy import deepcopy
import numpy as np
from binding7 import carry6 as rgbd
from jsrua.memory.observations import _external, _patch, _REACH, _ARMS, _VALID, _validate


def _external_hit(mask,by,arm):
    v=np.zeros_like(mask)
    for cam,hit in by.items():
        if cam in ('head','left_wrist','right_wrist') and cam!=arm+'_wrist':v|=hit
    return mask&v


def _visible_checks(frames,arm,common,views,pred,color,u,center,p,b):
    """A patch can be concave or partially occluded at its median point.

    Return only current, external-view pixels on the observed material.
    The median describes the cloud, not an observable point on the surface.
    """
    out=[]
    for cam,seen in views.items():
        if cam==arm+'_wrist' or cam not in frames:continue
        frame=frames[cam]
        xyz,rgb=frame[:2]
        ids=np.flatnonzero(common&seen)
        if len(ids)<4:continue
        uv,z,scale=rgbd._project(pred[ids],frame)
        col,row=np.rint(uv).astype(int).T
        ii=np.flatnonzero((row>=0)&(row<len(xyz))&(col>=0)&(col<xyz.shape[1])&(z>0))
        if not len(ii):continue
        rc=row[ii],col[ii]
        actual=xyz[rc].astype(float)
        pu,d,_=rgbd._project(actual,frame)
        gap=d-z[ii]
        ok=np.isfinite(actual).all(1)&(d>0)&(abs(gap)<=3*np.maximum(u,scale[ii]))
        ok&=(np.abs(pu-np.c_[col[ii],row[ii]])<=1.5).all(1)
        ok&=rgbd._similar(rgb[rc].astype(float),color[ids[ii]])
        ok&=_external((actual-p)@b,arm,u)
        ix=np.flatnonzero(ok)
        if len(ix)==0:continue
        j=ix[np.linalg.norm(actual[ix]-center,axis=1).argmin()]
        out.append(dict(camera=cam,rc=[int(row[ii[j]]),int(col[ii[j]])],
                        depth_gap_mm=round(float(gap[j])*1000,1),xyz=actual[j].tolist(),
                        tolerance_mm=float(3000*max(u,scale[ii[j]]))))
    return sorted(out,key=lambda row:abs(row['depth_gap_mm']))[:2]


def _copy(frames):
    return {k:tuple(a.copy() for a in f) for k,f in frames.items()}


def _support(x,mask,u):
    return bool(mask.sum()>=4 and rgbd._span(x[mask],u))


class Observer:
    """Bounded memory, one set of non-authorizing hypotheses per hand."""
    def __init__(self):
        self._step=-1
        self._grips={}
        self._prev=None
        self._cycles={}
        self._closed=False

    def observe(self,st,frames):
        i=st.step
        if i<=self._step:raise ValueError('expected a new observation')
        if self._closed:raise ValueError('observer ended')
        if i!=self._step+1:
            self._cycles.clear()
            self._grips.clear()
            self._prev=None
        self._step=i
        if st.terminated or st.truncated:
            self._cycles.clear()
            self._prev=None
            self._closed=True
            return
        hands={k:rgbd._hand(st,k) for k in _ARMS}
        current=_copy(frames)
        for arm,(p,b,g) in hands.items():
            previous=self._grips.get(arm)
            if g>=.5 or previous is None or not frames:
                self._cycles.pop(arm,None)
            elif previous>=.5 and self._prev:
                self._cycles[arm]=dict(open=self._prev,closed=current,index=i,items={},probe_pose=p.copy())
            elif g>previous+1.e-4:
                self._cycles.pop(arm,None)
            else:
                cycle=self._cycles.get(arm)
                if not cycle:continue
                opposite=hands[_ARMS[1-_ARMS.index(arm)]][0]
                for w in cycle['items'].values():
                    self._assess(arm,w,p,b,opposite,frames,cycle)
        self._grips={a:v[2] for a,v in hands.items()}
        self._prev=current

    def suggest(self,st,frames,arm):
        """Find a remeasurement on a newly occupied, exposed patch.

        Search only external views after actual wrist displacement, near a
        closed hand. No semantic colours, privileged masks or known tasks.
        An empty prior ray suggests an inspection, not ownership of the patch.
        """
        cycle=self._cycles.get(arm)
        if not cycle or self._step!=st.step or cycle['index']>=st.step:return
        if any(not w.get('retired') for w in cycle['items'].values()):return
        p,b,g=rgbd._hand(st,arm)
        other=rgbd._hand(st,_ARMS[1-_ARMS.index(arm)])[0]
        if g>=.5 or np.linalg.norm(other-p)<2*_REACH:return
        if np.linalg.norm(p-cycle['probe_pose'])<=_REACH/2:return
        cycle['probe_pose']=p.copy()
        import cv2
        candidates=[]
        for cam,f in frames.items():
            if cam==arm+'_wrist':continue
            xyz,rgb,K,E=f
            row,col=np.where(np.isfinite(xyz).all(2)&np.any(xyz!=0,axis=2)
                          &(np.linalg.norm(xyz-p,axis=2)<_REACH))
            if len(row)<4:continue
            x=xyz[row,col].astype(float)
            uv,z,unit=rgbd._project(x,f)
            scale=float(np.median(unit))
            if not np.isfinite(scale) or scale<=0:continue
            ok=_external((x-p)@b,arm,scale)
            ok&=(z>0)&(abs(uv[:,0]-col)<=1.5)&(abs(uv[:,1]-row)<=1.5)
            if ok.sum()<4:continue
            ix=np.where(ok)[0]
            colors=rgb[row[ix],col[ix]].astype(float)
            valid=np.ones(len(ix),bool)
            for old in (cycle['closed'],cycle['open']):
                fixed,vacant,bad,_=rgbd._rays(x[ix],colors,scale,old)
                valid&=vacant&~fixed&~bad
            ix=ix[valid]
            if len(ix)<4:continue
            mask=np.zeros(xyz.shape[:2],np.uint8)
            mask[row[ix],col[ix]]=1
            # The interior of a new patch is less sensitive to mixed pixels.
            distance=cv2.distanceTransform(np.pad(mask,1),cv2.DIST_L2,5)[1:-1,1:-1]
            r,c=np.unravel_index(distance.argmax(),mask.shape)
            if distance[r,c]<=1.:continue
            candidates.append(dict(camera=cam,rc=[int(r),int(c)],step=int(st.step),
                                   arm=arm,clearance_m=float(distance[r,c]*scale)))
        return max(candidates,key=lambda z:z['clearance_m'],default=None)

    def offer(self,st,frames,uid,obj):
        if not uid or not obj or self._closed or st.step!=self._step:return
        if obj.get('status') not in _VALID or not obj.get('mesh'):return
        if _validate(obj,frames) is None:return
        c=np.asarray(obj['center'])
        hands={a:rgbd._hand(st,a) for a in _ARMS}
        arms=[a for a,(p,_,_) in hands.items() if np.linalg.norm(c-p)<_REACH]
        if len(arms)!=1:return
        a=arms[0]
        cycle=self._cycles.get(a)
        if not cycle or uid in cycle['items'] or cycle['index']>=st.step:return
        p,b,g=hands[a]
        if g>=.5 or not frames or obj['camera'] not in frames:return
        u,x,colors=_patch(obj,frames,obj.get('mesh'))
        if len(x)<4:return
        local=(x-p)@b
        external=_external(local,a,u)
        hit,empty,bad,by=rgbd._rays(x,colors,u,frames)
        valid=_external_hit(external&hit&~empty&~bad,by,a)
        for f in (cycle['open'],cycle['closed']):
            obs,vacant,conflict,_=rgbd._rays(x,colors,u,f)
            valid&=vacant&~obs&~conflict
        if not _support(x,valid,u) or valid.sum()<=len(x)/2:return
        cycle['items'][uid]=dict(source_step=int(st.step),source_camera=obj['camera'],
            x=x[valid],local=local[valid],color=colors[valid],unit=u,origin=p.copy(),
            prior=None,report=dict(arm=a,id=uid,state='candidate',source_step=int(st.step),
            source_camera=obj['camera'],observed_step=int(st.step),reason='need separate observed motions',
            evidence=dict(samples=len(x),initial_free=int(valid.sum()),finger_excluded=int((~external).sum()))))

    def _assess(self,arm,w,p,b,other,frames,cycle):
        r=w['report']
        prior=w['prior']
        if w.get('retired'):return
        r.update(observed_step=int(self._step),state='unknown',reason='insufficient new motion')
        for k in ('center','offset','samples_used','check'):r.pop(k,None)
        x,u,c=w['x'],w['unit'],w['color']
        y=w['local']@b.T+p
        def retire(why):
            w.update(retired=True,prior=None)
            r.update(state='unknown',reason=why)
        if np.linalg.norm(p-other)<2*_REACH or np.min(np.linalg.norm(y-other,axis=1))<_REACH:
            return retire('competing hand')
        shift=float(np.median(np.linalg.norm(y-x,axis=1)))
        fixed,empty,err,_=rgbd._rays(x,c,u,frames)
        hit,gone,bad,views,measured,conflict=rgbd._rays(y,c,u,frames,measure=True)
        valid=_external_hit(hit&~bad&~gone&empty&~err&~fixed,views,arm)
        valid&=_external((measured-p)@b,arm,u)
        count=int(valid.sum())
        r['evidence']=dict(samples=len(x),motion_m=shift,original_empty=int(empty.sum()),
            fixed=int(fixed.sum()),match=int(hit.sum()),disagreement=int(conflict.sum()),
            valid=count,views=[k for k,v in views.items() if (valid&v).sum()>=4])
        if shift<=6*u:
            w['prior']=None
            return
        if fixed.sum()>len(x)/2:return retire('surface remains at previous site')
        if (gone|bad).sum()>len(x)/2:return retire('predicted surface contradicted')
        if (count<=len(x)/2 or not _support(measured,valid,u) or
                not _support(x,valid,u) or conflict[valid].any()):
            w['prior']=None
            r['reason']='insufficient common external witnesses'
            return
        residual=np.linalg.norm(measured[valid]-y[valid],axis=1)
        if np.median(residual)>3*u:return retire('observed position mismatch')
        r.update(state='candidate',reason='need separate observed motions')
        if prior is None:
            w['prior']=(y.copy(),valid.copy(),int(self._step))
            return
        common=prior[1]&valid
        if not _support(x,common,u) or common.sum()<=len(x)/2:return
        if np.median(np.linalg.norm(y[common]-prior[0][common],axis=1))<=3*u:return
        # Reject the previous hypothesis if the former material is also present.
        anchor=prior[0][common]
        prev,free,dispute,_=rgbd._rays(anchor,c[common],u,frames)
        if prev.sum()>len(anchor)/2:return retire('two competing occupied sites')
        if not _support(anchor,free&~prev&~dispute,u) or free.sum()<=len(anchor)/2:return
        center=np.median(measured[common],axis=0)
        # The last accepted position becomes the next rival; once an item
        # moves, a similar object at the prior site must not inherit its track.
        w['prior']=(y.copy(),valid.copy(),int(self._step))
        r['evidence'].update(prior_step=prior[2],prior_free=int(free.sum()))
        r.update(state='co_moving',reason='partial surface moved with hand, object identity unresolved',
                 center=center.tolist(),offset=(center-p).tolist(),samples_used=int(common.sum()),
                 check=_visible_checks(frames,arm,common,views,y,c,u,center,p,b))

    def report(self,arm):
        if arm not in _ARMS:raise ValueError('arm')
        records=[w['report'] for w in self._cycles.get(arm,{}).get('items',{}).values()]
        if not records:return None
        live=[r for r in records if r['state']!='unknown']
        r=deepcopy((live or records)[-1])
        if len(live)>1:
            r.update(state='unknown',reason='multiple candidate surfaces',
                     alternatives=[dict(id=v['id'],source_step=v['source_step']) for v in live],id=None)
            for k in ('center','offset','samples_used','check'):r.pop(k,None)
        return r
