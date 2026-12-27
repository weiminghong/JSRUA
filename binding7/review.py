"""Review repeated attempts. A commanded release never establishes object identity."""
from math import dist, isfinite

def _xyz(p):
    return isinstance(p,(list,tuple)) and len(p)==3 and all(
        type(x) in (int,float) and isfinite(x) for x in p)

def _valid(row):
    if not isinstance(row,dict):
        return False
    r=row.get('scale_m')
    return (type(row.get('step')) is int and row['step'] >= 0
            and type(r) in (int,float) and isfinite(r) and r>0
            and _xyz(row.get('src')) and _xyz(row.get('dst'))
            and row.get('outcome') in ('inside','outside','unknown')
            and all(isinstance(row.get(k),str) for k in ('role','evidence','arm'))
            and bool(row['arm'].strip()))

def decide(history, *, done=False):
    """Evidence may motivate another look, not a claim the destination is wrong."""
    if done:
        return dict(branch='stop',reason='terminal')
    no=dict(branch='native',reason='insufficient_history')
    if not history or not _valid(history[-1]):
        return no
    b=history[-1]
    if b['outcome']=='inside':
        return dict(branch='native',reason='positive_report')
    seen=b['outcome']=='outside' and bool(b['evidence'].strip())
    first=dict(branch='inspect',reason='check_observed_displacement') if seen else no
    if len(history)<2 or not _valid(history[-2]):
        return first
    a=history[-2]
    if a['step']>=b['step']:
        return no
    if a.get('skip_next') or b.get('skip_next'):
        return first
    if a['outcome']=='inside' or a['role'].strip()!=b['role'].strip():
        return first
    err=dist(a['dst'],b['dst'])
    if err>a['scale_m']+b['scale_m']:
        return first
    # Entries inferred from commands require a similar source AND destination.
    if not b['role'].strip() and (a['arm']!=b['arm'] or
            dist(a['src'],b['src'])>a['scale_m']+b['scale_m']):
        return no
    strong=(seen and b['role'].strip() and a['evidence'].strip()
            and a['outcome']=='outside' and b['evidence'].casefold().split()!=a['evidence'].casefold().split())
    return dict(branch='reopen' if strong else 'inspect',
                reason='recheck_role_and_motion' if strong else 'repeated_site_unknown_outcome',
                steps=[a['step'],b['step']],shift_m=round(err,5),
                role=b['role'],identity_verified=False)

def _point(arm):
    return [float(z) for z in arm.tcp_pos]

class Transfers:
    """Observe per-hand open transitions, never infer grasp from closure."""
    def __init__(self):
        self.sources={}
        self.rows=[]
        self.last=None

    def observe(self,state):
        prev=self.last
        if prev is not None and state.step==prev.step:
            return []
        self.last=state
        if prev is None or state.step!=prev.step+1 or state.terminated or state.truncated:
            self.sources.clear()
            self.rows.clear()
            return []
        new=[]
        for hand in ('left','right'):
            a,b=prev.arm(hand),state.arm(hand)
            if not all(isfinite(z) for z in (a.gripper,b.gripper)):
                self.sources.pop(hand,None)
                continue
            if b.gripper<.5<=a.gripper:
                self.sources[hand]=(_point(b),state.step)
            if a.gripper<.5<=b.gripper and hand in self.sources:
                p,step=self.sources.pop(hand)
                dst=_point(b)
                extent=dist(b.tcp_pos,b.eef_pos)
                # One tool length is a coarse neighborhood, not an estimate
                # of object size or positional error. Exclude in-place pinches.
                if not (isfinite(extent) and extent>0 and dist(p,dst)>extent):
                    continue
                row=dict(step=state.step,arm=hand,src=p,dst=dst,scale_m=extent/2,
                         role='',outcome='unknown',evidence='',closed_at=step)
                if not _valid(row):
                    continue
                self.rows.append(row)
                new.append(row)
        return new

    def review(self,done=False):
        if done or not self.rows:
            return decide([],done=done)
        q=self.rows[-1]
        return decide([r for r in self.rows if r['arm']==q['arm']][-2:])
