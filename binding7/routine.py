import numpy as np
CAMERAS=('head','left_wrist','right_wrist')
ARMS=('left','right')
def arr(v):
 x=np.asarray(v,dtype=float)
 if x.shape!=(3,) or not np.isfinite(x).all():raise ValueError('finite xyz required')
 return x
def rotation(q):
 q=np.asarray(q,dtype=float);n=np.linalg.norm(q)
 if q.shape!=(4,) or not np.isfinite(n) or n==0:raise ValueError('bad orientation')
 w,x,y,z=q/n
 return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
    [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
    [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
