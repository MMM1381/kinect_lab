"""Optional known-radius cylinder diagnostic; never used to calibrate camera poses."""
from types import SimpleNamespace
import numpy as np
from scipy.optimize import least_squares


def circle(points,radius=None):
    xy=points[:,:2];z=points[:,2]
    # Side samples below the top; exclude cap/rim points from cylinder diagnosis.
    keep=(z>np.quantile(z,.15))&(z<np.quantile(z,.7));xy=xy[keep]
    a=np.c_[2*xy,np.ones(len(xy))];b=np.sum(xy**2,axis=1)
    beta=np.linalg.lstsq(a,b,rcond=None)[0];initial=np.r_[beta[:2],np.sqrt(max(beta[2]+sum(beta[:2]**2),1e-6))]
    def residual(v):return np.linalg.norm(xy-v[:2],axis=1)-v[2]
    if radius is not None:
        fit=least_squares(lambda v:np.linalg.norm(xy-v,axis=1)-radius,initial[:2],loss='soft_l1',f_scale=.001,max_nfev=100)
        result=SimpleNamespace(x=np.r_[fit.x,radius],jac=fit.jac)
    else:result=least_squares(residual,initial,loss='soft_l1',f_scale=.001,max_nfev=100)
    radius=result.x[2];jac=result.jac;sing=np.linalg.svd(jac,compute_uv=False)
    return {'center_xy_m':result.x[:2].tolist(),'radius_m':float(radius),
            'radial_rms_m':float(np.sqrt(np.mean(residual(result.x)**2))),
            'jacobian_condition':float(sing[0]/max(sing[-1],1e-12)),'samples':len(xy)}
