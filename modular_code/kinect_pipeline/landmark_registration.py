"""Experimental rigid correction from identified physical RGB-D landmarks."""
import numpy as np
from scipy.spatial.transform import Rotation
from .transforms import RigidTransform,fit_rigid


def fit_landmarks(source,target,center,seed=0):
    source=np.asarray(source,float);target=np.asarray(target,float);center=np.asarray(center,float)
    identity=RigidTransform(np.eye(3),np.zeros(3))
    report={'method':'RGB-D physical landmark RANSAC','applied':False,'matches':len(source),'physical_accuracy_verified':False}
    if source.shape!=target.shape or source.ndim!=2 or source.shape[1]!=3 or not np.isfinite(source).all() or not np.isfinite(target).all():raise ValueError('Invalid landmark arrays')
    if len(source)<18:report['reason']='fewer than 18 depth-supported landmark matches';return identity,report
    held=np.arange(len(source))%3==0;train=~held;rng=np.random.default_rng(seed);best=None
    ids=np.flatnonzero(train)
    for _ in range(2000):
        selection=rng.choice(ids,3,replace=False)
        try:transform=fit_rigid(source[selection],target[selection])
        except ValueError:continue
        shift=np.linalg.norm(transform.apply(center)-center);angle=np.rad2deg(Rotation.from_matrix(transform.R).magnitude())
        if shift>.03 or angle>3:continue
        error=np.linalg.norm(transform.apply(source)-target,axis=1)
        keep=train&(error<.008)
        if best is None or keep.sum()>best[0]:best=(int(keep.sum()),keep)
    if best is None or best[0]<12:report['reason']='insufficient consistent bounded physical landmarks';return identity,report
    transform=fit_rigid(source[best[1]],target[best[1]])
    spread=np.linalg.svd(source[best[1]]-np.mean(source[best[1]],axis=0),compute_uv=False)/np.sqrt(best[0])
    if spread[1]<.015:report['reason']='landmarks have insufficient spatial spread';return identity,report
    before=np.linalg.norm(source[held]-target[held],axis=1);after=np.linalg.norm(transform.apply(source[held])-target[held],axis=1)
    report.update(train_inliers=best[0],held_samples=int(held.sum()),held_rms_before_m=float(np.sqrt(np.mean(before**2))),held_rms_after_m=float(np.sqrt(np.mean(after**2))),held_p95_after_m=float(np.percentile(after,95)),correction=transform.to_dict())
    # Unmatched held observations are retained: descriptor outliers cannot simply
    # be dropped during validation. Real data may need reviewed correspondences.
    if report['held_p95_after_m']>.01 or report['held_rms_after_m']>report['held_rms_before_m']*.95:
        report['reason']='held physical landmark matches failed validation';return identity,report
    if np.linalg.norm(transform.apply(center)-center)>.03 or np.rad2deg(Rotation.from_matrix(transform.R).magnitude())>3:
        report['reason']='refitted correction exceeds bounds';return identity,report
    report.update(applied=True,reason='shared physical landmarks passed bounded fit and held checks')
    return transform,report
