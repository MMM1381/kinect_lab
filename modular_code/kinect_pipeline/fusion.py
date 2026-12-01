"""Merge independently positioned robot-frame clouds; no implicit ICP drift."""
import numpy as np
from scipy.spatial import cKDTree

def overlap_report(a, b, tolerance=.005, search_radius=.03):
    if len(a)==0 or len(b)==0:
        raise ValueError('Cannot compare empty clouds')
    # Deterministic sample for reporting; all points are used in voxel fusion.
    sample=a[::max(1,len(a)//20000)]
    distance,_=cKDTree(b).query(sample,workers=1)
    overlap=distance<search_radius
    return {'sample_count':len(sample), 'overlap_fraction':float(overlap.mean()),
            'overlap_samples':int(overlap.sum()), 'search_radius_m':search_radius,
            'median_distance_m':float(np.median(distance[overlap])) if overlap.any() else None,
            'rms_distance_m':float(np.sqrt(np.mean(distance[overlap]**2))) if overlap.any() else None,
            'p95_distance_m':float(np.percentile(distance[overlap],95)) if overlap.any() else None,
            'fraction_within_5mm_in_overlap':float((distance[overlap]<tolerance).mean()) if overlap.any() else None,
            'note':'Nearest-neighbor overlap is a geometric diagnostic, not ground-truth accuracy.'}

def voxel_merge(point_sets, color_sets, voxel_m=.003, min_views=1):
    if not np.isfinite(voxel_m) or voxel_m<=0 or not 1<=min_views<=len(point_sets):
        raise ValueError('Invalid voxel size or independent-view count')
    points=np.vstack(point_sets);colors=np.vstack(color_sets)
    if not np.isfinite(points).all():raise ValueError('Nonfinite fusion input')
    views=np.concatenate([np.full(len(p),i,int) for i,p in enumerate(point_sets)])
    keys=np.floor(points/voxel_m).astype(np.int64)
    _,inverse=np.unique(keys,axis=0,return_inverse=True)
    groups=int(inverse.max())+1
    pairs=np.unique(np.column_stack((inverse,views)),axis=0)
    support=np.bincount(pairs[:,0],minlength=groups)
    # Keep an ACTUAL measured representative, closest to the voxel mean.
    # Do not smooth away disagreement or blend foreground and background.
    count=np.bincount(inverse,minlength=groups)
    centers=np.column_stack([np.bincount(inverse,weights=points[:,j],minlength=groups)/count for j in range(3)])
    distance=np.linalg.norm(points-centers[inverse],axis=1)
    order=np.lexsort((distance,inverse))
    chosen=order[np.r_[True,np.diff(inverse[order])!=0]]
    chosen=chosen[support[inverse[chosen]]>=min_views]
    return points[chosen],colors[chosen],support[inverse[chosen]],views[chosen]
