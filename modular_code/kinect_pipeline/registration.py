"""Bounded scene alignment after robot calibration; never scale or warp surfaces."""
from dataclasses import dataclass,asdict
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial import ConvexHull,Delaunay,QhullError
from scipy.spatial.transform import Rotation
from .transforms import RigidTransform


@dataclass(frozen=True)
class RegistrationConfig:
    voxel_m:float=.004
    correspondence_m:float=.04
    max_translation_m:float=.05
    max_rotation_deg:float=5.
    workspace_radius_m:float=.45
    max_iterations:int=45
    min_correspondences:int=250

    def __post_init__(self):
        values=(self.voxel_m,self.correspondence_m,self.max_translation_m,
                self.max_rotation_deg,self.workspace_radius_m)
        if not all(np.isfinite(x) and x>0 for x in values):
            raise ValueError('Registration distances and angles must be positive and finite')
        if self.max_iterations<1 or self.min_correspondences<30:
            raise ValueError('Invalid registration iteration or correspondence count')


def sample(points,colors,voxel):
    keys=np.floor(points/voxel).astype(np.int64)
    _,index=np.unique(keys,axis=0,return_index=True)
    return points[index].astype(float),colors[index].astype(float)/255


def normals(points):
    tree=cKDTree(points)
    distance,index=tree.query(points,k=min(20,len(points)),workers=1)
    neighborhoods=points[index]
    centered=neighborhoods-neighborhoods.mean(1)[:,None]
    values,vectors=np.linalg.eigh(np.einsum('nki,nkj->nij',centered,centered)/index.shape[1])
    normal=vectors[:,:,0]
    valid=(distance[:,-1]<.035)&(values[:,1]>1e-6)&(values[:,0]<.2*values[:,1])
    return normal,valid


def tabletop_features(points,colors):
    """Find a dominant near-horizontal support and measured surfaces above it.

    Scene geometry only: no object names, masks, or known object dimensions.
    Curtains/remote geometry outside the observed support hull are excluded.
    """
    edges=np.arange(points[:,2].min(),points[:,2].max()+.003,.003)
    if len(edges)<3:return None
    count,_=np.histogram(points[:,2],edges)
    z=edges[np.argmax(count)]+.0015
    candidates=points[np.abs(points[:,2]-z)<.02]
    if len(candidates)<300:return None
    rng=np.random.default_rng(0);best=None
    for _ in range(100):
        tri=candidates[rng.choice(len(candidates),3,replace=False)]
        n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);length=np.linalg.norm(n)
        if length<1e-8:continue
        n/=length
        if abs(n[2])<.9:continue
        n*=np.sign(n[2]);d=n@tri[0];inlier=np.abs(points@n-d)<.006
        if best is None or inlier.sum()>best[0]:best=(int(inlier.sum()),n,d,inlier)
    if best is None or best[0]<300:return None
    support=points[best[3]];center=np.mean(support,axis=0)
    _,_,vt=np.linalg.svd(support-center,full_matrices=False);n=vt[-1];n*=np.sign(n[2]);d=n@center
    try:
        hull=ConvexHull(support[:,:2]);polygon=Delaunay(support[hull.vertices,:2])
    except QhullError:return None
    height=points@n-d
    inside=polygon.find_simplex(points[:,:2])>=0
    # Interior hull and adaptive support-color contrast remove small cloth
    # creases from registration features; they remain in the exported cloud.
    margin=-np.max(points[:,:2]@hull.equations[:,:2].T+hull.equations[:,2],axis=1)
    support_color=np.median(colors[np.abs(points@n-d)<.006],axis=0)
    contrast=np.linalg.norm(colors-support_color,axis=1)
    feature=inside&(margin>.025)&(height>.015)&(height<.25)&((contrast>.18)|(height>.045))
    workspace=inside&(height>-.012)&(height<.25)
    return feature,workspace,{'normal':n.tolist(),'offset_m':float(d),'support_samples':len(support),'feature_samples':int(feature.sum())}


def validation(source,target,source_colors,target_colors,normal,normal_valid,config):
    distance,index=cKDTree(target).query(source,workers=1)
    color=np.linalg.norm(source_colors-target_colors[index],axis=1)
    keep=(distance<config.correspondence_m)&(color<.45)&normal_valid[index]
    signed=np.sum((source-target[index])*normal[index],axis=1)
    selected=np.abs(signed[keep])
    # Clip losses over ALL validation samples, including unmatched samples;
    # correspondence disappearance cannot manufacture an improvement.
    loss=np.full(len(source),.015)
    loss[keep]=np.minimum(selected,.015)
    return {'samples':len(source),'matched':int(keep.sum()),'matched_fraction':float(keep.mean()),
            'plane_median_m':float(np.median(selected)) if len(selected) else None,
            'plane_rms_m':float(np.sqrt(np.mean(selected**2))) if len(selected) else None,
            'clipped_plane_rms_m':float(np.sqrt(np.mean(loss**2)))}


def align_pair(source,target,source_colors,target_colors,center=None,config=RegistrationConfig()):
    """Reference remains fixed. Reject weak geometry, large moves or validation loss."""
    identity=RigidTransform(np.eye(3),np.zeros(3))
    report={'method':'bounded tabletop ICP with foreground constraints and calibrated-yaw prior',
            'config':asdict(config),'applied':False,'physical_accuracy_verified':False,
            'assumptions':'Static scene; horizontal support; objects extend in robot +Z above support; overlap with reference view 0',
            'validation_scope':'Held-out source spatial patches; not independent physical measurements'}
    source=np.asarray(source,float);target=np.asarray(target,float)
    if (source.ndim!=2 or source.shape[1]!=3 or target.ndim!=2 or target.shape[1]!=3
        or not np.isfinite(source).all() or not np.isfinite(target).all()):raise ValueError('Invalid registration points')
    if np.shape(source_colors)!=source.shape or np.shape(target_colors)!=target.shape:raise ValueError('Registration RGB shape mismatch')
    if not len(source) or not len(target):
        report['reason']='empty view';return identity,report
    if center is None:center=np.median(np.vstack((source,target)),axis=0)
    center=np.asarray(center,float)
    if center.shape!=(3,) or not np.isfinite(center).all():raise ValueError("Invalid workspace center")
    if (not np.isfinite(source_colors).all() or not np.isfinite(target_colors).all()
        or np.any(np.asarray(source_colors)<0) or np.any(np.asarray(source_colors)>255)
        or np.any(np.asarray(target_colors)<0) or np.any(np.asarray(target_colors)>255)):
        raise ValueError("RGB must be finite values in 0..255")
    src_mask=np.linalg.norm(source-center,axis=1)<config.workspace_radius_m
    dst_mask=np.linalg.norm(target-center,axis=1)<config.workspace_radius_m
    src,cs=sample(source[src_mask],np.asarray(source_colors)[src_mask],config.voxel_m)
    dst,ct=sample(target[dst_mask],np.asarray(target_colors)[dst_mask],config.voxel_m)
    report.update(workspace_center_m=center.tolist(),source_samples=len(src),target_samples=len(dst))
    if min(len(src),len(dst))<config.min_correspondences:
        report['reason']='insufficient workspace overlap';return identity,report
    ns,vs=normals(src);nt,vt=normals(dst);tree=cKDTree(dst)
    role_s=tabletop_features(src,cs);role_t=tabletop_features(dst,ct)
    if role_s is None or role_t is None:
        report['reason']='no reliable tabletop support';return identity,report
    fs,ws,plane_s=role_s;ft,wt,plane_t=role_t
    report.update(source_support=plane_s,target_support=plane_t)
    if min(fs.sum(),ft.sum())<40:
        report['reason']='flat support alone cannot determine tabletop alignment';return identity,report
    # Spatial blocks, rather than random adjacent points, hold out local patches.
    blocks=np.floor((src-center)/.015).astype(np.int64)
    held=((blocks[:,0]*73856093 ^ blocks[:,1]*19349663 ^ blocks[:,2]*83492791)%5)==0
    held &= ws;train=~held & ws
    if held.sum()<100 or train.sum()<config.min_correspondences:
        report['reason']='insufficient independent validation patches';return identity,report
    support_held=held&~fs
    initial_distance,initial_index=tree.query(src[support_held])
    initial_good=(initial_distance<config.correspondence_m)&vt[initial_index]&(np.linalg.norm(cs[support_held]-ct[initial_index],axis=1)<.45)
    support_indices=np.flatnonzero(support_held)[initial_good]
    if len(support_indices)<100:
        report['reason']='insufficient common support validation patches';return identity,report
    before=validation(src[support_indices],dst,cs[support_indices],ct,nt,vt,config)
    feature_held=held&fs
    if feature_held.sum()<12:
        report['reason']='insufficient held-out object-support patches';return identity,report
    def feature_validation(moved):
        # Common objects may expose different faces: evaluate bidirectionally.
        # Unmatched surfaces stay in the clipped error denominator.
        a=moved[feature_held];b=dst[ft]
        target_blocks=np.floor((dst-center)/.015).astype(np.int64)
        target_held=((target_blocks[:,0]*73856093 ^ target_blocks[:,1]*19349663 ^ target_blocks[:,2]*83492791)%5)==0
        da=cKDTree(b).query(a)[0];db=cKDTree(moved[fs]).query(dst[ft&target_held])[0]
        return float(np.sqrt(np.mean(np.minimum(np.r_[da,db],config.correspondence_m)**2)))
    feature_before=feature_validation(src)
    transform=identity;rank=0;history=[]
    for iteration in range(config.max_iterations):
        moved=transform.apply(src)
        distance,index=tree.query(moved,k=4,workers=1)
        color_error=np.linalg.norm(cs[:,None]-ct[index],axis=2)
        # Color filters wrong surfaces; no semantic/object-specific thresholds.
        score=distance+config.voxel_m*color_error
        score[(distance>config.correspondence_m)|(color_error>.45)|(fs[:,None]!=ft[index])|(~wt[index])]=np.inf
        choice=np.argmin(score,axis=1);rows=np.arange(len(src));idx=index[rows,choice]
        dist=distance[rows,choice];color=color_error[rows,choice]
        rotated_normal=ns@transform.R.T
        eligible=train&np.isfinite(score[rows,choice])
        keep=eligible&vs&vt[idx]&(np.abs(np.sum(rotated_normal*nt[idx],axis=1))>.85)
        if keep.sum()<config.min_correspondences:
            report['reason']='too few consistent correspondences';return identity,report
        p=moved[keep];q=dst[idx[keep]];n=nt[idx[keep]]
        residual=np.sum((p-q)*n,axis=1)
        keep_res=np.abs(residual)<config.correspondence_m*.8
        p,q,n,residual=p[keep_res],q[keep_res],n[keep_res],residual[keep_res]
        # Huber robust influence and normal-bin balancing prevent a large flat
        # tabletop from completely swamping small nonparallel supporting surfaces.
        canonical=n.copy();axis=np.argmax(np.abs(canonical),axis=1)
        canonical*=np.sign(canonical[np.arange(len(n)),axis])[:,None]
        bins=np.rint(canonical*3).astype(int)
        _,inverse,counts=np.unique(bins,axis=0,return_inverse=True,return_counts=True)
        weight=np.minimum(1,.003/np.maximum(np.abs(residual),1e-9)) / np.sqrt(counts[inverse])
        a=np.column_stack((np.cross(p-center,n)/.2,n))
        aw=a*np.sqrt(weight[:,None]);bw=-residual*np.sqrt(weight)
        # Small nonplanar surfaces must not be drowned by the tabletop. Add
        # robust point-to-point constraints only for geometry ABOVE the support.
        fk=eligible&fs
        fp=moved[fk];fq=dst[idx[fk]];fr=fp-fq
        if len(fp)<30:
            report['reason']='insufficient consistent foreground support';return identity,report
        feature_weight=np.minimum(1,.005/np.maximum(np.linalg.norm(fr,axis=1),1e-9))
        # Balance aggregate feature influence against aggregate plane influence.
        feature_weight*=float(weight.sum())/max(float(feature_weight.sum()),1e-9)
        rows_a=[];rows_b=[]
        for axis_i in range(3):
            e=np.eye(3)[axis_i]
            rows_a.append(np.column_stack((np.cross(fp-center,e)/.2,np.tile(e,(len(fp),1))))*np.sqrt(feature_weight[:,None]))
            rows_b.append(-fr[:,axis_i]*np.sqrt(feature_weight))
        aw=np.vstack([aw,*rows_a]);bw=np.concatenate([bw,*rows_b])
        # A local object with complementary faces gives a weak yaw estimate.
        # Keep the calibrated yaw as a soft prior rather than chase its silhouette.
        prior=np.zeros((1,6));prior[0,2]=np.sqrt(weight.sum())
        yaw=Rotation.from_matrix(transform.R).as_rotvec()[2]
        aw=np.vstack((aw,prior));bw=np.r_[bw,-prior[0,2]*.2*yaw]
        _,singular,_=np.linalg.svd(aw,full_matrices=False)
        rank=int(np.sum(singular>singular[0]*.01))
        if rank<6:
            report.update(reason='geometry cannot constrain all six rigid directions',observable_rank=rank);return identity,report
        update=np.linalg.lstsq(aw,bw,rcond=.01)[0]
        rotation=update[:3]/.2;translation=update[3:]
        rotation*=min(1,np.deg2rad(.5)/max(np.linalg.norm(rotation),1e-12))
        translation*=min(1,.005/max(np.linalg.norm(translation),1e-12))
        delta=Rotation.from_rotvec(rotation).as_matrix()
        transform=RigidTransform(delta@transform.R,delta@(transform.t-center)+center+translation)
        angle=float(np.rad2deg(Rotation.from_matrix(transform.R).magnitude()))
        center_shift=float(np.linalg.norm(transform.apply(center)-center))
        if center_shift>config.max_translation_m or angle>config.max_rotation_deg:
            report.update(reason='correction exceeds calibrated-pose bounds',center_shift_m=center_shift,rotation_deg=angle,candidate_correction=transform.to_dict());return identity,report
        history.append({'iteration':iteration,'pairs':len(p),'plane_rms_m':float(np.sqrt(np.mean(residual**2)))})
        if np.linalg.norm(translation)<.00002 and np.linalg.norm(rotation)<.0001:break
    after=validation(transform.apply(src[support_indices]),dst,cs[support_indices],ct,nt,vt,config)
    feature_after=feature_validation(transform.apply(src))
    report.update(before=before,after=after,observable_rank=rank,iterations=history,
                  correction=transform.to_dict(),center_shift_m=center_shift,rotation_deg=angle)
    improvement=1-after['clipped_plane_rms_m']/max(before['clipped_plane_rms_m'],1e-12)
    report['validation_improvement_fraction']=improvement
    report.update(feature_validation_before_m=feature_before,feature_validation_after_m=feature_after)
    if (improvement<.02 or feature_after>feature_before*.95 or after['matched_fraction']<before['matched_fraction']-.02
        or after['plane_rms_m'] is None or after['plane_rms_m']>before['plane_rms_m']):
        report['reason']='held-out patches did not improve reliably';return identity,report
    report.update(applied=True,reason='bounded correction passed geometry and held-out patch checks')
    return transform,report


def write_aligned_cloud(source_path, output_path, transform, alignment):
    """Transform both XYZ representations; retain RGB, pixel indices and masks."""
    import json
    from pathlib import Path
    from .storage import save_ply, write_json
    source_path=Path(source_path);output_path=Path(output_path)
    with np.load(source_path,allow_pickle=False) as bundle:
        arrays={key:bundle[key].copy() for key in bundle.files}
    metadata=json.loads(str(arrays['metadata']))
    arrays['points']=transform.apply(arrays['points']).astype(arrays['points'].dtype)
    if 'color_pixel_xyz' in arrays:
        xyz=arrays['color_pixel_xyz'];valid=np.isfinite(xyz).all(axis=-1)
        xyz[valid]=transform.apply(xyz[valid]).astype(xyz.dtype)
    metadata.update(scene_alignment=alignment,original_cloud=str(source_path.resolve()),
                    physical_accuracy_verified=False)
    arrays['metadata']=json.dumps(metadata)
    output_path.parent.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output_path,**arrays)
    save_ply(output_path.with_suffix('.ply'),arrays['points'],arrays['colors'])
    write_json(output_path.parent/'report.json',metadata)
    return arrays['points']
