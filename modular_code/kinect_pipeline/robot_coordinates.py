"""Explicit orthogonal basis changes at the shared-to-robot boundary.

Camera poses remain proper rigid transforms. Robot coordinate conventions may
have the opposite handedness, represented by a separate axis basis change.
One positive uniform scale can be applied at this boundary. Camera poses stay
rigid; scale is never folded into their rotation matrices.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from .transforms import RigidTransform, fit_rigid
from .shared_coordinates import shared_basis


def valid_basis(basis):
    return any(np.array_equal(basis, option) for option in
               (np.eye(3), np.diag([-1.,1.,1.]), np.diag([1.,-1.,1.]), np.diag([1.,1.,-1.])))


@dataclass
class RobotCoordinateTransform:
    R: np.ndarray
    t: np.ndarray
    scale: float = 1.

    def __post_init__(self):
        self.R = np.asarray(self.R, float)
        self.t = np.asarray(self.t, float)
        if (isinstance(self.scale,bool) or not isinstance(self.scale,(int,float,np.integer,np.floating))
                or not np.isfinite(self.scale) or self.scale<=0):
            raise ValueError('Robot scale must be a finite positive scalar')
        self.scale = float(self.scale)
        if (self.R.shape != (3, 3) or self.t.shape != (3,)
                or not np.isfinite(self.R).all() or not np.isfinite(self.t).all()
                or not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-6)
                or not np.isclose(abs(np.linalg.det(self.R)), 1, atol=1e-6)):
            raise ValueError('Robot rotation requires an orthogonal basis change; store uniform scale separately')

    @property
    def source_basis_change(self):
        basis = np.eye(3)
        if np.linalg.det(self.R) < 0:
            # Equivalent decompositions have the same point mapping. Choose the
            # axis convention requiring the smallest remaining proper rotation.
            basis[np.argmin(np.diag(self.R)), np.argmin(np.diag(self.R))] = -1
        return basis

    @property
    def rotation(self):
        return self.R @ self.source_basis_change

    def apply(self, points):
        return self.scale * (np.asarray(points) @ self.R.T) + self.t

    def inverse(self):
        return RobotCoordinateTransform(self.R.T, -(self.R.T @ self.t)/self.scale, 1/self.scale)

    def to_dict(self):
        return dict(kind='robot_similarity_v1' if self.scale!=1 else 'robot_isometry_v1',
                    R=self.R.tolist(), t=self.t.tolist(),scale=self.scale,
                    rotation=self.rotation.tolist(), source_basis_change=self.source_basis_change.tolist(),
                    units='meters', convention='p_robot = scale * rotation @ source_basis_change @ p_shared + t')


def fit_robot_coordinates(source, target, source_basis_change=None):
    source, target = np.asarray(source, float), np.asarray(target, float)
    # Keep ordinary pose validation and degeneracy checks in the rigid fitter.
    proper = fit_rigid(source, target)
    if source_basis_change is None:
        a, b = source - source.mean(0), target - target.mean(0)
        source_basis_change = np.eye(3)
        if min(np.linalg.svd(a, compute_uv=False)[-1], np.linalg.svd(b, compute_uv=False)[-1]) > .001:
            u, _, vt = np.linalg.svd(a.T @ b)
            if np.linalg.det(vt.T @ u.T) < 0:
                source_basis_change[0, 0] = -1
    basis = np.asarray(source_basis_change, float)
    if not valid_basis(basis):
        raise ValueError('Invalid robot source basis convention')
    fitted = proper if np.array_equal(basis, np.eye(3)) else fit_rigid(source @ basis.T, target)
    return RobotCoordinateTransform(fitted.R @ basis, fitted.t)


def fit_robot_similarity(source, target, source_basis_change=None, scale=None):
    """Estimate one uniform scale, or fit rotation/translation at a fixed scale."""
    source,target=np.asarray(source,float),np.asarray(target,float)
    fitted=fit_robot_coordinates(source,target,source_basis_change)
    a,b=source-source.mean(0),target-target.mean(0)
    if scale is None:
        scale=float(np.sum((a @ fitted.R.T)*b)/np.sum(a*a))
    translation=target.mean(0)-scale*(fitted.R @ source.mean(0))
    return RobotCoordinateTransform(fitted.R,translation,scale)


def fit_median_scale_robot(source, target, source_basis_change=None):
    """Median of all valid six-point scale fits, then fixed-scale fit to every point.

    Validation errors never select or weight folds. The nine-point case is used
    inside leave-one-out diagnostics so that the held-out point cannot set scale.
    """
    source,target=np.asarray(source,float),np.asarray(target,float)
    if len(source)<7:
        raise ValueError('Median-scale fitting needs at least seven points')
    basis=fit_robot_coordinates(source,target,source_basis_change).source_basis_change
    scales=[];train_errors=[];validation_errors=[];skipped=[]
    for indices in combinations(range(len(source)),6):
        train=np.array(indices);validation=np.setdiff1d(np.arange(len(source)),train)
        try:
            fitted=fit_robot_similarity(source[train],target[train],basis)
        except ValueError as error:
            skipped.append(dict(training_points=(train+1).tolist(),reason=str(error)))
            continue
        scales.append(fitted.scale)
        train_errors.append(float(np.sqrt(np.mean(np.sum((fitted.apply(source[train])-target[train])**2,axis=1)))*1000))
        validation_errors.append(float(np.sqrt(np.mean(np.sum((fitted.apply(source[validation])-target[validation])**2,axis=1)))*1000))
    if not scales:
        raise ValueError('No non-collinear six-point groups can determine scale')
    median=float(np.median(scales))
    report=dict(method='median_of_all_six_point_fits',training_count=6,validation_count=len(source)-6,
                total_groups=len(scales)+len(skipped),valid_groups=len(scales),skipped_groups=skipped,
                median=median,min=float(np.min(scales)),max=float(np.max(scales)),
                p10=float(np.percentile(scales,10)),p90=float(np.percentile(scales,90)),
                scales=scales,training_rms_mm_median=float(np.median(train_errors)),
                validation_rms_mm_median=float(np.median(validation_errors)),
                validation_used_for_scale_selection=False)
    return fit_robot_similarity(source,target,basis,median),report


def registration_transform(registration):
    rotation = registration.get('rotation', np.eye(3))
    # A reflection is never accepted as a camera rotation or hidden in this field.
    RigidTransform(rotation, [0., 0., 0.])
    basis = np.asarray(registration.get('source_basis_change', np.eye(3)), float)
    if not valid_basis(basis):
        raise ValueError('Invalid robot source basis convention')
    return RobotCoordinateTransform(np.asarray(rotation) @ basis, registration['translation_m'],registration.get('scale',1.))


def with_robot_transform(registration, mapping):
    return dict(registration, rotation=mapping.rotation.tolist(),
                source_basis_change=mapping.source_basis_change.tolist(), translation_m=mapping.t.tolist(),scale=mapping.scale)


def cloud_robot_transform(registration, metadata):
    """Undo a saved correction of the robot's anchor camera before robot mapping."""
    base = registration_transform(registration)
    basis = shared_basis(metadata.get('shared_frame_handedness', 'right'))
    camera = registration.get('reference_camera_id')
    if not camera:
        return RobotCoordinateTransform(base.R @ basis, base.t, base.scale)
    alignment = next((metadata.get(name) for name in ('multi_ball_alignment','sphere_alignment','grid_alignment')
                      if metadata.get(name)), None)
    if not alignment:
        return RobotCoordinateTransform(base.R @ basis, base.t, base.scale)
    if camera in alignment.get('transforms', {}):
        item = alignment['transforms'][camera]
        correction = RigidTransform(item['R'], item['t'])
    elif camera in alignment.get('offsets_m', {}):
        correction = RigidTransform(np.eye(3), alignment['offsets_m'][camera])
    else:
        raise ValueError('Saved alignment lacks the robot reference camera; reprocess this scene with that reference')
    inverse = correction.inverse()
    return RobotCoordinateTransform(base.R @ inverse.R @ basis, base.scale*(base.R @ inverse.t) + base.t,base.scale)


def canonical_robot_transform(mapping, metadata):
    """Remove a cloud's input basis before exporting its differently based views."""
    return RobotCoordinateTransform(mapping.R @ shared_basis(metadata.get('shared_frame_handedness', 'right')),
                                    mapping.t, mapping.scale)


def metadata_robot_transform(metadata):
    value = metadata.get('robot_transform')
    if value:
        if value.get('kind') in ('robot_isometry_v1','robot_similarity_v1'):
            mapping = registration_transform(dict(rotation=value['rotation'],
                        source_basis_change=value['source_basis_change'], translation_m=value['t'],scale=value.get('scale',1.)))
            if not np.allclose(mapping.R, value['R'], atol=1e-8):
                raise ValueError('Robot basis convention disagrees with the saved coordinate matrix')
            return mapping
        return RigidTransform(value['R'], value['t'])
    if metadata.get('frame_kind') == 'shared':
        return RobotCoordinateTransform(shared_basis(metadata.get('shared_frame_handedness', 'right')), np.zeros(3))
    return RigidTransform(np.eye(3), metadata.get('robot_offset_m', [0.,0.,0.]))
