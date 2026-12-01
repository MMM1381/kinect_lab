"""One explicit rigid transform: p_target = R @ p_source + t, meters."""
from dataclasses import dataclass
import numpy as np

@dataclass
class RigidTransform:
    R: np.ndarray
    t: np.ndarray

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=float); self.t = np.asarray(self.t, dtype=float)
        if self.R.shape != (3,3) or self.t.shape != (3,) or not np.isfinite(self.R).all() or not np.isfinite(self.t).all():
            raise ValueError('Invalid rigid transform')
        if not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(self.R),1,atol=1e-6):
            raise ValueError('Rotation must be orthonormal with determinant +1')

    def apply(self, points):
        return np.asarray(points) @ self.R.T + self.t

    def inverse(self):
        return RigidTransform(self.R.T, -self.R.T @ self.t)

    def to_dict(self):
        return {'R': self.R.tolist(), 't': self.t.tolist(), 'units': 'meters',
                'convention': 'p_target = R @ p_source + t'}

def fit_rigid(source, target):
    source = np.asarray(source, float); target = np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source)<3:
        raise ValueError('Need corresponding Nx3 points, N >= 3')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Calibration points must be finite')
    for points in (source, target):
        if np.linalg.matrix_rank(points - points.mean(0), tol=1e-8) < 2:
            raise ValueError('Collinear calibration points cannot determine rotation')
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source-a).T @ (target-b))
    correction = np.diag([1,1,np.linalg.det(vt.T @ u.T)])
    r = vt.T @ correction @ u.T
    return RigidTransform(r, b-r@a)
