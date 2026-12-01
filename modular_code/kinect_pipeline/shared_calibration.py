"""Robot-independent rigid camera calibration and relative grid verification."""
from itertools import combinations
import numpy as np
from .calibration import diagnostics
from .transforms import RigidTransform, fit_rigid


def grid_points(spacing_m=(.057,.057), sheet_count=1, second_offset_m=(0,.215,.111)):
    spacing = np.asarray(spacing_m, float)
    offset = np.asarray(second_offset_m, float)
    if (spacing.shape != (2,) or not np.isfinite(spacing).all() or np.any(spacing <= 0)
            or sheet_count not in (1,2) or offset.shape != (3,) or not np.isfinite(offset).all()
            or (sheet_count == 2 and abs(offset[2]) < .01)):
        raise ValueError('Use positive center spacing and one grid, or two separated parallel grids')
    first = np.array([[column*spacing[0],row*spacing[1],0] for row in range(3) for column in range(3)])
    return first if sheet_count == 1 else np.vstack((first, first+offset))


def transform(record):
    return RigidTransform(record['R'], record['t'])


def grid_seed_usable(profile):
    """Grid residual limits are advisory for a valid coarse initialization."""
    report = profile.get('report', {})
    if (profile.get('schema_version') != 2
            or report.get('numerical_validation_domain') not in ('calibration_plane_only', 'two_target_planes')
            or report.get('reflection_preferred', False)):
        return False
    try:
        transform(profile)
        return bool(np.isfinite([report['fit_rms_m'], report['fit_max_m']]).all())
    except (ValueError, KeyError, TypeError):
        return False


def solve_camera(observation, definition, board_pose=None):
    local = grid_points(definition['spacing_m'], definition['sheet_count'], definition['second_offset_m'])
    indices = np.asarray(observation['point_indices'], int)
    expected = local if board_pose is None else board_pose.apply(local)
    fitted, report = diagnostics(observation['camera_points_m'], expected[indices], definition['spacing_m'],
                                 sheet_count=definition['sheet_count'], point_indices=indices)
    report['camera_direction_shared_positive_z'] = report.pop('camera_direction_robot_positive_z')
    report['note'] = 'Rigid camera-to-shared fit. Plane checks do not certify accuracy away from the target.'
    return fitted, report, expected[indices]


def locate_board(observation, calibration, definition):
    shared = transform(calibration).apply(observation['camera_points_m'])
    local = grid_points(definition['spacing_m'], definition['sheet_count'], definition['second_offset_m'])
    indices = np.asarray(observation['point_indices'], int)
    _, report = diagnostics(shared, local[indices], definition['spacing_m'],
                            sheet_count=definition['sheet_count'], point_indices=indices)
    if report['reflection_preferred']:
        raise ValueError('Reference grid failed geometry checks; check square order, depth, and center spacing')
    return fit_rigid(local[indices], shared), report


def compare_layout(observations, calibrations, definition, tolerance_m=.005, angle_deg=2.):
    if not np.isfinite([tolerance_m,angle_deg]).all() or tolerance_m <= 0 or angle_deg <= 0:
        raise ValueError('Verification tolerances must be positive')
    if len(observations) < 2:
        raise ValueError('Capture the same stationary grid from at least two cameras')
    poses, points, pairs = {}, {}, []
    for camera, observation in observations.items():
        pose, _ = locate_board(observation, calibrations[camera], definition)
        poses[camera] = pose
        points[camera] = dict(zip(observation['point_indices'], transform(calibrations[camera]).apply(observation['camera_points_m'])))
    cameras = list(observations)
    agrees = {}
    for a,b in combinations(cameras,2):
        common = sorted(set(points[a]) & set(points[b]))
        if len(common) < 3:
            raise ValueError('Too few corresponding centers for layout comparison')
        errors = np.array([np.linalg.norm(points[a][i]-points[b][i]) for i in common])
        relative = poses[a].R @ poses[b].R.T
        angle = float(np.degrees(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1))))
        passed = bool(errors.max() <= tolerance_m and angle <= angle_deg)
        agrees[frozenset((a,b))] = passed
        pairs.append(dict(camera_a=a,camera_b=b,matched_centers=len(common),
                          rms_m=float(np.sqrt(np.mean(errors**2))),max_m=float(errors.max()),
                          rotation_deg=angle,consistent=passed))
    groups = []
    for size in range(len(cameras),1,-1):
        groups = [list(group) for group in combinations(cameras,size)
                  if all(agrees[frozenset(pair)] for pair in combinations(group,2))]
        if groups:
            break
    all_agree = all(agrees.values())
    majority = groups[0] if len(groups)==1 and len(groups[0])>len(cameras)/2 else []
    return dict(status='consistent' if all_agree else 'review',pairs=pairs,
                reference_candidates=cameras if all_agree else majority,
                suspect_cameras=[c for c in cameras if c not in majority] if majority else [],
                ambiguous=not all_agree and not majority,tolerance_m=tolerance_m,angle_tolerance_deg=angle_deg,
                physical_accuracy_verified=False,
                note='Relative agreement only. Grid motion, numbering errors and poor depth also cause disagreement. '
                     'Common motion of all cameras cannot be detected by this check.')
