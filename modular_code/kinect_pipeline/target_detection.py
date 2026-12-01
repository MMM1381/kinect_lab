"""Detect measured square centers and infer discrete grid orientation, not dimensions."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from .calibration import detect_square_center, diagnostics, target_points


def order_grid(points):
    """Find a 3x3 lattice under modest perspective; return one arbitrary orientation."""
    points = np.asarray(points, float)
    if points.shape != (9, 2):
        raise ValueError('Each sheet needs nine detected squares')
    lattice = np.array([[x, y, 1] for y in range(3) for x in range(3)])
    best = None
    for origin in range(9):
        for x in range(9):
            for y in range(9):
                if len({origin, x, y}) != 3:
                    continue
                u, v = points[x]-points[origin], points[y]-points[origin]
                if abs(np.linalg.det(np.stack((u, v)))) < 20:
                    continue
                predicted = lattice @ np.stack((u, v, points[origin]))
                cost = np.linalg.norm(predicted[:, None]-points[None], axis=2)
                _, assignment = linear_sum_assignment(cost)
                fitted = lattice @ np.linalg.lstsq(lattice, points[assignment], rcond=None)[0]
                error = np.linalg.norm(fitted-points[assignment], axis=1)
                score = float(error.max())
                if best is None or score < best[0]:
                    best = (score, points[assignment])
    if best is None or best[0] > 3:
        raise ValueError('Detected squares do not form a reliable 3x3 grid; use manual selection')
    return best[1]


def detect_grids(frame):
    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    centers = []
    for contour in contours:
        area = cv2.contourArea(contour)
        _, _, w, h = cv2.boundingRect(contour)
        if not 40 < area < 500 or max(w, h)/min(w, h) > 1.8:
            continue
        m = cv2.moments(contour)
        if not m['m00']:
            continue
        try:
            center = detect_square_center(frame.rgb, [m['m10']/m['m00'], m['m01']/m['m00']])
        except ValueError:
            continue
        if not any(np.linalg.norm(np.asarray(c)-center) < 4 for c in centers):
            centers.append(center)
    if len(centers) < 18:
        raise ValueError(f'Found {len(centers)} isolated squares instead of 18; use manual selection')
    # Raised sheet above lower sheet is checked explicitly by the operator and
    # subsequently against the frozen two-sheet geometry, never silently assumed.
    centers = np.asarray(centers)
    if len(centers) > 80:
        raise ValueError('Too many possible squares; use manual selection')
    # Nearby square-like background contours must not force manual selection.
    # A central target square has its eight grid neighbors nearby. Only actual
    # measured centers forming a lattice can become a candidate sheet.
    groups = {}
    lattice = np.array([[x,y,1] for y in range(3) for x in range(3)])
    for center in centers:
        ids = tuple(sorted(np.argsort(np.linalg.norm(centers-center,axis=1))[:9]))
        if ids in groups:continue
        try: ordered = order_grid(centers[list(ids)])
        except ValueError:continue
        fitted = lattice @ np.linalg.lstsq(lattice,ordered,rcond=None)[0]
        groups[ids] = (ordered,float(np.max(np.linalg.norm(ordered-fitted,axis=1))))
    pairs = []
    for ia,(a,score_a) in groups.items():
        for ib,(b,score_b) in groups.items():
            if set(ia)&set(ib) or a[:,1].max() >= b[:,1].min()-2:continue
            pairs.append((score_a+score_b,a,b))
    if not pairs:
        raise ValueError('Cannot separate two complete grids; use manual selection')
    _,upper,lower = min(pairs,key=lambda item:item[0])
    return np.vstack((lower,upper))


def infer_orientation(camera, indices, target):
    """Compare 64 grid symmetries, require a unique proper rigid solution."""
    grid = np.arange(9).reshape(3, 3)
    permutations = [np.rot90(np.fliplr(grid) if flip else grid, k).ravel()
                    for flip in (False, True) for k in range(4)]
    expected = target_points(target)
    candidates = []
    for lower in permutations:
        for upper in permutations:
            mapped = np.r_[lower, upper+9][indices]
            transform, report = diagnostics(camera, expected[mapped], target['spacing_m'], point_indices=mapped)
            candidates.append((report['fit_rms_m'], mapped, transform, report))
    candidates.sort(key=lambda c: c[0])
    best = candidates[0]
    if best[3]['reflection_preferred'] or candidates[1][0]-best[0] < .010 or best[0] > .015:
        raise ValueError('Grid orientation is ambiguous or inconsistent; select physical numbering manually')
    audit = {'method': '64 discrete grid symmetries; target dimensions unchanged',
             'best_rms_m': best[0], 'runner_up_rms_m': candidates[1][0]}
    return best[1], audit
