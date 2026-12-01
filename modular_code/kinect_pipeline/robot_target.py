"""Color-adaptive disk detection and metric center measurement on a flat board."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from .transforms import fit_rigid
from .robot_coordinates import fit_robot_coordinates, fit_median_scale_robot


def target_candidates(rgb, appearance=None, box=None):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    luminance = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if appearance and appearance.get('kind') == 'dark':
        if 'max_luminance' in appearance:
            masks = [('dark', luminance <= appearance['max_luminance'])]
        else:
            # Earlier sessions stored an HSV-value threshold. Black pixels can
            # have high saturation after Kinect white balance, so do not gate S.
            masks = [('dark', hsv[..., 2] <= appearance['max_value'])]
    elif appearance:
        hue = np.abs(hsv[..., 0].astype(float) - appearance['hue'])
        masks = [('color', (np.minimum(hue, 180 - hue) < appearance['hue_tolerance'])
                  & (hsv[..., 1] >= appearance['min_saturation'])
                  & (hsv[..., 2] >= appearance['min_value']))]
    else:
        # Keep these hypotheses separate: a color cast on white paper must not
        # join the black disk to its background and erase its outer silhouette.
        masks = [('dark', (luminance < 100) & (hsv[..., 2] < 160)),
                 ('color', (hsv[..., 1] > 45) & (hsv[..., 2] > 25))]
    region = np.ones(rgb.shape[:2], bool)
    if box is not None:
        a = np.asarray(box, float)
        h, w = rgb.shape[:2]
        if (a.shape != (4,) or not np.isfinite(a).all() or np.any(a < 0)
                or a[2] > w or a[3] > h or a[2] - a[0] < 8 or a[3] - a[1] < 8):
            raise ValueError('Draw a rough box around the complete target disk, with a little background')
        region[:] = False
        x1, y1 = np.floor(a[:2]).astype(int)
        x2, y2 = np.ceil(a[2:]).astype(int)
        region[y1:y2, x1:x2] = True
    result = []
    for kind, source_mask in masks:
        mask = source_mask & region
        binary = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8'))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour) < 20 or cv2.contourArea(contour) < 40:
                continue
            ellipse = cv2.fitEllipse(contour)
            (cx, cy), (width, height), angle = ellipse
            if min(width, height) < 8 or min(width, height) / max(width, height) < .3:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if x < 2 or y < 2 or x + w >= rgb.shape[1] - 2 or y + h >= rgb.shape[0] - 2:
                continue
            if box is not None and (x <= box[0] + 1 or y <= box[1] + 1
                                    or x + w >= box[2] - 1 or y + h >= box[3] - 1):
                continue
            theta = np.deg2rad(angle)
            p = contour[:, 0, :] - [cx, cy]
            q = p @ np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            radial = np.sqrt((q[:, 0] / (width / 2)) ** 2 + (q[:, 1] / (height / 2)) ** 2)
            error = float(np.sqrt(np.mean((radial - 1) ** 2)))
            if error > .14:
                continue
            # The same tinted black disk may also pass the chromatic hypothesis.
            # Treat coincident silhouettes as one candidate, preferring dark.
            if any(np.linalg.norm(np.array([cx, cy]) - item['ellipse'][0]) < min(width, height) * .2
                   and .7 < width * height / np.prod(item['ellipse'][1]) < 1.4 for item in result):
                continue
            filled = np.zeros_like(binary)
            cv2.drawContours(filled, [contour], -1, 1, -1)
            colored = (filled > 0) & mask
            if np.count_nonzero(colored) < 20:
                continue
            if kind == 'dark':
                model = dict(kind='dark', max_luminance=float(min(160, max(65,
                             np.percentile(luminance[colored], 95) + 35))))
            else:
                hue = hsv[..., 0][colored].astype(float)
                radians = hue * np.pi / 90
                mean = np.arctan2(np.sin(radians).mean(), np.cos(radians).mean()) * 90 / np.pi % 180
                dist = np.minimum(np.abs(hue - mean), 180 - np.abs(hue - mean))
                model = dict(kind='color', hue=float(mean),
                             hue_tolerance=float(min(22, max(10, np.percentile(dist, 95) + 5))),
                             min_saturation=float(max(25, np.median(hsv[..., 1][colored]) * .4)),
                             min_value=float(max(15, np.median(hsv[..., 2][colored]) * .25)))
            result.append(dict(contour=contour, ellipse=ellipse, appearance=model, shape_error=error,
                               box=[x, y, x + w, y + h]))
    if not result:
        raise ValueError('No complete target disk found. Reselect it with a small margin and check lighting/visibility')
    return sorted(result, key=lambda c: c['shape_error'])[:12]


def measure_target(frames, candidate):
    frame=frames[len(frames)//2]
    (cx,cy),(width,height),angle=candidate['ellipse']
    uv=frame.color_uv.reshape(-1,2)
    theta=np.deg2rad(angle)
    q=(uv-[cx,cy]) @ np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    inside=(q[:,0]/(width*.675))**2+(q[:,1]/(height*.675))**2<1
    ids=np.flatnonzero(inside & (frame.depth_mm.reshape(-1)>0))
    if len(ids)<30:
        raise ValueError('The disk has too little valid depth; use a larger disk or a clearer view')
    xyz=np.stack([f.xyz_m.reshape(-1,3)[ids] for f in frames]).astype(float)
    valid=np.stack([(f.depth_mm.reshape(-1)[ids]>0)&(f.depth_mm.reshape(-1)[ids]<10000) for f in frames])
    valid &= np.isfinite(xyz).all(axis=2)
    masked=np.ma.array(xyz,mask=np.repeat((~valid)[...,None],3,axis=2))
    points=np.ma.median(masked,axis=0).filled(np.nan)
    spread=np.ma.std(masked[...,2]*1000,axis=0).filled(np.inf)
    stable=(valid.mean(axis=0)>=.8)&np.isfinite(points).all(axis=1)&(spread<10)
    points=points[stable];pixels=uv[ids[stable]].astype(float)
    if len(points)<30:
        raise ValueError('Target depth is unstable or missing; keep the robot and board stationary and recapture')
    keep=np.ones(len(points),bool)
    for _ in range(5):
        origin=points[keep].mean(axis=0)
        _,_,basis=np.linalg.svd(points[keep]-origin,full_matrices=False)
        distance=(points-origin) @ basis[2]
        median=np.median(distance);mad=1.4826*np.median(np.abs(distance-median))
        keep=np.abs(distance-median)<max(.003,3*mad)
        if keep.sum()<30:
            raise ValueError('A stable flat board could not be measured')
    origin=points[keep].mean(axis=0)
    _,_,basis=np.linalg.svd(points[keep]-origin,full_matrices=False)
    plane_rms=float(np.sqrt(np.mean(((points[keep]-origin) @ basis[2])**2))*1000)
    if plane_rms>4 or keep.mean()<.65:
        raise ValueError('The target region is not a reliable flat surface; check board rigidity and occlusions')
    tangent=(points[keep]-origin) @ basis[:2].T
    homography,inliers=cv2.findHomography(pixels[keep],tangent,cv2.RANSAC,.003)
    if homography is None or inliers.mean()<.7:
        raise ValueError('RGB/depth registration on the target is insufficient')
    edge=candidate['contour'][:,0,:].astype(float)
    metric=cv2.perspectiveTransform(edge[None],homography)[0]
    a=np.column_stack((2*metric,np.ones(len(metric))))
    algebraic=np.linalg.lstsq(a,np.sum(metric**2,axis=1),rcond=None)[0]
    start=np.r_[algebraic[:2],np.sqrt(max(1e-8,algebraic[2]+algebraic[:2] @ algebraic[:2]))]
    fit=least_squares(lambda v:np.linalg.norm(metric-v[:2],axis=1)-v[2],start,loss='soft_l1',f_scale=.001)
    radius=float(fit.x[2]);rms=float(np.sqrt(np.mean(fit.fun**2))*1000)
    if not fit.success or not .004<radius<.15 or rms>max(2.,radius*1000*.10):
        raise ValueError('The selected boundary does not form a consistent physical circle')
    center=origin+fit.x[:2] @ basis[:2]
    rgb_center=cv2.perspectiveTransform(fit.x[:2].reshape(1,1,2),np.linalg.inv(homography))[0,0]
    return dict(camera_center_m=center.tolist(),rgb_center=rgb_center.tolist(),radius_mm=radius*1000,
                circle_rms_mm=rms,plane_rms_mm=plane_rms,depth_samples=int(keep.sum()),
                burst_frames=len(frames),depth_spread_p95_mm=float(np.percentile(spread[stable],95)),
                box=candidate['box'],appearance=candidate['appearance'],
                center_method='native_depth_plane_projected_circle_v1')


def solve_robot_points(samples):
    source=np.asarray([s['shared_center_m'] for s in samples],float)
    target=np.asarray([s['robot_target_m'] for s in samples],float)
    if len(source)!=10:
        raise ValueError('Collect all ten target positions before fitting')
    spread=np.linalg.svd(source-source.mean(0),compute_uv=False)/np.sqrt(len(source))
    if spread[1]<.03:
        raise ValueError('Positions are too close or nearly collinear; spread them over the working area')
    distances=np.linalg.norm(source[:,None,:]-source[None,:,:],axis=2)+np.eye(10)
    if distances.min()<.015:
        raise ValueError('Two target positions are less than 1.5 cm apart; replace one with a different pose')
    unscaled=fit_robot_coordinates(source,target)
    fitted,scale_estimation=fit_median_scale_robot(source,target,unscaled.source_basis_change)
    residual=fitted.apply(source)-target
    errors=np.linalg.norm(residual,axis=1)*1000
    held=[];held_scales=[]
    for index in range(10):
        keep=np.arange(10)!=index
        model,_=fit_median_scale_robot(source[keep],target[keep],fitted.source_basis_change)
        held.append(float(np.linalg.norm(model.apply(source[index])-target[index])*1000))
        held_scales.append(model.scale)
    translation=(target-source).mean(0)
    angle=float(np.degrees(np.arccos(np.clip((np.trace(fitted.rotation)-1)/2,-1,1))))
    warnings=[]
    target_spread=np.linalg.svd(target-target.mean(0),compute_uv=False)/np.sqrt(len(target))
    handedness_observable=bool(min(spread[2],target_spread[2])>=.01)
    if not handedness_observable:
        warnings.append('Positions are mostly in one plane. Add several heights to determine the coordinate handedness before activation.')
    if np.linalg.det(fitted.R)<0:
        warnings.append('Shared and robot coordinates have opposite handedness. An explicit axis basis change is applied before rotation.')
    a,b=source-source.mean(0),target-target.mean(0)
    scale=float(np.sum((a @ fitted.R.T)*b)/np.sum(a*a))
    if abs(fitted.scale-1)>.1:
        warnings.append('The fitted scale differs from one by over 10%; verify physical measurements and coordinate units.')
    proper=fit_rigid(source,target)
    report=dict(rms_mm=float(np.sqrt(np.mean(errors**2))),max_error_mm=float(errors.max()),
                errors_mm=errors.tolist(),xyz_errors_mm=(residual*1000).tolist(),
                leave_one_out_mm=held,leave_one_out_rms_mm=float(np.sqrt(np.mean(np.square(held)))),
                leave_one_out_scale_factors=held_scales,
                leave_one_out_method='reestimate_median_scale_and_pose_using_other_nine_points',
                translation_only_rms_mm=float(np.sqrt(np.mean(np.sum((source+translation-target)**2,axis=1)))*1000),
                rotation_deg=angle,spread_mm=(spread*1000).tolist(),warnings=warnings,
                model='robot_median_scale_v1',handedness_change=bool(np.linalg.det(fitted.R)<0),
                source_basis_change=fitted.source_basis_change.tolist(),scale_applied=True,scale=fitted.scale,
                scale_estimation=scale_estimation,
                unscaled_rms_mm=float(np.sqrt(np.mean(np.sum((unscaled.apply(source)-target)**2,axis=1)))*1000),
                external_validation=dict(status='pending',expected_points=5,points=0,used_for_fitting=False),
                handedness_observable=handedness_observable,
                diagnostic_similarity_scale=scale,
                proper_rigid_rms_mm=float(np.sqrt(np.mean(np.sum((proper.apply(source)-target)**2,axis=1)))*1000),
                physical_accuracy_verified=False)
    report['numerical_checks_passed']=bool(handedness_observable and .5<=fitted.scale<=2 and report['rms_mm']<=8
                                         and report['max_error_mm']<=15 and report['leave_one_out_rms_mm']<=12)
    return fitted,report
