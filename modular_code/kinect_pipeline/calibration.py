"""Physical target correspondences, ordering checks and held-out rigid validation."""
from pathlib import Path
import json
import cv2
import numpy as np
from .transforms import fit_rigid
from .storage import write_json

DEFAULT_MAX_PLANE_CORRECTION_M = .005

def ray_fit_limit_m(coefficients, depth_m):
    """Bound inversion noise from +/- half a pixel on both SDK color axes.

    Triangle inequality gives a conservative bound for the fitted local Jacobian.
    Reject maps whose own quantization uncertainty exceeds a 3 mm budget.
    """
    quantization=.5*(np.linalg.norm(coefficients[0])+np.linalg.norm(coefficients[1]))*depth_m
    if not np.isfinite(quantization) or quantization>.003:
        raise ValueError('Local color-map quantization bound exceeds 3 mm')
    return max(.002,float(quantization)),float(quantization)

def grid_count(config):
    mode=config.get('calibration_mode','two_sheets')
    if mode not in ('single_grid','two_sheets'):raise ValueError('Unknown calibration mode')
    return 1 if mode=='single_grid' else 2

def target_points(config):
    if config['units'] != 'meters':
        raise ValueError('Robot target coordinates must use meters')
    dx, dy = np.asarray(config['spacing_m'], float)
    if grid_count(config)==1:
        origin=np.asarray(config['robot_anchors_m']['sheet1_0'],float)
        if origin.shape!=(3,) or not np.isfinite(origin).all() or not np.isfinite([dx,dy]).all() or min(dx,dy)<=0:
            raise ValueError('Invalid single-grid origin or spacing')
        if config.get('robot_handedness')!='left':raise ValueError('Single-grid mode requires the configured left-handed robot convention')
        return np.array([[col*dx,row*dy,0] for row in range(3) for col in range(3)])+origin
    offset = np.asarray(config['sheet2_offset_m'], float)
    if dx <= 0 or dy <= 0 or offset.shape != (3,):
        raise ValueError('Invalid target dimensions')
    a = config['robot_anchors_m']
    origin = np.asarray(a['sheet1_0'],float)
    board_basis = np.column_stack(([2*dx,0,0], [0,2*dy,0], offset))
    robot_basis = np.column_stack([np.asarray(a[k],float)-origin for k in ('sheet1_2','sheet1_6','sheet2_0')])
    if abs(np.linalg.det(board_basis)) < 1e-8:
        raise ValueError('Sheet 2 must have a measured height offset for this target')
    basis = robot_basis @ np.linalg.inv(board_basis)
    # Board convention can be left handed; the FINAL camera->robot rotation cannot.
    scales = np.linalg.svd(basis, compute_uv=False)
    if np.max(np.abs(scales-1)) > .01:
        raise ValueError(f'Robot anchors and target dimensions disagree (>1% metric distortion): {scales}')
    local = np.array([[col*dx,row*dy,0] for row in range(3) for col in range(3)])
    board = np.vstack([local, local+offset])
    return board @ basis.T + origin

def sample_centers(frame, safe_geometry, pixels, measured_plane=None, *,
                   max_plane_correction_m=DEFAULT_MAX_PLANE_CORRECTION_M):
    """Use native SDK XYZ; never read native depth at RGB coordinates.

    Fit a small measured local plane then intersect the nearest SDK depth ray.
    Mapping quantization remains visible in the report, not hidden by a fit.
    """
    rgb_bounds = [frame.rgb.shape[1],frame.rgb.shape[0]]
    color_scale = max(frame.rgb.shape[1]/frame.depth_mm.shape[1],frame.rgb.shape[0]/frame.depth_mm.shape[0],1)
    yy, xx = np.nonzero(safe_geometry)
    uv = frame.color_uv[yy,xx]
    inbounds = np.all((uv>=0) & (uv<rgb_bounds),axis=1)
    yy,xx,uv = yy[inbounds],xx[inbounds],uv[inbounds]
    points, details = [], []
    used = set()
    for i, pixel in enumerate(pixels):
        dist2 = ((uv-np.asarray(pixel,float))**2).sum(1)
        if not len(dist2) or dist2.min()>(1.5*color_scale)**2:
            raise ValueError(f'Point {i}: no reliable SDK sample within the native depth sampling footprint')
        nearest = int(np.lexsort((frame.xyz_m[yy,xx,2],dist2))[0]); y,x=int(yy[nearest]),int(xx[nearest])
        if (y,x) in used:
            raise ValueError('Two calibration centers selected the same depth sample')
        used.add((y,x))
        region=(slice(max(0,y-3),y+4),slice(max(0,x-3),x+4))
        patch = frame.xyz_m[region]
        mapped=frame.color_uv[region]
        keep = safe_geometry[region] & np.all((mapped>=0)&(mapped<rgb_bounds),axis=2)
        keep &= np.linalg.norm(mapped-np.asarray(pixel),axis=2)<=5*color_scale
        values = patch[keep].astype(float)
        if len(values)<12:
            raise ValueError(f'Point {i}: insufficient local plane support')
        if measured_plane is None:
            center = values.mean(axis=0)
            _,_,vt = np.linalg.svd(values-center)
            normal=vt[-1]
        else:
            center=np.asarray(measured_plane['center_m']);normal=np.asarray(measured_plane['normal'])
        residual = np.abs((values-center)@normal)
        if np.percentile(residual,95)>.005:
            raise ValueError(f'Point {i}: local surface not planar within 5 mm')
        # Fit local SDK ray directions against their measured color coordinates.
        # The map is integer-quantized; nearby samples estimate the continuous
        # center ray instead of repeatedly snapping to one depth pixel.
        if hasattr(frame,'profile'):
            from .sensor_geometry import rgb_ray_native
            ray_origin,ray=rgb_ray_native(pixel,frame.profile)
            ray_residual_m=np.zeros(len(values))
            ray_limit=quantization_bound=0.0
            ray_method='continuous calibrated RGB ray, including RGB/depth optical-center separation'
        else:
            color_offsets=mapped[keep].astype(float)-np.asarray(pixel)
            design=np.column_stack((color_offsets,np.ones(len(values))))
            if np.linalg.matrix_rank(design)<3:
                raise ValueError(f'Point {i}: local mapping does not span both color axes')
            rays=values[:,:2]/values[:,2,None]
            coefficients,_,_,_=np.linalg.lstsq(design,rays,rcond=None)
            ray_residual_m=np.linalg.norm(design@coefficients-rays,axis=1)*values[:,2]
            ray_limit,quantization_bound=ray_fit_limit_m(coefficients,float(np.median(values[:,2])))
            if np.percentile(ray_residual_m,95)>ray_limit:
                raise ValueError(f'Point {i}: local subpixel ray fit error exceeds its {ray_limit*1000:.2f} mm quantization-aware limit')
            ray=np.r_[coefficients[-1],1.0]
            ray_origin=np.zeros(3)
            ray_method='local affine fit of SDK rays to integer color map, evaluated at subpixel RGB center'
        denominator = normal@ray
        if abs(denominator)<1e-8:
            raise ValueError('Degenerate plane intersection')
        point = ray_origin+ray*((normal@(center-ray_origin))/denominator)
        depth_anchor=ray_origin+ray*((frame.xyz_m[y,x,2]-ray_origin[2])/ray[2])
        correction=float(np.linalg.norm(point-depth_anchor))
        if correction > max_plane_correction_m:
            raise ValueError(f'Point {i}: plane correction exceeds {max_plane_correction_m * 1000:g} mm')
        points.append(point)
        details.append({'depth_pixel_xy':[x,y], 'mapped_rgb_xy':uv[nearest].tolist(),
                        'selection_rgb_xy':list(pixel), 'mapping_distance_pixels':float(np.sqrt(dist2[nearest])),
                        'plane_rms_m':float(np.sqrt(np.mean(residual**2))),
                        'plane_support':len(values), 'plane_correction_m':correction,
                        'max_plane_correction_m':max_plane_correction_m,
                        'subpixel_ray_fit_p95_m':float(np.percentile(ray_residual_m,95)),
                        'subpixel_ray_fit_limit_m':ray_limit,
                        'color_map_quantization_bound_m':quantization_bound,
                        'plane_method':'measured_sheet_plane' if measured_plane is not None else 'local_measured_patch',
                        'ray_method':ray_method})
    return np.asarray(points),details

def sheet_plane(frame, geometry, pixels):
    """Fit only observed points inside the RGB hull of one flat printed sheet."""
    polygon=cv2.convexHull(np.asarray(pixels,np.float32)).reshape(-1,2)
    rgb_bounds=[frame.rgb.shape[1],frame.rgb.shape[0]]
    mask=np.zeros(frame.rgb.shape[:2],np.uint8)
    cv2.fillConvexPoly(mask,np.rint(polygon).astype(np.int32),1)
    yy,xx=np.nonzero(geometry);uv=frame.color_uv[yy,xx]
    inside=np.all((uv>=0)&(uv<rgb_bounds),axis=1)
    yy,xx,uv=yy[inside],xx[inside],uv[inside]
    selected=mask[uv[:,1],uv[:,0]]>0
    values=frame.xyz_m[yy[selected],xx[selected]].astype(float)
    if len(values)<100:raise ValueError('Insufficient measured sheet-plane support')
    center=values.mean(0);_,_,vt=np.linalg.svd(values-center,full_matrices=False);normal=vt[-1]
    residual=np.abs((values-center)@normal)
    if np.percentile(residual,95)>.005:
        raise ValueError('Measured sheet is not planar within 5 mm')
    return {'center_m':center.tolist(),'normal':normal.tolist(),'support':len(values),
            'residual_p95_m':float(np.percentile(residual,95)),
            'rms_m':float(np.sqrt(np.mean(residual**2)))}

def diagnostics(camera, robot, spacing, threshold=.005, point_indices=None, sheet_count=2):
    camera=np.asarray(camera,float);robot=np.asarray(robot,float)
    if sheet_count not in (1,2):raise ValueError('Need one or two grids')
    total=9*sheet_count
    indices=np.arange(total) if point_indices is None else np.asarray(point_indices)
    if (indices.shape!=(len(camera),) or camera.shape!=(len(indices),3) or robot.shape!=camera.shape
        or indices.dtype.kind not in 'iu' or len(set(indices.tolist()))!=len(indices)
        or np.any((indices<0)|(indices>=total))
        or any(np.sum(indices//9==sheet)<8 for sheet in range(sheet_count))):
        raise ValueError('Calibration requires at least eight distinct measured centers per sheet with original grid indices')
    transform=fit_rigid(camera,robot)
    u,_,vt=np.linalg.svd((camera-camera.mean(0)).T@(robot-robot.mean(0)))
    unconstrained=vt.T@u.T
    unconstrained_error=np.linalg.norm((camera-camera.mean(0))@unconstrained.T+robot.mean(0)-robot,axis=1)
    error=np.linalg.norm(transform.apply(camera)-robot,axis=1)
    loo=[]
    for i in range(len(camera)):
        keep=np.arange(len(camera))!=i
        trial=fit_rigid(camera[keep],robot[keep])
        loo.append(float(np.linalg.norm(trial.apply(camera[i])-robot[i])))
    boards=[];spacing_errors=[]
    for sheet in range(sheet_count):
        grid=np.full((9,3),np.nan)
        selected=indices//9==sheet
        grid[indices[selected]%9]=camera[selected]
        grid=grid.reshape(3,3,3)
        dx=np.linalg.norm(np.diff(grid,axis=1),axis=2)
        dy=np.linalg.norm(np.diff(grid,axis=0),axis=2)
        spacing_errors.extend(np.abs(dx[np.isfinite(dx)]-spacing[0]))
        spacing_errors.extend(np.abs(dy[np.isfinite(dy)]-spacing[1]))
        flat=camera[selected];center=flat.mean(0)
        _,sing,vt=np.linalg.svd(flat-center)
        boards.append({'x_spacing_m':[[float(v) if np.isfinite(v) else None for v in row] for row in dx],
                       'y_spacing_m':[[float(v) if np.isfinite(v) else None for v in row] for row in dy],
                       'measured_centers':len(flat),
                       'plane_rms_m':float(np.sqrt(np.mean(((flat-center)@vt[-1])**2)))})
    centered_camera=camera-camera.mean(0);centered_robot=robot-robot.mean(0)
    diagnostic_scale=float(np.sum((centered_camera@transform.R.T)*centered_robot)/np.sum(centered_camera**2))
    scale_discrepancy=abs(diagnostic_scale-1)
    report={'diagnostic_similarity_scale':diagnostic_scale,
            'scale_discrepancy_fraction':scale_discrepancy,'scale_applied':False,
            'geometry_warnings':(['Sampled grid size differs from configured geometry by more than 2%; verify printed spacing, selected centers and depth measurements.'] if scale_discrepancy>.02 else []),
            'fit_rms_m':float(np.sqrt(np.mean(error**2))), 'fit_max_m':float(error.max()),
            'point_indices':indices.tolist(),'excluded_point_indices':sorted(set(range(total))-set(indices.tolist())),
            'sheet_count':sheet_count,
            'numerical_validation_domain':'calibration_plane_only' if sheet_count==1 else 'two_target_planes',
            'unconstrained_determinant':float(np.linalg.det(unconstrained)),
            'unconstrained_rms_m':float(np.sqrt(np.mean(unconstrained_error**2))),
            # For a plane the unconstrained SVD determinant is arbitrary: its
            # null-space normal has no measured sign. Physical XY order and the
            # same-handed proper-rotation constraint determine the normal sign.
            'reflection_preferred':bool(sheet_count==2 and np.linalg.det(unconstrained)<0),
            'reflection_test_applicable':sheet_count==2,
            'normal_sign_method':'physical XY order and determinant +1 in the configured coordinate conventions',
            'camera_direction_robot_positive_z':transform.R.T[:,2].tolist(),
            'point_errors_m':error.tolist(),'leave_one_out_errors_m':loo,
            'leave_one_out_max_m':max(loo),'spacing_max_error_m':float(max(spacing_errors)),
            'boards':boards,'threshold_m':threshold,
            'numerical_checks_passed':bool(error.max()<threshold and max(loo)<threshold and max(spacing_errors)<threshold),
            'physical_accuracy_verified':False,
            'note':'Leave-one-out checks reuse this capture and provisional target geometry. Independent robot checkpoints are required.'}
    return transform,report

def sample_burst_centers(frames, geometry_masks, reference_pixels, plane_mode='local', *,
                         max_plane_correction_m=DEFAULT_MAX_PLANE_CORRECTION_M):
    """Reduce calibration noise only, using corresponding stationary observations.

    Each frame uses its OWN detected RGB center, SDK map and local plane. Failed
    observations are reported. No transform residual is used to select data.
    """
    points=[];report=[]
    calibrated=all(hasattr(frame,'profile') for frame in frames)
    if calibrated:
        from .sensor_calibration import subpixel_centers
        refine=lambda frame,pixels:subpixel_centers(frame.rgb,pixels).tolist()
        if plane_mode=='local' and len(reference_pixels)==9:
            plane_mode='sheet'
    else:
        refine=lambda frame,pixels:[detect_square_center(frame.rgb,pixel) for pixel in pixels]
    planes={}
    if plane_mode not in ('local','sheet'):raise ValueError('Unknown plane mode')
    if plane_mode=='sheet':
        for frame,geometry in zip(frames,geometry_masks):
            if len(reference_pixels) not in (9,18):raise ValueError('Sheet-plane sampling requires complete grids')
            for sheet in range(len(reference_pixels)//9):
                centers=refine(frame,reference_pixels[sheet*9:sheet*9+9])
                if any(np.linalg.norm(np.asarray(a)-b)>2 for a,b in zip(centers,reference_pixels[sheet*9:sheet*9+9])):
                    raise ValueError('Sheet moved by more than two RGB pixels during burst')
                planes[(frame.metadata['frame_id'],sheet)]=sheet_plane(frame,geometry,centers)
    for i,pixel in enumerate(reference_pixels):
        samples=[];details=[];rejected=[]
        for frame,geometry in zip(frames,geometry_masks):
            try:
                center=refine(frame,[pixel])[0]
                if np.linalg.norm(np.asarray(center)-pixel)>2:
                    raise ValueError('RGB center moved by more than two pixels')
                plane=planes.get((frame.metadata['frame_id'],i//9))
                p,detail=sample_centers(frame,geometry,[center],plane,
                                        max_plane_correction_m=max_plane_correction_m)
                samples.append(p[0]);details.append({'frame_id':frame.metadata['frame_id'],**detail[0],
                                                    'sheet_plane':plane})
            except ValueError as e:
                rejected.append({'frame_id':frame.metadata['frame_id'],'reason':str(e)})
        if len(samples)<max(3,int(np.ceil(.75*len(frames)))):
            raise ValueError(f'Center {i}: insufficient valid burst observations ({len(samples)}/{len(frames)}): {rejected}')
        samples=np.asarray(samples);center=np.median(samples,axis=0)
        radius=np.linalg.norm(samples-center,axis=1)
        if np.percentile(radius,95)>.005:
            raise ValueError(f'Center {i}: temporal calibration scatter {np.percentile(radius,95)*1000:.2f} mm exceeds 5 mm')
        points.append(center)
        report.append({'valid_observations':len(samples),'rejected_observations':rejected,
                       'radius_p95_m':float(np.percentile(radius,95)),
                       'observations':details,'method':'coordinate median of measured per-frame plane intersections'})
    return np.asarray(points),report

def detect_square_center(image, click):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    _,binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    scale=max(image.shape[1]/640,image.shape[0]/480)
    contours,_=cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for contour in contours:
        area=cv2.contourArea(contour)
        if not 40*scale**2<area<4000*scale**2 or cv2.pointPolygonTest(contour,tuple(map(float,click)),False)<0:
            continue
        corners=None
        for fraction in (.025,.04,.06):
            candidate=cv2.approxPolyDP(contour,fraction*cv2.arcLength(contour,True),True)
            if len(candidate)==4 and cv2.isContourConvex(candidate):
                corners=candidate;break
        if corners is None:continue
        p=corners[:,0].astype(float)
        # Intersection of diagonals respects projective center; area centroid does not.
        matrix=np.column_stack((p[2]-p[0],-(p[3]-p[1])))
        try: ab=np.linalg.solve(matrix,p[1]-p[0])
        except np.linalg.LinAlgError: continue
        if np.all((ab>0)&(ab<1)):
            candidates.append((area,p[0]+ab[0]*(p[2]-p[0])))
    if not candidates:
        raise ValueError('Click inside an isolated black square')
    return min(candidates,key=lambda p:p[0])[1].tolist()

def select_centers(frame, output, sheet_count=2):
    """Human orders physical grid axes, with undo and explicit saving."""
    if sheet_count not in (1,2):raise ValueError('Need one or two grids')
    total=9*sheet_count
    selected=[];window='Kinect calibration - physical grid order'
    display=frame.rgb[...,::-1].copy()
    message=[f'Click {"SINGLE" if sheet_count==1 else "LOWER"} sheet square 0: physical min X, min Y']
    def on_mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and len(selected)<total:
            try:
                point=detect_square_center(frame.rgb,(x,y))
                if any(p is not None and np.linalg.norm(np.asarray(p)-point)<5 for p in selected):
                    raise ValueError('Square already selected')
                selected.append(point);message[0]=''
            except ValueError as e:message[0]=str(e)
    cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE);cv2.setMouseCallback(window,on_mouse)
    try:
        while True:
            image=display.copy()
            for i,p in enumerate(selected):
                if p is None:continue
                xy=tuple(np.rint(p).astype(int));cv2.circle(image,xy,3,(0,0,255),-1)
                cv2.putText(image,f'{i//9+1}:{i%9}',xy,cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1)
            n=len(selected)
            axis_names=('min','middle','max')
            text=(f'Next {"SINGLE" if sheet_count==1 else "LOWER" if n<9 else "ELEVATED"} sheet square {n%9}: '
                  f'{axis_names[n%3]} X, {axis_names[(n%9)//3]} Y') if n<total else 'Review physical numbering; Enter saves'
            cv2.putText(image,text,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
            cv2.putText(image,'X first. U undo. S skip one/sheet. Q cancel. Enter save.',(8,45),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,255,255),1)
            cv2.putText(image,message[0],(8,470),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1)
            cv2.imshow(window,image);key=cv2.waitKey(30)&255
            if key in (27,ord('q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                raise ValueError('Calibration selection cancelled')
            if key==ord('u') and selected:selected.pop()
            if key==ord('s') and len(selected)<total:
                if all(p is not None for p in selected[(len(selected)//9)*9:]):selected.append(None)
                else:message[0]='Only one skipped center per sheet is allowed'
            if key in (10,13) and len(selected)==total:
                indices=[i for i,p in enumerate(selected) if p is not None]
                write_json(output,{'rgb_pixels_xy':[selected[i] for i in indices],'point_indices':indices,
                                   'exclusion_reasons':{str(i):'Operator skipped unresolvable image center before fitting' for i,p in enumerate(selected) if p is None},
                                   'sensor_id':frame.metadata['sensor_id'],
                                   'array_sha256':frame.metadata['array_sha256'],
                                   'order':'sheet1 then sheet2; row Y=0..2, column X=0..2'})
                return
    finally:cv2.destroyAllWindows()
