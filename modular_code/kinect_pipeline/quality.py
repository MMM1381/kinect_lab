"""Reject uncertain measurements. Never fill holes, move XYZ, or borrow old maps."""
from dataclasses import dataclass, asdict
import cv2
import numpy as np

@dataclass(frozen=True)
class QualityConfig:
    profile: str = 'conservative'
    min_depth_mm: int = 800
    max_depth_mm: int = 4000
    jump_mm: float = 20
    edge_margin: int = 2
    temporal_range_mm: float = 10
    min_valid_fraction: float = .9
    color_margin: int = 2
    foreground_margin: int = 3

    def validate(self):
        if self.profile not in ('conservative','balanced'):
            raise ValueError('Unknown quality profile')
        if not all(np.isfinite(v) for k,v in asdict(self).items() if k!='profile'):
            raise ValueError('Quality thresholds must be finite')
        if not (800 <= self.min_depth_mm < self.max_depth_mm <= 4000):
            raise ValueError('Default-mode depth limits must be inside 800..4000 mm')
        if min(self.edge_margin, self.color_margin, self.foreground_margin) < 0:
            raise ValueError('Margins must be nonnegative')
        if self.jump_mm <= 0 or self.temporal_range_mm <= 0 or not 0 < self.min_valid_fraction <= 1:
            raise ValueError('Invalid quality thresholds')

def quality_profile(name='balanced', edge_margin=None, temporal_range_mm=None):
    """Cloud policy; calibration continues to use the conservative default."""
    if name not in ('balanced','conservative'):raise ValueError('Unknown quality profile')
    return QualityConfig(profile=name, edge_margin=(1 if name=='balanced' else 2) if edge_margin is None else edge_margin,
                         color_margin=1 if name=='balanced' else 2,
                         temporal_range_mm=10 if temporal_range_mm is None else temporal_range_mm)

def dilate(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), np.ones((2*radius+1, 2*radius+1), np.uint8)).astype(bool)

def assess(frame, burst, config=QualityConfig(), foreground=None, return_stages=False):
    config.validate(); frame.validate()
    for other in burst:
        other.validate()
        for k in ('sensor_id', 'capture_id', 'camera_frame'):
            if other.metadata[k] != frame.metadata[k]:
                raise ValueError('Temporal filtering requires one stationary sensor/capture')
    unique_times = {b.metadata['depth_timestamp_ms'] for b in burst}
    if len(unique_times) < 3 or frame.metadata['depth_timestamp_ms'] not in unique_times:
        raise ValueError('Need three distinct burst frames including the reference')
    if max(unique_times)-min(unique_times) > 5000:
        raise ValueError('Burst exceeds five seconds; capture a short stationary burst')
    d = frame.depth_mm.astype(np.float32)
    valid = (d >= config.min_depth_mm) & (d <= config.max_depth_mm)
    risk = ~valid
    for axis in (0, 1):
        diff = np.abs(np.diff(d, axis=axis)) > config.jump_mm
        a=[slice(None)]*2; b=a.copy(); a[axis]=slice(None,-1); b[axis]=slice(1,None)
        risk[tuple(a)] |= diff; risk[tuple(b)] |= diff
    edge_seed=risk.copy()
    risk = dilate(edge_seed, config.edge_margin)
    if config.edge_margin:
        risk[:config.edge_margin] = True
        risk[-config.edge_margin:] = True
        risk[:, :config.edge_margin] = True; risk[:, -config.edge_margin:] = True
    stack = np.stack([b.depth_mm for b in burst]).astype(np.float32)
    measured = (stack >= config.min_depth_mm) & (stack <= config.max_depth_mm)
    lo = np.min(np.where(measured, stack, np.inf), axis=0)
    hi = np.max(np.where(measured, stack, -np.inf), axis=0)
    if config.profile=='balanced':
        # One bad burst frame must not invalidate a stable reference sample.
        # Accept only a >=90% cluster within +/-5 mm of its median, AND require
        # the actual reference measurement to belong to that same cluster.
        count=measured.sum(axis=0)
        ordered=np.sort(np.where(measured,stack,np.inf),axis=0)
        lower=np.take_along_axis(ordered,np.maximum((count-1)//2,0)[None],axis=0)[0]
        upper=np.take_along_axis(ordered,np.maximum(count//2,0)[None],axis=0)[0]
        median=np.where(count>0,(lower+upper)/2,0)
        consistent=measured & (np.abs(stack-median)<=config.temporal_range_mm/2)
        stable=(consistent.mean(axis=0)>=config.min_valid_fraction) & (np.abs(d-median)<=config.temporal_range_mm/2)
    else:
        stable = (measured.mean(axis=0) >= config.min_valid_fraction) & ((hi-lo) <= config.temporal_range_mm)
    geometry = valid & ~risk & stable
    color_h,color_w = frame.rgb.shape[:2]
    uv = frame.color_uv
    u, v = uv[..., 0], uv[..., 1]
    inside = (u >= 0) & (u < color_w) & (v >= 0) & (v < color_h)
    # Pixel collisions: retain only the frontmost native sample. Close competing
    # depths are not averaged into a made-up position.
    yy, xx = np.nonzero(valid & inside)
    index = v[yy,xx] * color_w + u[yy,xx]
    order = np.lexsort((xx, yy, d[yy,xx], index))
    selected = order[np.r_[True, np.diff(index[order]) != 0]] if len(order) else order
    winner = np.zeros_like(valid); winner[yy[selected],xx[selected]] = True
    projected_risk = np.zeros((color_h,color_w),bool)
    # Geometry already carries its native-grid inset. Project the ORIGINAL edge
    # seed for RGB protection rather than dilating the inset a second time.
    color_risk_source=edge_seed if config.profile=='balanced' else risk
    ry, rx = np.nonzero(color_risk_source & inside)
    projected_risk[v[ry,rx],u[ry,rx]] = True
    projected_risk = dilate(projected_risk, config.color_margin)
    color_safe = np.zeros_like(valid)
    color_safe[inside] = ~projected_risk[v[inside],u[inside]]
    if foreground is not None:
        if foreground.shape != frame.rgb.shape[:2] or foreground.dtype != np.uint8:
            raise ValueError('Foreground must be native RGB-grid uint8 mask')
        fg = cv2.erode((foreground>0).astype(np.uint8), np.ones((2*config.foreground_margin+1,)*2,np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        color_safe[inside] &= fg[v[inside],u[inside]]
    accepted = geometry & inside & winner & color_safe
    report = {'thresholds': asdict(config), 'total_pixels': d.size,
              'valid_depth': int(valid.sum()), 'geometry_safe': int(geometry.sum()),
              'accepted_colored_points': int(accepted.sum()),
              'rejected_edge_or_missing': int((valid & risk).sum()),
              'rejected_temporal': int((valid & ~stable).sum()),
              'rejected_color_projection':int((geometry & inside & ~color_safe).sum()),
              'rejected_color_collision':int((geometry & inside & color_safe & ~winner).sum()),
              'rejected_outside_color':int((geometry & ~inside).sum()),
              'temporal_method':'median consensus with reference membership' if config.profile=='balanced' else 'full burst range',
              'color_edge_method':'project raw edge seeds, then inset once' if config.profile=='balanced' else 'project dilated depth risks, then inset again',
              'temporal_frames': len(burst), 'object_mask_used': foreground is not None,
              'confidence': 'conservative heuristics; not a probability or metric certification'}
    if return_stages:
        return accepted,geometry,report,{'valid_depth':valid,'edge_seed':edge_seed,'spatial_safe':valid & ~risk,
                 'temporal_safe':valid & stable,'geometry_safe':geometry,'inside_color':inside,
                 'frontmost_color_sample':winner,'color_safe':color_safe,'accepted':accepted}
    return accepted, geometry, report

def color_pixel_map(frame, accepted, points):
    result = np.full(frame.rgb.shape, np.nan, np.float32)
    yy, xx = np.nonzero(accepted)
    uv = frame.color_uv[yy,xx]
    result[uv[:,1],uv[:,0]] = points
    return result
