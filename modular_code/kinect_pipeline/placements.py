"""Axis-aligned paired-sheet placements measured in one robot-origin session."""
from uuid import uuid4
import numpy as np
from .calibration import target_points

OFFSETS = ((0., -.215, -.111), (0., .215, -.111))


def make_placement(name, offset, elevated_origin, spacing, robot_frame, robot_origin_id):
    offset = np.asarray(offset, float); upper = np.asarray(elevated_origin, float)
    spacing = np.asarray(spacing, float)
    if (offset.shape != (3,) or upper.shape != (3,) or spacing.shape != (2,)
        or not np.isfinite(np.r_[offset,upper,spacing]).all() or np.any(spacing<=0)
        or offset[2] >= 0 or not name.strip() or not robot_origin_id):
        raise ValueError('Use finite XYZ coordinates, positive spacing, and negative offset Z for the elevated sheet')
    # Preserve the original board convention: X/Y agree with robot axes; board
    # offset Z is downward-positive. Robot Z is upward-positive.
    displacement = offset * [1,1,-1]
    lower = upper-displacement
    placement = {'schema_version':1,'units':'meters','robot_frame':robot_frame,
        'calibration_mode':'two_sheets','robot_handedness':'left',
        'robot_origin_id':robot_origin_id,'placement_id':uuid4().hex,'placement_name':name,
        'axis_alignment_confirmed':True,'measurements_verified':False,
        'offset_convention':'sheet2 minus sheet1; XY robot-aligned, negative offset Z means robot +Z height',
        'spacing_m':spacing.tolist(),'sheet2_offset_m':offset.tolist(),
        'sheet2_origin_robot_m':upper.tolist(),
        'robot_anchors_m':{'sheet1_0':lower.tolist(),
            'sheet1_2':(lower+[2*spacing[0],0,0]).tolist(),
            'sheet1_6':(lower+[0,2*spacing[1],0]).tolist(),'sheet2_0':upper.tolist()}}
    target_points(placement)
    return placement

def make_single_placement(name, origin, spacing, robot_frame, robot_origin_id):
    origin=np.asarray(origin,float);spacing=np.asarray(spacing,float)
    if (origin.shape!=(3,) or spacing.shape!=(2,) or not np.isfinite(np.r_[origin,spacing]).all()
        or np.any(spacing<=0) or not name.strip() or not robot_origin_id):
        raise ValueError('Use finite single-grid XYZ, positive spacing and a current robot origin')
    placement={'schema_version':1,'units':'meters','calibration_mode':'single_grid',
        'robot_handedness':'left','robot_frame':robot_frame,'robot_origin_id':robot_origin_id,
        'placement_id':uuid4().hex,'placement_name':name,'axis_alignment_confirmed':True,
        'measurements_verified':False,'spacing_m':spacing.tolist(),
        'board_origin_robot_m':origin.tolist(),'robot_anchors_m':{'sheet1_0':origin.tolist()}}
    target_points(placement)
    return placement


def ask_vector(console, prompt, size):
    while True:
        value=console.ask(prompt+' (meters; comma or space separated)')
        try:
            numbers=np.asarray([float(s) for s in value.replace('(','').replace(')','').replace(',',' ').split()])
            if numbers.shape==(size,) and np.isfinite(numbers).all():return numbers
        except ValueError:pass
        console.tell(f'Enter exactly {size} finite numbers in meters.')


def prompt_placement(console, name, template, robot_origin_id):
    console.tell('Calibration mode 1: one 3x3 grid, 9 points (default). Mode 2: two grids, 18 points.')
    while True:
        mode=console.ask('Calibration mode','1')
        if mode in ('1','2'):break
        console.tell('Choose 1 or 2.')
    console.tell('Robot frame convention: LEFT-handed. The grid must be flat and aligned with robot +X/+Y.')
    if mode=='2':console.tell('Both sheets must be rigid and parallel.')
    console.tell('Square 0 is physical min X/min Y; increasing columns follow robot +X, rows robot +Y.')
    if not console.yes('Confirm that alignment in the CURRENT robot frame',False):
        raise ValueError('Align the sheets before measuring an axis-aligned placement')
    if mode=='1':
        origin=ask_vector(console,'CURRENT robot XYZ of the single-grid square 0 CENTER (min X/min Y)',3)
        spacing=template['spacing_m']
        if not console.yes(f'Use square-center spacing X={spacing[0]*1000:g}, Y={spacing[1]*1000:g} mm?',True):
            while True:
                spacing=ask_vector(console,'Square-center spacing X Y',2)
                if np.all(spacing>0):break
                console.tell('Spacing must be positive.')
        placement=make_single_placement(name,origin,spacing,template['robot_frame'],robot_origin_id)
        console.tell(f'Grid square 0: {origin.tolist()} m; all nine robot Z values are identical.')
        if not console.yes('Use these placement measurements?',True):raise ValueError('Placement measurements not accepted')
        return placement
    console.tell('Offset = sheet 2 minus sheet 1 in the existing board convention: negative Z means elevated robot +Z.')
    console.tell('1: (0, -0.215, -0.111) m; 2: (0, +0.215, -0.111) m; 3: custom offset')
    while True:
        choice=console.ask('Offset option','1')
        if choice in ('1','2'):offset=OFFSETS[int(choice)-1];break
        if choice=='3':
            offset=ask_vector(console,'Custom offset XYZ',3)
            if offset[2]<0:break
            console.tell('Offset Z must be negative for the elevated sheet.');continue
        console.tell('Choose 1, 2, or 3.')
    upper=ask_vector(console,'CURRENT robot XYZ of sheet 2 square 0 CENTER (elevated, min X/min Y)',3)
    spacing=template['spacing_m']
    if not console.yes(f'Use square-center spacing X={spacing[0]*1000:g}, Y={spacing[1]*1000:g} mm?',True):
        while True:
            spacing=ask_vector(console,'Square-center spacing X Y',2)
            if np.all(spacing>0):break
            console.tell('Spacing must be positive.')
    placement=make_placement(name,offset,upper,spacing,template['robot_frame'],robot_origin_id)
    console.tell(f'Derived lower square 0: {placement["robot_anchors_m"]["sheet1_0"]} m')
    console.tell(f'Elevated square 0: {upper.tolist()} m; height {-float(offset[2])*1000:g} mm')
    if not console.yes('Use these placement measurements?',True):raise ValueError('Placement measurements not accepted')
    return placement
