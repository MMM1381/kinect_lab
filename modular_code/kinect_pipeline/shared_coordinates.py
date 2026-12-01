"""Explicit output bases for the shared grid frame; camera poses stay proper."""
from copy import deepcopy
import json
import threading
import numpy as np

_export_lock = threading.Lock()


def validate_handedness(value):
    if value not in ('right', 'left'):
        raise ValueError('Choose right-handed or left-handed shared coordinates')
    return value


def shared_basis(handedness='right'):
    return np.diag([1., 1., -1. if validate_handedness(handedness) == 'left' else 1.])


def rebase_recipe(recipe, handedness):
    """Change Z convention while retaining the same physical spatial selections."""
    result = deepcopy(recipe)
    handedness = validate_handedness(handedness)
    if result.get('shared_frame_handedness', 'right') != handedness:
        steps = result['steps']
        box = steps['box']
        box['min_m'][2], box['max_m'][2] = -box['max_m'][2], -box['min_m'][2]
        polygon = steps['polygon']
        if 'z' in polygon['plane']:
            axis = polygon['plane'].index('z')
            for point in polygon['vertices']:
                point[axis] *= -1
        else:
            polygon['min_m'], polygon['max_m'] = -polygon['max_m'], -polygon['min_m']
        plane = steps['plane']
        for point in plane['points']:
            point[2] *= -1
        if plane['axis'] == 'z':
            plane['axis_sign'] = -plane.get('axis_sign', 1)
    result['shared_frame_handedness'] = handedness
    return result


def rebase_arrays(arrays, handedness):
    """Create a shared-coordinate export without changing its saved source files."""
    metadata = json.loads(str(arrays['metadata']))
    if metadata.get('frame_kind') != 'shared':
        raise ValueError('Handedness switching applies to shared clouds, not robot coordinates')
    handedness = validate_handedness(handedness)
    previous = metadata.get('shared_frame_handedness', 'right')
    basis = shared_basis(previous) @ shared_basis(handedness)
    result = dict(arrays)
    for key in ('points', 'color_pixel_xyz', 'normals'):
        if key in result:
            result[key] = (result[key] @ basis.T).astype(result[key].dtype)
    metadata.update(shared_frame_handedness=handedness,
                    canonical_shared_frame_handedness='right',
                    shared_basis_from_canonical=shared_basis(handedness).tolist())
    if previous != handedness and metadata.get('processing_recipe'):
        metadata['processing_recipe'] = rebase_recipe(metadata['processing_recipe'], handedness)
    result['metadata'] = json.dumps(metadata)
    return result


def shared_cloud_output(lab, workspace_id, scene_id, handedness, kind):
    """Cached, separate exports for either basis, including already saved scenes."""
    from .raw_scene import digest
    from .storage import save_ply
    from .viewer import create_viewer

    validate_handedness(handedness)
    if kind not in ('cloud', 'ply', 'viewer'):
        raise ValueError('Choose a cloud, PLY or viewer output')
    scene = lab.owned('scene', scene_id, workspace_id)
    if scene['status'] != 'complete':
        raise ValueError('Complete this scene before viewing its shared coordinates')
    source = lab.store.artifact(scene['cloud'])
    with np.load(source, allow_pickle=False) as bundle:
        metadata = json.loads(str(bundle['metadata']))
        if metadata.get('frame_kind') != 'shared':
            raise ValueError('Choose a shared-frame scene')
        if metadata.get('shared_frame_handedness', 'right') == handedness:
            return lab.store.artifact(scene[kind])
        key = digest(source) + '_' + handedness
        folder = lab.store.directory(workspace_id, 'shared_outputs', scene_id) / key
        with _export_lock:
            folder.mkdir(parents=True, exist_ok=True)
            cloud = folder / 'cloud.npz'
            if not cloud.exists():
                arrays = rebase_arrays({k: bundle[k] for k in bundle.files}, handedness)
                temporary = folder / 'pending.npz'
                np.savez_compressed(temporary, **arrays)
                temporary.replace(cloud)
            if kind == 'cloud':
                return cloud
            if kind == 'viewer':
                viewer = cloud.with_suffix('.viewer.html')
                if not viewer.exists():
                    create_viewer(cloud, open_browser=False)
                return viewer
            ply = cloud.with_suffix('.ply')
            if not ply.exists():
                with np.load(cloud, allow_pickle=False) as converted:
                    save_ply(ply, converted['points'], converted['colors'])
            return ply
