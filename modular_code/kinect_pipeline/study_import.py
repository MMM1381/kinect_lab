"""Import archived two-camera study bursts into an isolated editor workspace."""

from copy import deepcopy
import json
from pathlib import Path

from .acquisition import Progress
from .lab import record
from .processing import default_recipe
from .raw_scene import archive_scene, digest
from .storage import load_frame, write_json
from .transforms import RigidTransform


def import_study(lab, folder, calibration_id='grid_lower__01', progress=None):
    """Keep original bundles in place and snapshot calibration in a new workspace.

    Requires the study directory to be inside this LabStore so normal artifact
    containment and hash verification continue to apply. Repeated imports resume
    the same workspace and never replace a user's edited scene draft.
    """
    folder = Path(folder).resolve()
    progress = progress or Progress()
    if not folder.is_relative_to(lab.store.root):
        raise ValueError('Keep the complete study folder inside the application data root before importing')
    accepted = json.loads((folder/'accepted_scenes.json').read_text())
    records = json.loads((folder/'captures.json').read_text())
    candidates = folder/'calibration_candidates.json'
    protocol = json.loads((folder/'protocol.json').read_text())
    if digest(candidates) != protocol['calibration_source_sha256']:
        raise ValueError('The study calibration archive changed')
    model = next((m for m in json.loads(candidates.read_text())['models']
                  if m['id'] == calibration_id), None)
    if model is None:
        raise ValueError('Choose a calibration present in the study archive')
    annotations = json.loads((folder/'annotations.json').read_text())
    first = json.loads((folder/'reference/camera_1/calibration.json').read_text())
    if bool(first['synthetic']) != bool(lab.acquisition.synthetic):
        raise ValueError('Import real and simulated studies into matching application modes')
    source_key = dict(folder=lab.store.relative(folder/'accepted_scenes.json'),
                      calibration_id=calibration_id, calibration_sha256=digest(candidates))
    workspace = next((w for w in lab.store.list('workspace')
                      if w.get('imported_study') == source_key), None)
    if workspace is None:
        # Validate source identities before creating records.
        for scene in accepted.values():
            chosen = [r for r in records if r['label'] in scene['full_capture_labels']]
            if sorted(r['camera_id'] for r in chosen) != ['1', '2']:
                raise ValueError('This importer needs one full burst per camera for each scene')
            for source in chosen:
                path = lab.store.artifact(source['frame'])
                if digest(path) != source['frame_sha256']:
                    raise ValueError('An accepted source reference changed')
        workspace = lab.create_workspace('Saved ball-alignment scenes', 2)
        workspace.update(imported_study=source_key)
        lab.store.save('workspace', workspace, replace=True)
    if not all(c['calibration_id'] for c in workspace['cameras'].values()):
        workspace['shared_frame']['axes_confirmed'] = True
        anchor = RigidTransform(first['R'], first['t'])
        relative = RigidTransform(model['transform']['R'], model['transform']['t'])
        poses = {'1': anchor,
                 '2': RigidTransform(anchor.R @ relative.R, anchor.R @ relative.t + anchor.t)}
        with lab.store.transaction() as tx:
            for camera, pose in poses.items():
                source = json.loads((folder/f'reference/camera_{camera}/calibration.json').read_text())
                profile = deepcopy(source)
                profile.update(id=record()['id'], workspace_id=workspace['id'],
                               shared_frame_id=workspace['shared_frame']['id'],
                               target_frame='shared:'+workspace['shared_frame']['id'],
                               R=pose.R.tolist(), t=pose.t.tolist(),
                               imported_study=source_key)
                if camera == '2':
                    # The external study fit is not a newly validated robot
                    # calibration. Preserve its diagnostics without borrowing
                    # the previous camera profile's passing check.
                    profile['report'] = dict(profile['report'], numerical_checks_passed=False,
                                             numerical_validation_domain='external_study_grid',
                                             study_fit=model['fit'])
                path = lab.store.directory(workspace['id'], 'calibrations', profile['id'])/'calibration.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(path, profile)
                profile.update(path=lab.store.relative(path), sha256=digest(path))
                tx.put('calibration', profile)
                workspace['cameras'][camera].update(
                    sensor_id=source['sensor_id'], mount_id=source['pose_id'],
                    status='ready', calibration_id=profile['id'], confirmed_run_id=None)
            tx.put('workspace', workspace, replace=True)
    workspace_id = workspace['id']
    imported = []
    for scene_name, acceptance in sorted(accepted.items()):
        progress.check()
        existing = next((s for s in lab.store.list('scene', workspace_id)
                         if s.get('imported_scene') == scene_name and s.get('scene_kind') == 'raw'), None)
        if existing and existing['status'] == 'complete':
            imported.append(existing)
            continue
        scene = existing or record(
            workspace_id, name='Random '+scene_name.replace('_', ' ').title(),
            camera_ids=['1', '2'], captures={},
            calibrations={c: workspace['cameras'][c]['calibration_id'] for c in ('1', '2')},
            status='collecting', shared_frame_id=workspace['shared_frame']['id'],
            quality_profile='balanced', voxel_mm=3., strict=False, synthetic=workspace['synthetic'],
            application_run_id=lab.run_id, raw_schema_version=1, scene_kind='raw',
            imported_scene=scene_name, imported_study=source_key)
        if existing is None:
            lab.store.save('scene', scene)
        chosen = [r for r in records if r['label'] in acceptance['full_capture_labels']]
        for source in chosen:
            camera = source['camera_id']
            if camera in scene['captures']:
                continue
            path = lab.store.artifact(source['frame'])
            if digest(path) != source['frame_sha256']:
                raise ValueError('An accepted reference frame changed')
            frame = load_frame(path)
            if frame.metadata['sensor_id'] != source['sensor_id'] or frame.metadata['pose_id'] != source['pose_id']:
                raise ValueError('Study source sensor or mounting changed')
            capture = record(
                workspace_id, camera_id=camera, purpose='scene', round_id=None, scene_id=scene['id'],
                shared_frame_id=scene['shared_frame_id'], pose_id=source['pose_id'],
                calibration_id=scene['calibrations'][camera], synthetic=workspace['synthetic'],
                application_run_id=lab.run_id, sensor_geometry=None, sensor_geometry_sha256=None,
                frame=lab.store.relative(path), sensor_id=source['sensor_id'],
                source_frame=frame.metadata['camera_frame'], array_sha256=frame.metadata['array_sha256'],
                sensor_type=frame.metadata.get('sensor_type', 'kinect_v1'),
                rgb_size=[frame.rgb.shape[1], frame.rgb.shape[0]],
                depth_size=[frame.depth_mm.shape[1], frame.depth_mm.shape[0]])
            with lab.store.transaction() as tx:
                tx.put('capture', capture)
                scene['captures'][camera] = capture['id']
                tx.put('scene', scene, replace=True)
        progress.log(f'Importing {scene["name"]} with complete native bursts…')
        result = archive_scene(lab, workspace_id, scene, progress)
        recipe = default_recipe('raw')
        recipe['steps']['depth'].update(enabled=True, min_m=.65, max_m=4.)
        recipe['steps']['edges'].update(enabled=True, margin_px=2, jump_mm=20.)
        recipe['steps']['temporal_fusion']['enabled'] = True
        recipe['steps']['multi_ball_alignment'].update(
            enabled=True, source_scene_id=result['id'], reference_camera_id='1',
            circumference_mm=210., boxes={c: annotations[scene_name][c]['balls'] for c in ('1', '2')})
        # Previously human-marked search boxes are retained as editable scene
        # annotations, not presented as automatic detections.
        lab.store.save('processing_draft', record(workspace_id, scene_id=result['id'], recipe=recipe))
        imported.append(result)
    return dict(workspace_id=workspace_id, workspace_name=workspace['name'],
                scenes=[dict(id=s['id'], name=s['name']) for s in imported])
