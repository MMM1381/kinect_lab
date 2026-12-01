"""Offline object extraction from saved Kinect sessions; never starts capture."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from uuid import uuid4
import cv2
import numpy as np
from .object_cloud import read_session,masks_to_points,bounded_expand
from .segmentation.catalog import Catalog
from .storage import save_ply,write_json
from .viewer import create_viewer
from .workflow import Console

ROOT=Path(__file__).resolve().parents[1]


def sha256(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):checksum.update(block)
    return checksum.hexdigest()


def list_sessions(root):
    found=[]
    for path in Path(root).rglob('session.json'):
        try:
            data=json.loads(path.read_text(encoding='utf-8'))
            if data.get('status')=='complete' and data.get('views') and data.get('final_cloud'):
                found.append((path.resolve(),len(data['views'])))
        except (ValueError,OSError):continue
    return sorted(found,key=lambda pair:str(pair[0]),reverse=True)


def review_mask(rgb,spec,mask,instances,details,backend):
    window='Object mask review - Y accept, N skip, B correct box, Q stop'
    try:
        while True:
            image=rgb[...,::-1].copy();image[mask]=(image[mask]*.5+np.array([30,220,255])*.5).astype(np.uint8)
            cv2.putText(image,'Y accept | N skip | B correct box | Q stop',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),2)
            cv2.imshow(window,image)
            key=cv2.waitKey(0)&255
            if key==ord('y'):
                return mask,instances,{**details,'review':'operator_accepted'}
            if key==ord('n'):return np.zeros(rgb.shape[:2],bool),[],{**details,'review':'operator_skipped'}
            if key in (ord('q'),27) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:raise KeyboardInterrupt
            if key==ord('b'):
                if backend is None:raise ValueError('Manual SAM2 box correction needs models; rerun without --masks-dir')
                x,y,w,h=cv2.selectROI(window,rgb[...,::-1],showCrosshair=True,fromCenter=False)
                if w>0 and h>0:
                    mask,instances,details=backend.segment_box(rgb,spec,[x,y,x+w,y+h])
    finally:cv2.destroyAllWindows()


def extract(session_path,spec,backend,catalog_path,inset=1,radius_cm=0,min_neighbors=5,expansion_pixels=2,no_open=False,masks_dir=None,review=False,reviewer=None):
    path,session,final,base,views,source_rows=read_session(session_path)
    if inset<0 or expansion_pixels<0 or not np.isfinite(radius_cm) or radius_cm<0 or min_neighbors<1:
        raise ValueError('Margins/radius must be nonnegative; neighbor count must be positive')
    slug=re.sub(r'[^A-Za-z0-9_-]+','_',spec['id']).strip('_') or 'object'
    output=path.parent/'separated_objects'/slug/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:6])
    output.mkdir(parents=True,exist_ok=False)
    report={'schema_version':1,'status':'running','object':spec,'source_session':str(path),'source_session_sha256':sha256(path),
        'source_cloud':str(final),'source_cloud_sha256':sha256(final),'catalog':str(Path(catalog_path).resolve()),
        'catalog_sha256':sha256(catalog_path),'frame':base['meta']['frame'],'units':'meters',
        'robot_origin_id':base['meta'].get('robot_origin_id'),'views':[],
        'frame_kind':base['meta'].get('frame_kind','robot'),'shared_frame_id':base['meta'].get('shared_frame_id'),
        'synthetic':bool(base['meta'].get('synthetic',False)),
        'selection':{'inset_rgb_pixels':inset,'expansion_radius_cm':radius_cm,'min_seed_neighbors':min_neighbors,
        'expansion_rgb_margin_pixels':expansion_pixels,'recursive':False},
        'note':'Exact subset of the chosen scene cloud. Expansion is optional geometric evidence, not certified object membership. Multiple detected instances are combined without cross-view instance tracking.'}
    write_json(output/'report.json',report)
    try:
        masks=[]
        for index,view in enumerate(views):
            directory=output/f'view_{index+1:02d}';directory.mkdir()
            print(f'Segmenting view {index+1}/{len(views)}: {view["entry"]["camera"]}',flush=True)
            frame=view['frame']
            if masks_dir:
                cached=Path(masks_dir)/f'view_{index+1:02d}'
                provenance=json.loads((cached/'mask_provenance.json').read_text())
                if provenance['rgb_sha256']!=frame.metadata['array_sha256']['rgb'] or provenance['object_id']!=spec['id']:
                    raise ValueError('Cached mask belongs to a different image or object')
                spec_hash=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
                if provenance.get('mask_sha256')!=sha256(cached/'mask.png') or provenance.get('spec_sha256')!=spec_hash:
                    raise ValueError('Cached mask content or prompt settings changed; rerun segmentation')
                image=cv2.imread(str(cached/'mask.png'),cv2.IMREAD_GRAYSCALE)
                if image is None or image.shape!=frame.rgb.shape[:2]:raise ValueError('Cached mask must be native RGB resolution')
                mask=image>0;instances=[];details={'cached_mask':str(cached.resolve())}
            else:
                mask,instances,details=backend.segment(frame.rgb,spec)
            if mask.shape!=frame.rgb.shape[:2] or mask.dtype!=bool:raise ValueError('Segmentation returned the wrong RGB grid')
            if review:mask,instances,details=(reviewer or review_mask)(frame.rgb,spec,mask,instances,details,backend)
            masks.append(mask)
            cv2.imwrite(str(directory/'mask.png'),mask.astype(np.uint8)*255)
            core=cv2.erode(mask.astype(np.uint8),np.ones((2*inset+1,)*2,np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            cv2.imwrite(str(directory/'mask_core.png'),core*255)
            for number,instance in enumerate(instances,1):cv2.imwrite(str(directory/f'instance_{number:02d}.png'),instance.astype(np.uint8)*255)
            overlay=frame.rgb[...,::-1].copy();overlay[mask]=(overlay[mask]*.5+np.array([30,220,255])*.5).astype(np.uint8)
            for detection in details.get('detections',[]):
                x1,y1,x2,y2=np.rint(detection['box_xyxy_rgb']).astype(int)
                cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,255,0),1)
            cv2.imwrite(str(directory/'overlay.png'),overlay)
            write_json(directory/'detections.json',details)
            write_json(directory/'mask_provenance.json',{'rgb_sha256':frame.metadata['array_sha256']['rgb'],
                       'object_id':spec['id'],'source_frame':str(view['frame_path']),'source_cloud_sha256':sha256(view['cloud_path']),
                       'mask_sha256':sha256(directory/'mask.png'),
                       'spec_sha256':hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()})
            report['views'].append({'camera':view['entry']['camera'],'frame':str(view['frame_path']),
                'rgb_sha256':frame.metadata['array_sha256']['rgb'],'cloud':str(view['cloud_path']),
                'source_cloud_sha256':sha256(view['cloud_path']),'mask_pixels':int(mask.sum()),
                'mask_instances':len(instances),'status':'detected' if mask.any() else 'not_detected'})
            report['views'][-1]['review']=details.get('review','not_reviewed')
            print(f'  {int(mask.sum()):,} RGB mask pixels',flush=True)
            write_json(output/'report.json',report)
        strict,allowed=masks_to_points(base,views,source_rows,masks,inset,expansion_pixels)
        selected,counts=bounded_expand(base['points'],strict,allowed,radius_cm/100,min_neighbors)
        indices=np.flatnonzero(selected);report.update(status='complete' if len(indices) else 'not_found',
             strict_seed_points=int(strict.sum()),expanded_points=int((selected&~strict).sum()),points=len(indices),
             exact_source_subset=True,physical_accuracy_verified=False,
             missing_views=[i+1 for i,m in enumerate(masks) if not m.any()])
        if len(indices):
            metadata={**base['meta'],'object_id':spec['id'],'object_name':spec['name'],
                      'extraction_report':str(output/'report.json'),'source_cloud_sha256':report['source_cloud_sha256'],
                      'exact_source_subset':True,'complete_surface_verified':False}
            payload={'points':base['points'][indices],'colors':base['colors'][indices],
                     'source_indices':indices,'source_view':base['source_view'][indices],
                     'source_view_point_indices':source_rows[indices],'is_strict_seed':strict[indices],
                     'seed_neighbors':counts[indices],'metadata':json.dumps(metadata)}
            for key in (
                "view_support",
                "depth_pixels_xy",
                "color_pixels_xy",
                "has_color",
                "is_generated",
                "parents_raw_indices",
                "parent_weights",
                "source_raw_indices",
                "is_temporal",
                "temporal_support",
                "temporal_spread_mm",
                "temporal_support_fraction",
            ):
                if key in base and len(base[key]) == len(base["points"]):
                    payload[key] = base[key][indices]
            np.savez_compressed(output / "object_cloud.npz", **payload)
            save_ply(output/'object_cloud.ply',payload['points'],payload['colors'])
            report['viewer']=str(create_viewer(output/'object_cloud.npz',open_browser=not no_open))
        write_json(output/'report.json',report)
        print(f'\n{report["status"]}: {len(indices):,} points ({report["strict_seed_points"]:,} seeds + {report["expanded_points"]:,} expansion).')
        print('Output:',output)
        if not review:print('Automatic masks were not reviewed; inspect the saved overlays to confirm object identity.')
        if len(indices):print('Open object_cloud.viewer.html to rotate/pan/zoom; import object_cloud.ply or load object_cloud.npz.')
        else:print('No measured points selected. Inspect masks/overlays and detection thresholds; original session is unchanged.')
        return output,report
    except (KeyboardInterrupt,EOFError):
        report.update(status='stopped');write_json(output/'report.json',report);raise
    except Exception as error:
        report.update(status='failed',error=str(error));write_json(output/'report.json',report);raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,help='Saved session directory or session.json; otherwise select interactively')
    parser.add_argument('--sessions-root',type=Path,default=ROOT/'data/sessions')
    parser.add_argument('--object',dest='object_name',help='Exact object ID, name, or unambiguous short name')
    parser.add_argument('--catalog',type=Path,default=ROOT/'config/object_prompts.json')
    parser.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    parser.add_argument('--expand-cm',type=float,default=None,help='Single-pass expansion radius; zero disables (default)')
    parser.add_argument('--min-neighbors',type=int,default=5)
    parser.add_argument('--mask-inset',type=int,default=1)
    parser.add_argument('--expansion-pixels',type=int,default=2,help='RGB mask margin limiting expansion candidates')
    parser.add_argument('--masks-dir',type=Path,help='Reuse mask/provenance folders from a prior extraction; no models loaded')
    parser.add_argument('--allow-download',action='store_true',help='Allow fetching missing model weights (default local cache only)')
    parser.add_argument('--no-open',action='store_true')
    review_options=parser.add_mutually_exclusive_group()
    review_options.add_argument('--review',dest='review',action='store_true',help='Review/correct each view mask in an image window')
    review_options.add_argument('--no-review',dest='review',action='store_false')
    parser.set_defaults(review=None)
    parser.add_argument('--list-objects',action='store_true')
    parser.add_argument('--list-sessions',action='store_true')
    args=parser.parse_args(argv);console=Console()
    interactive=args.session is None or args.object_name is None
    if args.review is None:args.review=interactive and args.masks_dir is None
    try:
        catalog=Catalog(args.catalog)
        if args.list_objects:
            for o in catalog.objects:print(o['id'],':',o['name'])
            return 0
        sessions=list_sessions(args.sessions_root)
        if args.list_sessions or args.session is None:
            for i,(p,n) in enumerate(sessions,1):print(f'{i}: {p.parent.relative_to(args.sessions_root.resolve())} ({n} views)')
            if args.list_sessions:return 0
            if not sessions:raise ValueError('No completed scene sessions found')
            while True:
                value=console.ask('Select saved session number or enter its path')
                if value.isdigit() and 1<=int(value)<=len(sessions):args.session=sessions[int(value)-1][0];break
                candidate=Path(value)
                if candidate.exists():args.session=candidate;break
                print('Select a listed session or valid path.')
        if args.object_name is None:
            for i,o in enumerate(catalog.objects,1):print(f'{i}: {o["id"]} - {o["name"]}')
            while True:
                name=console.ask('Object number, ID, or name')
                if name.isdigit() and 1<=int(name)<=len(catalog.objects):name=catalog.objects[int(name)-1]['id']
                try:spec=catalog.resolve(name);break
                except ValueError as error:print(error)
            if args.expand_cm is None and console.yes('Enable bounded proximity expansion?',False):
                while True:
                    try:
                        value=float(console.ask('Expansion radius in cm','0.5'))
                        if np.isfinite(value) and value>0:args.expand_cm=value;break
                    except ValueError:pass
                    print('Enter a positive finite radius.')
                args.min_neighbors=console.number('Minimum ORIGINAL seed neighbors',5)
        else:spec=catalog.resolve(args.object_name)
        radius=0 if args.expand_cm is None else args.expand_cm
        if radius<0 or not np.isfinite(radius) or min(args.mask_inset,args.expansion_pixels)<0 or args.min_neighbors<1:
            raise ValueError('Invalid extraction margins, radius, or neighbor count')
        # Validate saved data before spending memory/time loading models.
        read_session(args.session)
        backend=None
        if not args.masks_dir:
            from .segmentation.models import DinoSam2
            defaults=catalog.data.get('defaults',{})
            backend=DinoSam2(args.device,defaults.get('dino_model','openmmlab-community/mm_grounding_dino_large_all'),
                             defaults.get('sam2_model','facebook/sam2.1-hiera-small'),args.allow_download)
        extract(args.session,spec,backend,args.catalog,args.mask_inset,radius,args.min_neighbors,args.expansion_pixels,args.no_open,args.masks_dir,args.review)
        return 0
    except (KeyboardInterrupt,EOFError):print('\nStopped. Original sessions are unchanged.');return 130
    except (ValueError,OSError,KeyError,ImportError,RuntimeError) as error:parser.exit(1,f'ERROR: {error}\n')


if __name__=='__main__':raise SystemExit(main())
