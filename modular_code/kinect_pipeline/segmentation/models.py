"""Large MM Grounding DINO + SAM2 only. No SAM1 or grasp-code fallback."""
import inspect
import re
import numpy as np


def box_overlap(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))


def choose_mask(candidates,scores,box,min_iou=0):
    """Preserve the supplied pipeline's prompted-mask composite ranking."""
    x1,y1,x2,y2=box;bw=max(1,x2-x1);bh=max(1,y2-y1)
    point=np.array([(x1+x2)/2,y1+.4*bh]);best=None
    for mask,iou in zip(candidates,scores):
        mask=np.asarray(mask,bool);area=int(mask.sum())
        if not area or not np.isfinite(iou) or iou<min_iou:continue
        inside=mask[int(y1):int(y2),int(x1):int(x2)].sum()
        px,py=np.rint(point).astype(int);h,w=mask.shape
        window=mask[max(0,py-2):min(h,py+3),max(0,px-2):min(w,px+3)]
        covered=float(window.mean()) if window.size else 0
        y,x=np.nonzero(mask);alignment=np.exp(-2*np.linalg.norm([x.mean()-point[0],y.mean()-point[1]])/(np.hypot(bw,bh)+1e-6))
        rank=.32*float(iou)+.27*inside/area+.19*inside/(area+bw*bh-inside)+.17*covered+.05*alignment
        if best is None or rank>best[0]:best=(float(rank),mask,float(iou))
    return best


class DinoSam2:
    def __init__(self,device='auto',dino_model='openmmlab-community/mm_grounding_dino_large_all',
                 sam2_model='facebook/sam2.1-hiera-small',allow_download=False):
        import torch
        from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection,Sam2Processor,Sam2Model
        self.torch=torch;self.device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
        if self.device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable')
        self.dino_id=dino_model;self.sam_id=sam2_model
        print(f'Loading large DINO and SAM2 on {self.device}; '+('downloads allowed' if allow_download else 'local cache only'),flush=True)
        kwargs={'local_files_only':not allow_download}
        # Some AutoProcessor versions probe optional Hub files even with
        # local_files_only. Resolve to the existing snapshot directory first.
        def checkpoint(model_id):
            from pathlib import Path
            from huggingface_hub import try_to_load_from_cache
            if allow_download or Path(model_id).is_dir():return model_id
            cached=try_to_load_from_cache(model_id,'config.json')
            if not isinstance(cached,str):raise RuntimeError(f'Weights not cached: {model_id}. Use --allow-download once or provide a local checkpoint in the catalog.')
            return str(Path(cached).parent)
        dino_path=checkpoint(dino_model);sam_path=checkpoint(sam2_model)
        self.det_processor=AutoProcessor.from_pretrained(dino_path,**kwargs)
        self.det_model=AutoModelForZeroShotObjectDetection.from_pretrained(dino_path,**kwargs).to(self.device).eval()
        self.sam_processor=Sam2Processor.from_pretrained(sam_path,**kwargs)
        self.sam_model=Sam2Model.from_pretrained(sam_path,**kwargs).to(self.device).eval()

    def segment(self,rgb,spec):
        if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:raise ValueError('Use exact native RGB, not a display thumbnail')
        text=re.sub(r'[_-]+',' ',spec['prompt'].lower()).strip(' .')+'.'
        inputs=self.det_processor(images=rgb,text=text,return_tensors='pt').to(self.device)
        with self.torch.inference_mode():outputs=self.det_model(**inputs)
        params={'text_threshold':float(spec['text_threshold'])}
        signature=inspect.signature(self.det_processor.post_process_grounded_object_detection)
        params['box_threshold' if 'box_threshold' in signature.parameters else 'threshold']=float(spec['box_threshold'])
        result=self.det_processor.post_process_grounded_object_detection(outputs=outputs,input_ids=inputs.input_ids,
                   target_sizes=[rgb.shape[:2]],**params)[0]
        boxes=result['boxes'].detach().cpu().numpy();scores=result['scores'].detach().cpu().numpy()
        keep=[]
        for i in np.argsort(-scores):
            box=np.clip(boxes[i],[0,0,0,0],[rgb.shape[1],rgb.shape[0],rgb.shape[1],rgb.shape[0]]).tolist()
            if box[2]<=box[0] or box[3]<=box[1] or any(box_overlap(box,k[1])>.65 for k in keep):continue
            keep.append((float(scores[i]),box))
            if len(keep)>=int(spec['max_objects']):break
        return self._segment_boxes(rgb,spec,keep,'dino')

    def segment_box(self,rgb,spec,box):
        box=np.clip(box,[0,0,0,0],[rgb.shape[1],rgb.shape[0],rgb.shape[1],rgb.shape[0]]).tolist()
        if box[2]<=box[0] or box[3]<=box[1]:raise ValueError('Manual box has no area')
        return self._segment_boxes(rgb,spec,[(None,box)],'manual_box')

    def _segment_boxes(self,rgb,spec,keep,method):
        union=np.zeros(rgb.shape[:2],bool);detections=[];instances=[]
        if keep:
            sam_inputs=self.sam_processor(images=rgb,input_boxes=[[k[1] for k in keep]],return_tensors='pt').to(self.device)
            with self.torch.inference_mode():sam_output=self.sam_model(**sam_inputs)
            masks=self.sam_processor.post_process_masks(sam_output.pred_masks.detach().cpu(),
                    sam_inputs['original_sizes'].detach().cpu(),mask_threshold=float(spec['sam_mask_threshold']))[0]
            masks=masks.detach().cpu().numpy();ious=sam_output.iou_scores.detach().cpu().numpy().reshape(len(keep),-1)
            masks=masks.reshape(len(keep),ious.shape[1],*rgb.shape[:2])
            for (score,box),candidates,sam_scores in zip(keep,masks,ious):
                choice=choose_mask(candidates,sam_scores,box,float(spec['sam_min_iou']))
                record={'dino_score':score,'box_xyxy_rgb':box,'sam_candidate_iou':sam_scores.tolist(),'accepted':choice is not None}
                if choice:
                    rank,mask,iou=choice;union|=mask;instances.append(mask)
                    record.update(sam_selected_iou=iou,mask_rank=rank,mask_pixels=int(mask.sum()))
                detections.append(record)
        return union,instances,{'detections':detections,'prompt':spec['prompt'],'dino_model':self.dino_id,'sam2_model':self.sam_id,
                               'device':self.device,'detection_method':method,
                               'thresholds':{k:spec[k] for k in ('box_threshold','text_threshold','sam_min_iou','sam_mask_threshold')}}
