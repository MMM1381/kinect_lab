"""Persistent model worker in the existing pytorch environment; JSON-line RPC."""
from collections import OrderedDict
import contextlib
import gc
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np


def emit(**value):
    print(json.dumps(value, allow_nan=False), flush=True)


class Backend:
    def __init__(self):
        import torch

        self.torch = torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.dino = self.sam = None
        self.dino_path = self.sam_path = None
        self.embeddings = OrderedDict()
        self.cuda_failed = set()
        self.devices = {}

    def configure(self, dino_path, sam_path, device):
        self.requested_device = device
        for kind, path in (("dino", dino_path), ("sam", sam_path)):
            if path is None:
                continue
            path = str(path) if path else None
            if path != getattr(self, kind+"_path"):
                # Release the old model before allocating its replacement.
                setattr(self, kind, None)
                setattr(self, kind+"_path", path)
                if kind == "sam":
                    self.embeddings.clear()
                gc.collect()
                if self.torch.cuda.is_available():
                    self.torch.cuda.empty_cache()

    def _load(self, kind):
        if getattr(self, kind) is not None:
            return
        emit(message=f"Loading {kind.upper()} from local weights…")
        with contextlib.redirect_stdout(sys.stderr):
            if kind == "dino":
                from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

                self.det_processor = AutoProcessor.from_pretrained(self.dino_path, local_files_only=True, use_fast=False)
                self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.dino_path, local_files_only=True, disable_custom_kernels=True).eval()
            else:
                from .sam_checkpoint import load_sam

                self.sam, self.sam_processor = load_sam(Path(self.sam_path))

    def _device(self, kind, working_bytes):
        torch = self.torch
        if self.requested_device != "auto":
            return self.requested_device
        if not torch.cuda.is_available() or (kind, getattr(self, kind+"_path"), working_bytes) in self.cuda_failed:
            return "cpu"
        model = getattr(self, kind)
        weights = sum(p.numel()*p.element_size() for p in model.parameters())
        resident = next(model.parameters()).is_cuda
        free, _ = torch.cuda.mem_get_info()
        return "cuda" if free > working_bytes + (0 if resident else weights) else "cpu"

    def _run(self, kind, function, working_bytes):
        self._load(kind)
        # Do not keep both models' weights on the GPU during a stage.
        other = self.sam if kind == "dino" else self.dino
        if other is not None and next(other.parameters()).is_cuda:
            other.to("cpu")
            self.torch.cuda.empty_cache()
        device = self._device(kind, working_bytes)
        emit(message=f"{kind.upper()}: using {device.upper()} with available memory.")
        try:
            model = getattr(self, kind).to(device)
            value = function(model, device)
        except self.torch.OutOfMemoryError:
            if self.requested_device != "auto" or device != "cuda":
                raise
        else:
            self.devices[kind] = device
            return value
        # Retry outside the exception scope, releasing its intermediate tensors.
        self.cuda_failed.add((kind, getattr(self, kind+"_path"), working_bytes))
        getattr(self, kind).to("cpu")
        gc.collect()
        self.torch.cuda.empty_cache()
        emit(message=f"{kind.upper()}: GPU memory exhausted; retrying this stage on CPU.")
        value = function(getattr(self, kind), "cpu")
        self.devices[kind] = "cpu"
        return value

    def detect(self, rgb, prompt, purpose):
        from .models import box_overlap

        def infer(model, device):
            text = prompt.strip().rstrip(".").lower()+"."
            inputs = self.det_processor(images=rgb, text=text, return_tensors="pt").to(device)
            with self.torch.inference_mode():
                outputs = model(**inputs)
            method = self.det_processor.post_process_grounded_object_detection
            signature = inspect.signature(method).parameters
            params = dict(target_sizes=[rgb.shape[:2]])
            params["box_threshold" if "box_threshold" in signature else "threshold"] = .22 if purpose == "balls" else .30
            if "text_threshold" in signature:
                params["text_threshold"] = .20
            if "input_ids" in signature:
                params["input_ids"] = inputs.input_ids
            result = method(outputs, **params)[0]
            return result["boxes"].detach().cpu().numpy(), result["scores"].detach().cpu().numpy()

        emit(message=f"Detecting {prompt} with DINO…")
        boxes, scores = self._run("dino", infer, int(1.2*1024**3))
        kept = []
        for index in np.argsort(-scores):
            box = np.clip(boxes[index], [0,0,0,0], [rgb.shape[1],rgb.shape[0],rgb.shape[1],rgb.shape[0]]).tolist()
            if (not np.isfinite(box).all() or not np.isfinite(scores[index])
                    or box[2]-box[0] < 4 or box[3]-box[1] < 4
                    or any(box_overlap(box, other["box"]) > .65 for other in kept)):
                continue
            kept.append(dict(id=len(kept)+1, box=box, origin="dino", dino_score=float(scores[index])))
            if len(kept) == 32:
                break
        return kept

    def segment(self, rgb, prompt, purpose, box_records=None):
        from .models import choose_mask

        kept = self.detect(rgb, prompt, purpose) if box_records is None else box_records
        detections, masks = [], []
        if kept:
            emit(message=f"SAM: segmenting {len(kept)} numbered boxes…")
            image_key = sha256(rgb.tobytes()).hexdigest()
            def infer(model, device):
                inputs = self.sam_processor(images=rgb, input_boxes=[[b["box"] for b in kept]], return_tensors="pt").to(device)
                pixels = inputs.pop("pixel_values")
                with self.torch.inference_mode():
                    if image_key not in self.embeddings:
                        emit(message="SAM: encoding native image…")
                        embedding = model.get_image_embeddings(pixels)
                        self.embeddings[image_key] = embedding.detach().cpu()
                        while len(self.embeddings) > 4:
                            self.embeddings.popitem(last=False)
                    else:
                        emit(message="SAM: reusing image features for edited boxes…")
                        self.embeddings.move_to_end(image_key)
                    del pixels
                    output = model(image_embeddings=self.embeddings[image_key].to(device), **inputs, multimask_output=True)
                native = self.sam_processor.image_processor.post_process_masks(
                    output.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0].numpy()
                return native, output.iou_scores.detach().cpu().numpy().reshape(len(kept), -1)

            working = int((.25 if image_key in self.embeddings else 2.25)*1024**3)
            native, ious = self._run("sam", infer, working)
            for item, candidates, qualities in zip(kept, native, ious):
                box = item["box"]
                choice = choose_mask(candidates, qualities, box)
                mask = choice[1] if choice else np.zeros(rgb.shape[:2], bool)
                if purpose == "balls":
                    y,x = np.nonzero(mask)
                    if len(x) < 30 or not .5 < (np.ptp(x)+1)/(np.ptp(y)+1) < 2:
                        continue
                    margin = max(2,.04*max(np.ptp(x)+1,np.ptp(y)+1))
                    box = [max(0,float(x.min()-margin)),max(0,float(y.min()-margin)),
                           min(rgb.shape[1],float(x.max()+1+margin)),min(rgb.shape[0],float(y.max()+1+margin))]
                detections.append(dict(id=item["id"], origin=item["origin"], box_xyxy_rgb=box,
                                       dino_score=item.get("dino_score"), accepted=choice is not None,
                                       sam_selected_iou=choice[2] if choice else None, mask_pixels=int(mask.sum())))
                masks.append(mask)
        masks = np.asarray(masks,bool).reshape(-1,*rgb.shape[:2])
        return masks, dict(detections=detections, prompt=prompt, purpose=purpose,
                           detection_method="dino" if box_records is None else "reviewed_boxes",
                           dino_model=self.dino_path if box_records is None else None, sam_model=self.sam_path,
                           device=self.devices.get("dino") if box_records is None else None,
                           sam_device=self.devices.get("sam") if kept else None)

    def propose(self, rgb, prompt, purpose):
        """DINO-only coarse boxes; sphere fitting decides their depth validity."""
        boxes = self.detect(rgb, prompt, purpose)
        detections = [dict(id=item['id'], origin=item['origin'], box_xyxy_rgb=item['box'],
                           dino_score=item.get('dino_score'), accepted=True) for item in boxes]
        return np.zeros((0, *rgb.shape[:2]), bool), dict(
            detections=detections, prompt=prompt, purpose=purpose, detection_method='dino_boxes',
            dino_model=self.dino_path, device=self.devices.get('dino'), sam_model=None, sam_device=None)


def main():
    backend = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("action") == "shutdown":
                return
            started = time.monotonic()
            if backend is None:
                backend = Backend()
            backend.configure(request["dino"], request["sam"], request["device"])
            rgb = np.load(request["image"], allow_pickle=False)
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError("Expected native uint8 RGB")
            if request.get('action') == 'detect':
                masks, details = backend.propose(rgb, request['prompt'], request['purpose'])
            else:
                masks, details = backend.segment(rgb, request["prompt"], request["purpose"], request.get("boxes"))
            details.update(elapsed_seconds=round(time.monotonic()-started,3),
                           dino_variant=request["dino_variant"], sam_variant=request["sam_variant"])
            np.savez_compressed(request["output"], masks=masks, details=json.dumps(details))
            emit(done=True)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            emit(error=f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
