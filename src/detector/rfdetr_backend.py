"""RF-DETR inference on full frames and overlapping source-pixel tiles."""
from contextlib import nullcontext

import numpy as np

from .base import BaseDetectorBackend
from .yolo_backend import tile_grid, is_interior_tile_sliver
from tracker.metrics import hard_nms


class RfdetrSahiBackend(BaseDetectorBackend):
    def __init__(self, checkpoint, device="cuda:0", img_scale=None, score_thr=.10, tile_size=576,
                 tile_overlap=.20, full_frame=True, merge_nms_iou=.45, allow_classes=None,
                 merge_center_dist_px=0.0, batch_size=4, num_classes=5, model_factory=None):
        for name, value in (("batch_size", batch_size), ("num_classes", num_classes), ("tile_size", tile_size)):
            if value is None and name == "tile_size":
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= tile_overlap < 1 or not 0 < merge_nms_iou <= 1 or not 0 <= score_thr <= 1:
            raise ValueError("Invalid tile overlap, merge NMS IoU or score threshold")
        if not np.isfinite(merge_center_dist_px) or merge_center_dist_px < 0:
            raise ValueError("merge_center_dist_px must be finite and nonnegative")
        if img_scale is not None and (len(img_scale) != 2 or any(type(x) is not int or x < 1 for x in img_scale)):
            raise ValueError("img_scale requires positive width and height")
        try:
            import torch
            self.inference_mode = torch.inference_mode
        except ImportError:
            if model_factory is None:
                raise
            self.inference_mode = nullcontext
        try:
            from PIL import Image
            self.to_image = Image.fromarray
        except ImportError:
            if model_factory is None:
                raise
            self.to_image = np.ascontiguousarray
        if model_factory is None:
            from rfdetr import RFDETRMedium
            self.model = RFDETRMedium(pretrain_weights=str(checkpoint), num_classes=num_classes, device=device)
        else:
            self.model = model_factory(checkpoint)
        names = self.model.class_names
        items = enumerate(names) if isinstance(names, (list, tuple)) else names.items()
        self.names = {int(index): name for index, name in items}
        self.allowed = None if allow_classes is None else {name.casefold() for name in allow_classes}
        self.score_thr = score_thr
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.full_frame = full_frame
        self.batch_size = batch_size
        self.merge_nms_iou = merge_nms_iou
        self.merge_center_dist_px = merge_center_dist_px
        self.predict_kwargs = {"shape": tuple(reversed(img_scale))} if img_scale else {}

    @property
    def class_names(self):
        return tuple(self.names[i] for i in sorted(self.names))

    def _detections(self, pred, bounds):
        left, top, right, bottom = bounds
        limits = [right-left, bottom-top] * 2
        for box, score, idx in zip(pred.xyxy, pred.confidence, pred.class_id):
            if not self.score_thr <= float(score) <= 1 or not np.isfinite(box).all():
                continue
            name = self.names.get(idx)
            if name is None or (self.allowed is not None and name.casefold() not in self.allowed):
                continue
            x1, y1, x2, y2 = np.clip(box, 0, limits).tolist()
            if x1 < x2 and y1 < y2:
                yield dict(bbox_xyxy=[left+x1, top+y1, left+x2, top+y2], score=float(score),
                           class_id=int(idx), class_name=name)

    def predict_frame(self, frame_bgr):
        height, width = frame_bgr.shape[:2]
        full = (0, 0, width, height)
        bounds = [full] if self.full_frame or self.tile_size is None else []
        if self.tile_size is not None:
            bounds.extend(b for b in tile_grid(width, height, self.tile_size, self.tile_overlap)
                          if b != full or not self.full_frame)
        rgb = frame_bgr[:, :, ::-1]
        detections = []
        with self.inference_mode():
            for start in range(0, len(bounds), self.batch_size):
                batch = bounds[start:start+self.batch_size]
                images = [self.to_image(rgb[y:b, x:r]) for x, y, r, b in batch]
                predictions = self.model.predict(images, threshold=self.score_thr, **self.predict_kwargs)
                if hasattr(predictions, "xyxy"):
                    predictions = [predictions]
                if len(predictions) != len(batch):
                    raise ValueError("RF-DETR prediction count differs from input batch size")
                for pred, crop in zip(predictions, batch):
                    detections.extend(d for d in self._detections(pred, crop)
                                      if crop == full or not is_interior_tile_sliver(d["bbox_xyxy"], crop, (width, height)))
        for idx, det in enumerate(detections):
            det["det_id"] = idx
        return hard_nms(detections, self.merge_nms_iou, self.merge_center_dist_px)
