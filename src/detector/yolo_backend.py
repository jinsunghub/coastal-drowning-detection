"""Ultralytics inference on full frames and overlapping crops in source pixels."""
import numpy as np

from .base import BaseDetectorBackend
from tracker.metrics import hard_nms


DEFAULT_INPUT_SIZE = (640, 640)


def tile_grid(width, height, size, overlap):
    """Yield xyxy crop bounds, anchoring the final tile at each image edge."""
    stride = max(1, int(size * (1 - overlap)))

    def starts(length):
        last = max(0, length - size)
        return [*range(0, last, stride), last]

    xs = starts(width)
    for y in starts(height):
        for x in xs:
            yield x, y, min(x + size, width), min(y + size, height)


def is_interior_tile_sliver(box, crop_bounds, frame_size, edge_tol_px=2., max_thickness_px=9.):
    x1, y1, x2, y2 = box
    left, top, right, bottom = crop_bounds
    width, height = frame_size
    return ((x2-x1 <= max_thickness_px and
             ((left > 0 and x1 <= left+edge_tol_px) or (right < width and x2 >= right-edge_tol_px))) or
            (y2-y1 <= max_thickness_px and
             ((top > 0 and y1 <= top+edge_tol_px) or (bottom < height and y2 >= bottom-edge_tol_px))))


class YoloSahiBackend(BaseDetectorBackend):
    def __init__(self, checkpoint, device="cuda:0", img_scale=None, score_thr=.10,
                 tile_size=None, tile_overlap=.20, full_frame=True, merge_nms_iou=.45, allow_classes=None,
                 merge_center_dist_px=0.0):
        if not np.isfinite(merge_center_dist_px) or merge_center_dist_px < 0:
            raise ValueError("merge_center_dist_px must be finite and nonnegative")
        if tile_size is not None and (type(tile_size) is not int or tile_size < 1):
            raise ValueError("tile_size must be a positive integer")
        if not 0 <= tile_overlap < 1 or not 0 < merge_nms_iou <= 1 or not 0 <= score_thr <= 1:
            raise ValueError("Invalid tile overlap, merge NMS IoU or score threshold")
        if img_scale is not None and (len(img_scale) != 2 or min(img_scale) <= 0):
            raise ValueError("img_scale requires positive width and height")
        try:
            import torch
            from ultralytics import YOLO
        except (ImportError, OSError) as exc:
            raise RuntimeError("Install ultralytics and PyTorch in the active environment.") from exc
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the active environment or use --device cpu.")
        self.model = YOLO(str(checkpoint))
        names = self.model.names
        self.names = dict(enumerate(names)) if isinstance(names, (list, tuple)) else dict(names)
        self.allowed = None if allow_classes is None else {name.casefold() for name in allow_classes}
        self.input_size = list(img_scale or DEFAULT_INPUT_SIZE)  # CLI and JSON use width, height.
        self.device = device
        self.score_thr = score_thr
        # Ultralytics uses a strict cutoff; apply our inclusive threshold after inference.
        self.predict_conf = max(0., float(np.nextafter(np.float32(score_thr), np.float32(-np.inf))))
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.full_frame = full_frame
        self.merge_nms_iou = merge_nms_iou
        self.merge_center_dist_px = merge_center_dist_px

    @property
    def class_names(self):
        return tuple(self.names[i] for i in sorted(self.names))

    def _predict_crop(self, image, left, top):
        height, width = image.shape[:2]
        result, = self.model.predict(source=image, device=self.device, imgsz=self.input_size[::-1],
                                     conf=self.predict_conf, verbose=False)
        boxes = result.boxes.cpu().numpy()
        for coords, score, idx in zip(boxes.xyxy, boxes.conf, boxes.cls):
            if not self.score_thr <= float(score) <= 1 or not np.isfinite(coords).all():
                continue
            class_id = int(idx)
            name = self.names[class_id]
            if self.allowed is not None and name.casefold() not in self.allowed:
                continue
            x1, y1, x2, y2 = np.clip(coords, 0, [width, height, width, height]).tolist()
            if x1 < x2 and y1 < y2:
                yield dict(bbox_xyxy=[left+x1, top+y1, left+x2, top+y2], score=float(score),
                           class_id=class_id, class_name=name)

    def predict_frame(self, frame_bgr):
        height, width = frame_bgr.shape[:2]
        if self.tile_size is None:
            return list(self._predict_crop(frame_bgr, 0, 0))
        detections = []
        if self.full_frame:
            detections.extend(self._predict_crop(frame_bgr, 0, 0))
        for x, y, right, bottom in tile_grid(width, height, self.tile_size, self.tile_overlap):
            if self.full_frame and (x, y, right, bottom) == (0, 0, width, height):
                continue
            crop = (x, y, right, bottom)
            detections.extend(d for d in self._predict_crop(frame_bgr[y:bottom, x:right], x, y)
                              if not is_interior_tile_sliver(d["bbox_xyxy"], crop, (width, height)))
        for idx, det in enumerate(detections):
            det["det_id"] = idx
        return hard_nms(detections, self.merge_nms_iou, self.merge_center_dist_px)
