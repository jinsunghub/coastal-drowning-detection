"""Run YOLO or RF-DETR and export frame-indexed detections."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detector.rfdetr_backend import RfdetrSahiBackend
from detector.yolo_backend import DEFAULT_INPUT_SIZE, YoloSahiBackend
from output_files import save_json, staged_path
from tracker.schema import validate_detections


def add_detector_args(parser, required=True):
    parser.add_argument("--backend", choices=("yolo", "rfdetr"), required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path, required=required)
    parser.add_argument("--model-tag", required=required)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score-thr", type=float, default=0.10)
    parser.add_argument("--img-scale", type=int, nargs=2, metavar=("W", "H"))
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--tile-size", type=int)
    parser.add_argument("--tile-overlap", type=float, default=.20)
    parser.add_argument("--no-full-frame", action="store_true")
    parser.add_argument("--merge-nms-iou", type=float, default=.45)
    parser.add_argument("--merge-center-dist-px", type=float, default=0.)
    parser.add_argument("--classes", nargs="+")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_detector_args(parser)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vis-out", type=Path)
    args = parser.parse_args(argv)
    return args


def run(args, backend_factory=None):
    import cv2

    paths = [p.resolve() for p in (args.video, args.checkpoint, args.output, args.vis_out) if p]
    if len(set(paths)) != len(paths):
        raise ValueError("Detector inputs and outputs must have distinct paths")
    if not 0 <= args.score_thr <= 1 or (args.img_scale and min(args.img_scale) <= 0):
        raise ValueError("Invalid score threshold or image size")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("max_frames must be positive")
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    frames = []
    count, elapsed = 0, 0.
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(args.video))
        stack.callback(cap.release)
        ok, image = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot decode video or read its FPS: {args.video}")
        height, width = image.shape[:2]
        config = "ultralytics"
        rf = args.backend == "rfdetr"
        factory = backend_factory or (RfdetrSahiBackend if rf else YoloSahiBackend)
        tile_size = 576 if rf and args.tile_size is None else args.tile_size
        backend = factory(args.checkpoint, args.device, args.img_scale, args.score_thr,
                          tile_size=tile_size, tile_overlap=args.tile_overlap, full_frame=not args.no_full_frame,
                          merge_nms_iou=args.merge_nms_iou, merge_center_dist_px=args.merge_center_dist_px,
                          allow_classes=args.classes, **({"batch_size": args.batch_size} if rf else {}))
        framework, input_size = "Ultralytics/YOLO", args.img_scale or list(DEFAULT_INPUT_SIZE)
        if rf:
            framework, config, input_size = "Roboflow/RF-DETR", "rfdetr_medium", args.img_scale or [tile_size]*2
        writer = None
        if args.vis_out:
            temp = stack.enter_context(staged_path(args.vis_out))
            writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            stack.callback(writer.release)
            if not writer.isOpened():
                raise OSError(f"Cannot open overlay writer for {args.vis_out}")
        while ok:
            if image.shape[:2] != (height, width):
                raise ValueError(f"Video dimensions changed at frame {len(frames)}")
            start = perf_counter()
            detections = backend.predict_frame(image)
            elapsed += perf_counter() - start
            for det_id, det in enumerate(detections):
                det["det_id"] = det_id
                if writer is not None:
                    x1, y1, x2, y2 = map(round, det["bbox_xyxy"])
                    cv2.rectangle(image, (x1, y1), (x2, y2), (40, 220, 255), 1)
                    cv2.putText(image, f'{det["class_name"]} {det["score"]:.2f}', (x1, max(12, y1-2)),
                                cv2.FONT_HERSHEY_SIMPLEX, .4, (40, 220, 255), 1)
            if writer is not None:
                writer.write(image)
            idx = len(frames)
            frames.append(dict(frame_idx=idx, timestamp_sec=idx/fps, detections=detections))
            count += len(detections)
            if len(frames) == args.max_frames:
                break
            ok, image = cap.read()
        result = dict(schema_version="1.0",
                      video=dict(path=args.video.as_posix(), filename=args.video.name, width=width,
                                 height=height, fps=fps, num_frames=len(frames)),
                      detector=dict(framework=framework, model_tag=args.model_tag,
                                    checkpoint=args.checkpoint.as_posix(), config=config,
                                    input_size=input_size, score_thr=args.score_thr),
                      stats=dict(total_detections=count, avg_fps=len(frames)/max(elapsed, 1e-9),
                                 created_at=datetime.now().astimezone().isoformat()), frames=frames)
        validate_detections(result)
    save_json(args.output, result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(parse_args())["stats"]))
