"""Track a detections.json file, optionally rendering track histories on video."""
import argparse
from collections import defaultdict, deque
from contextlib import ExitStack
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "tracker"

from .schema import validate_tracks
from .tiny_tracker import Config, track_video
from .water_roi import load_polygon
if "." in __package__:
    from ..output_files import save_json, staged_path
else:
    from output_files import save_json, staged_path


def render(result, source, destination):
    try:
        import cv2
    except ImportError as exc:
        print(f"Overlay skipped: OpenCV unavailable ({exc})", file=sys.stderr)
        return
    video = result["video"]
    capture = cv2.VideoCapture(str(source))
    with ExitStack() as stack:
        stack.callback(capture.release)
        if not capture.isOpened():
            raise ValueError(f"Cannot open video {source}")
        temp = stack.enter_context(staged_path(destination))
        size = (video["width"], video["height"])
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), video["fps"], size)
        stack.callback(writer.release)
        if not writer.isOpened():
            raise ValueError(f"Cannot open overlay writer for {destination}")
        timeline = defaultdict(list)
        for track in result["tracks"]:
            for obs in track["observations"]:
                timeline[obs["frame_idx"]].append((track["track_id"], obs))
        trails = defaultdict(lambda: deque(maxlen=30))
        for idx in range(video["num_frames"]):
            ok, image = capture.read()
            if not ok or image.shape[1::-1] != size:
                raise ValueError(f"Missing or incorrectly sized video frame {idx}")
            for tid, obs in timeline[idx]:
                stage = obs["matched_stage"]
                color = {"high": (60, 220, 80), "low": (40, 210, 255), "missed": (50, 80, 255)}[stage]
                x1, y1, x2, y2 = map(round, obs["bbox_xyxy"])
                trail = trails[tid]
                trail.append(tuple(map(round, obs["center_xy"])))
                for a, b in zip(trail, list(trail)[1:]):
                    cv2.line(image, a, b, color, 1)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
                cv2.putText(image, f"{tid} {stage}", (x1, max(12, y1-2)),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
            writer.write(image)


def parse_args(argv=None):
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--vis-out", type=Path)
    parser.add_argument("--water-polygon", type=Path, help="Water ROI vertices in original video pixels")
    parser.add_argument("--nms-iou", type=float, default=defaults.nms_iou,
                        help="Suppress same-class boxes at or above this IoU (1 disables the IoU gate)")
    parser.add_argument("--metric", choices=["diou", "center_dist", "hybrid"],
                        default=defaults.matching_metric)
    for name in ("high_thresh", "low_thresh", "match_thresh", "max_center_dist_px",
                 "max_center_dist_ratio", "min_hits", "max_age", "tentative_max_age",
                 "max_box_area_ratio", "max_box_height_ratio", "nms_center_dist_px"):
        default = getattr(defaults, name)
        parser.add_argument("--"+name.replace("_", "-"), type=type(default), default=default)
    return parser.parse_args(argv)


def run(args):
    defaults = Config()
    paths = [p.resolve() for p in (args.detections, args.output, args.video, args.vis_out, args.water_polygon) if p]
    if len(set(paths)) != len(paths):
        raise ValueError("Input and output paths must be distinct")
    cfg = Config(**{k: getattr(args, k) for k in vars(defaults) if k != "matching_metric"},
                 matching_metric=args.metric)
    data = json.loads(args.detections.read_text(encoding="utf-8-sig"))
    polygon = load_polygon(args.water_polygon) if args.water_polygon else None
    result = track_video(data, args.detections.as_posix(), cfg, water_polygon=polygon)
    validate_tracks(result)
    save_json(args.output, result)
    if args.vis_out and args.video:
        render(result, args.video, args.vis_out)
    elif args.vis_out:
        print("Overlay skipped: --video was omitted", file=sys.stderr)
    return result


def main():
    print(json.dumps(run(parse_args())["stats"]))


if __name__ == "__main__":
    main()
