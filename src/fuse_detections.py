"""Fuse saved coastal detections from multiple models in source-frame coordinates."""
import argparse
from datetime import datetime
import json
from math import hypot, isfinite, prod
from pathlib import Path
from time import perf_counter

from output_files import save_json
from tracker.schema import require, validate_detections


SCORE_MODES = ("average", "max", "noisy_or")


class Cluster:
    def __init__(self, box):
        self.box = box
        self.mass = 0.
        self.count = 0
        self.peaks = {}

    def add(self, model, box, weight):
        self.count += 1
        self.mass += weight
        # At a zero skip threshold a cluster may initially contain only zero scores.
        fraction = weight/self.mass if self.mass else 1/self.count
        self.box = [old + fraction*(new-old) for old, new in zip(self.box, box)]
        self.peaks[model] = max(weight, self.peaks.get(model, 0.))


def affinity(a, b, iou_thr, radius):
    """Prefer greatest IoU, then shortest center distance, among admissible clusters."""
    x, y, xx, yy = a
    u, v, uu, vv = b
    overlap = max(0, min(xx, uu)-max(x, u)) * max(0, min(yy, vv)-max(y, v))
    iou = overlap / ((xx-x)*(yy-y) + (uu-u)*(vv-v) - overlap)
    distance = hypot((x+xx-u-uu)/2, (y+yy-v-vv)/2)
    if iou >= iou_thr or (radius > 0 and distance <= radius):
        return iou, -distance
    return None


def fuse_frame(frames, weights, width, height, iou_thr, center_dist_px, skip_thr, score_thr, class_name,
               score_mode="average"):
    require(score_mode in SCORE_MODES, "score_mode")
    candidates = [(det["score"]*weight, model, det["bbox_xyxy"])
                  for model, (frame, weight) in enumerate(zip(frames, weights))
                  for det in frame["detections"] if det["score"] >= skip_thr]
    clusters = []
    for weighted_score, model, box in sorted(candidates, key=lambda c: c[0], reverse=True):
        best = best_rank = None
        for cluster in clusters:
            rank = affinity(box, cluster.box, iou_thr, center_dist_px)
            if rank is not None and (best_rank is None or rank > best_rank):
                best, best_rank = cluster, rank
        if best is None:
            best = Cluster(box)
            clusters.append(best)
        best.add(model, box, weighted_score)
    detections = []
    for cluster in clusters:
        peaks = cluster.peaks.values()
        if score_mode == "max":
            score = min(1., max(peaks))
        elif score_mode == "noisy_or":
            score = 1. - prod(1. - min(1., max(0., value)) for value in peaks)
        else:
            score = min(1., sum(peaks) / sum(weights))
        if score >= score_thr:
            box = [max(0., min(limit, coord)) for coord, limit in zip(cluster.box, (width, height, width, height))]
            detections.append(dict(bbox_xyxy=box, score=score, class_id=0, class_name=class_name))
    detections.sort(key=lambda d: d["score"], reverse=True)
    for idx, det in enumerate(detections):
        det["det_id"] = idx
    return detections


def fuse(paths, output, *, weights=None, iou_thr=.45, center_dist_px=18., skip_thr=.05, score_thr=0.,
         class_name="swimmer", model_tag="wbf_fused", score_mode="average"):
    require(score_mode in SCORE_MODES, "score_mode")
    require(len(paths) >= 2, "at least two detections inputs")
    resolved = {p.resolve() for p in paths}
    require(len(resolved) == len(paths) and output.resolve() not in resolved, "distinct input and output paths")
    if weights is None:
        weights = [1.] * len(paths)
    require(len(weights) == len(paths) and all(isfinite(w) and w > 0 for w in weights), "weights")
    require(all(0 <= x <= 1 for x in (iou_thr, skip_thr, score_thr)), "fusion thresholds")
    require(isfinite(center_dist_px) and center_dist_px >= 0, "center_dist_px")
    require(class_name.strip() and model_tag.strip(), "class_name and model_tag")
    inputs = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        validate_detections(data)
        inputs.append(data)
    reference = inputs[0]
    video = reference["video"]
    for source in inputs[1:]:
        require(all(source["video"][k] == video[k] for k in ("width", "height", "num_frames"))
                and len(source["frames"]) == len(reference["frames"]), "video dimensions or frame count")
    start = perf_counter()
    frames = []
    total = 0
    # Common rescaling preserves both the order and the weighted averages for large weights.
    scale = max(weights)
    normalized = [w/scale for w in weights]
    for group in zip(*(s["frames"] for s in inputs)):
        first = group[0]
        require(all(f["frame_idx"] == first["frame_idx"] for f in group), "frame index mismatch")
        found = fuse_frame(group, normalized, video["width"], video["height"], iou_thr, center_dist_px,
                           skip_thr, score_thr, class_name, score_mode)
        frames.append(dict(frame_idx=first["frame_idx"], timestamp_sec=first["timestamp_sec"], detections=found))
        total += len(found)
    sources = [dict(path=p.as_posix(), model_tag=s["detector"]["model_tag"], weight=w)
               for p, s, w in zip(paths, inputs, weights)]
    detector = dict(framework="Weighted Boxes Fusion", model_tag=model_tag, config="wbf", checkpoint="ensemble",
                    input_size=[video["width"], video["height"]], score_thr=score_thr, sources=sources,
                    iou_thr=iou_thr, center_dist_px=center_dist_px, skip_thr=skip_thr, score_mode=score_mode)
    stats = dict(total_detections=total, avg_fps=len(frames)/max(perf_counter()-start, 1e-9),
                 created_at=datetime.now().astimezone().isoformat())
    result = dict(schema_version="1.0", video=video, detector=detector, frames=frames, stats=stats)
    validate_detections(result)
    save_json(output, result)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", dest="paths", type=Path, action="append", default=[])
    parser.add_argument("--weights", type=float, nargs="+")
    parser.add_argument("--iou-thr", type=float, default=.45)
    parser.add_argument("--center-dist-px", type=float, default=18.)
    parser.add_argument("--skip-thr", type=float, default=.05)
    parser.add_argument("--score-thr", type=float, default=0.)
    parser.add_argument("--score-mode", choices=SCORE_MODES, default="average")
    parser.add_argument("--class-name", default="swimmer")
    parser.add_argument("--model-tag", default="wbf_fused")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(fuse(**vars(args))))


if __name__ == "__main__":
    main()
