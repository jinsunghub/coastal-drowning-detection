"""Fuse person detections on land and specialist swimmer detections near water."""
import argparse
from collections import Counter
from datetime import datetime
import json
from math import isclose, isfinite, prod
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from detector.yolo_backend import tile_grid
from fuse_detections import SCORE_MODES, Cluster, affinity
from output_files import save_json
from tracker.schema import require, validate_detections
from tracker.water_roi import load_polygon


def water_candidate(box, contour, buffer):
    x1, y1, x2, y2 = box
    x = (x1+x2)/2
    return any(cv2.pointPolygonTest(contour, (x, y), True) >= -buffer
               for y in (y2, (y1+y2)/2))


def oversized(box, width, height, area_ratio, width_ratio):
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    return w*h > width*height*area_ratio or (w >= h and w > width*width_ratio)


def area(det):
    l, t, r, b = det["bbox_xyxy"]
    return (r-l)*(b-t)


def oversized_land(det, width, height, args):
    box = det["bbox_xyxy"]
    w, h = box[2]-box[0], box[3]-box[1]
    limit = args.max_land_box_area_ratio
    if (w <= width*args.max_land_box_width_ratio and h/max(w, 1e-6) >= args.land_upright_min_aspect
            and det["score"] >= args.land_upright_min_score):
        limit = max(limit, args.max_land_upright_area_ratio)
    return oversized(box, width, height, limit, args.max_land_box_width_ratio)


def fuse_zone(zone, args):
    candidates = [(det["score"], model, det["bbox_xyxy"])
                  for model, frame in enumerate(zone) for det in frame["detections"]]
    clusters = []
    for score, model, box in sorted(candidates, key=lambda d: d[0], reverse=True):
        best = best_rank = None
        left, top, right, bottom = box
        box_area = (right-left)*(bottom-top)
        for cluster in clusters:
            rank = affinity(box, cluster.box, args.iou_thr, args.center_dist_px)
            if rank is None or (best_rank is not None and rank <= best_rank):
                continue
            if rank[0] < args.iou_thr:
                # A center match alone would average a head into the body before
                # the containment pass can preserve the larger box and peak score.
                x,y,r,b = cluster.box
                intersection = max(0,min(r,right)-max(x,left))*max(0,min(b,bottom)-max(y,top))
                if intersection >= args.nested_contain_thr*min(box_area,(r-x)*(b-y)):
                    continue
            best, best_rank = cluster, rank
        if best is None:
            best = Cluster(box)
            clusters.append(best)
        best.add(model, box, score)
    result = []
    for cluster in clusters:
        peaks = cluster.peaks.values()
        if args.score_mode == "max":
            score = max(peaks)
        elif args.score_mode == "average":
            score = sum(peaks)/len(zone)
        else:
            score = 1-prod(1-p for p in peaks)
        result.append(dict(bbox_xyxy=cluster.box, score=score, class_id=0, class_name=args.class_name))
    return result


def interior_tile_edges(width, height):
    # Retain which side was cut so the legacy JSON heuristic matches crop geometry.
    edges = [set() for _ in range(4)]
    for size in (640, 576):
        for bounds in tile_grid(width, height, size, .20):
            for lines, coordinate, limit in zip(edges, bounds, (width, height, width, height)):
                if 0 < coordinate < limit:
                    lines.add(coordinate)
    return edges


def orphan_tile_sliver(box, edges):
    x1, y1, x2, y2 = box
    for i, thickness in enumerate((x2-x1, y2-y1)):
        if thickness <= 9. and any(abs(box[k]-line) <= 2. for k in (i, i+2) for line in edges[k]):
            return True
    return False


def merge_nested(detections, contain_thr, max_ratio, sliver_contain_thr=.90, sliver_max_ratio=60.,
                 tile_edges=None):
    kept = []
    for det in sorted(detections, key=area, reverse=True):
        x, y, r, b = det["bbox_xyxy"]
        small = area(det)
        width, height = r-x, b-y
        thin = min(width, height)
        # A compact distant person can be fully contained by a foreground box.
        # Only extend the area ratio for strips aligned with the short-axis cut.
        box = det["bbox_xyxy"]
        cuts = [k for k in range(4) if any(abs(box[k]-line) <= 2. for line in tile_edges[k])] if tile_edges else []
        strip = (thin <= 9. and max(width, height) >= 1.5*thin
                 and (tile_edges is None or any(k % 2 == (0 if width < height else 1) for k in cuts)))
        best, best_fraction = None, 0.
        for parent in kept:
            threshold = contain_thr
            if area(parent) > small*max_ratio:
                if area(parent) > small*sliver_max_ratio:
                    continue
                # The head of an upright person can form a slightly thicker cap
                # above the tile bottom. Check both the cut and the uncut top.
                left, top, right, bottom = parent["bbox_xyxy"]
                body_height = bottom-top
                head_cap = (3 in cuts and height <= 18. and width >= height
                            and body_height >= 1.5*(right-left) and height <= .25*body_height
                            and abs(y-top) <= 2.)
                if not strip and not head_cap:
                    continue
                threshold = sliver_contain_thr
            l, t, u, v = parent["bbox_xyxy"]
            fraction = max(0, min(r,u)-max(x,l))*max(0, min(b,v)-max(y,t))/small
            if fraction >= threshold and fraction > best_fraction:
                best, best_fraction = parent, fraction
        if best is None:
            kept.append(det.copy())
        else:
            best["score"] = max(best["score"], det["score"])
    kept.sort(key=lambda d: d["score"], reverse=True)
    for idx, det in enumerate(kept):
        det["det_id"] = idx
    return kept


def default_fusion_args(**overrides):
    """Return a Namespace matching beach_fusion CLI defaults for in-memory streaming calls."""
    defaults = dict(
        shore_buffer_px=30., land_score_thr=.20, water_score_thr=.15,
        max_land_box_area_ratio=.045, max_land_box_width_ratio=.16,
        max_land_upright_area_ratio=.09, land_upright_min_aspect=1.35,
        land_upright_min_score=.50,
        max_water_specialist_area_ratio=.040, max_water_specialist_width_ratio=.18,
        iou_thr=.45, center_dist_px=18., nested_contain_thr=.72,
        nested_max_area_ratio=8., nested_sliver_max_area_ratio=60.,
        nested_sliver_contain_thr=.90, strip_tile_slivers=False,
        score_mode="max", class_name="person", model_tag="beach_zone_fused",
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def fuse_frame(land_det_lists, water_det_lists, width, height, contour, args, *, edges=None, counts=None):
    """Fuse per-model detection lists for a single frame in memory without JSON I/O."""
    nland = len(land_det_lists)
    all_models = list(land_det_lists) + list(water_det_lists)
    land = [{"detections": []} for _ in range(nland)]
    water = [{"detections": []} for _ in all_models]
    if edges is None:
        edges = interior_tile_edges(width, height)
    if counts is None:
        counts = Counter(oversized_water_specialist=0, tile_edge_sliver=0)
    for model, dets in enumerate(all_models):
        for det in dets:
            box = det["bbox_xyxy"]
            wet = water_candidate(box, contour, args.shore_buffer_px)
            if not wet and model >= nland:
                counts["outside_water_specialist"] += 1
            elif model >= nland and (
                    (box[2]-box[0])*(box[3]-box[1]) > width*height*args.max_water_specialist_area_ratio
                    or box[2]-box[0] > width*args.max_water_specialist_width_ratio):
                counts["oversized_water_specialist"] += 1
            elif not wet and oversized_land(det, width, height, args):
                counts["oversized_land"] += 1
            elif det["score"] >= (args.water_score_thr if wet else args.land_score_thr):
                (water if wet else land)[model]["detections"].append(det)
    merged = fuse_zone(land, args) + fuse_zone(water, args)
    kept = merge_nested(merged, args.nested_contain_thr, args.nested_max_area_ratio,
                        args.nested_sliver_contain_thr, args.nested_sliver_max_area_ratio, edges)
    counts["nested_removed"] += len(merged)-len(kept)
    if args.strip_tile_slivers:
        retained = [d for d in kept if not orphan_tile_sliver(d["bbox_xyxy"], edges)]
        counts["tile_edge_sliver"] += len(kept) - len(retained)
        kept = retained
        for idx, det in enumerate(kept):
            det["det_id"] = idx
    return kept


def fuse(args):
    paths = args.land_detections + args.water_detections
    all_paths = paths + [args.water_polygon, args.output]
    require(len(set(p.resolve() for p in all_paths)) == len(all_paths), "distinct paths")
    require(all(0 <= n <= 1 for n in (args.land_score_thr, args.water_score_thr, args.land_upright_min_score)), "score threshold")
    require(isfinite(args.land_upright_min_aspect) and args.land_upright_min_aspect > 0, "upright aspect ratio")
    require(all(0 < n <= 1 for n in (args.iou_thr, args.nested_contain_thr, args.nested_sliver_contain_thr,
                args.max_land_box_area_ratio, args.max_land_box_width_ratio, args.max_land_upright_area_ratio,
                args.max_water_specialist_area_ratio, args.max_water_specialist_width_ratio)), "box thresholds")
    require(all(isfinite(n) and n >= 0 for n in (args.shore_buffer_px, args.center_dist_px))
            and all(isfinite(r) and r >= 1 for r in (args.nested_max_area_ratio, args.nested_sliver_max_area_ratio)), "distances and ratios")
    contour = np.asarray(load_polygon(args.water_polygon), np.float32)
    sources = [json.loads(p.read_text(encoding="utf-8-sig")) for p in paths]
    video = sources[0]["video"]
    width, height = video["width"], video["height"]
    for source in sources:
        validate_detections(source)
        meta = source["video"]
        require(all(video[k] == meta[k] for k in ("filename", "width", "height", "num_frames"))
                and isclose(meta["fps"], video["fps"], abs_tol=.001)
                and len(source["frames"]) == len(sources[0]["frames"]), "video mismatch")
    nland = len(args.land_detections)
    edges = interior_tile_edges(width, height)
    frames, counts = [], Counter(oversized_water_specialist=0, tile_edge_sliver=0)
    start = perf_counter()
    for group in zip(*(s["frames"] for s in sources)):
        ref = group[0]
        for frame in group:
            require(frame["frame_idx"] == ref["frame_idx"] and
                    isclose(frame["timestamp_sec"], ref["timestamp_sec"], abs_tol=.001), "frame mismatch")
        kept = fuse_frame(
            [f["detections"] for f in group[:nland]],
            [f["detections"] for f in group[nland:]],
            width, height, contour, args, edges=edges, counts=counts,
        )
        frames.append(dict(frame_idx=ref["frame_idx"], timestamp_sec=ref["timestamp_sec"], detections=kept))
    stats = dict(total_detections=sum(len(f["detections"]) for f in frames),
                 avg_fps=len(frames)/max(perf_counter()-start, 1e-9),
                 created_at=datetime.now().astimezone().isoformat(), rejection_counts=dict(counts))
    settings = {k:v for k,v in vars(args).items() if isinstance(v, (float, str, bool))}
    detector = dict(framework="Weighted Boxes Fusion", config="beach_zones", checkpoint="ensemble",
                    input_size=[width,height], score_thr=0., **settings,
                    land_sources=[str(p) for p in args.land_detections],
                    water_sources=[str(p) for p in args.water_detections], water_polygon=contour.tolist())
    result = dict(schema_version="1.0", video=video, detector=detector, frames=frames, stats=stats)
    validate_detections(result)
    save_json(args.output, result)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--land-detections", action="append", type=Path, required=True)
    parser.add_argument("--water-detections", action="append", type=Path, default=[])
    parser.add_argument("--water-polygon", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    for key, default in (("shore-buffer-px", 30.), ("land-score-thr", .20), ("water-score-thr", .15),
                         ("max-land-box-area-ratio", .045), ("max-land-box-width-ratio", .16),
                         ("max-land-upright-area-ratio", .09), ("land-upright-min-aspect", 1.35),
                         ("land-upright-min-score", .50),
                         ("max-water-specialist-area-ratio", .040), ("max-water-specialist-width-ratio", .18),
                         ("iou-thr", .45), ("center-dist-px", 18.), ("nested-contain-thr", .72),
                         ("nested-max-area-ratio", 8.), ("nested-sliver-max-area-ratio", 60.),
                         ("nested-sliver-contain-thr", .90)):
        parser.add_argument("--"+key, type=float, default=default)
    parser.add_argument("--strip-tile-slivers", action=argparse.BooleanOptionalAction, default=False,
                        help="Drop thin boxes near inferred tile edges in detections without crop provenance")
    parser.add_argument("--score-mode", choices=SCORE_MODES, default="max")
    parser.add_argument("--class-name", default="person")
    parser.add_argument("--model-tag", default="beach_zone_fused")
    return fuse(parser.parse_args(argv))


if __name__ == "__main__":
    print(json.dumps(main()))
