"""Review only first-pass beach alerts using evidence ending at their confirmation frame."""
import argparse
from collections import Counter
import json
from math import isclose, isfinite
import os
from pathlib import Path
import shutil
import sys

import cv2

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "classifier"

from . import beach_states
from .features import extract
from .roi_extractor import export_rois
from .roi_verifier import build_contact_sheet
from .rules import Settings
from .vlm_verifier import (LocalVlmRoiVerifier, VlmRoiVerifier, MEDIA_MODES, POLICIES,
                           MIN_BOARD_DOWNGRADE_DIAG_PX, MIN_BUOY_DOWNGRADE_DIAG_PX, transmission_image)
from output_files import save_json, staged_path
from tracker.schema import validate_tracks
from tracker.water_roi import load_polygon

EVIDENCE_FILES = ("clip.mp4", "context.png", "contact_sheet.jpg", "vlm_verifier_result.json")


def alert_row(track, alert_frame, fps, pre_sec, delay_sec, *, trigger_frame=None, incident_idx=0,
              deep_polygon=None):
    start = max(track["start_frame"], alert_frame-round(pre_sec*fps))
    end = min(track["end_frame"], alert_frame+round(delay_sec*fps))
    first = track["start_frame"]
    obs = track["observations"][start-first:end-first+1]
    peak = dict(start_frame=start, end_frame=end, start_time_sec=obs[0]["timestamp_sec"],
                end_time_sec=obs[-1]["timestamp_sec"])
    window = dict(peak, duration_sec=peak["end_time_sec"]-peak["start_time_sec"], features=extract(obs,fps))
    # Beach states are categorical. Seed the verifier with the existing alert threshold.
    row = dict(track_id=track["track_id"], incident_idx=incident_idx,
               trigger_frame=alert_frame if trigger_frame is None else trigger_frame,
               first_alert_frame=alert_frame,
               original_label="drowning_suspect", label="drowning_suspect", risk_score=Settings().drowning_thresh,
               reasons=["beach_state_alert"], peak_window=peak, windows=[window])
    if deep_polygon is not None:
        seen = [o for o in obs if o["is_observed"]] or obs
        row["in_deep_water"] = sum(beach_states.inside(o, deep_polygon) for o in seen) * 2 >= len(seen)
    return row


def downgrade_threshold(base, video, scale_by_resolution):
    scale = min(1., video["width"] / 1920., video["height"] / 1080.) if scale_by_resolution else 1.
    return base * scale


def verifier_for(args):
    options = dict(policy=args.vlm_policy, media_mode=args.vlm_media,
                   min_video_downgrade_diag_px=args.effective_min_downgrade_diag_px,
                   min_board_downgrade_diag_px=args.effective_min_board_downgrade_diag_px,
                   min_buoy_downgrade_diag_px=getattr(args, "vlm_min_buoy_downgrade_diag_px",
                                                     MIN_BUOY_DOWNGRADE_DIAG_PX),
                   confirm_alert_votes=getattr(args, "vlm_confirm_alert_votes", 1),
                   max_video_downgrade_risk=args.vlm_max_downgrade_risk)
    if args.vlm_model:
        options["model"] = args.vlm_model
    if args.provider == "vlm_local":
        if args.vlm_base_url:
            options["base_url"] = args.vlm_base_url
        return LocalVlmRoiVerifier(**options)
    return VlmRoiVerifier(**options)


def verify_selected(args, data, rows, selected):
    meta = data["video"]
    cap = cv2.VideoCapture(str(args.video))
    try:
        if (not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) != meta["width"]
                or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != meta["height"]
                or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != meta["num_frames"]
                or not isclose(cap.get(cv2.CAP_PROP_FPS), meta["fps"], abs_tol=.001)):
            raise ValueError("Source video and tracks must match in dimensions, frame count and FPS")
    finally:
        cap.release()
    # Group rows into batches where each batch has unique track_ids so multi-incident tracks never clobber ROIs.
    batches = []
    for row, trk in zip(rows, selected):
        placed = False
        for b_rows, b_trks in batches:
            if all(r["track_id"] != row["track_id"] for r in b_rows):
                b_rows.append(row)
                b_trks.append(trk)
                placed = True
                break
        if not placed:
            batches.append(([row], [trk]))
    for b_idx, (b_rows, b_trks) in enumerate(batches):
        last_frame = max(row["peak_window"]["end_frame"] for row in b_rows)
        longest = max(row["peak_window"]["end_frame"]-row["peak_window"]["start_frame"]+1 for row in b_rows)
        batch_root = args.roi_dir.resolve() if b_idx == 0 else (args.roi_dir.resolve() / f"incident_batch_{b_idx}")
        export_rois(cv2, args.video, dict(video=dict(meta, num_frames=last_frame+1), tracks=b_trks),
                    {"tracks": b_rows}, batch_root, {"drowning_suspect"},
                    pad_ratio=2., min_px=64, sample_fps=4., export_clips=True,
                    max_clip_sec=max(1., longest/meta["fps"]+1.))
    verifier = verifier_for(args)
    for row in rows:
        directory = Path(row["roi_crops"]["dir"])
        roi_meta = directory/"roi_meta.json"
        sheet = build_contact_sheet(roi_meta)
        if not sheet:
            raise ValueError(f"Cannot build contact sheet for track {row['track_id']}")
        mime, jpg = transmission_image(sheet.read_bytes())
        if mime != "image/jpeg":
            raise ValueError(f"Cannot encode contact sheet for track {row['track_id']}")
        (directory/"contact_sheet.jpg").write_bytes(jpg)
        label, score, reasons = verifier.verify(track=row, roi_meta=roi_meta)
        audit_path = directory/"vlm_verifier_result.json"
        if not audit_path.is_file():
            # Early returns (e.g. no API key) must never appear to be a successful review.
            missing_key = (verifier.requires_key and verifier.transport is None
                           and not os.environ.get(verifier.api_key_env, "").strip())
            audit = dict(track_id=row["track_id"], backend=args.provider,
                         status="missing_key" if missing_key else "unverified", applied=False,
                         parsed=None, original_label=row["original_label"], final_label=row["original_label"])
            save_json(audit_path, audit)
            label, score, reasons = row["label"], row["risk_score"], row["reasons"]
        else:
            audit = beach_states.read_json(audit_path)
        row.update(label=label, risk_score=score, reasons=reasons, review_status=audit["status"],
                   review_applied=bool(audit.get("applied")),
                   suppressed_downgrade=bool(audit.get("suppressed_downgrade")))
        # Keep JSON references pinned to this run. Expose the latest evidence at the fixed CLI paths.
        latest = args.roi_dir / directory.name
        for name in EVIDENCE_FILES:
            with staged_path(latest/name) as temp:
                shutil.copyfile(directory/name, temp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("tracks", "video", "water-polygon", "deep-water-polygon", "output", "roi-dir"):
        parser.add_argument("--"+flag, type=Path, required=flag != "deep-water-polygon")
    parser.add_argument("--provider", choices=("vlm_gemini", "vlm_local"), default="vlm_gemini")
    parser.add_argument("--vlm-model")
    parser.add_argument("--vlm-base-url")
    parser.add_argument("--vlm-policy", choices=POLICIES, default="video_judge")
    parser.add_argument("--vlm-media", choices=MEDIA_MODES, default="video")
    parser.add_argument("--vlm-min-downgrade-diag-px", type=float, default=32.0)
    parser.add_argument("--vlm-min-board-downgrade-diag-px", type=float, default=MIN_BOARD_DOWNGRADE_DIAG_PX)
    parser.add_argument("--vlm-min-buoy-downgrade-diag-px", type=float, default=MIN_BUOY_DOWNGRADE_DIAG_PX)
    parser.add_argument("--vlm-confirm-alert-votes", type=int, default=1)
    parser.add_argument("--scale-diag-by-resolution", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vlm-max-downgrade-risk", type=float, default=.20)
    parser.add_argument("--max-tracks", type=int, default=12, help="Maximum review events (0 for unlimited)")
    for key, default in (("pre-sec", 5.), ("confirm-delay-sec", 1.5), ("window-sec", 4.),
                         ("min-eval-sec", 1.5), ("min-state-sec", .4)):
        parser.add_argument("--"+key, type=float, default=default)
    args = parser.parse_args(argv)
    if not isfinite(args.vlm_min_downgrade_diag_px) or args.vlm_min_downgrade_diag_px < 0:
        parser.error("--vlm-min-downgrade-diag-px must be finite and nonnegative")
    if not 0 <= args.vlm_max_downgrade_risk <= 1:
        parser.error("--vlm-max-downgrade-risk must be between 0 and 1")
    if not isfinite(args.vlm_min_board_downgrade_diag_px) or args.vlm_min_board_downgrade_diag_px < 0:
        parser.error("--vlm-min-board-downgrade-diag-px must be finite and nonnegative")
    if not isfinite(args.vlm_min_buoy_downgrade_diag_px) or args.vlm_min_buoy_downgrade_diag_px < 0:
        parser.error("--vlm-min-buoy-downgrade-diag-px must be finite and nonnegative")
    if args.vlm_confirm_alert_votes < 1 or args.vlm_confirm_alert_votes % 2 == 0:
        parser.error("--vlm-confirm-alert-votes must be a positive odd integer")
    paths = beach_states.monitor_paths(args.water_polygon, args.deep_water_polygon, args.tracks,
                                       args.video, args.output, args.roi_dir)
    if args.max_tracks < 0 or not all(isfinite(n) and n >= 0 for n in (args.pre_sec,args.confirm_delay_sec)):
        raise ValueError("Review budget and clip durations must be finite and nonnegative")
    data = beach_states.read_json(args.tracks)
    validate_tracks(data)
    args.effective_min_downgrade_diag_px = downgrade_threshold(
        args.vlm_min_downgrade_diag_px, data["video"], args.scale_diag_by_resolution)
    args.effective_min_board_downgrade_diag_px = downgrade_threshold(
        args.vlm_min_board_downgrade_diag_px, data["video"], args.scale_diag_by_resolution)
    deep = load_polygon(args.deep_water_polygon) if args.deep_water_polygon else None
    report = beach_states.analyze(data, load_polygon(args.water_polygon),
                                  deep_polygon=deep,
                                  window_sec=args.window_sec, min_eval_sec=args.min_eval_sec, min_state_sec=args.min_state_sec)
    alerts = []
    for trk_res in report["tracks"]:
        for inc in trk_res.get("incidents") or []:
            if inc.get("alert_frame") is not None:
                alerts.append(dict(track_id=trk_res["track_id"], incident_idx=inc["incident_idx"],
                                   trigger_frame=inc["trigger_frame"], first_alert_frame=inc["alert_frame"]))
    alerts.sort(key=lambda a: (a["first_alert_frame"], a["track_id"], a["incident_idx"]))
    selected_alerts = alerts if args.max_tracks == 0 else alerts[:args.max_tracks]
    for alert in selected_alerts:
        latest = args.roi_dir / f"track_{alert['track_id']}"
        if any((latest/name).resolve() in paths for name in EVIDENCE_FILES):
            raise ValueError("Evidence files must differ from inputs and the output JSON")
    by_id = {track["track_id"]:track for track in data["tracks"]}
    selected = [by_id[a["track_id"]] for a in selected_alerts]
    rows = [alert_row(t, a["first_alert_frame"], data["video"]["fps"], args.pre_sec, args.confirm_delay_sec,
                      trigger_frame=a["trigger_frame"], incident_idx=a["incident_idx"], deep_polygon=deep)
            for t,a in zip(selected,selected_alerts)]
    if rows:
        verify_selected(args,data,rows,selected)
    statuses = Counter(row["review_status"] for row in rows)
    stats = dict(effective_min_downgrade_diag_px=args.effective_min_downgrade_diag_px,
                 effective_min_board_downgrade_diag_px=args.effective_min_board_downgrade_diag_px,
                 min_buoy_downgrade_diag_px=args.vlm_min_buoy_downgrade_diag_px,
                 confirm_alert_votes=args.vlm_confirm_alert_votes,
                 alert_tracks=len(alerts), selected_tracks=len(rows), skipped_by_budget=len(alerts)-len(rows),
                 parsed_reviews=statuses["parsed"], review_status_counts=dict(statuses))
    result = dict(video=data["video"], provider=args.provider, tracks=rows, stats=stats)
    save_json(args.output,result,indent=2)
    return result


if __name__ == "__main__":
    print(json.dumps(main()["stats"]))
