"""Assign causal beach states to confirmed full-frame tracks and render a Korean monitor."""
import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
import json
from math import isclose, isfinite
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "classifier"

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .features import extract
from output_files import save_json, staged_path
from tracker.water_roi import load_polygon, point_in_polygon

LABELS = {"on_beach": "LAND", "wading_standing": "WADE",
          "swimming": "SWIM", "drowning_suspect": "ALERT"}
COLORS = {"on_beach": (210, 175, 110), "wading_standing": (0, 210, 255),
          "swimming": (50, 220, 60), "drowning_suspect": (30, 30, 245), "checking": (0, 140, 255)}
BENIGN = {"swimming", "on_shore", "vessel_occupant", "rock_or_debris",
          "buoy_or_equipment", "wave_foam"}
CLEAR_REASONS = {"vlm_false_positive_background", "vlm_on_shore_person",
                 "vlm_wave_foam", "vlm_vessel_occupant", "vlm_buoy_or_equipment",
                 "vlm_video_swimming"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def monitor_paths(water_polygon, deep_water_polygon, *other_paths):
    # A scene can use its entire water region as the deep-water region.
    polygons = {p.resolve() for p in (water_polygon, deep_water_polygon) if p}
    paths = [*polygons, *(p.resolve() for p in other_paths if p)]
    if len(paths) != len(set(paths)):
        raise ValueError("Input and output paths must be distinct")
    return set(paths)


def review_incidents(path, video):
    """Read incident-scoped verifier decisions preserving trigger_frame for safe rearming."""
    data = read_json(path)
    if data.get("video") and any(data["video"].get(k) != video.get(k)
                                 for k in ("filename", "width", "height", "num_frames")):
        raise ValueError("Classifications and tracks refer to different videos")
    incidents = defaultdict(list)
    for row in data["tracks"]:
        peak = row.get("peak_window") or {}
        end = peak.get("end_frame")
        if end is None and "end_time_sec" in peak:
            end = round(peak["end_time_sec"] * video["fps"])
        if end is None:
            continue
        start = peak.get("start_frame")
        # Archived targeted reviews saved the pre-debounce onset as trigger_frame.
        # Their first alert is the sustained onset used by both gates now.
        trigger = row.get("first_alert_frame")
        if trigger is None:
            trigger = row.get("trigger_frame")
        audit = {}
        directory = (row.get("roi_crops") or {}).get("dir")
        if directory:
            candidate = Path(directory) / "vlm_verifier_result.json"
            for file in (path.parent / candidate, candidate):
                if file.is_file():
                    audit = read_json(file)
                    if audit.get("track_id") != row["track_id"]:
                        raise ValueError("Verifier audit track ID mismatch")
                    break
        result = audit.get("final_label", row.get("label"))
        original = audit.get("original_label", row.get("original_label"))
        if original is None:
            original = next((w.get("label") for w in row.get("windows", [])
                             if w.get("end_frame") == end and w.get("start_frame") == peak.get("start_frame")), None)
        reasons = {r.split(":")[0] for r in audit.get("final_reasons", row.get("reasons", []))}
        action = None
        if result == original == "drowning_suspect" and (audit or row.get("review_status") or "vlm_verified" in reasons):
            action = "confirm"
        else:
            if (audit and (audit.get("status") != "parsed" or not audit.get("applied")
                           or audit.get("suppressed_downgrade"))) or (
                    not audit and (row.get("review_status", "parsed") != "parsed" or
                                   row.get("review_applied") is False or row.get("suppressed_downgrade"))):
                continue
            obj = (audit.get("parsed") or {}).get("object_type")
            if result != "drowning_suspect" and (reasons & CLEAR_REASONS or
                    (audit and (result in BENIGN or obj in BENIGN)) or result in BENIGN - {"swimming"} or
                    (result == "swimming" and "vlm_verified" in reasons)):
                action = "clear"
            elif result == "drowning_suspect" and original == "uncertain" and (audit or "vlm_verified" in reasons):
                action = "promote"
        if action:
            incidents[row["track_id"]].append(
                dict(trigger_frame=trigger, start_frame=start, end_frame=end, action=action)
            )
    for items in incidents.values():
        items.sort(key=lambda d: (d["trigger_frame"] if d["trigger_frame"] is not None else d["end_frame"], d["end_frame"]))
    return dict(incidents)


def review_decisions(path, video):
    """Read timed clearances, promotions, and retained alerts (tuple for single-incident legacy callers)."""
    grouped = review_incidents(path, video)
    out = {}
    for tid, items in grouped.items():
        if len(items) == 1:
            out[tid] = (items[0]["end_frame"], items[0]["action"])
        else:
            out[tid] = items
    return out


def normalize_decisions(raw):
    if not raw:
        return []
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], (int, float)):
        items = [dict(trigger_frame=None, start_frame=None, end_frame=int(raw[0]), action=raw[1])]
    elif isinstance(raw, dict):
        items = [dict(trigger_frame=raw.get("trigger_frame"), start_frame=raw.get("start_frame"),
                      end_frame=int(raw["end_frame"]), action=raw["action"])]
    else:
        items = []
        for entry in raw:
            if isinstance(entry, tuple) and len(entry) == 2:
                items.append(dict(trigger_frame=None, start_frame=None, end_frame=int(entry[0]), action=entry[1]))
            elif isinstance(entry, dict):
                items.append(dict(trigger_frame=entry.get("trigger_frame"), start_frame=entry.get("start_frame"),
                                  end_frame=int(entry["end_frame"]), action=entry["action"]))
    for item in items:
        item["used"] = False
    items.sort(key=lambda d: (d["trigger_frame"] if d["trigger_frame"] is not None else d["end_frame"], d["end_frame"]))
    return items


def match_incident_decision(decision_list, trigger_frame, fps, min_state_sec):
    """Bind at most one unused verifier decision to the risk incident opening at trigger_frame."""
    tol = max(3, round(min_state_sec * fps) + 3)
    for d in decision_list:
        if d["used"]:
            continue
        if d["trigger_frame"] is not None:
            if trigger_frame - 3 <= d["trigger_frame"] <= trigger_frame + tol:
                d["used"] = True
                return d
    # Legacy single-decision tuple/dict without trigger_frame binds once to the first overlapping incident.
    legacy_tol = max(tol, round(2.5 * fps))
    for d in decision_list:
        if d["used"] or d["trigger_frame"] is not None:
            continue
        if trigger_frame <= d["end_frame"] + legacy_tol:
            if d["start_frame"] is None or d["start_frame"] <= trigger_frame:
                d["used"] = True
                return d
    return None


def inside(obs, polygon):
    x1, y1, x2, y2 = obs["bbox_xyxy"]
    if x2 - x1 < 6.0 or y2 - y1 < 6.0:
        return False
    x = (x1 + x2) / 2
    return (point_in_polygon((x, y2), polygon) or
            (x2 - x1 >= 1.25 * (y2 - y1) and point_in_polygon((x, (y1 + y2) / 2), polygon)))


def swimming(features, obs, deep):
    f = features
    x1, y1, x2, y2 = obs["bbox_xyxy"]
    cur_ar = (x2 - x1) / max(1.0, y2 - y1)
    # Full upright standing/wading silhouette in shallow water is wading_standing, not swim.
    if not deep and (cur_ar < .68 or f["mean_aspect_ratio"] < .68):
        return False
    advancing = (f["net_displacement_diag"] >= 1.6 and f["straightness_ratio"] >= .35
                 and f["mean_speed_diag_per_sec"] >= .45)
    horizontal = f["mean_aspect_ratio"] >= 1.25 and f["path_length_diag"] >= 1.5
    deep_motion = (deep and f["net_displacement_diag"] >= 1 and f["straightness_ratio"] >= .35
                   and f["mean_speed_diag_per_sec"] >= .45)
    return advancing or horizontal or deep_motion


def sustained_missing_episodes(history, fps, min_episode_sec=.5):
    count = 0
    run = 0
    min_frames = max(1, round(min_episode_sec * fps))
    for o in history:
        if not o["is_observed"]:
            run += 1
        else:
            if run >= min_frames:
                count += 1
            run = 0
    if run >= min_frames:
        count += 1
    return count


def risk_signals(f, history, obs, last_seen, video):
    stationary = f["net_displacement_diag"] < 1 or f["straightness_ratio"] < .35
    sustained = sustained_missing_episodes(history, video["fps"], min_episode_sec=.5)
    repeated = (sustained >= 2 and f["missing_ratio"] >= .10
                and (stationary or f["heading_consistency"] < .5))
    margin = .05 * min(video["width"], video["height"])
    x, y = last_seen["center_xy"]
    disappearing_inside = (not obs["is_observed"] and margin < x < video["width"] - margin
                           and margin < y < video["height"] - margin
                           and obs["timestamp_sec"] - last_seen["timestamp_sec"] >= 2.5 - 1e-8)
    fade = f["low_conf_ratio"] >= .20 or f["score_trend_per_sec"] < -.03
    return repeated or (f["max_missing_sec"] >= 2.5 and (fade or disappearing_inside))


def deep_surface_thrashing(f):
    """Detect a resolved swimmer thrashing in place in deep water without submerging."""
    return (f["visible_ratio"] >= .60
            and f["p75_diag_px"] >= 32.0
            and f["path_length_diag"] >= 5.5
            and f["straightness_ratio"] <= .22
            and f["heading_consistency"] <= .28
            and f["mean_speed_diag_per_sec"] >= .90
            and f["area_cv"] >= .45)


class _TrackState:
    def __init__(self, track_id, decision):
        self.track_id = track_id
        self.motion, self.risk = deque(), deque()
        self.states, self.transitions, self.incidents = [], [], []
        self.counts = Counter()
        self.decision_list = normalize_decisions(decision)
        self.active = self.pending = self.pending_since = None
        self.entered = self.last_seen = self.last_any_seen = self.first_alert = None
        self.raw_risk_since = None
        self.inc_active = self.inc_cleared = self.inc_confirmed = False
        self.inc_trigger_time = self.inc_calm_since = None
        self.inc_decision = self.inc_record = None

    def step(self, obs, video, polygon, deep_polygon, window_sec, min_eval_sec, min_state_sec,
             alert_gate, confirm_delay_sec, rearm_calm_sec):
        idx, now = obs["frame_idx"], obs["timestamp_sec"]
        if obs["is_observed"]:
            self.last_any_seen = now
        # Never let an unobserved Kalman-coasting box cross from dry sand into water.
        wet = inside(obs, polygon) if (obs["is_observed"] or self.entered is not None) else False
        base_target = "on_beach"
        raw_risk = False
        promote_now = False
        if not wet:
            self.entered = self.last_seen = None
            self.motion.clear()
            self.risk.clear()
        else:
            if self.entered is None:
                self.entered = now
            if obs["is_observed"]:
                self.last_seen = obs
            for history, seconds in ((self.motion, window_sec), (self.risk, 8.0)):
                history.append(obs)
                while history[0]["timestamp_sec"] < now - seconds - 1e-8:
                    history.popleft()
            base_target = "wading_standing"
            if self.last_seen and now - self.entered >= min_eval_sec - 1e-8:
                in_deep = deep_polygon is not None and inside(obs, deep_polygon)
                f = extract(self.motion, video["fps"])
                first_seen = next((o for o in self.motion if o["is_observed"]), None)
                if (first_seen and self.last_seen["timestamp_sec"] - first_seen["timestamp_sec"] >= min_eval_sec - 1e-8
                        and swimming(f, self.last_seen, in_deep)):
                    base_target = "swimming"
                if now - self.entered >= 3 - 1e-8:
                    evidence = extract(self.risk, video["fps"])
                    brief_dive = evidence["missing_episodes"] == 1 and evidence["max_missing_sec"] < 2.5
                    raw_risk = (((not brief_dive) and risk_signals(evidence, self.risk, obs, self.last_seen, video))
                                or (in_deep and deep_surface_thrashing(evidence)))
                    promote_now = any(d["action"] == "promote" and idx >= d["end_frame"]
                                      for d in self.decision_list)

        # Rearm rule: an active incident closes & rearms once either
        # (a) the person exits water (after any in-flight vlm_confirm check resolves), or
        # (b) raw_risk stays continuously False for >= rearm_calm_sec (default 2.0s).
        if self.inc_active:
            awaiting_resolution = alert_gate == "vlm_confirm" and not self.inc_cleared and not self.inc_confirmed
            if not wet:
                if not awaiting_resolution:
                    self.inc_record["end_frame"] = idx
                    self.inc_active = False
                    self.inc_decision = self.inc_record = self.inc_calm_since = None
                    self.inc_cleared = self.inc_confirmed = False
            elif raw_risk:
                self.inc_calm_since = None
            else:
                if self.inc_calm_since is None:
                    self.inc_calm_since = now
                calm_elapsed = now - self.inc_calm_since >= rearm_calm_sec - 1e-8
                past_confirm = now - self.inc_trigger_time >= confirm_delay_sec - 1e-8
                # Close and rearm once calm for >= rearm_calm_sec (even if an overdue VLM response never arrived).
                if calm_elapsed and (self.inc_cleared or self.inc_confirmed or alert_gate == "immediate" or past_confirm):
                    if self.inc_record["outcome"] == "open":
                        self.inc_record["outcome"] = "calmed"
                    self.inc_record["end_frame"] = idx
                    self.inc_active = False
                    self.inc_decision = self.inc_record = self.inc_calm_since = None
                    self.inc_cleared = self.inc_confirmed = False

        if wet and raw_risk:
            if self.raw_risk_since is None:
                self.raw_risk_since = now
        else:
            self.raw_risk_since = None
        sustained_risk = self.raw_risk_since is not None and now - self.raw_risk_since >= min_state_sec - 1e-8
        if not self.inc_active and sustained_risk:
            self.inc_active = True
            self.inc_trigger_time = now
            self.inc_calm_since = None
            self.inc_cleared = False
            self.inc_confirmed = False
            self.inc_decision = match_incident_decision(self.decision_list, idx, video["fps"], min_state_sec)
            self.inc_record = dict(incident_idx=len(self.incidents), trigger_frame=idx, trigger_time_sec=now,
                                   alert_frame=None, alert_time_sec=None, end_frame=None, outcome="open")
            self.incidents.append(self.inc_record)

        target = base_target
        incident_just_cleared = False
        if promote_now and wet and not self.inc_active:
            target = "drowning_suspect"
        elif self.inc_active:
            if alert_gate == "immediate":
                if (self.inc_decision and idx >= self.inc_decision["end_frame"]
                        and self.inc_decision["action"] == "clear"):
                    if not self.inc_cleared:
                        incident_just_cleared = True
                    self.inc_cleared = True
                    self.inc_record["outcome"] = "cleared"
                if not self.inc_cleared and (raw_risk or promote_now):
                    target = "drowning_suspect"
            else:
                # vlm_confirm gate: hold in CHECK until this incident's decision arrives or confirm_delay_sec elapses.
                if self.inc_cleared:
                    pass  # Keep normal wading/swimming until calm rearm; never repeat CHECK for same incident.
                elif self.inc_confirmed:
                    if not wet:
                        target = "on_beach"
                    elif raw_risk or promote_now:
                        target = "drowning_suspect"
                    else:
                        target = base_target
                else:
                    ready = (idx >= self.inc_decision["end_frame"] if self.inc_decision is not None
                             else (now - self.inc_trigger_time >= confirm_delay_sec - 1e-8))
                    if not ready:
                        target = "checking"
                    elif self.inc_decision and self.inc_decision["action"] == "clear":
                        self.inc_cleared = True
                        incident_just_cleared = True
                        self.inc_record["outcome"] = "cleared"
                        target = base_target
                    else:
                        self.inc_confirmed = True
                        self.inc_record["outcome"] = "confirmed" if self.inc_decision else "failsafe_timeout"
                        target = "drowning_suspect"

        if self.pending != target:
            self.pending, self.pending_since = target, now
        # Never carry a red box onto land or beyond an applied incident clearance.
        clear_alert = self.active == "drowning_suspect" and (not wet or incident_just_cleared)
        x1, y1, x2, y2 = obs["bbox_xyxy"]
        stood_up = (self.active == "swimming" and target == "wading_standing" and obs["is_observed"]
                    and x2 - x1 < .62 * (y2 - y1))
        gate_transition = alert_gate == "vlm_confirm" and (self.active == "checking" or
                                                           target in ("checking", "drowning_suspect"))
        if self.active != target and (self.active is None or clear_alert or stood_up or gate_transition
                                      or (target == "drowning_suspect" and sustained_risk)
                                      or now - self.pending_since >= min_state_sec - 1e-8):
            if self.active is not None:
                self.transitions.append(dict(frame_idx=idx, timestamp_sec=now, from_state=self.active, to_state=target))
            self.active = target
        if self.active == "drowning_suspect":
            if self.first_alert is None:
                self.first_alert = (idx, now)
            if self.inc_record is not None and self.inc_record["alert_frame"] is None:
                self.inc_record["alert_frame"] = idx
                self.inc_record["alert_time_sec"] = now
                if self.inc_record["outcome"] == "open":
                    self.inc_record["outcome"] = "alerted"
        unobs_sec = 0.0
        if not obs["is_observed"]:
            unobs_sec = now - self.last_any_seen if self.last_any_seen is not None else 999.0
        self.states.append(dict(frame_idx=idx, timestamp_sec=now, state=self.active, in_water=wet,
                                bbox_xyxy=obs["bbox_xyxy"], is_observed=obs["is_observed"],
                                unobserved_sec=round(unobs_sec, 4)))
        self.counts[self.active] += 1

    def report(self):
        return dict(track_id=self.track_id, start_time_sec=self.states[0]["timestamp_sec"],
                    end_time_sec=self.states[-1]["timestamp_sec"], states_seen=list(self.counts),
                    transitions=self.transitions, first_alert_frame=self.first_alert[0] if self.first_alert else None,
                    first_alert_time_sec=self.first_alert[1] if self.first_alert else None,
                    incidents=self.incidents, frame_states=self.states)


def track_states(track, video, polygon, deep_polygon, decision, window_sec, min_eval_sec, min_state_sec,
                 alert_gate="immediate", confirm_delay_sec=1.5, rearm_calm_sec=2.0):
    state = _TrackState(track["track_id"], decision)
    for obs in track["observations"]:
        state.step(obs, video, polygon, deep_polygon, window_sec, min_eval_sec, min_state_sec,
                   alert_gate, confirm_delay_sec, rearm_calm_sec)
    return state.report()


def _validate_settings(window_sec, min_eval_sec, min_state_sec, alert_gate, confirm_delay_sec, rearm_calm_sec):
    if alert_gate not in ("immediate", "vlm_confirm") or not isfinite(confirm_delay_sec) or confirm_delay_sec < 0:
        raise ValueError("Invalid alert gate or confirmation delay")
    if not (all(map(isfinite, (window_sec, min_eval_sec, min_state_sec, rearm_calm_sec))) and
            0 < min_eval_sec <= window_sec and min_state_sec >= 0 and rearm_calm_sec >= 0):
        raise ValueError("Invalid window or state duration")


def _report(video, tracks, counts, polygon, deep_polygon, window_sec, min_eval_sec, min_state_sec,
            alert_gate, confirm_delay_sec, rearm_calm_sec):
    alerts = [{k: t[k] for k in ("track_id", "first_alert_frame", "first_alert_time_sec")}
              for t in tracks if t["first_alert_frame"] is not None]
    result = dict(video=video, water_polygon=polygon, settings=dict(deep_water_polygon=deep_polygon,
                window_sec=window_sec, min_eval_sec=min_eval_sec, min_state_sec=min_state_sec,
                risk_window_sec=8., rearm_calm_sec=rearm_calm_sec),
                summary=dict(state_frame_counts={k: counts[k] for k in LABELS},
                             tracks_with_transitions=sum(bool(t["transitions"]) for t in tracks),
                             alert_tracks=alerts), tracks=tracks)
    if alert_gate == "vlm_confirm":
        result["settings"].update(alert_gate=alert_gate, confirm_delay_sec=confirm_delay_sec)
        result["summary"]["checking_frames"] = counts["checking"]
    return result


def analyze(data, polygon, *, deep_polygon=None, decisions=None, window_sec=4., min_eval_sec=1.5,
            min_state_sec=.4, alert_gate="immediate", confirm_delay_sec=1.5, rearm_calm_sec=2.0):
    _validate_settings(window_sec, min_eval_sec, min_state_sec, alert_gate, confirm_delay_sec, rearm_calm_sec)
    video = data["video"]
    tracks = [track_states(t, video, polygon, deep_polygon, (decisions or {}).get(t["track_id"]),
                           window_sec, min_eval_sec, min_state_sec, alert_gate, confirm_delay_sec,
                           rearm_calm_sec) for t in data["tracks"]]
    counts = Counter(s["state"] for t in tracks for s in t["frame_states"])
    return _report(video, tracks, counts, polygon, deep_polygon, window_sec, min_eval_sec, min_state_sec,
                   alert_gate, confirm_delay_sec, rearm_calm_sec)


class OnlineBeachStateAnalyzer:
    """Analyze successive complete, relinked track snapshots for one stream.

    Both update methods compare the previously seen observations for each track.
    An unchanged prefix reuses its state machine, a revised track is replayed,
    and IDs missing from the current snapshot are dropped.
    """

    def __init__(self, polygon, *, deep_polygon=None, decisions=None, window_sec=4., min_eval_sec=1.5,
                 min_state_sec=.4, alert_gate="immediate", confirm_delay_sec=1.5, rearm_calm_sec=2.0):
        _validate_settings(window_sec, min_eval_sec, min_state_sec, alert_gate, confirm_delay_sec, rearm_calm_sec)
        self._options = dict(polygon=deepcopy(polygon), deep_polygon=deepcopy(deep_polygon), window_sec=window_sec,
                             min_eval_sec=min_eval_sec, min_state_sec=min_state_sec, alert_gate=alert_gate,
                             confirm_delay_sec=confirm_delay_sec, rearm_calm_sec=rearm_calm_sec)
        self._decisions = deepcopy(decisions or {})
        self._cache = {}
        self._geometry = None

    def _advance(self, data):
        video = data["video"]
        geometry = tuple(video.get(key) for key in ("fps", "width", "height"))
        if geometry != self._geometry:
            self._cache.clear()
            self._geometry = geometry

        current = {}
        states = []
        for track in data["tracks"]:
            tid, observations = track["track_id"], track["observations"]
            history, state = self._cache.pop(tid, ([], None))
            # Relinking may replace interpolated gaps or shorten a previously merged track.
            if state is None or history != observations[:len(history)]:
                history, state = [], _TrackState(tid, self._decisions.get(tid))
            for obs in observations[len(history):]:
                owned = deepcopy(obs)
                state.step(owned, video, **self._options)
                history.append(owned)
            current[tid] = history, state
            states.append(state)
        self._cache = current
        return states

    def update(self, data):
        """Return a detached analyze()-format report for the latest snapshot."""
        states = self._advance(data)
        counts = Counter()
        for state in states:
            counts.update(state.counts)
        report = _report(data["video"], [s.report() for s in states], counts, **self._options)
        return deepcopy(report)

    def update_incidents(self, data):
        """Return only (alert frame, track ID, incident index, trigger frame) rows for live review."""
        return sorted((inc["alert_frame"], state.track_id, inc["incident_idx"], inc["trigger_frame"])
                      for state in self._advance(data) for inc in state.incidents
                      if inc["alert_frame"] is not None)


@lru_cache(maxsize=8)
def label_font(size):
    for name in ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf",
                 "C:/Windows/Fonts/gulim.ttc", "NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=1024)
def badge(text, size, warning=False):
    font = label_font(size)
    x1, y1, x2, y2 = font.getbbox(text)
    tile = Image.new("RGBA", (max(1, x2-x1+8), max(1, y2-y1+6)),
                     (155, 12, 12, 215) if warning else (10, 20, 30, 185))
    ImageDraw.Draw(tile).text((4-x1, 3-y1), text, font=font, fill="white")
    return tile


def paste_label(canvas, tile, x, y):
    x = max(0, min(x, canvas.width-tile.width))
    y = max(0, min(y, canvas.height-tile.height))
    canvas.paste(tile, (x, y), tile)


def label_position(canvas, tile, box, occupied):
    x1, y1, x2, y2 = box
    best, least = None, float("inf")
    for top in (y1-tile.height, y2, y1-2*tile.height, y2+tile.height):
        for left in (x1, x2-tile.width, x2, x1-tile.width):
            x = max(0, min(left, canvas.width-tile.width))
            y = max(0, min(top, canvas.height-tile.height))
            rect = (x, y, x+tile.width, y+tile.height)
            overlap = sum(max(0, min(rect[2], r)-max(x, l)) * max(0, min(rect[3], b)-max(y, t))
                          for l, t, r, b in occupied)
            if not overlap:
                return rect
            if overlap < least:
                best, least = rect, overlap
    return best


def annotated(frame, people, timestamp, font_size, land_style="full"):
    canvas = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    counts = Counter()
    labels = []
    for tid, state in people:
        key = state["state"]
        alert = key == "drowning_suspect"
        if not state["is_observed"] and key not in ("checking", "drowning_suspect") and state.get("unobserved_sec", 0.0) > .35:
            continue
        box = tuple(map(round, state["bbox_xyxy"]))
        if box[2] - box[0] < 6 or box[3] - box[1] < 6:
            continue
        counts[key] += 1
        if land_style == "minimal" and key == "on_beach":
            draw.rectangle(box, outline=COLORS[key][::-1], width=1)
            continue
        draw.rectangle(box, outline=COLORS[key][::-1], width=3 if alert else 2)
        tile = badge(f"#{tid} {LABELS.get(key, 'CHECK')}", font_size, alert)
        labels.append((alert, tile, box, COLORS[key][::-1]))

    hud = " | ".join(f"{label}: {counts[key]}" for key, label in LABELS.items())
    if counts["checking"]:
        hud += f" | CHECK: {counts['checking']}"
    hud_size = max(12, min(24, font_size + 3))
    stamp = round(timestamp * 10)
    clock = badge(f"{stamp//600:02d}:{stamp%600/10:04.1f}", hud_size)
    banner = badge(hud, hud_size)
    right_y = banner.height if banner.width + clock.width > canvas.width else 0
    occupied = [(0, 0, banner.width, banner.height),
                (canvas.width-clock.width, right_y, canvas.width, right_y+clock.height)]
    warning = None
    if counts["drowning_suspect"]:
        warning = badge(f"ALERT  DISTRESS x{counts['drowning_suspect']}", hud_size, True)
        occupied.append((0, banner.height, warning.width, banner.height+warning.height))
    placed = []
    # Reserve space for alerts first and paint them last on densely packed scenes.
    for _, tile, box, color in sorted(labels, key=lambda label: label[0], reverse=True):
        rect = label_position(canvas, tile, box, occupied)
        occupied.append(rect)
        x, y, right, bottom = rect
        anchor = (max(x, min(box[0], right)), max(y, min(box[1], bottom)))
        draw.line((box[0], box[1], *anchor), fill=color, width=1)
        placed.append((tile, x, y))
    for tile, x, y in reversed(placed):
        paste_label(canvas, tile, x, y)
    paste_label(canvas, banner, 0, 0)
    paste_label(canvas, clock, canvas.width-clock.width, right_y)
    if warning:
        paste_label(canvas, warning, 0, banner.height)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def render(result, source, monitor, comparison, land_style="full"):
    timeline = defaultdict(list)
    for track in result["tracks"]:
        for state in track["frame_states"]:
            timeline[state["frame_idx"]].append((track["track_id"], state))
    video = result["video"]
    with ExitStack() as stack:
        capture = cv2.VideoCapture(str(source))
        stack.callback(capture.release)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if (not capture.isOpened() or (width, height) != (video["width"], video["height"])
                or not isclose(fps, video["fps"], abs_tol=.001)
                or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != video["num_frames"]):
            raise ValueError("Video and tracks must have matching dimensions, frame count and FPS")
        if monitor and (width % 2 or height % 2):
            raise ValueError("MP4 writer needs even dimensions to preserve monitor resolution")

        def open_writer(path, size):
            temp = stack.enter_context(staged_path(path))
            writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            stack.callback(writer.release)
            if not writer.isOpened():
                raise ValueError(f"Cannot encode {path}")
            return writer

        # Even sizes avoid implicit cropping by the MP4 encoder.
        half = min(width, 960)
        comp_height = max(2, 2 * round(height * half / width / 2))
        primary = open_writer(monitor, (width, height)) if monitor else None
        paired = open_writer(comparison, (2 * half, comp_height)) if comparison else None
        size = max(11, min(18, height // 58))
        for idx in range(video["num_frames"]):
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (height, width):
                raise ValueError(f"Cannot decode source frame {idx}")
            overlay = annotated(frame, timeline.get(idx, ()), idx / fps, size, land_style)
            if primary:
                primary.write(overlay)
            if paired:
                both = np.hstack([cv2.resize(panel, (half, comp_height), interpolation=cv2.INTER_AREA)
                                  for panel in (frame, overlay)])
                combined = Image.fromarray(cv2.cvtColor(both, cv2.COLOR_BGR2RGB))
                for left, text in ((0, "ORIGINAL"), (half, "BEACH MONITOR (LAND / WADE / SWIM / ALERT)")):
                    tile = badge(text, max(11, min(20, comp_height // 35)))
                    paste_label(combined, tile, left, comp_height-tile.height)
                paired.write(cv2.cvtColor(np.asarray(combined), cv2.COLOR_RGB2BGR))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("tracks", "video", "water-polygon", "deep-water-polygon",
                 "classifications", "output", "vis-out", "side-by-side-out"):
        parser.add_argument("--"+flag, type=Path, required=flag in ("tracks", "video", "water-polygon"))
    parser.add_argument("--window-sec", type=float, default=4.)
    parser.add_argument("--land-style", choices=("full", "minimal"), default="full")
    parser.add_argument("--min-eval-sec", type=float, default=1.5)
    parser.add_argument("--min-state-sec", type=float, default=.4)
    parser.add_argument("--alert-gate", choices=("immediate", "vlm_confirm"), default="immediate")
    parser.add_argument("--confirm-delay-sec", type=float, default=1.5)
    parser.add_argument("--rearm-calm-sec", type=float, default=2.0)
    args = parser.parse_args(argv)
    if not (args.output or args.vis_out or args.side_by_side_out):
        parser.error("Specify at least one output")
    monitor_paths(args.water_polygon, args.deep_water_polygon, args.tracks, args.video,
                  args.classifications, args.output, args.vis_out, args.side_by_side_out)
    data = read_json(args.tracks)
    decisions = review_incidents(args.classifications, data["video"]) if args.classifications else {}
    result = analyze(data, load_polygon(args.water_polygon), decisions=decisions,
                     deep_polygon=load_polygon(args.deep_water_polygon) if args.deep_water_polygon else None,
                     window_sec=args.window_sec, min_eval_sec=args.min_eval_sec, min_state_sec=args.min_state_sec,
                     alert_gate=args.alert_gate, confirm_delay_sec=args.confirm_delay_sec,
                     rearm_calm_sec=args.rearm_calm_sec)
    if args.vis_out or args.side_by_side_out:
        render(result, args.video, args.vis_out, args.side_by_side_out, args.land_style)
    if args.output:
        save_json(args.output, result)
    return result


if __name__ == "__main__":
    print(json.dumps(main()["summary"]))


