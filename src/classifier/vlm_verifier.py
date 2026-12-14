"""Optional Gemini contact-sheet review of eligible first-pass track decisions."""
import base64
from email.utils import parsedate_to_datetime
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from output_files import save_json
from .roi_verifier import build_contact_sheet
from .rules import BaseRoiVerifier, LABELS, Settings


DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_TIMEOUT_SEC = 45.
POLICIES = ("recall_first", "full", "video_judge")
DEFAULT_POLICY = "recall_first"
MIN_VIDEO_DOWNGRADE_DIAG_PX = 45.0
MIN_BOARD_DOWNGRADE_DIAG_PX = 14.0
MIN_BUOY_DOWNGRADE_DIAG_PX = 32.0
DEEP_WATER_BACKGROUND_GUARD_TYPES = ("buoy_or_equipment", "rock_or_debris", "wave_foam")
ACTIVE_BOARD_CONTEXTS = ("surfboard_active", "bodyboard_active")
MAX_VIDEO_DOWNGRADE_RISK = 0.20
MEDIA_MODES = ("sheet", "video")
DEFAULT_MEDIA_MODE = "sheet"
MAX_INLINE_VIDEO_BYTES = 8 * 1024 * 1024
DEFAULT_LOCAL_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_LOCAL_URL = "http://127.0.0.1:8000/v1"
OBJECT_TYPES = ("swimmer", "rock_or_debris", "wave_foam", "buoy_or_equipment", "vessel_occupant", "on_shore", "unknown")
EQUIPMENT_CONTEXTS = ("none", "surfboard_active", "bodyboard_active", "rescue_tube_assisted", "unknown")
BACKGROUND_REASONS = {"rock_or_debris": "vlm_false_positive_background", "wave_foam": "vlm_wave_foam",
                      "buoy_or_equipment": "vlm_buoy_or_equipment", "vessel_occupant": "vlm_vessel_occupant",
                      "on_shore": "vlm_on_shore_person"}
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "object_type": {"type": "STRING", "enum": [*OBJECT_TYPES, "swimming"]},
        "equipment_context": {"type": "STRING", "enum": list(EQUIPMENT_CONTEXTS)},
        "behavior": {"type": "STRING", "enum": list(LABELS)},
        "risk_score": {"type": "NUMBER"},
        "reason": {"type": "STRING"},
    },
    "required": ["object_type", "behavior", "risk_score", "reason"],
}


def _peak_record(track):
    records = track.get("windows") or []
    peak = track.get("peak_window") or {}
    for record in records:
        if all(key in peak and record.get(key) == peak[key] for key in ("start_frame", "end_frame")):
            return record
    return records[0] if records else {}


def peak_window_features(track):
    features = _peak_record(track).get("features")
    return features if isinstance(features, dict) else None


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def build_vlm_prompt(track, media_mode="sheet", policy=DEFAULT_POLICY):
    window = track.get("peak_window") or {}
    metadata = {"track_id": track["track_id"],
                "peak_window": {k: window[k] for k in ("start_time_sec", "end_time_sec") if k in window}}
    record = _peak_record(track)
    features = record.get("features")
    if isinstance(features, dict):
        summary = {}
        for key in ("duration_sec", "mean_diag_px", "net_displacement_diag", "straightness_ratio",
                    "missing_episodes", "max_missing_sec", "visible_ratio"):
            value = record.get(key, features.get(key)) if key == "duration_sec" else features.get(key)
            if _finite_number(value):
                summary[key] = round(value, 3)
        summary["ended_early_interior"] = bool(track.get("ended_early_interior", False))
        summary["first_pass_reasons"] = list(track.get("reasons", []))
        if "in_deep_water" in track:
            summary["in_deep_water"] = bool(track["in_deep_water"])
        metadata["trajectory_summary"] = summary
    video = media_mode == "video"
    intro = (
        "Judge the boxed target throughout the tracking video clip. Use the wide context image, when provided, "
        "to locate the target relative to waves, shoreline, boats and buoys. Green boxes are observed detections "
        "and yellow boxes are predicted positions. Distinguish rhythmic strokes and forward swimming from "
        "playing or resting in place. Look for flailing, repeated submergence, rip-current drift or early "
        "disappearance. Account for camera and crop motion when interpreting drift. "
        if video else
        "Judge only the boxed target in the images, reading the tiles in time order. "
        "If a wide context image appears above the tiles, use the target's position relative to waves, "
        "the shoreline, boats and buoys when assessing object_type and risk. "
        "An obs box is a detection; a miss box is a predicted position. "
    )
    sequence = "the clip" if video else "tiles"
    board_types = "paddleboard or surfboard"
    board_guidance = ""
    low_risk_cues = "purposeful unassisted strokes or calm deliberate movement"
    if policy == "video_judge":
        board_types = "or paddleboard"
        low_risk_cues += " or visibly controlled surfing or bodyboarding"
        board_guidance = (
            "For an active surfer or bodyboarder, use object_type swimming, behavior swimming and risk_score "
            "<= 0.20 when the target controls the board: paddling purposefully, sitting waiting for a wave, "
            "or deliberately duck-diving under a breaker and resurfacing with the board. Rough surf or repeated "
            "dives alone do not negate visible control. Set equipment_context to surfboard_active or bodyboard_active. "
            "Repeated submergence without a board or forward progress, flailing after losing the board, or "
            "clinging to a lifeguard rescue tube requires risk_score >= 0.45. Never clear these as swimming. "
            "Use rescue_tube_assisted for the person relying on that tube. Use none for no equipment or unknown "
            "if its role cannot be seen. "
            "For a small dark target (mean_diag_px < 32) floating beyond the surf line or in deep water with "
            "intermittent submergence or movement, prefer swimmer or unknown rather than buoy_or_equipment "
            "unless an unmistakable rigid buoy, marker, or empty float structure is clearly visible. "
            "In the shallow breaking surf zone among other standing or wading beachgoers, a swimmer briefly "
            "covered by a single breaking wave who resurfaces upright or raises an arm for balance without "
            "sustained struggle is swimming (risk_score <= 0.20), not drowning_suspect. "
        )
    return (
        intro +
        "First identify the object: swimmer, rock_or_debris (including seaweed, shadows and floating debris), "
        "wave_foam, buoy_or_equipment, vessel_occupant, on_shore, or unknown. Use on_shore for a person clearly "
        "standing, walking, or sitting on dry sand, beach, rocks, dock, or pier out of the water. "
        "Use buoy_or_equipment only when the boxed target is "
        "unoccupied equipment such as a buoy, safety rope, empty inner tube, board, boat or post. "
        "Use vessel_occupant for a person visibly seated or standing stably aboard a boat, kayak, jet ski, "
        f"{board_types}, including someone paddling or driving with their body out of the water. "
        "A person immersed in the water, including beside a board or boat, is a swimmer even when wearing "
        "a life jacket or holding a flotation aid. "
        "If a person immersed in the water is touching, holding, or immediately adjacent to the boxed buoy, "
        "rescue tube, float, or board in ANY frame of the clip or context image, ALWAYS classify object_type "
        "as swimmer, NEVER buoy_or_equipment. Apply the same rule to the contact sheet. "
        "Look for a head, arms, torso, swimwear, fins or recognizable human movement. "
        "Classify a dark patch or rock pattern without human features or movement as rock_or_debris or unknown. "
        f"Only for a swimmer, judge behavior across {sequence} and estimate risk independently: "
        "swimming 0.00-0.35, uncertain 0.36-0.59, suspected drowning 0.60-1.00. "
        "Use visual motion together with trajectory_summary when available. For distant targets with mean_diag_px "
        "< 45, strokes may be invisible: give repeated submergence, prolonged disappearance or early interior loss "
        "in rough surf strong weight. For clearly visible swimmers with mean_diag_px >= 45, rhythmic forward strokes "
        "or calmly diving under a wave indicate swimming (risk 0.00-0.20). "
        "In coastal waters a person wearing a life jacket or using a flotation aid can still be in distress "
        "in a rip current or rough surf. Flotation equipment alone cannot establish safe swimming. "
        "Holding or clinging to a rescue tube, buoy, or flotation aid while stationary or drifting in rough surf "
        "or a rip current warrants at least uncertain (risk_score >= 0.45), or suspected drowning (>= 0.60) when "
        f"distress is visible. Reserve swimming at 0.00-0.20 for {low_risk_cues}. "
        f"Look for visible distress across {sequence}, such as slipping off "
        "the tube and struggling, repeated submergence, a head tilted back while struggling for air, "
        "or flailing in place. " + board_guidance +
        "Motion or white water alone is insufficient evidence of distress. For other object types, "
        "use uncertain and 0 as placeholders. Return one JSON object matching the response schema. "
        "Give a short reason describing the visible evidence.\n"
        + json.dumps(metadata, allow_nan=False)
    )


def parse_vlm_response(text):
    """Validate the model's JSON decision, accepting an optional Markdown fence."""
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    data = json.loads(fenced.group(1) if fenced else text)
    # Keep the established downstream object vocabulary for both model spellings.
    if isinstance(data, dict) and data.get("object_type") == "swimming":
        data["object_type"] = "swimmer"
    if not isinstance(data, dict) or data.get("object_type") not in OBJECT_TYPES or data.get("behavior") not in LABELS:
        raise ValueError("Invalid VLM object type or behavior")
    score, reason = data.get("risk_score"), data.get("reason")
    if type(score) not in (int, float) or not math.isfinite(score) or not isinstance(reason, str) or not reason.strip():
        raise ValueError("Invalid VLM score or reason")
    result = dict(object_type=data["object_type"], behavior=data["behavior"], risk_score=score, reason=reason)
    if "equipment_context" in data:
        if data["equipment_context"] not in EQUIPMENT_CONTEXTS:
            raise ValueError("Invalid equipment context")
        result["equipment_context"] = data["equipment_context"]
    return result


def _http_transport(url, payload, timeout):
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    request.add_unredirected_header("x-goog-api-key", os.environ["GEMINI_API_KEY"])
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def _decision_from_envelope(body):
    envelope = json.loads(body) if isinstance(body, (str, bytes)) else body
    candidate = envelope["candidates"][0]
    if candidate.get("finishReason", "STOP") != "STOP":
        raise ValueError("Incomplete model output")
    parts = candidate["content"]["parts"]
    return parse_vlm_response("".join(p["text"] for p in parts if "text" in p and not p.get("thought")))


def _retry_after(headers):
    value = headers.get("Retry-After") if headers else None
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError, OSError):
            return None
    return min(seconds, 30.) if math.isfinite(seconds) and seconds > 0 else None


def vlm_eligible(track):
    return track["label"] != "swimming" and not any(r.startswith("insufficient_") for r in track["reasons"])


def transmission_image(png):
    """Encode for transport without changing the archived contact sheet."""
    try:
        import cv2
        import numpy as np
        image = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is not None:
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                return "image/jpeg", jpeg.tobytes()
    except Exception:
        # A missing or failing optional codec still leaves the original PNG usable.
        pass
    return "image/png", png


def inline_part(mime, content):
    return {"inlineData": {"mimeType": mime, "data": base64.b64encode(content).decode("ascii")}}


def video_parts(directory):
    clip = directory / "clip.mp4"
    try:
        if not 0 < clip.stat().st_size <= MAX_INLINE_VIDEO_BYTES:
            return []
        with clip.open("rb") as stream:
            content = stream.read(MAX_INLINE_VIDEO_BYTES + 1)
        if not 0 < len(content) <= MAX_INLINE_VIDEO_BYTES:
            return []
    except OSError:
        return []
    parts = []
    try:
        mime, image = transmission_image((directory / "context.png").read_bytes())
        if mime == "image/jpeg":
            parts.append(inline_part(mime, image))
    except OSError:
        pass
    parts.append(inline_part("video/mp4", content))
    return parts


def sheet_image(meta):
    path = meta.parent / "contact_sheet.png"
    if not path.is_file():
        build_contact_sheet(meta)
    png = path.read_bytes()
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG")
    return transmission_image(png)


class VlmRoiVerifier(BaseRoiVerifier):
    """Injected transport(url, payload, timeout) returns a Gemini REST response body."""
    name = "vlm_gemini"
    api_key_env = "GEMINI_API_KEY"
    requires_key = True
    http_transport = staticmethod(_http_transport)
    parse_envelope = staticmethod(_decision_from_envelope)

    def __init__(self, model=DEFAULT_MODEL, timeout_sec=DEFAULT_TIMEOUT_SEC, transport=None, *, settings=Settings(),
                 max_retries=2, retry_backoff_sec=4., sleep=time.sleep, request_delay_sec: float = 0.0,
                 policy: str = DEFAULT_POLICY, media_mode: str = DEFAULT_MEDIA_MODE,
                 min_video_downgrade_diag_px: float = MIN_VIDEO_DOWNGRADE_DIAG_PX,
                 max_video_downgrade_risk: float = MAX_VIDEO_DOWNGRADE_RISK,
                 min_board_downgrade_diag_px: float = MIN_BOARD_DOWNGRADE_DIAG_PX,
                 min_buoy_downgrade_diag_px: float = MIN_BUOY_DOWNGRADE_DIAG_PX,
                 confirm_alert_votes: int = 1):
        if not model.strip() or not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("VLM model must be nonempty and timeout must be positive and finite")
        self.model = model
        self.timeout_sec = timeout_sec
        self.transport = transport
        self.settings = settings
        if policy not in POLICIES:
            raise ValueError(f"Invalid VLM policy: {policy!r}")
        self.policy = policy
        if media_mode not in MEDIA_MODES:
            raise ValueError(f"Invalid VLM media mode: {media_mode!r}")
        self.media_mode = media_mode
        if not math.isfinite(min_video_downgrade_diag_px) or min_video_downgrade_diag_px < 0:
            raise ValueError("min_video_downgrade_diag_px must be finite and nonnegative")
        if not 0 <= max_video_downgrade_risk <= 1:
            raise ValueError("max_video_downgrade_risk must be between 0 and 1")
        self.min_video_downgrade_diag_px = min_video_downgrade_diag_px
        if not math.isfinite(min_board_downgrade_diag_px) or min_board_downgrade_diag_px < 0:
            raise ValueError("min_board_downgrade_diag_px must be finite and nonnegative")
        self.min_board_downgrade_diag_px = min_board_downgrade_diag_px
        if not math.isfinite(min_buoy_downgrade_diag_px) or min_buoy_downgrade_diag_px < 0:
            raise ValueError("min_buoy_downgrade_diag_px must be finite and nonnegative")
        self.min_buoy_downgrade_diag_px = min_buoy_downgrade_diag_px
        if type(confirm_alert_votes) is not int or confirm_alert_votes < 1 or confirm_alert_votes % 2 == 0:
            raise ValueError("confirm_alert_votes must be a positive odd integer")
        self.confirm_alert_votes = confirm_alert_votes
        self.max_video_downgrade_risk = max_video_downgrade_risk
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if not math.isfinite(retry_backoff_sec) or retry_backoff_sec < 0:
            raise ValueError("retry_backoff_sec must be finite and nonnegative")
        if not math.isfinite(request_delay_sec) or request_delay_sec < 0:
            raise ValueError("request_delay_sec must be finite and nonnegative")
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.sleep = sleep
        self.request_delay_sec = request_delay_sec
        self._sent_track_request = False

    def _request(self, url, payload):
        transport = self.transport or self.http_transport
        if self._sent_track_request and self.request_delay_sec > 0:
            self.sleep(self.request_delay_sec)
        self._sent_track_request = True
        retried_network_error = False
        for attempt in range(self.max_retries + 1):
            try:
                return transport(url, payload, self.timeout_sec)
            except HTTPError as exc:
                if exc.code != 429 or attempt == self.max_retries:
                    raise
                delay = _retry_after(exc.headers)
                exc.close()
            except (TimeoutError, URLError):
                if retried_network_error or attempt == self.max_retries:
                    raise
                retried_network_error = True
                delay = None
            self.sleep(delay if delay is not None else self.retry_backoff_sec * 2**attempt)

    def prepare_request(self, track, meta):
        parts = video_parts(meta.parent) if self.media_mode == "video" else []
        if parts:
            media_used = "video"
        else:
            media_used = "sheet_fallback" if self.media_mode == "video" else "sheet"
            parts.append(inline_part(*sheet_image(meta)))
        parts.insert(0, {"text": build_vlm_prompt(track, "video" if media_used == "video" else "sheet", self.policy)})
        payload = {"contents": [{"role": "user", "parts": parts}],
                   "generationConfig": {"responseMimeType": "application/json", "temperature": 0,
                                        "responseSchema": RESPONSE_SCHEMA}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{quote(self.model, safe='')}:generateContent"
        return url, payload, media_used, media_used == "video"

    def _single_pass(self, url, payload, key):
        parsed = None
        try:
            body = self._request(url, payload)
        except HTTPError as exc:
            status = f"http_{exc.code}"
            print(f"{self.name}: HTTP {exc.code}; retaining first-pass decision", file=sys.stderr)
            exc.close()
        except Exception:
            # A transport may include the credential or response body in its exception message.
            status = "request_failed"
            print(f"{self.name}: request failed; retaining first-pass decision", file=sys.stderr)
        else:
            try:
                decision = self.parse_envelope(body)
                if key and key in decision["reason"]:
                    raise ValueError("Unusable response")
                parsed = decision
                status = "parsed"
            except (ValueError, TypeError, AttributeError, IndexError, KeyError, OverflowError, RecursionError):
                status = "invalid_response"
                print(f"{self.name}: invalid response; retaining first-pass decision", file=sys.stderr)
        return parsed, status

    def verify(self, *, track, roi_meta):
        label, risk, reasons = track["label"], track["risk_score"], track["reasons"]
        original = label, risk, reasons
        if roi_meta is None or not vlm_eligible(track):
            return original
        key = os.environ.get(self.api_key_env, "")
        if self.requires_key and self.transport is None and not key.strip():
            print(f"{self.name}: {self.api_key_env} is missing; retaining first-pass decision", file=sys.stderr)
            return original
        meta = Path(roi_meta)
        try:
            url, payload, media_used, temporal_evidence = self.prepare_request(track, meta)
        except Exception:
            print(f"{self.name}: contact sheet unavailable; retaining first-pass decision", file=sys.stderr)
            return original
        parsed, status = self._single_pass(url, payload, key)
        audit = self.apply_decision(track, parsed, media_used, temporal_evidence, status)

        # Adaptive majority re-confirmation when an active swimmer alert is eligible for video downgrade.
        effective_diag = audit.get("effective_diag_px")
        required_diag = audit.get("required_downgrade_diag_px")
        assisted = (self.policy == "video_judge" and parsed is not None
                    and parsed.get("equipment_context") == "rescue_tube_assisted")
        can_reconfirm = (
            self.confirm_alert_votes > 1
            and status == "parsed"
            and audit["final_label"] == "drowning_suspect"
            and parsed is not None
            and parsed["object_type"] == "swimmer"
            and not assisted
            and effective_diag is not None
            and required_diag is not None
            and effective_diag >= required_diag
        )
        if can_reconfirm:
            majority = self.confirm_alert_votes // 2 + 1
            audits = [audit]
            alert_votes = 1
            clear_votes = 0
            while len(audits) < self.confirm_alert_votes and alert_votes < majority and clear_votes < majority:
                p_next, s_next = self._single_pass(url, payload, key)
                a_next = self.apply_decision(track, p_next, media_used, temporal_evidence, s_next)
                audits.append(a_next)
                if s_next == "parsed" and a_next["final_label"] != "drowning_suspect":
                    clear_votes += 1
                else:
                    # Any parsed alert or failed/unparseable pass counts conservatively toward retaining alert.
                    alert_votes += 1
            if clear_votes >= majority:
                chosen = next(a for a in audits if a["status"] == "parsed" and a["final_label"] != "drowning_suspect")
            else:
                chosen = next((a for a in audits if a["status"] == "parsed" and a["final_label"] == "drowning_suspect"), audit)
            audit = dict(chosen, vote_summary=dict(
                votes_requested=self.confirm_alert_votes,
                votes_completed=len(audits),
                alert_votes=alert_votes,
                clear_votes=clear_votes,
                vote_labels=[a["final_label"] for a in audits],
                vote_statuses=[a["status"] for a in audits],
                vote_parsed=[a["parsed"] for a in audits],
            ))
        try:
            save_json(meta.parent/"vlm_verifier_result.json", audit, indent=2)
        except OSError:
            print(f"{self.name}: could not save decision audit; retaining first-pass decision", file=sys.stderr)
            return original
        return audit["final_label"], audit["final_risk_score"], audit["final_reasons"]

    def apply_decision(self, track, parsed, media_used, temporal_evidence, status):
        """Apply the same policy to live and archived validated responses."""
        label, risk, reasons = track["label"], track["risk_score"], track["reasons"]
        original = label, risk
        applied = suppressed_downgrade = False
        features = peak_window_features(track) or {}
        peak_diag = features.get("mean_diag_px")
        if not _finite_number(peak_diag):
            peak_diag = None
        p75 = features.get("p75_diag_px")
        use_p75 = _finite_number(p75) and p75 > 0
        effective_diag = p75 if use_p75 else peak_diag
        required_diag = self.min_video_downgrade_diag_px
        if parsed is not None:
            obj = parsed["object_type"]
            assisted = self.policy == "video_judge" and parsed.get("equipment_context") == "rescue_tube_assisted"
            if assisted and (obj != "swimmer" or parsed["behavior"] != "drowning_suspect"):
                suppressed_downgrade = True
                risk = max(risk, .45)
                applied = risk != original[1]
                reasons = [*reasons, "vlm_rescue_tube_assisted"]
            elif obj in BACKGROUND_REASONS:
                in_deep_water = bool(track.get("in_deep_water", False))
                guarded_bg = (
                    self.policy == "video_judge"
                    and effective_diag is not None
                    and effective_diag < self.min_buoy_downgrade_diag_px
                    and (obj == "buoy_or_equipment" or (in_deep_water and obj in DEEP_WATER_BACKGROUND_GUARD_TYPES))
                )
                if guarded_bg:
                    required_diag = self.min_buoy_downgrade_diag_px
                    suppressed_downgrade = label == "drowning_suspect"
                    reasons = [*reasons, f"vlm_small_background_suppressed:{obj}"]
                else:
                    label, risk, reasons = "uncertain", min(risk, .15), [*reasons, BACKGROUND_REASONS[obj]]
                    applied = True
            elif obj == "swimmer":
                if self.policy == "video_judge" and parsed.get("equipment_context") in ACTIVE_BOARD_CONTEXTS:
                    required_diag = min(required_diag, self.min_board_downgrade_diag_px)
                behavior = parsed["behavior"]
                score = max(0., min(1., parsed["risk_score"]))
                reason = parsed["reason"].strip()
                if (self.policy == "video_judge" and behavior == "swimming" and temporal_evidence
                        and effective_diag is not None and effective_diag >= required_diag
                        and score <= self.max_video_downgrade_risk):
                    label, risk = behavior, min(score, self.settings.swimming_thresh)
                    reasons = [*reasons, "vlm_video_swimming:" + reason]
                    applied = True
                elif self.policy != "full" and behavior != "drowning_suspect":
                    suppressed_downgrade = label == "drowning_suspect" or behavior == "swimming"
                    reasons = [*reasons, "vlm_swimmer_confirmed:" + reason]
                else:
                    if behavior == "drowning_suspect":
                        floor = risk if self.policy != "full" and label == behavior else self.settings.drowning_thresh
                        score = max(floor, score)
                    elif behavior == "swimming":
                        score = min(score, self.settings.swimming_thresh)
                    label, risk, reasons = behavior, score, [*reasons, "vlm_verified:" + reason]
                    applied = True

        # Persist only validated decision fields. Raw responses and request headers may contain secrets.
        return dict(track_id=track["track_id"], backend=self.name, status=status, parsed=parsed, applied=applied,
                     policy=self.policy, media_used=media_used, peak_mean_diag_px=peak_diag,
                     mean_diag_px=peak_diag, effective_diag_px=effective_diag, required_downgrade_diag_px=required_diag,
                     diag_metric="p75_diag_px" if use_p75 else "mean_diag_px",
                     suppressed_downgrade=suppressed_downgrade,
                     original_label=original[0], original_risk_score=original[1], final_label=label,
                     final_risk_score=risk, final_reasons=reasons)



def _sample_indices(count, limit):
    length = min(count, limit)
    if length <= 1:
        return [count//2] if length else []
    return [round(i*(count-1)/(length-1)) for i in range(length)]


def _clip_jpegs(path, limit):
    import cv2
    if not path.is_file():
        return []
    cap = cv2.VideoCapture(str(path))
    images = []
    try:
        for index in _sample_indices(max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))), limit):
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                return []
            ok, frame = cap.read()
            if not ok:
                return []
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                return []
            images.append(jpeg.tobytes())
    except (ValueError, OverflowError, cv2.error):
        return []
    finally:
        cap.release()
    return images


def _read_jpeg(path):
    try:
        mime, image = transmission_image(path.read_bytes())
        return image if mime == "image/jpeg" else None
    except OSError:
        return None


def _crop_jpegs(meta, limit):
    try:
        crops = json.loads(meta.read_bytes())["crops"]
        # A single timestamp is one observation even if a manifest repeats a crop.
        by_frame = {crop["frame_idx"]: crop["filename"] for crop in crops}
        names = [by_frame[idx] for idx in sorted(by_frame)]
        frames = []
        for i in _sample_indices(len(names), limit):
            p = (meta.parent / names[i]).resolve()
            if p.parent == meta.parent.resolve():
                image = _read_jpeg(p)
                if image:
                    frames.append(image)
        return frames
    except (OSError, KeyError, TypeError, ValueError):
        return []


class LocalVlmRoiVerifier(VlmRoiVerifier):
    name = "vlm_local"
    requires_key = False

    def __init__(self, model=DEFAULT_LOCAL_MODEL, timeout_sec=DEFAULT_TIMEOUT_SEC, transport=None, *,
                 base_url=DEFAULT_LOCAL_URL, api_key_env="LOCAL_VLM_API_KEY", max_frames=6, **kwargs):
        super().__init__(model, timeout_sec, transport, **kwargs)
        if type(max_frames) is not int or max_frames < 1:
            raise ValueError("max_frames must be a positive integer")
        self.max_frames = max_frames
        self.api_key_env = api_key_env
        self.url = base_url.rstrip("/") + "/chat/completions"

    def http_transport(self, url, payload, timeout):
        request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        key = os.environ.get(self.api_key_env, "").strip()
        if key:
            request.add_unredirected_header("Authorization", "Bearer " + key)
        with urlopen(request, timeout=timeout) as response:
            return response.read()

    @staticmethod
    def parse_envelope(body):
        envelope = json.loads(body) if isinstance(body, (str, bytes)) else body
        choice = envelope["choices"][0]
        if choice.get("finish_reason", "stop") != "stop":
            raise ValueError("Incomplete model output")
        content = choice["message"]["content"]
        if isinstance(content, list):
            content = "".join(part["text"] for part in content if part.get("type") == "text")
        return parse_vlm_response(content)

    def prepare_request(self, track, meta):
        frames = []
        if self.media_mode == "video":
            frames = _clip_jpegs(meta.parent/"clip.mp4", self.max_frames) or _crop_jpegs(meta, self.max_frames)
        temporal_evidence = len(frames) >= 3
        if frames:
            media = "local_frames"
            context = _read_jpeg(meta.parent/"context.png")
            images = ([context] if context else []) + frames
        else:
            media = "sheet_fallback" if self.media_mode == "video" else "sheet"
            mime, sheet = sheet_image(meta)
            if mime != "image/jpeg":
                raise ValueError("Cannot encode contact sheet as JPEG")
            images = [sheet]
        prompt = build_vlm_prompt(track, "video" if frames else "sheet", self.policy)
        if frames:
            prompt += "\nThe tracking images are chronological samples. In unmarked crops, judge the centered target."
        prompt += ("\nReturn JSON with object_type, behavior, risk_score and reason. "
                   "Use behavior swimming, uncertain, or drowning_suspect.")
        content = [{"type": "text", "text": prompt}]
        for image in images:
            url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": url}})
        payload = dict(model=self.model, messages=[dict(role="user", content=content)],
                       temperature=0, response_format={"type": "json_object"})
        return self.url, payload, media, temporal_evidence
