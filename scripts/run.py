"""Run a local two-detector beach monitor. Network review is opt-in."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {
    'coco_yolo26x.pt': '9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92',
    'seadronessee_rfdetr_medium.pth': '7cde3dff50f2ea3eec5289308d8de03c5b73852676f365b6f691e3ba3fcae8d1',
}


def checkpoints(directory):
    paths = []
    for name, expected in WEIGHTS.items():
        path = directory / name
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != expected:
            raise ValueError(f'Unexpected SHA-256 for {name}. Check the model source and version.')
        paths.append(path)
    return paths


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    parser.add_argument('--weights', type=Path, default=ROOT/'checkpoints')
    parser.add_argument('--water', type=Path, help='Polygon JSON in original pixel coordinates')
    parser.add_argument('--deep-water', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--gemini', action='store_true',
                        help='Send candidate videos and images to Gemini. API charges may apply.')
    parser.add_argument('--max-reviews', type=int, default=12)
    parser.add_argument('--votes', type=int, choices=(1, 3), default=1)
    args = parser.parse_args()
    if args.gemini and not os.environ.get('GEMINI_API_KEY', '').strip():
        parser.error('Set GEMINI_API_KEY in your environment for --gemini.')
    if args.max_reviews < 1:
        parser.error('--max-reviews must be positive')
    if not args.gemini and args.votes != 1:
        parser.error('--votes needs --gemini')
    return args


def main(args):
    import cv2
    sys.path.insert(0, str(ROOT/'src'))
    from tracker.water_roi import load_polygon

    video = args.video.resolve(strict=True)
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    for polygon in (args.water, args.deep_water):
        if polygon:
            load_polygon(polygon)
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0 or not cap.read()[0]:
            raise ValueError('Cannot read video')
    finally:
        cap.release()
    person, swimmer = checkpoints(args.weights.resolve())
    if args.device.startswith('cuda'):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Check your PyTorch install or use --device cpu.')
    out.mkdir(parents=True, exist_ok=False)
    times = {}
    env = dict(os.environ, YOLO_OFFLINE='True', HF_HUB_OFFLINE='1',
               YOLO_CONFIG_DIR=str(out/'config'), PYTHONUTF8='1')
    env.pop('GEMINI_API_KEY', None)
    env.pop('GOOGLE_API_KEY', None)

    def step(name, script, *params, review=False):
        print(f'[{name}]', flush=True)
        variables = env.copy()
        if review:
            variables['GEMINI_API_KEY'] = os.environ['GEMINI_API_KEY']
        start = time.perf_counter()
        subprocess.run([sys.executable, '-B', str(ROOT/'src'/script), *map(str, params)],
                       env=variables, cwd=ROOT, check=True)
        times[name] = round(time.perf_counter()-start, 3)

    yolo = out/'detections_coco.json'
    rf = out/'detections_rfdetr.json'
    fused = out/'detections.json'
    tracks = out/'tracks.json'
    linked = out/'tracks_relinked.json'
    water = args.water.resolve() if args.water else out/'water.json'
    if not args.water:
        step('water', 'tracker/auto_water_roi.py', '--video', video, '--output', water)
    for backend, weights, tag, label, size, dst in (
        ('yolo', person, 'coco_person', 'person', 640, yolo),
        ('rfdetr', swimmer, 'sds_rfdetr_swimmer', 'swimmer', 576, rf),
    ):
        step(backend, 'detector/run_detector.py', '--video', video, '--device', args.device,
             '--backend', backend, '--checkpoint', weights, '--model-tag', tag,
             '--classes', label, '--tile-size', size, '--score-thr', .15, '--output', dst)
    step('fusion', 'beach_fusion.py', '--land-detections', yolo, '--water-detections', rf,
         '--water-polygon', water, '--output', fused, '--max-water-specialist-area-ratio', .025)
    step('tracking', 'tracker/run_tracker.py', '--detections', fused, '--max-age', max(1,round(fps)),
         '--output', tracks)
    step('relink', 'tracker/relink_tracks.py', '--tracks', tracks, '--water-polygon', water,
         '--video', video, '--shore-buffer-px', 30, '--output', linked)
    common = ['--tracks', linked, '--video', video, '--water-polygon', water]
    if args.deep_water:
        common += ['--deep-water-polygon', args.deep_water.resolve()]
    render = [] if args.no_render else ['--vis-out', out/'beach_monitor.mp4',
                                        '--side-by-side-out', out/'comparison.mp4']
    if args.gemini:
        labels = out/'classifications_water.json'
        step('review', 'classifier/verify_beach_alerts.py', *common, '--output', labels,
             '--roi-dir', out/'rois', '--provider', 'vlm_gemini', '--vlm-policy', 'video_judge',
             '--vlm-media', 'video', '--max-tracks', args.max_reviews,
             '--vlm-confirm-alert-votes', args.votes, review=True)
        common.extend(['--classifications', labels])
    gate = 'vlm_confirm' if args.gemini else 'immediate'
    step('states', 'classifier/beach_states.py', *common, '--alert-gate', gate,
         '--output', out/'beach_states.json', *render)
    summary = dict(fps=fps, device=args.device, alert_gate=gate, stage_wall_seconds=times)
    (out/'run.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print('Saved:', out)


if __name__ == '__main__':
    try:
        main(cli())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
