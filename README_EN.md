# Coastal CCTV Drowning-Alert Pipeline

**[한국어](README.md) | English**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white) ![RF-DETR](https://img.shields.io/badge/RF--DETR-006B5B) ![YOLO26x](https://img.shields.io/badge/YOLO26x-243B53)

When a swimmer disappears behind a wave and reappears moments later, **can we keep tracking the same person and display the alert on that exact target?** This repository tracks per-person motion on coastal CCTV footage, flags sustained distress windows, and optionally reviews candidate clips with Gemini.

**Key Results** · based on [4-clip live benchmarks](docs/c1-live.csv) (and [26-video regression](docs/regression.md))

- **58.7% faster runtime** — On the same 609 frames across 4 clips, the two-model baseline (`YOLO26x + RF-DETR`) took 13m 05s, while the swimmer-focused **C1** pipeline (`RF-DETR` only) took 5m 24s (`1.88 FPS`), with additional GTX 1660 Ti optimizations cutting local processing by another **~20%** ([details](docs/c1.md)).
- **2/2 rescue target match** — C1 alerted on the actual rescue target in both rescue clips, with `0` false alarms on the Waikiki and Songjeong control clips.
- **Full 26-video review completed** — All 68 alert candidates across 26 videos (`3,801` frames) were reviewed (`4/9` distress clips alerted, `1/17` control/non-human-trap clips false-alarmed).

![Two frames from NSRI #1 showing CHECK at 8.88s and ALERT at 10.32s on swimmer #93](assets/c1/alert_en.jpg)

**Rescue Case 1 · Swimmer #93** — Detection dropped for 8 frames, yet the tracker re-acquired the same ID at `9.00s`. Timestamps above show positions in the rendered clip. [View tracking GIF & Gemini response](docs/c1.md)

[Setup](docs/setup.md) · [Timing CSV](docs/c1-live.csv) · [26-Video Regression](docs/regression.md) · [Extensions (SSPNet & 2Dseq)](docs/step-b.md) · [Baseline](docs/baseline.md) · [Notices](NOTICE.md)

## What Changed Across the Four Benchmark Clips

We compared runtime and alert targets between the **2-model baseline** (`YOLO26x + RF-DETR`) and **C1** (`RF-DETR` only) on the exact same frames and water ROIs.

| Clip | 2-Model | C1 | 2-Model Outcome | C1 Outcome |
|---|---:|---:|---|---|
| NSRI #1 · 16s | 151.54s | 62.09s | Target matched | **Target matched** |
| NSRI #2 · 9s | 59.22s | 23.17s | Missed | **Target matched** |
| Waikiki · 30s | 344.29s | 143.45s | None | None |
| Songjeong Surfing · 20s | 229.56s | 95.15s | 1 false alarm | **None** |
| **Total · Throughput** | **784.62s** | **323.86s** | **0.78 FPS** | **1.88 FPS** |

Measured once per clip on a GTX 1660 Ti Max-Q using identical sampled frames (~8 FPS stride) and water ROIs, including Gemini API wait time (excluding model load, warmup, and MP4 encoding).

### Songjeong Follow-Up · Finding Distant Surfers

[Setup](docs/setup.md) — Pass `--small-swimmers` to `scripts/c1.py` to enable distant-swimmer thresholds; omit it to keep default C1 settings.

With RF-DETR alone using tuned detection/tracking thresholds and automatic water-ROI estimation, **33 more of 62 annotations were detected, while 39 surfers sitting/waiting on boards were misclassified as swimming.**

| Metric | Default C1 · Fixed Water ROI | Distant Settings · Auto Water ROI |
|---|---:|---:|
| Person recall | 30.6% (19/62) | **83.9% (52/62)** |
| Detection precision | 95.0% (19/20) | 92.9% (52/56) |
| State accuracy | 31.6% (6/19) | 23.1% (12/52) |
| Review candidates | 14 | 22 → 21 |
| Final false alarms | 0 | 1 → **0** |

Arrows show before/after updating the [water relinking rule](docs/c1.md), re-evaluated from saved detections and cached Gemini responses.

Detection and state numbers come from manual review of 3 frames (2s, 10s, 18s), where the same person may appear across frames. Candidate and false-alarm counts cover the full 20s clip (`95.15s` runtime above is from the default C1 run).

<details>
<summary>Water ROI behavior and cause of the pre-fix false alarm</summary>

- **Distant settings**: detection score threshold `0.09`, tracker high/low thresholds `0.11 / 0.09`, merge center distance `12px`.
- **Automatic water ROI**: estimated once from 16 sampled frames and applied across all 160 frames.
- **18s camera angle shift**: under the same distant settings, fixed water ROI found `8/21` targets while automatic water ROI found `19/21`.
- **7.75s false alarm before fix**: Gemini judged track #102 as normal surfing, yet one alert frame remained because the 75th-percentile box diagonal (`12.69px`) stayed below the `14px` release threshold. The updated rule stops linking #215 (2.27× larger diagonal after a 23-frame gap) to #102, eliminating that false candidate.

</details>

## System Architecture

![Pipeline flow showing YOLO26x and RF-DETR detection fusion, per-person tracking and relinking, state classification, and optional Gemini review](assets/architecture.png)

The diagram shows the **default 2-model runner** covering both beach and water. **C1** drops YOLO in the first stage to focus solely on swimmers. Both runners record occlusion gaps and motion patterns per track ID.

### Why Both Runners Are Kept

[RF-DETR Medium fine-tuned on SeaDronesSee](https://huggingface.co/dronefreak/seadronessee-rfdetr-medium) targets small swimmers in maritime scenes. We measured the trade-off against combining it with YOLO26x for land-side monitoring:

| Use Case | Detector Configuration | Matched Water Observations | Matched Land Observations |
|---|---|---:|---:|
| [Full Beach · Default Runner](scripts/run.py) | YOLO26x + RF-DETR | **43/43** | **196/202** |
| [Swimmer-Focused · C1](scripts/c1.py) | RF-DETR only, fixed water ROI | 35/43 | 4/202 |

Evaluated manually across 9 frames from 3 clips (observation-level counts). We keep the 2-model runner when land-side pedestrians and shoreline waders must also be tracked. [State evaluation details](docs/regression.md)

## How a Single Swimmer Is Tracked

![Tracking replay for swimmer #93 showing detections, Kalman predictions, missed streak, and CHECK/ALERT transitions](assets/c1/track_en.gif)

**Track #93 timeline**: `WADE` → `2.52s SWIM` → `8.88s CHECK` → `10.32s ALERT`

- **Detection** — Estimates water boundaries, prunes non-water tiles ([water_tiles.py](src/detector/water_tiles.py)), and fuses full-frame + overlapping tile predictions in `FP32` (after measuring `FP16` ~3× slower for RF-DETR on GTX 1660 Ti).
- **Tracking** — Predicts positions with a Kalman filter during wave occlusions, relinks broken IDs every second, and selects candidates based on repeated misses and in-water stillness/thrashing.
- **Alert Verification** — When `--gemini` is enabled, worker threads asynchronously build a short ROI crop clip, context frame, and track summary (`c1_media.py`), optionally filter via `ActionScorer` ([action_scorer.py](scripts/action_scorer.py)), and confirm alerts with 3-vote Gemini review.

[Walk through water ROI, tiling, tracking, and Gemini payloads →](docs/c1.md)

<details>
<summary><strong>From 25 Configurations to C1 · Key Experiments</strong></summary>

| Experiment | Finding | Design Change |
|---|---|---|
| [25-config grid & A/B comparison](docs/experiments.md) | Config B fired an alert on Rescue #1, but on the wrong target. | Evaluated target-ID match separately from raw alert count. |
| [C1 speed optimizations](docs/c1-live.csv) | Swimmer-only detection, GPU tile batching, water-ROI tile pruning (`-21.5%` on 1080p), and async ROI media + prefetch (`-20.2%` on 30s NSRI) sped up local processing without changing candidates. | Separated C1 runner while preserving the 2-model runner. |
| [26-video regression check](docs/regression.md) | Rescue #2 required a deep-water boundary to trigger the stillness/thrashing rule. | Supported both auto water ROI and per-camera deep-water polygons. |

Early A/B runs used 600 uniformly sampled frames, while C1 live benchmarks used 609 fixed-stride frames. In the [26-video regression evaluation](docs/regression.md), all 68 candidates across 26 videos were reviewed end-to-end.

</details>

## Run Without Models or GPUs

Generate a [synthetic trajectory demo](assets/demo.mp4) on Python 3.12 with no GPU or API key required:

```bash
python -m pip install numpy scipy opencv-python "Pillow>=11" av
python scripts/demo.py --media
```

For real video inference, see [Setup & Weights](docs/setup.md). Outbound network requests are disabled by default unless `--gemini` is passed. This repository is a proof-of-concept tool intended to assist human monitoring.

## Team Research Background & Roles

Three researchers collaborated across tiny-object detection, temporal drowning action classification, and end-to-end coastal alerting. This repository packages the end-to-end coastal CCTV alert pipeline validated on real rescue footage, alongside follow-up integration benchmarks ([docs/step-b.md](docs/step-b.md)).

| Contributor | Research Focus |
|---|---|
| [**Jinsung Kim**](https://github.com/jinsunghub) | End-to-end coastal CCTV alert pipeline (`RF-DETR`, water ROI, Kalman relinking, Gemini review, C1 optimization) and rescue video validation |
| [**Taein Kim**](https://github.com/taein0926) | Tiny swimmer detector benchmarking, `SSPNet` fine-tuning, and external beach recall evaluation |
| [**Sinjeong Kang**](https://github.com/seen02) | Temporal drowning action classifier comparison (`2Dseq-tiny`, `YOLO11-LiB`, `H20Saver`) |

## Limitations & Future Work

- **Alert coverage** — Across the [26-video evaluation](docs/regression.md), `4/9` distress clips alerted (`44.4%`) and `1/17` control/trap clips produced a false alarm (`5.9%`). Two distress clips (`V10`, `V13`) produced zero candidates due to missed detections.
- **Throughput** — Sampled at ~8 FPS, C1 runs at `1.88–3.22 FPS` on a laptop GTX 1660 Ti Max-Q (`74.55s` local analysis on a 30s 720p clip). Real-time deployment requires desktop/server-class GPUs.
- **Distant action classification** — Offline A/B replay showed naive `RF-DETR + SSPNet` fusion did not recover `V10` while increasing normal-swimmer review candidates (`1 → 3` on `V17`) ([docs/step-b.md](docs/step-b.md)). Future work can drop trained `2Dseq-tiny` weights into the `ActionScorer` hook (`scripts/action_scorer.py`) to filter swimming vs. distress before Gemini review.
