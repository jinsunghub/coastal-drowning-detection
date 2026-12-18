<div align="center">

<img src="assets/logo-mark.svg" width="64" height="64" alt="Coastal Drowning Detection logo">

# Coastal Drowning Detection

### From coastal CCTV waves to verified distress alerts — tracking the same swimmer through every occlusion.

**RF-DETR · YOLO26x · Kalman Re-ID · Gemini 3-Vote Review**

Local-first candidate detection with water-ROI tile pruning, Kalman wave-occlusion ID relinking,<br>
and optional asynchronous 3-vote Gemini verification — validated on real coastal rescue footage.

[![CI](https://github.com/jinsunghub/coastal-drowning-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/jinsunghub/coastal-drowning-detection/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![RF-DETR](https://img.shields.io/badge/RF--DETR-006B5B)](https://huggingface.co/dronefreak/seadronessee-rfdetr-medium)
[![YOLO26x](https://img.shields.io/badge/YOLO26x-243B53)](scripts/run.py)

[Quick start](#quick-start) · [Why C1?](#built-for-real-coastal-cctv-ready-for-full-beach-monitoring) · [Benchmarks](#benchmarks) · [How it works](#how-it-works) · [Architecture](#architecture) · [Team](#team--limitations)

**English** · [한국어](README.ko.md)

</div>

---

When a swimmer disappears behind a wave and reappears moments later, **can we keep tracking the same person and display the alert on that exact target?** This pipeline tracks per-person motion on coastal CCTV footage, flags sustained in-water distress windows locally, and optionally reviews candidate clips with Gemini (`58.7%` faster runtime, `2/2` rescue target match with `0` false alarms across Waikiki and Songjeong controls, and `68` alert candidates reviewed across `26` videos / `3,801` frames).

[![Tracking replay for swimmer #93 showing detections, Kalman predictions, missed streak, and CHECK/ALERT transitions](assets/c1/track_en.gif)](assets/c1/track_en.gif)

<sub>Rescue Case 1 · Swimmer #93: <code>WADE → 2.52s SWIM → 8.88s CHECK → 10.32s ALERT</code> — detection dropped for 8 frames behind waves, yet the Kalman tracker re-acquired the same ID at <code>9.00s</code>. Click the image to inspect full-size.</sub>

---

## Built for Real Coastal CCTV. Ready for Full-Beach Monitoring.

Two execution modes share the same tracking, relinking, and verification core — pick **C1** for faster swimmer-focused inference or the **default 2-model runner** when shoreline pedestrians must also be tracked.

| Swimmer-Focused C1 (`scripts/c1.py`) | Full-Beach Runner (`scripts/run.py`) |
|---|---|
| **58.7% faster 4-clip runtime** — drops YOLO in stage 1 (`RF-DETR` only), cutting 609-frame analysis from **13m 05s → 5m 24s** (`1.88 FPS`) | **Complete beach + water coverage** — fuses `YOLO26x + RF-DETR` (`43/43` matched water & `196/202` matched land observations) |
| **Water-ROI tile pruning** — skips dry-land tiles ([water_tiles.py](src/detector/water_tiles.py)), cutting 1080p local compute by **21.5%** with no candidate loss | **Local-first by default** — runs candidate detection offline with outbound network calls disabled unless `--gemini` is explicitly passed |
| **2/2 rescue target match** — triggers alerts on the actual rescue target in NSRI #1 and #2 with **0** false alarms on Waikiki & Songjeong controls | **Async ROI media & ActionScorer hook** — background ROI clip prefetch (`-20.2%` on 30s NSRI) plus optional pre-VLM filtering ([action_scorer.py](scripts/action_scorer.py)) |
| **Distant-swimmer preset (`--small-swimmers`)** — raises Songjeong recall from **30.6% → 83.9%** (`52/62`) while keeping **0** final false alarms | **Zero-GPU synthetic demo & CI** — deterministic trajectory generator ([demo.py](scripts/demo.py)) and `pytest` suite verify tracking & contracts offline |

---

## Benchmarks

### 4-Clip Live Comparison (2-Model Baseline vs. C1)

Runtime and alert targets compared on identical sampled frames and fixed water ROIs across the four benchmark clips.

| Clip | 2-Model (`YOLO26x + RF-DETR`) | C1 (`RF-DETR` only) | 2-Model Outcome | C1 Outcome |
|---|---:|---:|---|---|
| NSRI #1 · 16s | 151.54s | 62.09s | Target matched | **Target matched** |
| NSRI #2 · 9s | 59.22s | 23.17s | Missed | **Target matched** |
| Waikiki · 30s | 344.29s | 143.45s | None | None |
| Songjeong Surfing · 20s | 229.56s | 95.15s | 1 false alarm | **None** |
| **Total · Throughput** | **784.62s (0.78 FPS)** | **323.86s (1.88 FPS)** | — | **58.7% faster · 2/2 matched** |

<sub>Measured once per clip on a GTX 1660 Ti Max-Q (`609` frames total at ~8 FPS stride), including Gemini API wait time and excluding model load, warmup, and MP4 encoding. Full logs in [docs/c1-live.csv](docs/c1-live.csv).</sub>

### Songjeong Follow-Up · Finding Distant Surfers (`--small-swimmers`)

Pass `--small-swimmers` to [scripts/c1.py](scripts/c1.py) for distant-swimmer thresholds; omit it to keep default C1 settings. With tuned thresholds and automatic water-ROI estimation, **33 more of 62 annotations were detected, while 39 surfers sitting/waiting on boards were misclassified as swimming.**

| Metric | Default C1 · Fixed Water ROI | Distant Settings · Auto Water ROI |
|---|---:|---:|
| Person recall | 30.6% (19/62) | **83.9% (52/62)** |
| Detection precision | 95.0% (19/20) | 92.9% (52/56) |
| State accuracy | 31.6% (6/19) | 23.1% (12/52) |
| Review candidates | 14 | 22 → 21 |
| Final false alarms | 0 | 1 → **0** |

<sub>Arrows show before/after updating the [water relinking rule](docs/c1.md) on saved detections and cached Gemini responses. Detection/state metrics are manual counts across 3 frames (`2s`, `10s`, `18s`); candidate/false-alarm counts cover the full `20s` clip (`95.15s` runtime above is from default C1).</sub>

<details>
<summary>Water ROI behavior and cause of the pre-fix false alarm</summary>

- **Distant settings**: detection score threshold `0.09`, tracker high/low thresholds `0.11 / 0.09`, merge center distance `12px`.
- **Automatic water ROI**: estimated once from 16 sampled frames and applied across all 160 frames.
- **18s camera angle shift**: under the same distant settings, fixed water ROI found `8/21` targets while automatic water ROI found `19/21`.
- **7.75s false alarm before fix**: Gemini judged track #102 as normal surfing, yet one alert frame remained because the 75th-percentile box diagonal (`12.69px`) stayed below the `14px` release threshold. The updated rule stops linking #215 (`2.27×` larger diagonal after a `23`-frame gap) to #102, eliminating that false candidate.

</details>

<details>
<summary>From 25 Configurations to C1 · Key Experiments</summary>

| Experiment | Finding | Design Change |
|---|---|---|
| [25-config grid & A/B comparison](docs/experiments.md) | Config B fired an alert on Rescue #1, but on the wrong target. | Evaluated target-ID match separately from raw alert count. |
| [C1 speed optimizations](docs/c1-live.csv) | Swimmer-only detection, GPU tile batching, water-ROI tile pruning (`-21.5%` on 1080p), and async ROI media + prefetch (`-20.2%` on 30s NSRI) sped up local processing without changing candidates. | Separated C1 runner while preserving the 2-model runner. |
| [26-video regression check](docs/regression.md) | Rescue #2 required a deep-water boundary to trigger the stillness/thrashing rule. | Supported both auto water ROI and per-camera deep-water polygons. |

<sub>Early A/B runs used 600 uniformly sampled frames, while C1 live benchmarks used 609 fixed-stride frames. In the [26-video regression evaluation](docs/regression.md), all 68 candidates across 26 videos (`3,801` frames) were reviewed end-to-end.</sub>

</details>

---

## How It Works

<table>
<tr>
<td width="380" align="center">
<a href="assets/c1/alert_en.jpg">
<img src="assets/c1/alert_en.jpg" width="360" alt="Two frames from NSRI #1 showing CHECK at 8.88s and ALERT at 10.32s on swimmer #93">
</a>
</td>
<td valign="top">
<h3>Rescue Case 1 · Swimmer #93</h3>
<p>Detection dropped for 8 frames behind breaking waves, yet the tracker re-linked the same person at <code>9.00s</code> and escalated <code>CHECK (8.88s) → ALERT (10.32s)</code> on track #93.</p>
<ol>
<li><b>Detection &amp; Water Tiling</b> — Estimates water boundaries, prunes dry tiles (<a href="src/detector/water_tiles.py">water_tiles.py</a>), and fuses full-frame + overlapping tile predictions in <code>FP32</code> (measured ~3× faster than <code>FP16</code> for RF-DETR on GTX 1660 Ti).</li>
<li><b>Kalman Tracking &amp; Re-ID</b> — Predicts positions during wave occlusions, relinks broken IDs every second, and flags sustained in-water stillness, thrashing, or repeated misses.</li>
<li><b>Async 3-Vote Gemini Verification</b> — With <code>--gemini</code>, worker threads build an ROI crop clip, context frame, and track summary (<a href="scripts/c1_media.py">c1_media.py</a>), optionally score via <a href="scripts/action_scorer.py">action_scorer.py</a>, and confirm alerts with 3-vote review.</li>
</ol>
<p><a href="docs/c1.md">Walk through water ROI, tiling, tracking &amp; Gemini payloads →</a></p>
<sub>Timestamps mark positions in the rendered NSRI #1 output clip. Click the image to enlarge.</sub>
</td>
</tr>
</table>

---

## Architecture

[![Pipeline flow showing YOLO26x and RF-DETR detection fusion, per-person tracking and relinking, state classification, and optional Gemini review](assets/architecture.png)](assets/architecture.png)

<sub>End-to-end pipeline for the default 2-model runner covering beach and water; C1 omits YOLO26x in stage 1 to focus compute on swimmers while sharing tracking, relinking, and optional Gemini review.</sub>

### Why Both Runners Are Kept

[RF-DETR Medium fine-tuned on SeaDronesSee](https://huggingface.co/dronefreak/seadronessee-rfdetr-medium) targets tiny swimmers in maritime scenes. We keep both runners because combining with `YOLO26x` remains essential when shoreline pedestrians and waders must also be monitored:

| Runner | Detector Configuration | Matched Water Observations | Matched Land Observations |
|---|---|---:|---:|
| [Full Beach · Default Runner](scripts/run.py) | `YOLO26x + RF-DETR` | **43/43** | **196/202** |
| [Swimmer-Focused · C1](scripts/c1.py) | `RF-DETR` only, fixed water ROI | 35/43 | 4/202 |

<sub>Manual observation-level counts across 9 frames from 3 clips (same person may appear across frames). See [docs/regression.md](docs/regression.md) for state-level criteria and results.</sub>

---

## Quick Start

### 1. Run the synthetic demo (no GPU or API key)

Generate a [synthetic trajectory demo](assets/demo.mp4) on Python 3.12 without model weights or network calls:

```bash
python -m pip install numpy scipy opencv-python "Pillow>=11" av
python scripts/demo.py --media
```

### 2. Run on real coastal CCTV footage

Install full dependencies and weights via [Setup & Weights](docs/setup.md), then choose the runner matching your scene:

| Mode | Command | Best For |
|---|---|---|
| Swimmer-focused local run | `python scripts/c1.py --video <path>` | Fastest water-only detection & tracking (offline) |
| Distant surfers / small targets | `python scripts/c1.py --video <path> --small-swimmers` | Long-range coastal cameras with auto water ROI |
| Gemini-verified alerts | `python scripts/c1.py --video <path> --gemini` | 3-vote VLM review on flagged distress candidates |
| Full beach + shoreline | `python scripts/run.py --video <path>` | Tracking both beachgoers and swimmers |

### 3. Run the test suite

```bash
python -m pytest -q
```

<sub>Outbound network requests are disabled by default unless <code>--gemini</code> is passed. This repository is a proof-of-concept tool intended to assist human monitoring.</sub>

---

## Team & Limitations

Three researchers collaborated across tiny-object detection, temporal drowning action classification, and end-to-end coastal alerting. This repository packages the end-to-end pipeline validated on real rescue footage alongside follow-up integration benchmarks ([docs/step-b.md](docs/step-b.md)).

| Contributor | Research Focus |
|---|---|
| [**Jinsung Kim**](https://github.com/jinsunghub) | End-to-end coastal CCTV alert pipeline (`RF-DETR`, water ROI, Kalman relinking, Gemini review, C1 optimization) and rescue video validation |
| [**Taein Kim**](https://github.com/taein0926) | Tiny swimmer detector benchmarking, `SSPNet` fine-tuning, and external beach recall evaluation |
| [**Sinjeong Kang**](https://github.com/seen02) | Temporal drowning action classifier comparison (`2Dseq-tiny`, `YOLO11-LiB`, `H20Saver`) |

### Known Limitations & Future Work

- **Alert coverage** — Across the [26-video evaluation](docs/regression.md), `4/9` distress clips alerted (`44.4%`) and `1/17` control/trap clips produced a false alarm (`5.9%`). Two distress clips (`V10`, `V13`) produced zero candidates due to missed detections.
- **Throughput** — Sampled at ~8 FPS, C1 runs at `1.88–3.22 FPS` on a laptop GTX 1660 Ti Max-Q (`74.55s` local analysis on a 30s 720p clip). Real-time deployment requires desktop/server-class GPUs.
- **Distant action classification** — Offline A/B replay showed naive `RF-DETR + SSPNet` fusion did not recover `V10` while increasing normal-swimmer review candidates (`1 → 3` on `V17`) ([docs/step-b.md](docs/step-b.md)). Future work can drop trained `2Dseq-tiny` weights into the `ActionScorer` hook ([scripts/action_scorer.py](scripts/action_scorer.py)) to filter swimming vs. distress before Gemini review.

---

## Find Out More

| Looking for… | Read |
|---|---|
| Installation · weights · CLI flags | [Setup & Weights](docs/setup.md) |
| Visual walkthrough (ROI → tiling → Kalman → Gemini) | [C1 Walkthrough](docs/c1.md) |
| Raw 4-clip benchmark timings | [4-Clip Live CSV](docs/c1-live.csv) |
| 26-video regression & 68-candidate review | [26-Video Regression](docs/regression.md) |
| 25-config grid & early A/B runs | [Experiments](docs/experiments.md) |
| SSPNet & 2Dseq-tiny integration study | [Follow-up Benchmarks](docs/step-b.md) |
| Baseline runner benchmarks | [Baseline](docs/baseline.md) |
| Data sources & third-party notices | [Notices](NOTICE.md) |
